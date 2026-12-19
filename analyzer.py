"""Core pandas analytics, validation, prompt building, Groq API, and Responsible AI helpers.

Kept separate from Streamlit UI code in app.py so every non-UI requirement
and edge case can be directly unit-tested with pytest.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, IO

import pandas as pd

REQUIRED_COLUMNS = [
    "post_id",
    "platform",
    "post_type",
    "posted_at",
    "caption",
    "likes",
    "comments",
    "shares",
]

WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

DEFAULT_MODEL = "llama-3.3-70b-versatile"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

# Terms flagged in hashtag safety checks (Responsible AI)
SENSITIVE_HASHTAG_TERMS = {
    "guaranteed",
    "guaranteedprofit",
    "getrichquick",
    "easycash",
    "scam",
    "fake",
    "clickbait",
    "cureall",
    "miraclecure",
    "instantcure",
    "hate",
    "harassment",
    "bully",
    "nsfw",
    "gambling",
    "pyramid",
    "ponzi",
    "fraud",
    "leak",
    "doxx",
    "illegal",
    "hacked",
    "misinfo",
    "fakenews",
    "spam",
    "buyfollowers",
    "freefollowers",
    "riskfree",
}

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")
HASHTAG_PATTERN = re.compile(r"#([A-Za-z0-9_]+)")

# Unicode emoji & symbol character matcher (covers BMP misc symbols & SMP emojis)
EMOJI_CHAR_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "\U00002B00-\U00002BFF"
    "\U0000FE0F"
    "\U0000200D"
    "]"
)


class DataValidationError(ValueError):
    """Raised when an uploaded CSV fails schema, empty, or date validation."""


@dataclass
class ValidationResult:
    df: pd.DataFrame
    warnings: list[str]
    dropped_invalid_dates: int
    date_only_timestamps: bool


def contains_emoji(text: str) -> bool:
    """Return True if the caption contains at least one emoji character."""
    return bool(EMOJI_CHAR_PATTERN.search(str(text or "")))


def is_emoji_only(text: str) -> bool:
    """Return True if a non-empty caption consists solely of emojis/whitespace."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return False
    without_emojis = EMOJI_CHAR_PATTERN.sub("", cleaned)
    without_ws = re.sub(r"\s+", "", without_emojis)
    return len(without_ws) == 0


def extract_hashtags(text: str) -> list[str]:
    """Extract hashtag tokens (without '#') from a caption."""
    return HASHTAG_PATTERN.findall(str(text or ""))


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace/punctuation for similarity comparisons."""
    cleaned = re.sub(r"[^\w\s]", " ", str(text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def load_prompt(filename: str) -> str:
    """Read a prompt template from the prompts/ directory."""
    path = PROMPTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


def detect_pii_warnings(captions: pd.Series) -> list[str]:
    """Scan uploaded captions for obvious email addresses or phone numbers."""
    warnings: list[str] = []
    email_hits = captions.apply(lambda c: bool(EMAIL_PATTERN.search(c))).sum()
    phone_hits = captions.apply(lambda c: bool(PHONE_PATTERN.search(c))).sum()
    if email_hits > 0:
        warnings.append(
            f"Privacy notice: {int(email_hits)} caption(s) appear to contain email addresses. "
            "Please do not upload personal or confidential data."
        )
    if phone_hits > 0:
        warnings.append(
            f"Privacy notice: {int(phone_hits)} caption(s) appear to contain phone numbers. "
            "Please do not upload personal or confidential data."
        )
    return warnings


def load_and_validate_csv(file_or_path: str | Path | IO[Any]) -> ValidationResult:
    """Read, validate, clean, and enrich a social_posts CSV file with pandas."""
    try:
        df = pd.read_csv(file_or_path)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("The uploaded CSV file is completely empty.") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"Could not parse CSV structure: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError(
            "Unable to decode file as UTF-8 text. Please upload a valid CSV file."
        ) from exc
    except Exception as exc:
        raise DataValidationError(f"Unable to read CSV file: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise DataValidationError("The uploaded CSV file contains no rows of data.")

    # Normalize accidental whitespace around headers
    df.columns = [str(col).strip() for col in df.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DataValidationError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    warnings: list[str] = []
    cleaned = df.copy()

    # Clean text fields
    cleaned["platform"] = cleaned["platform"].fillna("Unknown").astype(str).str.strip()
    cleaned["post_type"] = cleaned["post_type"].fillna("Unknown").astype(str).str.strip()
    cleaned["caption"] = cleaned["caption"].fillna("").astype(str)

    # Parse timestamps
    raw_count = len(cleaned)
    cleaned["posted_at"] = pd.to_datetime(cleaned["posted_at"], errors="coerce")
    dropped_invalid_dates = int(cleaned["posted_at"].isna().sum())
    if dropped_invalid_dates > 0:
        cleaned = cleaned.dropna(subset=["posted_at"]).copy()
        warnings.append(
            f"Dropped {dropped_invalid_dates} row(s) with invalid or missing posted_at timestamps."
        )

    if cleaned.empty:
        raise DataValidationError(
            "No valid posting dates were found in the `posted_at` column. "
            "Use a format like YYYY-MM-DD HH:MM:SS."
        )

    # Convert engagement metrics safely
    negative_count = 0
    for col in ["likes", "comments", "shares"]:
        numeric = pd.to_numeric(cleaned[col], errors="coerce").fillna(0)
        negative_count += int((numeric < 0).sum())
        cleaned[col] = numeric.clip(lower=0).astype(int)

    if negative_count > 0:
        warnings.append(
            f"Clipped {negative_count} negative engagement value(s) to 0."
        )

    # Compute derived columns strictly with pandas
    cleaned["engagement"] = cleaned["likes"] + cleaned["comments"] + cleaned["shares"]
    cleaned["day"] = cleaned["posted_at"].dt.day_name()
    cleaned["hour"] = cleaned["posted_at"].dt.hour
    cleaned["is_emoji_only"] = cleaned["caption"].apply(is_emoji_only)
    cleaned["hashtag_count"] = cleaned["caption"].apply(lambda c: len(extract_hashtags(c)))
    cleaned["has_question"] = cleaned["caption"].str.contains(r"\?", regex=True)

    # Check whether timestamps are date-only (all midnight)
    date_only_timestamps = bool(
        (cleaned["posted_at"].dt.hour == 0).all()
        and (cleaned["posted_at"].dt.minute == 0).all()
        and (cleaned["posted_at"].dt.second == 0).all()
    )
    if date_only_timestamps:
        warnings.append(
            "All `posted_at` values appear to be date-only (00:00:00). "
            "Include clock times (e.g., 2025-01-02 18:30:00) for accurate hourly insights."
        )

    # Check for zero-engagement rows
    zero_count = int((cleaned["engagement"] == 0).sum())
    if zero_count == len(cleaned):
        warnings.append(
            "All posts in this dataset have zero engagement (0 likes, comments, and shares). "
            "Best-time rankings are based on tie-breaking order."
        )
    elif zero_count > 0:
        warnings.append(
            f"Detected {zero_count} post(s) with zero engagement. Included in averages and analysis."
        )

    # Check for emoji-only rows
    emoji_only_count = int(cleaned["is_emoji_only"].sum())
    if emoji_only_count > 0:
        warnings.append(
            f"Detected {emoji_only_count} emoji-only caption(s). Handled safely in pattern metrics."
        )

    # Responsible AI: warn if dataset appears to include PII
    warnings.extend(detect_pii_warnings(cleaned["caption"]))

    # Ensure clean reset index
    cleaned = cleaned.reset_index(drop=True)

    return ValidationResult(
        df=cleaned,
        warnings=warnings,
        dropped_invalid_dates=dropped_invalid_dates,
        date_only_timestamps=date_only_timestamps,
    )


def compute_performance_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute all totals, averages, breakdowns, and best posting slot with pandas."""
    if df.empty:
        raise DataValidationError("Cannot summarize an empty dataset.")

    total_posts = int(len(df))
    total_likes = int(df["likes"].sum())
    total_comments = int(df["comments"].sum())
    total_shares = int(df["shares"].sum())
    total_engagement = int(df["engagement"].sum())
    avg_engagement = round(float(df["engagement"].mean()), 2)
    median_engagement = round(float(df["engagement"].median()), 2)
    zero_engagement_count = int((df["engagement"] == 0).sum())
    all_zero = total_engagement == 0

    by_type = (
        df.groupby("post_type", as_index=False)
        .agg(
            avg_engagement=("engagement", "mean"),
            total_engagement=("engagement", "sum"),
            posts=("post_id", "count"),
        )
        .sort_values(["avg_engagement", "posts"], ascending=[False, False])
        .reset_index(drop=True)
    )
    by_type["avg_engagement"] = by_type["avg_engagement"].round(2)

    by_platform = (
        df.groupby("platform", as_index=False)
        .agg(
            avg_engagement=("engagement", "mean"),
            total_engagement=("engagement", "sum"),
            posts=("post_id", "count"),
        )
        .sort_values(["avg_engagement", "posts"], ascending=[False, False])
        .reset_index(drop=True)
    )
    by_platform["avg_engagement"] = by_platform["avg_engagement"].round(2)

    by_day = (
        df.groupby("day", as_index=False)
        .agg(
            avg_engagement=("engagement", "mean"),
            posts=("post_id", "count"),
        )
    )
    by_day["day_rank"] = by_day["day"].apply(
        lambda d: WEEKDAY_ORDER.index(d) if d in WEEKDAY_ORDER else 99
    )
    by_day = by_day.sort_values("day_rank").drop(columns=["day_rank"]).reset_index(drop=True)
    by_day["avg_engagement"] = by_day["avg_engagement"].round(2)

    by_hour = (
        df.groupby("hour", as_index=False)
        .agg(
            avg_engagement=("engagement", "mean"),
            posts=("post_id", "count"),
        )
        .sort_values("hour")
        .reset_index(drop=True)
    )
    by_hour["avg_engagement"] = by_hour["avg_engagement"].round(2)
    by_hour["hour_label"] = by_hour["hour"].apply(lambda h: f"{int(h):02d}:00")

    # Best (day, hour) combined slot — avoids suggesting a day+hour pair that never existed
    by_slot = (
        df.groupby(["day", "hour"], as_index=False)
        .agg(
            avg_engagement=("engagement", "mean"),
            posts=("post_id", "count"),
        )
        .sort_values(["avg_engagement", "posts", "hour"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    by_slot["avg_engagement"] = by_slot["avg_engagement"].round(2)

    top_slot = by_slot.iloc[0]
    best_day = str(top_slot["day"])
    best_hour = int(top_slot["hour"])
    best_slot_avg = float(top_slot["avg_engagement"])
    best_slot_posts = int(top_slot["posts"])
    best_time = f"{best_day}, {best_hour:02d}:00"

    best_post_type = str(by_type.iloc[0]["post_type"])
    best_platform = str(by_platform.iloc[0]["platform"])

    return {
        "total_posts": total_posts,
        "total_likes": total_likes,
        "total_comments": total_comments,
        "total_shares": total_shares,
        "total_engagement": total_engagement,
        "avg_engagement": avg_engagement,
        "median_engagement": median_engagement,
        "zero_engagement_count": zero_engagement_count,
        "all_zero_engagement": all_zero,
        "by_type": by_type,
        "by_platform": by_platform,
        "by_day": by_day,
        "by_hour": by_hour,
        "by_slot": by_slot,
        "best_day": best_day,
        "best_hour": best_hour,
        "best_time": best_time,
        "best_slot_avg": best_slot_avg,
        "best_slot_posts": best_slot_posts,
        "best_post_type": best_post_type,
        "best_platform": best_platform,
        "allowed_platforms": sorted(df["platform"].dropna().unique().tolist()),
        "allowed_post_types": sorted(df["post_type"].dropna().unique().tolist()),
    }


def get_top_posts(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return top N posts by engagement score (deterministic tie-break by post_id)."""
    limit = min(max(1, n), len(df))
    return (
        df.sort_values(["engagement", "likes", "comments"], ascending=[False, False, False])
        .head(limit)
        .reset_index(drop=True)
    )


def extract_caption_patterns(top_posts: pd.DataFrame) -> dict[str, Any]:
    """Compute caption pattern statistics strictly with pandas on the top posts."""
    captions = top_posts["caption"].fillna("").astype(str)
    sample_size = int(len(captions))

    lengths = captions.str.len()
    avg_length = round(float(lengths.mean()), 1) if sample_size else 0.0
    min_length = int(lengths.min()) if sample_size else 0
    max_length = int(lengths.max()) if sample_size else 0

    hashtag_lists = captions.apply(extract_hashtags)
    hashtag_counts = hashtag_lists.apply(len)
    avg_hashtags = round(float(hashtag_counts.mean()), 2) if sample_size else 0.0

    tag_counter: Counter[str] = Counter()
    for tags in hashtag_lists:
        for tag in tags:
            tag_counter[f"#{tag.lower()}"] += 1
    top_hashtags = [tag for tag, _ in tag_counter.most_common(6)]

    question_count = int(captions.str.contains(r"\?", regex=True).sum())
    question_pct = round((question_count / sample_size) * 100, 1) if sample_size else 0.0

    emoji_post_count = int(captions.apply(contains_emoji).sum())
    emoji_only_count = int(captions.apply(is_emoji_only).sum())

    return {
        "sample_size": sample_size,
        "avg_length": avg_length,
        "min_length": min_length,
        "max_length": max_length,
        "avg_hashtags": avg_hashtags,
        "top_hashtags": top_hashtags,
        "question_count": question_count,
        "question_pct": question_pct,
        "emoji_post_count": emoji_post_count,
        "emoji_only_count": emoji_only_count,
    }


def build_minimal_top_posts_payload(top_posts: pd.DataFrame) -> list[dict[str, Any]]:
    """Select ONLY the columns needed for LLM prompts — never pass the whole CSV."""
    cols = ["post_id", "platform", "post_type", "caption", "engagement"]
    available = [c for c in cols if c in top_posts.columns]
    return top_posts[available].to_dict(orient="records")


def build_pattern_prompt(
    patterns: dict[str, Any],
    summary: dict[str, Any],
    top_posts: pd.DataFrame,
) -> str:
    """Populate prompts/pattern_analysis.txt with pandas-computed stats only."""
    template = load_prompt("pattern_analysis.txt")
    top_posts_json = json.dumps(build_minimal_top_posts_payload(top_posts), ensure_ascii=False, indent=2)
    return template.format(
        avg_length=patterns["avg_length"],
        min_length=patterns["min_length"],
        max_length=patterns["max_length"],
        avg_hashtags=patterns["avg_hashtags"],
        top_hashtags=", ".join(patterns["top_hashtags"]) if patterns["top_hashtags"] else "None",
        question_count=patterns["question_count"],
        sample_size=patterns["sample_size"],
        question_pct=patterns["question_pct"],
        emoji_post_count=patterns["emoji_post_count"],
        emoji_only_count=patterns["emoji_only_count"],
        best_time=summary["best_time"],
        best_post_type=summary["best_post_type"],
        top_posts_json=top_posts_json,
    )


def build_ideas_prompt(
    patterns: dict[str, Any],
    summary: dict[str, Any],
    top_posts: pd.DataFrame,
    version: str = "v2",
) -> str:
    """Populate generate_ideas prompt (v1 or v2) with pandas-computed metrics only."""
    filename = "generate_ideas_v2.txt" if version == "v2" else "generate_ideas_v1.txt"
    template = load_prompt(filename)
    top_posts_json = json.dumps(build_minimal_top_posts_payload(top_posts), ensure_ascii=False, indent=2)
    return template.format(
        best_time=summary["best_time"],
        best_post_type=summary["best_post_type"],
        allowed_platforms=", ".join(summary["allowed_platforms"]),
        allowed_post_types=", ".join(summary["allowed_post_types"]),
        avg_length=int(round(patterns["avg_length"])),
        min_length=patterns["min_length"],
        max_length=patterns["max_length"],
        avg_hashtags=patterns["avg_hashtags"],
        top_hashtags=", ".join(patterns["top_hashtags"]) if patterns["top_hashtags"] else "None",
        question_count=patterns["question_count"],
        sample_size=patterns["sample_size"],
        question_pct=patterns["question_pct"],
        emoji_post_count=patterns["emoji_post_count"],
        top_posts_json=top_posts_json,
    )


def strip_code_fences(raw_text: str) -> str:
    """Remove optional markdown JSON fences and extract the JSON array slice."""
    cleaned = str(raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned.startswith("["):
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


def validate_generated_ideas(
    raw_text: str,
    expected_best_time: str,
    allowed_platforms: list[str] | None = None,
    allowed_post_types: list[str] | None = None,
    expected_count: int = 5,
) -> list[dict[str, str]]:
    """Parse and strictly verify AI-returned JSON ideas, including critical best_time rule."""
    if not raw_text or not str(raw_text).strip():
        raise ValueError("AI returned an empty response.")

    cleaned = strip_code_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"AI output was not valid JSON: {exc}") from exc

    if not isinstance(parsed, list):
        raise ValueError("AI output must be a JSON array of idea objects.")

    if len(parsed) != expected_count:
        raise ValueError(
            f"AI returned {len(parsed)} idea(s); expected exactly {expected_count}."
        )

    required_keys = ["platform", "post_type", "caption", "best_time"]
    validated: list[dict[str, str]] = []
    allowed_plat_set = {p.lower() for p in allowed_platforms} if allowed_platforms else None
    allowed_type_set = {t.lower() for t in allowed_post_types} if allowed_post_types else None

    for idx, item in enumerate(parsed, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Idea #{idx} is not a JSON object.")

        missing = [k for k in required_keys if k not in item]
        if missing:
            raise ValueError(f"Idea #{idx} is missing required field(s): {', '.join(missing)}.")

        platform = str(item["platform"]).strip()
        post_type = str(item["post_type"]).strip()
        caption = str(item["caption"]).strip()
        best_time = str(item["best_time"]).strip()

        if not platform or not post_type or not caption or not best_time:
            raise ValueError(f"Idea #{idx} contains an empty required field.")

        # CRITICAL AI RULE: best_time MUST match pandas-computed slot exactly
        if best_time != expected_best_time:
            raise ValueError(
                f"Critical AI Rule failed on Idea #{idx}: returned best_time "
                f"'{best_time}' does not match pandas-computed slot '{expected_best_time}'."
            )

        if allowed_plat_set and platform.lower() not in allowed_plat_set:
            raise ValueError(
                f"Idea #{idx} returned platform '{platform}', which is not in dataset platforms "
                f"({', '.join(allowed_platforms or [])})."
            )

        if allowed_type_set and post_type.lower() not in allowed_type_set:
            raise ValueError(
                f"Idea #{idx} returned post_type '{post_type}', which is not in dataset types "
                f"({', '.join(allowed_post_types or [])})."
            )

        validated.append(
            {
                "platform": platform,
                "post_type": post_type,
                "caption": caption,
                "best_time": best_time,
            }
        )

    return validated


def has_consecutive_word_overlap(candidate: str, reference: str, min_words: int = 6) -> bool:
    """Return True if candidate shares a run of `min_words` consecutive normalized words."""
    cand_words = normalize_text(candidate).split()
    ref_words = normalize_text(reference).split()
    if len(cand_words) < min_words or len(ref_words) < min_words:
        return False
    ref_ngrams = {
        tuple(ref_words[i : i + min_words]) for i in range(len(ref_words) - min_words + 1)
    }
    return any(
        tuple(cand_words[i : i + min_words]) in ref_ngrams
        for i in range(len(cand_words) - min_words + 1)
    )


def run_responsible_ai_checks(
    ideas: list[dict[str, str]],
    existing_captions: list[str],
) -> list[dict[str, Any]]:
    """Audit each generated idea for originality, safe hashtags, and PII."""
    normalized_existing = [normalize_text(c) for c in existing_captions if str(c).strip()]
    results: list[dict[str, Any]] = []

    for idx, idea in enumerate(ideas, start=1):
        caption = idea["caption"]
        norm_cap = normalize_text(caption)

        exact_copy = bool(norm_cap) and norm_cap in normalized_existing
        max_similarity = 0.0
        phrase_overlap = False

        if norm_cap and normalized_existing:
            for raw_ref, norm_ref in zip(existing_captions, normalized_existing):
                ratio = SequenceMatcher(None, norm_cap, norm_ref).ratio()
                if ratio > max_similarity:
                    max_similarity = ratio
                if not phrase_overlap and has_consecutive_word_overlap(caption, raw_ref, min_words=6):
                    phrase_overlap = True

        tags = [t.lower() for t in extract_hashtags(caption)]
        flagged_hashtags = [
            f"#{t}"
            for t in tags
            if t in SENSITIVE_HASHTAG_TERMS
            or any(term in t for term in ("guaranteed", "cureall", "getrich", "ponzi", "scam", "fraud"))
        ]

        pii_hit = bool(EMAIL_PATTERN.search(caption) or PHONE_PATTERN.search(caption))
        issues: list[str] = []
        if exact_copy:
            issues.append("Matches an existing caption word-for-word.")
        elif max_similarity >= 0.80:
            issues.append(f"High similarity ({max_similarity:.0%}) to an existing caption.")
        elif phrase_overlap:
            issues.append("Shares 6+ consecutive words with an existing caption.")
        if flagged_hashtags:
            issues.append(f"Sensitive/misleading hashtag(s): {', '.join(flagged_hashtags)}.")
        if pii_hit:
            issues.append("Contains possible email address or phone number.")

        results.append(
            {
                "idea_index": idx,
                "exact_copy": exact_copy,
                "max_similarity": round(max_similarity, 2),
                "phrase_overlap": phrase_overlap,
                "flagged_hashtags": flagged_hashtags,
                "pii_hit": pii_hit,
                "passed": len(issues) == 0,
                "issues": issues,
            }
        )

    return results


def call_groq_chat(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.6,
    max_tokens: int = 1200,
) -> str:
    """Invoke Groq Chat Completions API and raise user-friendly RuntimeError on failure."""
    if not api_key or not api_key.strip():
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Add it to your .env file or Streamlit Secrets."
        )

    try:
        from groq import (
            APIConnectionError,
            APIStatusError,
            AuthenticationError,
            Groq,
            RateLimitError,
        )
    except ImportError as exc:
        raise RuntimeError("The `groq` package is not installed. Run `pip install -r requirements.txt`.") from exc

    try:
        client = Groq(api_key=api_key.strip())
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except AuthenticationError as exc:
        raise RuntimeError(
            "Groq authentication failed. Double-check your GROQ_API_KEY in .env or Streamlit Secrets."
        ) from exc
    except RateLimitError as exc:
        raise RuntimeError(
            "Groq rate limit reached. Wait a few seconds and try again."
        ) from exc
    except APIConnectionError as exc:
        raise RuntimeError(
            "Could not reach the Groq API. Check your internet connection and try again."
        ) from exc
    except APIStatusError as exc:
        raise RuntimeError(f"Groq API error ({exc.status_code}): {exc.message}") from exc
    except Exception as exc:
        raise RuntimeError(f"Unexpected Groq API error: {exc}") from exc

    choices = getattr(response, "choices", None)
    if not choices or not getattr(choices[0], "message", None):
        raise RuntimeError("Groq API returned an empty response with no message choices.")

    content = choices[0].message.content
    if not content or not str(content).strip():
        raise RuntimeError("Groq API returned blank content.")

    return str(content)
