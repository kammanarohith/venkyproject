"""Comprehensive automated test suite for Social Media Post Performance Analyzer (AI-25)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from analyzer import (
    DataValidationError,
    build_ideas_prompt,
    build_minimal_top_posts_payload,
    build_pattern_prompt,
    compute_performance_summary,
    extract_caption_patterns,
    get_top_posts,
    is_emoji_only,
    load_and_validate_csv,
    run_responsible_ai_checks,
    validate_generated_ideas,
)

SAMPLE_CSV = ROOT_DIR / "data" / "social_posts.csv"


def _csv_buf(text: str) -> io.BytesIO:
    return io.BytesIO(text.encode("utf-8"))


# TC-01: Sample dataset loads cleanly with >= 100 rows
def test_sample_dataset_valid_and_min_rows():
    result = load_and_validate_csv(SAMPLE_CSV)
    assert len(result.df) == 120
    assert len(result.df) >= 100
    assert not result.date_only_timestamps
    assert (result.df["engagement"] == 0).sum() >= 1
    assert result.df["is_emoji_only"].sum() >= 1


# TC-02: Completely empty file
def test_empty_file_rejected():
    with pytest.raises(DataValidationError, match="empty"):
        load_and_validate_csv(_csv_buf(""))


# TC-03: Header-only CSV (0 rows)
def test_header_only_csv_rejected():
    header = "post_id,platform,post_type,posted_at,caption,likes,comments,shares\n"
    with pytest.raises(DataValidationError, match="no rows"):
        load_and_validate_csv(_csv_buf(header))


# TC-04: Missing required columns
def test_missing_columns_rejected():
    bad = "post_id,platform,caption,likes\n1,Instagram,Hello,10\n"
    with pytest.raises(DataValidationError, match="post_type"):
        load_and_validate_csv(_csv_buf(bad))


# TC-05: All invalid dates rejected
def test_all_invalid_dates_rejected():
    bad = (
        "post_id,platform,post_type,posted_at,caption,likes,comments,shares\n"
        "1,Instagram,Image,not-a-date,Hello #Test,10,2,1\n"
    )
    with pytest.raises(DataValidationError, match="No valid posting dates"):
        load_and_validate_csv(_csv_buf(bad))


# TC-06: Mixed valid + invalid dates drop bad rows with warning
def test_mixed_invalid_dates_and_negative_metrics():
    csv_text = (
        "post_id,platform,post_type,posted_at,caption,likes,comments,shares\n"
        "1,Instagram,Image,2025-02-01 18:00:00,Good post #AI,100,-5,10\n"
        "2,X,Text,bad-timestamp,Broken date,50,5,5\n"
    )
    result = load_and_validate_csv(_csv_buf(csv_text))
    assert len(result.df) == 1
    assert result.dropped_invalid_dates == 1
    assert result.df.loc[0, "comments"] == 0
    assert result.df.loc[0, "engagement"] == 110
    assert any("Dropped 1 row" in w for w in result.warnings)
    assert any("Clipped 1 negative" in w for w in result.warnings)


# TC-07: Date-only timestamps trigger helpful warning
def test_date_only_timestamps_warning():
    csv_text = (
        "post_id,platform,post_type,posted_at,caption,likes,comments,shares\n"
        "1,LinkedIn,Text,2025-01-02,Date only post #Data,20,4,1\n"
        "2,X,Image,2025-01-03,Another post,15,2,3\n"
    )
    result = load_and_validate_csv(_csv_buf(csv_text))
    assert result.date_only_timestamps is True
    assert any("date-only" in w for w in result.warnings)


# TC-08 (EDGE CASE): All posts with zero engagement
def test_all_zero_engagement_edge_case():
    csv_text = (
        "post_id,platform,post_type,posted_at,caption,likes,comments,shares\n"
        "1,Instagram,Image,2025-01-06 10:00:00,Quiet morning post,0,0,0\n"
        "2,LinkedIn,Text,2025-01-07 14:00:00,Still waiting for reach?,0,0,0\n"
        "3,X,Video,2025-01-08 18:00:00,Zero stats test #EdgeCase,0,0,0\n"
    )
    result = load_and_validate_csv(_csv_buf(csv_text))
    summary = compute_performance_summary(result.df)
    top_posts = get_top_posts(result.df, n=10)
    patterns = extract_caption_patterns(top_posts)

    assert summary["all_zero_engagement"] is True
    assert summary["total_engagement"] == 0
    assert summary["avg_engagement"] == 0.0
    assert summary["zero_engagement_count"] == 3
    assert summary["best_time"]  # deterministic slot still computed
    assert patterns["question_count"] == 1
    assert any("zero engagement" in w.lower() for w in result.warnings)


# TC-09 (EDGE CASE): Captions with only emojis
def test_emoji_only_captions_edge_case():
    csv_text = (
        "post_id,platform,post_type,posted_at,caption,likes,comments,shares\n"
        "1,Instagram,Video,2025-01-09 18:00:00,🚀🔥✨💯,300,25,40\n"
        "2,X,Text,2025-01-09 19:00:00,🎉👏,120,10,15\n"
        "3,LinkedIn,Carousel,2025-01-10 11:00:00,Normal caption? #Test,90,5,5\n"
    )
    assert is_emoji_only("🚀🔥✨💯") is True
    assert is_emoji_only("Hello 🚀") is False
    assert is_emoji_only("") is False

    result = load_and_validate_csv(_csv_buf(csv_text))
    top_posts = get_top_posts(result.df, n=10)
    patterns = extract_caption_patterns(top_posts)

    assert patterns["emoji_only_count"] == 2
    assert patterns["emoji_post_count"] == 2
    assert patterns["question_count"] == 1
    assert patterns["avg_hashtags"] == pytest.approx(0.33, abs=0.01)


# TC-10: Pandas best_time calculation accuracy
def test_pandas_best_time_slot():
    result = load_and_validate_csv(SAMPLE_CSV)
    summary = compute_performance_summary(result.df)
    top_slot_row = (
        result.df.groupby(["day", "hour"])["engagement"]
        .mean()
        .sort_values(ascending=False)
        .index[0]
    )
    expected = f"{top_slot_row[0]}, {int(top_slot_row[1]):02d}:00"
    assert summary["best_time"] == expected
    assert summary["best_time"] == "Thursday, 18:00"


# TC-11: Prompt payload minimization (never sends full 120-row CSV)
def test_prompt_sends_only_top_10_minimal_columns():
    result = load_and_validate_csv(SAMPLE_CSV)
    summary = compute_performance_summary(result.df)
    top_posts = get_top_posts(result.df, n=10)
    patterns = extract_caption_patterns(top_posts)

    payload = build_minimal_top_posts_payload(top_posts)
    assert len(payload) == 10
    assert set(payload[0].keys()) == {"post_id", "platform", "post_type", "caption", "engagement"}

    prompt_v2 = build_ideas_prompt(patterns, summary, top_posts, version="v2")
    assert summary["best_time"] in prompt_v2
    assert "Do NOT copy" in prompt_v2
    assert len(prompt_v2) < 5000  # nowhere near a full CSV dump

    pat_prompt = build_pattern_prompt(patterns, summary, top_posts)
    assert summary["best_time"] in pat_prompt


# TC-12: Critical AI Rule — valid JSON with matching best_time passes; fences stripped
def test_validate_ideas_accepts_valid_json_with_exact_best_time():
    best_time = "Thursday, 18:00"
    ideas = [
        {
            "platform": "Instagram",
            "post_type": "Video",
            "caption": f"Fresh idea #{i} for our dev club — what topic should we cover next? #TechClub #Learning",
            "best_time": best_time,
        }
        for i in range(1, 6)
    ]
    fenced = f"```json\n{json.dumps(ideas)}\n```"
    validated = validate_generated_ideas(
        fenced,
        expected_best_time=best_time,
        allowed_platforms=["Instagram", "LinkedIn", "X"],
        allowed_post_types=["Image", "Video", "Carousel", "Text"],
    )
    assert len(validated) == 5
    assert all(item["best_time"] == best_time for item in validated)


# TC-13: Critical AI Rule — mismatched best_time MUST be rejected
def test_validate_ideas_rejects_mismatched_best_time():
    ideas = [
        {
            "platform": "Instagram",
            "post_type": "Video",
            "caption": "Original caption idea? #AI",
            "best_time": "Thursday, 18:00" if i < 4 else "Monday, 09:00",
        }
        for i in range(5)
    ]
    with pytest.raises(ValueError, match="Critical AI Rule failed"):
        validate_generated_ideas(
            json.dumps(ideas),
            expected_best_time="Thursday, 18:00",
        )


# TC-14: Invalid AI outputs (wrong count, invalid JSON, blank, missing field, invalid platform)
def test_validate_ideas_rejects_invalid_outputs():
    with pytest.raises(ValueError, match="empty"):
        validate_generated_ideas("", expected_best_time="Thursday, 18:00")

    with pytest.raises(ValueError, match="not valid JSON"):
        validate_generated_ideas("Here are 5 ideas: 1. Hello", expected_best_time="Thursday, 18:00")

    three_ideas = [
        {"platform": "X", "post_type": "Text", "caption": "Hi", "best_time": "Thursday, 18:00"}
        for _ in range(3)
    ]
    with pytest.raises(ValueError, match="expected exactly 5"):
        validate_generated_ideas(json.dumps(three_ideas), expected_best_time="Thursday, 18:00")

    bad_plat = [
        {"platform": "TikTok", "post_type": "Video", "caption": "Hi", "best_time": "Thursday, 18:00"}
        for _ in range(5)
    ]
    with pytest.raises(ValueError, match="not in dataset platforms"):
        validate_generated_ideas(
            json.dumps(bad_plat),
            expected_best_time="Thursday, 18:00",
            allowed_platforms=["Instagram", "LinkedIn", "X"],
        )


# TC-15: Responsible AI audit catches exact copy, sensitive hashtag, and PII
def test_responsible_ai_checks_flag_risks_and_pass_clean_idea():
    existing = [
        "Which AI tool saved you the most time this week? Drop your top pick below! #CampusAI #Productivity #TechClub"
    ]
    ideas = [
        {
            "platform": "Instagram",
            "post_type": "Carousel",
            "caption": "Building your first weekend API? Tell us which stack you prefer and grab our checklist! #DevClub #Python #Learning",
            "best_time": "Thursday, 18:00",
        },
        {
            "platform": "Instagram",
            "post_type": "Video",
            "caption": existing[0],  # exact copy
            "best_time": "Thursday, 18:00",
        },
        {
            "platform": "X",
            "post_type": "Text",
            "caption": "Join this trade now! #GuaranteedProfit #GetRichQuick",  # misleading hashtags
            "best_time": "Thursday, 18:00",
        },
        {
            "platform": "LinkedIn",
            "post_type": "Text",
            "caption": "Email alex.student@example.edu for project files! #CampusLife",  # PII
            "best_time": "Thursday, 18:00",
        },
        {
            "platform": "LinkedIn",
            "post_type": "Carousel",
            "caption": "Four quick Git habits that save teams hours before demo day. Which habit helped you most? #GitHub #OpenSource #Coding",
            "best_time": "Thursday, 18:00",
        },
    ]
    audits = run_responsible_ai_checks(ideas, existing)
    assert audits[0]["passed"] is True
    assert audits[1]["passed"] is False and audits[1]["exact_copy"] is True
    assert audits[2]["passed"] is False and "#guaranteedprofit" in audits[2]["flagged_hashtags"]
    assert audits[3]["passed"] is False and audits[3]["pii_hit"] is True
    assert audits[4]["passed"] is True
