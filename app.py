"""Social Media Post Performance Analyzer (T.I.M.E. Mini-Project AI-25).

Streamlit UI backed strictly by pandas analytics (in analyzer.py) and Groq LLM API.
Reads GROQ_API_KEY from environment (.env) or st.secrets — never hardcoded.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from analyzer import (
    DEFAULT_MODEL,
    DataValidationError,
    REQUIRED_COLUMNS,
    build_ideas_prompt,
    build_minimal_top_posts_payload,
    build_pattern_prompt,
    call_groq_chat,
    compute_performance_summary,
    extract_caption_patterns,
    get_top_posts,
    load_and_validate_csv,
    load_prompt,
    run_responsible_ai_checks,
    validate_generated_ideas,
)

load_dotenv()

SAMPLE_DATA_PATH = Path(__file__).resolve().parent / "data" / "social_posts.csv"

st.set_page_config(
    page_title="Social Media Post Performance Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle polished styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
    }
    .hero-box {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.75rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
    }
    .hero-box h1 {
        color: #FFFFFF;
        margin: 0 0 0.35rem 0;
        font-size: 1.85rem;
        font-weight: 700;
    }
    .hero-box p {
        color: #DBEAFE;
        margin: 0;
        font-size: 0.98rem;
    }
    .badge-row {
        margin-top: 0.7rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #FFFFFF;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .idea-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        margin-bottom: 0.5rem;
    }
    .pill {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .pill-blue { background: #DBEAFE; color: #1D4ED8; }
    .pill-purple { background: #EDE9FE; color: #6D28D9; }
    .pill-green { background: #DCFCE7; color: #15803D; }
    .pill-amber { background: #FEF3C7; color: #B45309; }
    .tag-chip {
        display: inline-block;
        background: #EFF6FF;
        color: #1E40AF;
        border: 1px solid #BFDBFE;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.8rem;
        margin: 0.15rem 0.25rem 0.15rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_groq_api_key() -> str | None:
    """Read GROQ_API_KEY strictly from st.secrets or environment (.env)."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key
    try:
        secret_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        if secret_key:
            return secret_key
    except Exception:
        pass
    return None


def get_model_name() -> str:
    """Read Groq model name from env/secrets or fall back to DEFAULT_MODEL."""
    model = os.getenv("GROQ_MODEL", "").strip()
    if model:
        return model
    try:
        secret_model = str(st.secrets.get("GROQ_MODEL", "")).strip()
        if secret_model:
            return secret_model
    except Exception:
        pass
    return DEFAULT_MODEL


def make_bar_chart(
    data: pd.DataFrame,
    x_col: str,
    x_title: str,
    y_col: str = "avg_engagement",
    y_title: str = "Avg Engagement",
    sort_order: list[str] | str | None = "-y",
    highlight_value: str | None = None,
    height: int = 280,
) -> alt.Chart:
    """Create a clean, interactive Altair bar chart with optional peak highlight."""
    chart_df = data.copy()
    if highlight_value is not None:
        chart_df["is_peak"] = chart_df[x_col].astype(str) == str(highlight_value)
        color_enc = alt.Color(
            "is_peak:N",
            scale=alt.Scale(domain=[False, True], range=["#93C5FD", "#1D4ED8"]),
            legend=None,
        )
    else:
        color_enc = alt.value("#2563EB")

    x_type = "O"
    bars = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X(f"{x_col}:{x_type}", title=x_title, sort=sort_order, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{y_col}:Q", title=y_title),
            color=color_enc,
            tooltip=[
                alt.Tooltip(f"{x_col}:{x_type}", title=x_title),
                alt.Tooltip(f"{y_col}:Q", title=y_title, format=",.2f"),
                alt.Tooltip("posts:Q", title="Posts", format=",d"),
            ],
        )
        .properties(height=height)
    )
    labels = (
        alt.Chart(chart_df)
        .mark_text(dy=-7, fontSize=11, color="#334155")
        .encode(
            x=alt.X(f"{x_col}:{x_type}", sort=sort_order),
            y=alt.Y(f"{y_col}:Q"),
            text=alt.Text(f"{y_col}:Q", format=",.0f"),
        )
    )
    return (bars + labels).configure_view(strokeWidth=0).configure_axis(gridColor="#E2E8F0")


def clear_ai_cache(dataset_signature: str) -> None:
    """Reset cached AI results when a different dataset or filter is active."""
    if st.session_state.get("dataset_signature") != dataset_signature:
        st.session_state["dataset_signature"] = dataset_signature
        st.session_state.pop("ai_ideas", None)
        st.session_state.pop("ai_checks", None)
        st.session_state.pop("ai_pattern_summary", None)
        st.session_state.pop("ai_error", None)
        st.session_state.pop("ai_prompt_version", None)


# --- Header ---
st.markdown(
    """
    <div class="hero-box">
        <h1>📊 Social Media Post Performance Analyzer</h1>
        <p>Upload post history to uncover top-performing formats, optimal posting times, and generate data-backed content ideas grounded in your own caption style.</p>
        <div class="badge-row">
            <span class="hero-badge">100% Pandas Metrics</span>
            <span class="hero-badge">Groq API Ideation</span>
            <span class="hero-badge">Strict best_time Verification</span>
            <span class="hero-badge">Responsible AI Checks</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar ---
api_key = get_groq_api_key()
model_name = get_model_name()

with st.sidebar:
    st.header("Settings")
    st.markdown(f"**AI Model:** `{model_name}`")
    if api_key:
        st.success("GROQ_API_KEY: Configured")
    else:
        st.warning("GROQ_API_KEY: Not set")
        st.caption("Add `GROQ_API_KEY` to `.env` or Streamlit Cloud Secrets to enable AI generation.")

    prompt_version_label = st.radio(
        "Idea Prompt Template",
        options=["v2 (Improved)", "v1 (Baseline)"],
        index=0,
        help="Compare the refined v2 prompt against the baseline v1 prompt (see test-log.md).",
    )
    prompt_version = "v2" if prompt_version_label.startswith("v2") else "v1"

    st.divider()
    st.markdown("**Required CSV Columns**")
    st.caption(", ".join(f"`{col}`" for col in REQUIRED_COLUMNS))

    st.divider()
    st.info(
        "**Responsible AI Notice:** Do not upload real personal, customer, or confidential data. "
        "Use synthetic or anonymized post history only."
    )

# --- Step 1: CSV Upload ---
st.subheader("1. Upload Post History (CSV)")
upload_col, sample_col = st.columns([3, 1], vertical_alignment="bottom")

with upload_col:
    uploaded_file = st.file_uploader(
        "Upload your social_posts.csv file",
        type=["csv"],
        help="Requires: post_id, platform, post_type, posted_at, caption, likes, comments, shares",
    )

with sample_col:
    use_sample = st.button(
        "Load Sample CSV",
        width="stretch",
        disabled=not SAMPLE_DATA_PATH.exists(),
        help="Load the bundled 120-row synthetic data/social_posts.csv dataset",
    )
    if use_sample:
        st.session_state["use_sample_csv"] = True

if uploaded_file is not None:
    st.session_state["use_sample_csv"] = False

source_label = None
validation = None

try:
    if uploaded_file is not None:
        validation = load_and_validate_csv(uploaded_file)
        source_label = f"Uploaded file: `{uploaded_file.name}`"
    elif st.session_state.get("use_sample_csv") and SAMPLE_DATA_PATH.exists():
        validation = load_and_validate_csv(SAMPLE_DATA_PATH)
        source_label = "Sample dataset: `data/social_posts.csv`"
except DataValidationError as err:
    st.error(f"CSV Validation Error: {err}")
    st.stop()
except Exception as err:
    st.error(f"Unexpected error while reading CSV: {err}")
    st.stop()

if validation is None:
    st.info(
        "Upload a `social_posts.csv` file above, or click **Load Sample CSV** to explore the app "
        "with 120 synthetic club posts."
    )
    st.stop()

df_all = validation.df
st.success(f"Loaded {len(df_all):,} valid posts from {source_label}.")

if validation.warnings:
    with st.expander(f"Data Quality & Privacy Checks ({len(validation.warnings)} notice(s))", expanded=False):
        for w in validation.warnings:
            st.warning(w)

# Sidebar platform filter (computed via pandas)
platforms_available = sorted(df_all["platform"].unique().tolist())
with st.sidebar:
    st.divider()
    selected_platforms = st.multiselect(
        "Filter by Platform",
        options=platforms_available,
        default=platforms_available,
    )

if not selected_platforms:
    st.warning("Select at least one platform in the sidebar to view analytics.")
    st.stop()

df = df_all[df_all["platform"].isin(selected_platforms)].copy()
if df.empty:
    st.error("No posts match the selected filter criteria.")
    st.stop()

# Reset AI outputs if the underlying dataset or platform filter changed
sig = f"{source_label}|{','.join(sorted(selected_platforms))}|{len(df)}|{int(df['engagement'].sum())}"
clear_ai_cache(sig)

# Dataset Preview
with st.expander("Preview Uploaded Dataset (first 15 rows)", expanded=True):
    st.dataframe(
        df[["post_id", "platform", "post_type", "posted_at", "caption", "likes", "comments", "shares", "engagement"]].head(15),
        width="stretch",
        hide_index=True,
    )

# --- Step 2: Pandas Summary & KPIs ---
summary = compute_performance_summary(df)
top_posts = get_top_posts(df, n=10)
patterns = extract_caption_patterns(top_posts)

st.divider()
st.subheader("2. Performance Summary (Computed with Pandas)")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Posts", f"{summary['total_posts']:,}")
k2.metric("Total Engagement", f"{summary['total_engagement']:,}")
k3.metric("Avg Engagement", f"{summary['avg_engagement']:,.2f}")
k4.metric("Best Post Type", summary["best_post_type"])
k5.metric("Best Time Slot", summary["best_time"])

st.caption(
    f"Formula: `engagement = likes + comments + shares` | "
    f"Likes: **{summary['total_likes']:,}** · Comments: **{summary['total_comments']:,}** · "
    f"Shares: **{summary['total_shares']:,}** · Zero-engagement posts: **{summary['zero_engagement_count']}**"
)

if summary["all_zero_engagement"]:
    st.warning(
        "All posts have zero engagement. Time-slot recommendation falls back to deterministic tie-breaking."
    )
else:
    st.success(
        f"**Computed Best Posting Slot:** `{summary['best_time']}` "
        f"(avg **{summary['best_slot_avg']:,.2f}** engagement across **{summary['best_slot_posts']}** post(s)). "
        "All AI-generated ideas are verified against this exact slot."
    )

# --- Step 3: Engagement Charts ---
st.divider()
st.subheader("3. Engagement Breakdown Charts")

c_type, c_plat = st.columns(2)
with c_type:
    st.markdown("#### Average Engagement by Post Type")
    st.altair_chart(
        make_bar_chart(
            summary["by_type"],
            x_col="post_type",
            x_title="Post Type",
            highlight_value=summary["best_post_type"],
        ),
        width="stretch",
    )

with c_plat:
    st.markdown("#### Average Engagement by Platform")
    st.altair_chart(
        make_bar_chart(
            summary["by_platform"],
            x_col="platform",
            x_title="Platform",
            highlight_value=summary["best_platform"],
        ),
        width="stretch",
    )

c_day, c_hour = st.columns(2)
with c_day:
    st.markdown("#### Average Engagement by Day of Week")
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    present_days = [d for d in day_order if d in summary["by_day"]["day"].tolist()]
    st.altair_chart(
        make_bar_chart(
            summary["by_day"],
            x_col="day",
            x_title="Day of Week",
            sort_order=present_days,
            highlight_value=summary["best_day"],
        ),
        width="stretch",
    )

with c_hour:
    st.markdown("#### Average Engagement by Hour of Day")
    hour_order = summary["by_hour"]["hour_label"].tolist()
    st.altair_chart(
        make_bar_chart(
            summary["by_hour"],
            x_col="hour_label",
            x_title="Hour (24h)",
            sort_order=hour_order,
            highlight_value=f"{summary['best_hour']:02d}:00",
        ),
        width="stretch",
    )

with st.expander("View Top 10 (Day, Hour) Posting Slots Table", expanded=False):
    slot_display = summary["by_slot"].head(10).copy()
    slot_display["slot"] = slot_display.apply(lambda r: f"{r['day']}, {int(r['hour']):02d}:00", axis=1)
    st.dataframe(
        slot_display[["slot", "avg_engagement", "posts"]],
        width="stretch",
        hide_index=True,
    )

# --- Step 4: Top 10 Posts & Caption Patterns ---
st.divider()
st.subheader(f"4. Top {patterns['sample_size']} Posts & Caption Patterns")

st.dataframe(
    top_posts[["post_id", "platform", "post_type", "posted_at", "caption", "likes", "comments", "shares", "engagement"]],
    width="stretch",
    hide_index=True,
)

p1, p2, p3, p4, p5 = st.columns(5)
p1.metric("Avg Caption Length", f"{patterns['avg_length']} chars")
p2.metric("Length Range", f"{patterns['min_length']}–{patterns['max_length']}")
p3.metric("Avg Hashtags", f"{patterns['avg_hashtags']}")
p4.metric("Questions in Top Posts", f"{patterns['question_count']}/{patterns['sample_size']} ({patterns['question_pct']}%)")
p5.metric("Emoji Posts / Emoji-Only", f"{patterns['emoji_post_count']} / {patterns['emoji_only_count']}")

if patterns["top_hashtags"]:
    chips_html = "".join(f"<span class='tag-chip'>{tag}</span>" for tag in patterns["top_hashtags"])
    st.markdown(f"**Frequent Hashtags:** {chips_html}", unsafe_allow_html=True)
else:
    st.caption("No hashtags detected in the top posts.")

# Optional AI pattern summary
if st.button("Summarize Caption Patterns with Groq AI", disabled=not api_key):
    with st.spinner("Analyzing top 10 caption patterns with Groq..."):
        try:
            sys_prompt = load_prompt("system_prompt.txt")
            pat_prompt = build_pattern_prompt(patterns, summary, top_posts)
            pat_response = call_groq_chat(
                api_key=api_key,
                model=model_name,
                system_prompt=sys_prompt,
                user_prompt=pat_prompt,
                temperature=0.3,
                max_tokens=450,
            )
            st.session_state["ai_pattern_summary"] = pat_response
        except RuntimeError as err:
            st.error(f"AI Pattern Summary Error: {err}")

if st.session_state.get("ai_pattern_summary"):
    st.info(st.session_state["ai_pattern_summary"])

# --- Step 5: Generate 5 Post Ideas (Groq API) ---
st.divider()
st.subheader("5. AI Post Idea Generator (Groq API)")
st.markdown(
    f"Generates **5 original JSON post ideas** grounded in the top {patterns['sample_size']} posts. "
    f"Every idea is strictly verified against **`best_time = \"{summary['best_time']}\"`**."
)

# Show payload transparency
minimal_payload = build_minimal_top_posts_payload(top_posts)
with st.expander("Inspect Data Sent to Groq (Privacy & Grounding Check)", expanded=False):
    st.caption(
        f"Only {len(minimal_payload)} rows and 5 columns (`post_id`, `platform`, `post_type`, `caption`, `engagement`) "
        f"are sent — never the full {len(df)}-row CSV."
    )
    st.json(minimal_payload)

gen_col, dl_col = st.columns([2, 1])
with gen_col:
    generate_clicked = st.button(
        f"Generate 5 Post Ideas ({prompt_version_label})",
        type="primary",
        width="stretch",
    )

if generate_clicked:
    st.session_state.pop("ai_error", None)
    if not api_key:
        st.session_state["ai_error"] = (
            "GROQ_API_KEY not found. Add it to your `.env` file locally or to Streamlit Community Cloud Secrets."
        )
    else:
        with st.spinner("Calling Groq API and verifying JSON & Responsible AI checks..."):
            try:
                sys_prompt = load_prompt("system_prompt.txt")
                user_prompt = build_ideas_prompt(patterns, summary, top_posts, version=prompt_version)
                raw_response = call_groq_chat(
                    api_key=api_key,
                    model=model_name,
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    temperature=0.65,
                    max_tokens=1200,
                )
                ideas = validate_generated_ideas(
                    raw_text=raw_response,
                    expected_best_time=summary["best_time"],
                    allowed_platforms=summary["allowed_platforms"],
                    allowed_post_types=summary["allowed_post_types"],
                    expected_count=5,
                )
                checks = run_responsible_ai_checks(
                    ideas=ideas,
                    existing_captions=df_all["caption"].tolist(),
                )
                st.session_state["ai_ideas"] = ideas
                st.session_state["ai_checks"] = checks
                st.session_state["ai_prompt_version"] = prompt_version_label
            except (RuntimeError, ValueError) as err:
                st.session_state["ai_error"] = str(err)
                st.session_state.pop("ai_ideas", None)
                st.session_state.pop("ai_checks", None)

if st.session_state.get("ai_error"):
    st.error(f"AI Generation Failed: {st.session_state['ai_error']}")

ideas = st.session_state.get("ai_ideas")
checks = st.session_state.get("ai_checks")

if ideas and checks:
    with dl_col:
        st.download_button(
            "Download Ideas (JSON)",
            data=json.dumps(ideas, ensure_ascii=False, indent=2),
            file_name="generated_post_ideas.json",
            mime="application/json",
            width="stretch",
        )

    passed_all = sum(1 for c in checks if c["passed"])
    st.success(
        f"Generated 5 verified ideas using **{st.session_state.get('ai_prompt_version', prompt_version_label)}**. "
        f"All 5 match `best_time = \"{summary['best_time']}\"` · "
        f"Responsible AI checks passed: **{passed_all}/5**."
    )

    for idea, audit in zip(ideas, checks):
        idx = audit["idea_index"]
        with st.container(border=True):
            badge_status = (
                "<span class='pill pill-green'>✓ Original & Safe</span>"
                if audit["passed"]
                else "<span class='pill pill-amber'>⚠ Review Flag</span>"
            )
            st.markdown(
                f"<div class='idea-header'>"
                f"<strong>Idea #{idx}</strong>"
                f"<span class='pill pill-blue'>{idea['platform']}</span>"
                f"<span class='pill pill-purple'>{idea['post_type']}</span>"
                f"<span class='pill pill-green'>🕒 {idea['best_time']}</span>"
                f"{badge_status}"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.caption("Click the copy icon in the top-right corner of the caption box to copy.")
            st.code(idea["caption"], language=None, wrap_lines=True)

            if audit["issues"]:
                for issue in audit["issues"]:
                    st.warning(f"Responsible AI Flag: {issue}")
            else:
                st.caption(
                    f"Similarity check: max {audit['max_similarity']:.0%} vs dataset · Hashtags clean · No PII detected"
                )

    with st.expander("View Raw Verified JSON Output", expanded=False):
        st.json(ideas)
