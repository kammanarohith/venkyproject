# Test Log — Social Media Post Performance Analyzer (AI-25)

**Test Date:** 2026-12-19  
**Automated Suite:** `pytest -v` (`tests/test_analyzer.py`)  
**UI Smoke Suite:** `streamlit.testing.v1.AppTest` against `app.py`  
**Environment Note:** `GROQ_API_KEY` was **not** set in this test environment, so Groq generation UI flows and validator tests used mocked JSON responses. Re-run live Groq generation after adding your key to `.env` or Streamlit Cloud Secrets.

---

## Automated Test Cases (15 / 15 Passed)

| ID | Category | Test Input / Scenario | Expected Result | Actual Result | Status |
|---|---|---|---|---|---|
| TC-01 | Data Loading | Bundled `data/social_posts.csv` (120 rows) | Loads cleanly, ≥100 rows, includes full timestamps plus 1 zero-engagement and 1 emoji-only edge case | 120 rows loaded, timestamps valid, both edge cases detected | **PASS** |
| TC-02 | Error Handling | Completely empty CSV file (`""`) | Raises `DataValidationError` mentioning empty file | Raised `"The uploaded CSV file is completely empty."` | **PASS** |
| TC-03 | Error Handling | Header-only CSV (0 data rows) | Raises `DataValidationError` mentioning no rows | Raised `"The uploaded CSV file contains no rows of data."` | **PASS** |
| TC-04 | Schema Validation | CSV missing required columns (`post_type`, `posted_at`, `comments`, `shares`) | Raises `DataValidationError` listing missing columns | Raised exact missing column list | **PASS** |
| TC-05 | Date Validation | CSV where all `posted_at` values are `"not-a-date"` | Raises `DataValidationError` | Raised `"No valid posting dates were found..."` | **PASS** |
| TC-06 | Cleaning & Warnings | Mixed valid + invalid dates, plus negative `comments = -5` | Drops bad row, clips negative metric to `0`, emits warnings | 1 row retained, `comments=0`, `engagement=110`, 2 warnings emitted | **PASS** |
| TC-07 | Timestamp Quality | Date-only `posted_at` values (`2025-01-02`) | Flags `date_only_timestamps=True` and warns user about hourly insights | Flagged and warned clearly | **PASS** |
| TC-08 | **Edge Case** | All posts have **zero engagement** (`0, 0, 0`) | No crash / division by zero; computes `all_zero_engagement=True`, deterministic `best_time`, and warning | Clean summary returned, `avg_engagement=0.0`, warning shown | **PASS** |
| TC-09 | **Edge Case** | **Emoji-only captions** (`🚀🔥✨💯`, `🎉👏`) | Detects `emoji_only_count=2`, counts emojis, computes hashtag/question metrics accurately | `emoji_only_count=2`, `emoji_post_count=2`, `question_count=1` | **PASS** |
| TC-10 | Pandas Analytics | Best posting time calculation on `data/social_posts.csv` | Matches `groupby(["day", "hour"])["engagement"].mean().idxmax()` exactly | `Thursday, 18:00` (avg `1,180.33` across 3 posts) | **PASS** |
| TC-11 | Grounding / Privacy | Prompt payload builder on 120-row dataset | Sends only top 10 rows & 5 columns (`post_id`, `platform`, `post_type`, `caption`, `engagement`), never full CSV | 10 rows, 5 keys, prompt length < 5,000 chars | **PASS** |
| TC-12 | Critical AI Rule | Valid JSON array of 5 ideas wrapped in ```` ```json ```` fences with exact `best_time` | Strips fences, validates schema, returns 5 ideas matching `Thursday, 18:00` | 5 validated ideas returned | **PASS** |
| TC-13 | Critical AI Rule | Idea #5 returns `"Monday, 09:00"` instead of `"Thursday, 18:00"` | Strictly rejected with `ValueError` | Raised `"Critical AI Rule failed on Idea #5..."` | **PASS** |
| TC-14 | Invalid AI Output | Empty text, plain-text non-JSON, 3 ideas instead of 5, invalid platform (`TikTok`) | Each case raises a clear `ValueError` | All 4 invalid outputs rejected cleanly | **PASS** |
| TC-15 | Responsible AI | Batch containing clean ideas, exact copied caption, `#GuaranteedProfit #GetRichQuick`, and email PII | Flags copy, misleading hashtags, and email; approves 2 clean original ideas | Clean ideas passed; all 3 risky items flagged accurately | **PASS** |

---

## Streamlit UI End-to-End Smoke Tests (`AppTest`)

| ID | Scenario | Expected Result | Actual Result | Status |
|---|---|---|---|---|
| UI-01 | Initial load (no file uploaded) | Prompt user to upload CSV or load sample; no exceptions | Clean hero UI, uploader, sample button, privacy notice | **PASS** |
| UI-02 | Click **Load Sample CSV** | Preview table, KPIs, 4 Altair charts, top 10 table, and pattern metrics render | Rendered cleanly (`120` posts, `33,569` total eng, `Video`, `Thursday, 18:00`), zero deprecation warnings | **PASS** |
| UI-03 | Click **Generate 5 Post Ideas** without `GROQ_API_KEY` | Clear error message in UI (no crash/traceback) | Displayed `"GROQ_API_KEY not found. Add it to your .env file locally or to Streamlit Community Cloud Secrets."` | **PASS** |
| UI-04 | Click **Generate 5 Post Ideas** with mocked valid Groq JSON | 5 Idea Cards render with badges, copyable `st.code` captions, Responsible AI `5/5` badge, JSON download | All 5 cards + 5 copyable caption boxes rendered cleanly with zero errors | **PASS** |

---

## Prompt Improvement & Re-test (ONE Targeted Change)

- **Baseline prompt:** `prompts/generate_ideas_v1.txt`  
- **Improved prompt:** `prompts/generate_ideas_v2.txt`  
- **What changed (ONE consolidated constraint-grounding upgrade):** Added explicit dataset-bounded output constraints to the prompt — allowed `platform` / `post_type` enums computed from the CSV, min–max caption length range, frequent hashtag themes, exact question/emoji ratios, anti-copying rule (`no 5+ consecutive shared words`), safe-hashtag rule, and raw-JSON-only instruction.

### Re-test Findings (Honest Assessment)

- **What definitely improved (verified in code/tests):**
  - `v2` explicitly injects `allowed_platforms`, `allowed_post_types`, `best_post_type`, `min_length`–`max_length`, `question_pct`, and `top_hashtags` from pandas — closing the gap where `v1` only passed average length, average hashtags, and raw question count (allowing the model to drift into unrequested platforms like TikTok or generic captions).
  - Prompt payload size stayed minimal (only top 10 rows and 5 columns, well under 5,000 characters), so no extra CSV leakage occurred.
  - Because `v2` pairs stricter instructions with deterministic post-validation in `analyzer.py`, invalid platforms, wrong counts, mismatched `best_time` slots, copied captions, and risky hashtags are all caught automatically.
- **What still needs a live API check:**
  - Live LLM variance (tone quality, adherence without retries, and actual latency) could **not** be measured directly in this environment because no `GROQ_API_KEY` was present. Run both `v1 (Baseline)` and `v2 (Improved)` using the radio toggle in the app sidebar once your Groq key is configured and record live output observations here.
