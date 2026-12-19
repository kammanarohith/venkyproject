# 📊 Social Media Post Performance Analyzer (AI-25)

A Streamlit + Pandas + Groq API mini-project that analyzes historical social media post performance, discovers optimal posting times and caption patterns, and generates **5 original, data-backed post ideas** strictly grounded in pandas-computed analytics.

---

## 1. Problem Statement & Dataset Source

- **Problem:** Club and brand pages often guess what to post and when. This tool lets them upload their post history (`social_posts.csv`) to find which formats, platforms, days, and hours actually drive engagement, then generates 5 new post ideas matching their top-performing caption style.
- **Dataset:** `data/social_posts.csv` (**120 synthetic rows**, meeting the ≥100 row requirement).
  - Generated reproducibly by `scripts/generate_data.py` with **no real personal or confidential data**.
  - Covers `Instagram`, `LinkedIn`, and `X` across `Image`, `Video`, `Carousel`, and `Text` posts with full `YYYY-MM-DD HH:MM:SS` timestamps.
  - Intentionally includes **1 zero-engagement post** (row 50) and **1 emoji-only caption post** (row 90) to exercise required edge cases out of the box.
- **Required CSV Columns:** `post_id`, `platform`, `post_type`, `posted_at`, `caption`, `likes`, `comments`, `shares`.

---

## 2. AI Workflow & Prompts

All quantitative calculations (totals, averages, filters, rankings, caption lengths, hashtag counts, question rates, and the optimal posting time slot) are computed **exclusively with pandas** in `analyzer.py`. The Groq LLM is called **only** for pattern synthesis and generating 5 new captions — and it receives **only the top 10 posts and 5 required columns** (`post_id`, `platform`, `post_type`, `caption`, `engagement`), never the full CSV.

```text
Upload CSV ─► Validate & Clean (pandas)
           ─► Compute KPIs, Charts & Best (day, hour) Slot (pandas)
           ─► Extract Top 10 Caption Patterns (pandas)
           ─► Send Top 10 + Pre-computed Metrics to Groq API
           ─► Strictly Verify JSON Schema & Exact best_time Match
           ─► Run Responsible AI Checks (originality, hashtags, PII)
           ─► Display Idea Cards with Copy-Caption Buttons + JSON Export
```

All prompt templates live in `prompts/`:
- [`prompts/system_prompt.txt`](prompts/system_prompt.txt) — Grounding, originality, hashtag safety, and raw JSON rules.
- [`prompts/pattern_analysis.txt`](prompts/pattern_analysis.txt) — Optional 3-bullet qualitative summary of top 10 caption patterns.
- [`prompts/generate_ideas_v1.txt`](prompts/generate_ideas_v1.txt) — Baseline idea-generation prompt.
- [`prompts/generate_ideas_v2.txt`](prompts/generate_ideas_v2.txt) — Improved production prompt with dataset-bounded enums, style targets, anti-copying, and safety rules.

### Critical AI Rule Enforcement
The app computes `best_time` with pandas (e.g., `"Thursday, 18:00"` for the bundled dataset), passes it explicitly into the prompt, and **rejects** the entire AI response if any generated idea fails exact equality `idea["best_time"] == expected_best_time`.

---

## 3. Model Used

- **Provider:** Groq API (`groq` Python SDK)
- **Default Model:** `llama-3.3-70b-versatile` (overrideable via `GROQ_MODEL` in `.env` or Streamlit Secrets)
- **API Key Handling:** Read strictly from `GROQ_API_KEY` in environment (`.env`) or `st.secrets`. No secrets are hardcoded or committed (`.env` and `.streamlit/secrets.toml` are in `.gitignore`; see `.env.example`).

---

## 4. Test Results (Pass / Fail)

Full details are recorded in [`test-log.md`](test-log.md).

- **Automated Unit & Validation Suite (`pytest -v`):** **15 / 15 PASSED**
  - Valid 120-row sample CSV, empty CSV, header-only CSV, missing columns, invalid dates, mixed dates & negative metric clipping, date-only timestamp warning
  - Edge cases: **all zero-engagement posts** and **emoji-only captions**
  - Pandas `best_time` verification, minimal top-10 prompt payload check
  - Critical AI Rule pass/fail enforcement, invalid JSON/count/platform rejection, and Responsible AI flag detection
- **Streamlit UI Smoke Tests (`AppTest`):** **4 / 4 PASSED** (initial state, sample CSV load + charts/KPIs, graceful no-API-key error, mocked 5-idea card rendering with copyable captions and zero deprecation warnings).
- **Live Groq API Note:** `GROQ_API_KEY` was not configured in the build environment, so live LLM call verification should be completed after adding your key.

---

## 5. Improvement & Re-test

- **Change Made:** Upgraded from `prompts/generate_ideas_v1.txt` to `prompts/generate_ideas_v2.txt` by explicitly grounding the model with dataset-allowed `platform`/`post_type` lists, `best_post_type`, caption length range, question percentage, frequent hashtag themes, anti-copying rule (`no 5+ consecutive words`), and hashtag safety rules.
- **Outcome:** Eliminated structural prompt ambiguity and paired strict prompt constraints with automated Python validation. You can switch between `v2 (Improved)` and `v1 (Baseline)` directly from the sidebar to compare outputs live with your Groq API key. See [`test-log.md`](test-log.md) for the honest assessment.

---

## 6. Responsible AI Checks

1. **No Verbatim Copying:** Compares every generated caption against all dataset captions using normalized exact matching, `SequenceMatcher` similarity (flags ≥ 80%), and 6-word consecutive overlap checks.
2. **Hashtag Safety Scan:** Flags misleading, spammy, financial-guarantee, medical-cure, or sensitive hashtags (e.g., `#guaranteedprofit`, `#getrichquick`, `#cureall`, `#fake`).
3. **Privacy / PII Safeguards:** Displays a clear UI reminder against uploading personal/confidential data, and scans both uploaded CSV captions and generated captions for email addresses or phone numbers.
4. **Data Minimization:** Only top 10 posts and 5 needed columns are sent to Groq — never the full CSV.

---

## 7. Live App Link

- **Streamlit Community Cloud:** _`<ADD_YOUR_DEPLOYED_STREAMLIT_CLOUD_URL_HERE>`_

### Deploy to Streamlit Community Cloud
1. Push this repository to GitHub (confirm `.env` is **not** committed).
2. Open [share.streamlit.io](https://share.streamlit.io), select this repo, and set main file path to `app.py`.
3. In **App Settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```
4. Deploy and update the Live App Link above.

---

## 8. Run Locally

```bash
pip install -r requirements.txt
copy .env.example .env   # then add your real GROQ_API_KEY inside .env
streamlit run app.py
```

Run tests anytime with:

```bash
pytest -v
```
