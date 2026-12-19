"""Generate a realistic synthetic social_posts.csv dataset (120 rows) for AI-25.

All captions and metrics are synthetic club/brand posts with NO real personal
or confidential data. Run from the repository root:
    python scripts/generate_data.py
"""

from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

SEED = 42
TOTAL_ROWS = 120
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "social_posts.csv"

PLATFORMS = ["Instagram", "LinkedIn", "X"]
POST_TYPES = ["Image", "Video", "Carousel", "Text"]

# Realistic posting hours weighted toward afternoon/evening engagement peaks
HOURS = [8, 9, 10, 11, 12, 13, 15, 17, 18, 19, 20, 21]

# Top-performing style templates (questions, hooks, clean hashtags, natural emojis)
STRONG_CAPTIONS = [
    "Which AI tool saved you the most time this week? Drop your top pick below! #CampusAI #Productivity #TechClub",
    "3 mistakes beginners make when building their first portfolio project — swipe to avoid #2! Which one hit closest to home? #CareerTips #StudentDev #Learning",
    "Behind the scenes of our Friday hackathon sprint! 🚀 What would you build in 24 hours? #Hackathon #BuildInPublic #CodingCommunity",
    "Still sending the same resume to every role? Here is a quick 5-step checklist that doubled interview callbacks. Save this for later! #Placements #ResumeTips #CareerGrowth",
    "Hot take: shipping a messy v1 beats perfecting an idea in your notes app. Do you agree or disagree? #Startups #Makers #TechTalk",
    "We tested 4 note-taking workflows during exam week — carousel slide 4 was the clear winner! Which method do you swear by? #StudySmart #Productivity #CampusLife",
    "60-second demo: how our club automated event check-ins with Python. Want the starter template? Comment TEMPLATE! #Python #Automation #DevClub",
    "What is one skill you wish you learned in your first year? Let's build a crowd-sourced guide for freshers! #Mentorship #CollegeLife #Growth",
    "From zero lines of code to demo day in 30 days. Here is the exact roadmap our cohort followed. Ready to join the next batch? #LearnToCode #TechCommunity #AI",
    "Stop memorizing syntax. Build 3 tiny projects instead. Which weekend project are you starting tomorrow? #CodingTips #SoftwareEngineering #WebDev",
    "Our design team redesigned the club poster in 15 minutes — before vs after! Which layout pops more, A or B? #Design #UIUX #CreativeClub",
    "Data storytelling tip: one clear chart beats ten cluttered slides. What makes a presentation unforgettable for you? #DataScience #Analytics #PublicSpeaking",
]

STANDARD_CAPTIONS = [
    "Quick recap of yesterday's workshop on API basics. Thanks to everyone who joined! #Workshop #TechClub",
    "New blog post is live: getting started with pandas in under 10 minutes. #DataAnalytics #Python",
    "Registration closes tonight for the Sunday quiz night. Bring your squad! #CampusEvents #QuizNight",
    "Meet this week's project spotlight: a clean expense tracker built by our sophomore team. #StudentProjects",
    "Monday reminder: small daily commits add up faster than weekend marathons. #Consistency #Coding",
    "Here are the 4 slides everyone asked for after our LinkedIn optimization session. #CareerPrep",
    "Coffee + terminal + lo-fi beats = peak evening focus mode. #DevLife #CampusLife",
    "Our community just crossed 1,500 members! Thank you for learning and building together. #Milestone #Community",
    "Short explainer on how JSON keeps frontend and backend teams aligned. #WebDev #APIs",
    "Throwback to last semester's speaker panel with alumni engineers. #Alumni #TechTalk",
    "Weekend reading list: three short articles on responsible AI and privacy. #ResponsibleAI #Tech",
    "Room changed to Auditorium B for today's 5 PM club meetup. See you there! #Announcement",
    "Pro tip: write your README before you forget why you built the project. #GitHub #OpenSource",
    "Just wrapped up mock interviews for 40 students. Huge shoutout to our mentors! #Placements",
    "Testing a new layout format for our monthly newsletter. Feedback welcome. #Newsletter #Design",
    "Three keyboard shortcuts that quietly save hours every semester. #ProductivityTips",
]

SHORT_CASUAL_CAPTIONS = [
    "See you at the lab at 6 PM sharp!",
    "Slides from today's session are pinned in the bio link.",
    "Happy Monday, builders! What is on your sprint list?",
    "Fresh stickers arrived for club orientation week. #CampusLife",
    "Quick reminder: submit project abstracts before Friday noon.",
    "Great energy at tonight's demo rehearsal!",
    "New video drop tomorrow morning — stay tuned. #ComingSoon",
    "Appreciate everyone who shared feedback on our last guide.",
]


def build_rows() -> list[dict]:
    rng = random.Random(SEED)
    start_date = datetime(2025, 1, 2)
    rows: list[dict] = []

    for i in range(1, TOTAL_ROWS + 1):
        # Spread posts across ~110 days with varied days of week & hours
        day_offset = rng.randint(0, 110)
        post_date = start_date + timedelta(days=day_offset)

        platform = rng.choice(PLATFORMS)
        post_type = rng.choice(POST_TYPES)
        hour = rng.choice(HOURS)
        minute = rng.choice([0, 15, 30, 45])
        posted_at = post_date.replace(hour=hour, minute=minute, second=0)
        day_name = posted_at.strftime("%A")

        # Create realistic signal so pandas analysis discovers clear patterns
        is_peak_slot = day_name == "Thursday" and hour == 18
        is_strong_day = day_name in ("Tuesday", "Thursday")
        is_strong_hour = hour in (18, 19, 20)
        type_multiplier = {
            "Carousel": 1.55,
            "Video": 1.40,
            "Image": 1.05,
            "Text": 0.78,
        }[post_type]
        platform_multiplier = {
            "Instagram": 1.15,
            "LinkedIn": 1.25,
            "X": 0.85,
        }[platform]

        # Select caption style aligned with performance tier
        if is_peak_slot or (is_strong_day and is_strong_hour and rng.random() < 0.75):
            caption = rng.choice(STRONG_CAPTIONS)
            base_likes = rng.randint(420, 950)
            base_comments = rng.randint(45, 130)
            base_shares = rng.randint(55, 160)
        elif post_type in ("Carousel", "Video") and rng.random() < 0.45:
            caption = rng.choice(STRONG_CAPTIONS)
            base_likes = rng.randint(260, 560)
            base_comments = rng.randint(25, 75)
            base_shares = rng.randint(30, 95)
        elif rng.random() < 0.75:
            caption = rng.choice(STANDARD_CAPTIONS)
            base_likes = rng.randint(90, 290)
            base_comments = rng.randint(8, 38)
            base_shares = rng.randint(6, 42)
        else:
            caption = rng.choice(SHORT_CASUAL_CAPTIONS)
            base_likes = rng.randint(40, 160)
            base_comments = rng.randint(3, 18)
            base_shares = rng.randint(2, 20)

        slot_boost = 1.45 if is_peak_slot else (1.15 if (is_strong_day or is_strong_hour) else 0.92)
        likes = max(1, int(base_likes * type_multiplier * platform_multiplier * slot_boost * 0.65))
        comments = max(0, int(base_comments * type_multiplier * platform_multiplier * slot_boost * 0.65))
        shares = max(0, int(base_shares * type_multiplier * platform_multiplier * slot_boost * 0.65))

        rows.append(
            {
                "post_id": i,
                "platform": platform,
                "post_type": post_type,
                "posted_at": posted_at.strftime("%Y-%m-%d %H:%M:%S"),
                "caption": caption,
                "likes": likes,
                "comments": comments,
                "shares": shares,
            }
        )

    # Sort chronologically for clean readability and re-index post_id
    rows.sort(key=lambda r: r["posted_at"])
    for idx, row in enumerate(rows, start=1):
        row["post_id"] = idx

    # Include two realistic edge cases required by the project brief:
    # 1) A post with zero engagement (row 50)
    rows[49]["likes"] = 0
    rows[49]["comments"] = 0
    rows[49]["shares"] = 0
    rows[49]["caption"] = "Testing our quiet afternoon update — any questions about next week's schedule?"

    # 2) A post with an emoji-only caption (row 90)
    rows[89]["caption"] = "🚀🔥✨💯"

    return rows


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    fieldnames = [
        "post_id",
        "platform",
        "post_type",
        "posted_at",
        "caption",
        "likes",
        "comments",
        "shares",
    ]
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Created {OUTPUT_PATH} with {len(rows)} rows.")


if __name__ == "__main__":
    main()
