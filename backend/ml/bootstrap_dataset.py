"""
Clearly-labeled SYNTHETIC BOOTSTRAP dataset generator for pipeline verification
and initial baseline model development (Phase 4 -> Phase 5).

IMPORTANT HONESTY GUARANTEE:
- Every record is explicitly tagged:
    label_status = "synthetic_bootstrap"
    source       = "synthetic_bootstrap_v1"
- This data is NEVER mixed into or misrepresented as real user-confirmed ground truth.
- Designed with SAME-APP CONTRASTING CASES (e.g., VS Code coding vs browsing themes,
  Chrome PyTorch docs vs entertainment, Notion DSA notes vs blank dashboard) plus
  realistic ambiguity so ML evaluation measures real context understanding rather
  than memorizing app_name alone!
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from backend.config import ROOT
from backend.ml.dataset_schema import ACTIVITY_CLASSES, validate_sample
from backend.ml.splits import chronological_split, session_grouped_split

PROCESSED_DIR = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "data" / "splits"

# Realistic templates grouped by activity class (including same-app contrasts!)
TEMPLATES: dict[str, list[dict]] = {
    "software_development": [
        {"app": "Visual Studio Code", "proc": "Code.exe", "cat": "development_environment", "title": "{file} - {proj} - Visual Studio Code", "prod": "productive"},
        {"app": "Antigravity", "proc": "Antigravity.exe", "cat": "ai_development_environment", "title": "{task} - {proj} - Antigravity", "prod": "productive"},
        {"app": "Cursor", "proc": "Cursor.exe", "cat": "ai_development_environment", "title": "{file} - {proj}", "prod": "productive"},
        {"app": "Windows Terminal", "proc": "WindowsTerminal.exe", "cat": "terminal", "title": "{cmd} - PowerShell", "prod": "productive"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "github.com", "dcat": "development_platform", "path": "/org/{proj}/pull/{num}", "title": "Fix {topic} bug · Pull Request · GitHub", "prod": "productive"},
        {"app": "Google Chrome", "proc": "chrome.exe", "domain": "stackoverflow.com", "dcat": "technical_community", "cat": "web_browser", "path": "/questions/{num}/{slug}", "title": "{topic} error debugging - Stack Overflow", "prod": "productive"},
        {"app": "Google Chrome", "proc": "chrome.exe", "domain": "leetcode.com", "dcat": "coding_practice", "cat": "web_browser", "path": "/problems/{slug}/", "title": "{topic} - LeetCode Problem", "prod": "productive"},
        # Ambiguous coding/browser phrasing
        {"app": "Google Chrome", "proc": "chrome.exe", "domain": "github.com", "dcat": "development_platform", "cat": "web_browser", "path": "/{proj}/actions", "title": "CI build workflow run - GitHub", "prod": "productive"},
    ],
    "technical_learning": [
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "pytorch.org", "dcat": "technical_documentation", "path": "/docs/stable/{slug}.html", "title": "{topic} — PyTorch Documentation", "prod": "productive"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "scikit-learn.org", "dcat": "technical_documentation", "path": "/stable/modules/{slug}.html", "title": "{topic} — scikit-learn user guide", "prod": "productive"},
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "docs.python.org", "dcat": "technical_documentation", "path": "/3/library/{slug}.html", "title": "{topic} — Python 3 Documentation", "prod": "productive"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "fastapi.tiangolo.com", "dcat": "technical_documentation", "path": "/tutorial/{slug}/", "title": "{topic} Tutorial - FastAPI", "prod": "productive"},
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "huggingface.co", "dcat": "ml_platform", "path": "/learn/{slug}", "title": "{topic} Course - Hugging Face", "prod": "productive"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "kaggle.com", "dcat": "ml_platform", "path": "/learn/{slug}", "title": "Learn {topic} | Kaggle", "prod": "productive"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "chatgpt.com", "dcat": "ai_assistant", "path": "/c/<ID>", "title": "Explain {topic} math intuition - ChatGPT", "prod": "productive"},
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "claude.ai", "dcat": "ai_assistant", "path": "/chat/<ID>", "title": "Debug {topic} pipeline concepts - Claude", "prod": "productive"},
    ],
    "academic_study": [
        {"app": "Notion", "proc": "Notion.exe", "cat": "knowledge_notes", "title": "{subject} Lecture Notes - Week {num}", "prod": "productive"},
        {"app": "Obsidian", "proc": "Obsidian.exe", "cat": "knowledge_notes", "title": "{subject} Exam Revision - Obsidian", "prod": "productive"},
        {"app": "Adobe Acrobat", "proc": "Acrobat.exe", "cat": "pdf_reader", "title": "{subject}_Chapter_{num}_Slides.pdf", "prod": "productive"},
        {"app": "SumatraPDF", "proc": "SumatraPDF.exe", "cat": "pdf_reader", "title": "{subject} Textbook Assignment {num}.pdf", "prod": "productive"},
        {"app": "Microsoft Word", "proc": "WINWORD.EXE", "cat": "document_editor", "title": "{subject} Lab Report Assignment {num}.docx", "prod": "productive"},
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "docs.google.com", "dcat": "document_editor", "path": "/document/d/<ID>/edit", "title": "{subject} Homework Solutions - Google Docs", "prod": "productive"},
    ],
    "research_and_reading": [
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "arxiv.org", "dcat": "research_papers", "path": "/abs/{num}", "title": "Attention and {topic} Survey Paper - arXiv", "prod": "needs_review"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "scholar.google.com", "dcat": "research_papers", "path": "/scholar", "title": "{topic} empirical study - Google Scholar", "prod": "needs_review"},
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "wikipedia.org", "dcat": "reference_knowledge", "path": "/wiki/{slug}", "title": "{topic} - Wikipedia", "prod": "needs_review"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "perplexity.ai", "dcat": "ai_assistant", "path": "/search/<ID>", "title": "Compare {topic} benchmarks - Perplexity", "prod": "needs_review"},
        {"app": "SumatraPDF", "proc": "SumatraPDF.exe", "cat": "pdf_reader", "title": "Research Paper {topic} Analysis.pdf", "prod": "needs_review"},
        # Same-app contrast: general non-tech Wikipedia article
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "wikipedia.org", "dcat": "reference_knowledge", "path": "/wiki/history_of_{slug}", "title": "History of {hobby} - Wikipedia", "prod": "needs_review"},
    ],
    "writing_and_planning": [
        {"app": "Notion", "proc": "Notion.exe", "cat": "knowledge_notes", "title": "Weekly Sprint Roadmap & Task Plan", "prod": "productive"},
        {"app": "Obsidian", "proc": "Obsidian.exe", "cat": "knowledge_notes", "title": "Project Architecture Notes - {proj}", "prod": "productive"},
        {"app": "Visual Studio Code", "proc": "Code.exe", "cat": "development_environment", "title": "README.md - {proj} - Visual Studio Code", "prod": "productive"},
        {"app": "Microsoft Word", "proc": "WINWORD.EXE", "cat": "document_editor", "title": "Internship Resume Draft v{num}.docx", "prod": "productive"},
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "docs.google.com", "dcat": "document_editor", "path": "/document/d/<ID>/edit", "title": "Semester Goals & Planning Doc", "prod": "productive"},
        {"app": "Notepad", "proc": "notepad.exe", "cat": "text_editor", "title": "todo_meeting_notes.txt - Notepad", "prod": "productive"},
    ],
    "communication": [
        {"app": "Slack", "proc": "slack.exe", "cat": "communication_app", "title": "#{proj}-team - Slack", "prod": "needs_review"},
        {"app": "Microsoft Teams", "proc": "teams.exe", "cat": "communication_app", "title": "Project Standup Meeting | Microsoft Teams", "prod": "productive"},
        {"app": "Discord", "proc": "Discord.exe", "cat": "communication_app", "title": "#ml-study-group - Discord", "prod": "needs_review"},
        {"app": "WhatsApp", "proc": "WhatsApp.exe", "cat": "communication_app", "title": "College Study Group - WhatsApp", "prod": "needs_review"},
        {"app": "WhatsApp", "proc": "WhatsApp.exe", "cat": "communication_app", "title": "Weekend Hangout Chat - WhatsApp", "prod": "unproductive"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "linkedin.com", "dcat": "professional_social", "path": "/messaging/", "title": "Recruiter Message | LinkedIn", "prod": "needs_review"},
    ],
    "entertainment": [
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "netflix.com", "dcat": "streaming_platform", "path": "/watch/<ID>", "title": "Watch Episode {num} - Netflix", "prod": "unproductive"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "primevideo.com", "dcat": "streaming_platform", "path": "/detail/<ID>", "title": "Movie Night Trailer - Prime Video", "prod": "unproductive"},
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "twitch.tv", "dcat": "streaming_platform", "path": "/{hobby}", "title": "Live Gaming Stream Highlights - Twitch", "prod": "unproductive"},
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "hotstar.com", "dcat": "streaming_platform", "path": "/sports/cricket", "title": "IPL Cricket Final Live Highlights", "prod": "unproductive"},
        {"app": "Valorant", "proc": "valorant.exe", "cat": "game", "title": "VALORANT", "prod": "unproductive"},
        {"app": "Steam", "proc": "steam.exe", "cat": "gaming_platform", "title": "Steam Store - Summer Sale", "prod": "unproductive"},
        {"app": "Discord", "proc": "Discord.exe", "cat": "communication_app", "title": "Gaming Voice Lounge - Discord", "prod": "unproductive"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "music.youtube.com", "dcat": "streaming_platform", "path": "/watch", "title": "Bollywood Hits Playlist - YouTube Music", "prod": "needs_review"},
    ],
    "social_media": [
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "instagram.com", "dcat": "social_platform", "path": "/reels/", "title": "Instagram Reels Feed", "prod": "unproductive"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "x.com", "dcat": "social_platform", "path": "/home", "title": "Home / X", "prod": "unproductive"},
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "reddit.com", "dcat": "forum_social", "path": "/r/memes/", "title": "Top Memes Today - Reddit", "prod": "unproductive"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "facebook.com", "dcat": "social_platform", "path": "/", "title": "Facebook News Feed", "prod": "unproductive"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "linkedin.com", "dcat": "professional_social", "path": "/feed/", "title": "Scrolling Home Feed | LinkedIn", "prod": "unproductive"},
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "twitter.com", "dcat": "social_platform", "path": "/explore", "title": "Trending Topics / Twitter", "prod": "unproductive"},
    ],
    "shopping_and_browsing": [
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "amazon.in", "dcat": "shopping_platform", "path": "/dp/<ID>", "title": "Wireless Headphones Price - Amazon.in", "prod": "unproductive"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "flipkart.com", "dcat": "shopping_platform", "path": "/product/{slug}", "title": "Running Shoes Sale Offer - Flipkart", "prod": "unproductive"},
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "amazon.com", "dcat": "shopping_platform", "path": "/s", "title": "Mechanical Keyboard Deals - Amazon", "prod": "unproductive"},
        # SAME-APP CONTRAST: browsing extensions/themes inside VS Code!
        {"app": "Visual Studio Code", "proc": "Code.exe", "cat": "development_environment", "title": "Extensions Marketplace: Color Themes - Visual Studio Code", "prod": "unproductive"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "reddit.com", "dcat": "forum_social", "path": "/r/deals/", "title": "Best Laptop Deals Thread", "prod": "unproductive"},
    ],
    "system_and_idle": [
        {"app": "Windows Lock Screen", "proc": "LockApp.exe", "cat": "system_lock", "title": "", "prod": "excluded"},
        {"app": "Windows Settings", "proc": "settings.exe", "cat": "system_settings", "title": "Bluetooth & display settings", "prod": "excluded"},
        {"app": "File Explorer", "proc": "explorer.exe", "cat": "system_shell", "title": "Downloads - File Explorer", "prod": "excluded"},
        {"app": "Notion", "proc": "Notion.exe", "cat": "knowledge_notes", "title": "New Page - Idle Dashboard", "prod": "excluded"},
        {"app": "Idle", "proc": None, "cat": "system_and_idle", "title": "", "prod": "excluded"},
    ],
    "uncertain_or_mixed": [
        {"app": "Google Chrome", "proc": "chrome.exe", "cat": "web_browser", "domain": "google.com", "dcat": "other_domain", "path": "/search", "title": "New Tab - Quick Search", "prod": "needs_review"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "medium.com", "dcat": "other_domain", "path": "/@{hobby}/{slug}", "title": "10 Random Life Thoughts - Medium", "prod": "needs_review"},
        {"app": "Visual Studio Code", "proc": "Code.exe", "cat": "development_environment", "title": "Welcome - Visual Studio Code", "prod": "needs_review"},
        {"app": "Notepad", "proc": "notepad.exe", "cat": "text_editor", "title": "Untitled - Notepad", "prod": "needs_review"},
        {"app": "Brave", "proc": "brave.exe", "cat": "web_browser", "domain": "chatgpt.com", "dcat": "ai_assistant", "path": "/c/<ID>", "title": "Random weekend ideas - ChatGPT", "prod": "needs_review"},
    ],
}

FILES = ["train_model.py", "features.py", "builder.py", "app.py", "main.py", "api.py", "test_suite.py", "views.py", "models.py"]
PROJECTS = ["desktop-classifier", "ml-pipeline", "api-gateway", "study-tracker", "nlp-engine", "analytics-app"]
TASKS = ["Refactor auth middleware", "Debug TF-IDF pipeline", "Add session tests", "Review architecture", "Fix latency bug"]
CMDS = ["pytest -v", "git status", "uvicorn backend.main:app", "pip install", "python train.py"]
TOPICS = ["TF-IDF", "LinearSVC", "probability calibration", "dynamic programming", "binary trees", "gradient descent", "FastAPI routers", "SQLite indexing", "REST APIs", "transformers"]
SUBJECTS = ["DSA", "Operating Systems", "DBMS", "Linear Algebra", "Machine Learning", "Computer Networks", "Probability"]
HOBBIES = ["coffee", "photography", "cricket", "cinema", "travel", "cooking"]
SLUGS = ["overview", "quickstart", "calibration", "linear-models", "async-endpoints", "two-pointers", "dp-patterns", "guide"]
PREV_CATS = [None, "development_environment", "web_browser", "knowledge_notes", "terminal", "communication_app", "streaming_platform"]


def generate_bootstrap_dataset(samples_per_class: int = 100, seed: int = 42) -> dict:
    rng = random.Random(seed)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    base_dt = datetime(2026, 12, 1, 8, 0, 0, tzinfo=timezone.utc)
    records = []
    idx = 0
    class_list = list(ACTIVITY_CLASSES.values())

    # Interleave all 11 classes chronologically across simulated days (realistic daily mix!)
    for i in range(samples_per_class):
        day_order = class_list[:]
        rng.shuffle(day_order)
        for class_name in day_order:
            templates = TEMPLATES[class_name]
            tpl = rng.choice(templates)
            fmt = {
                "file": rng.choice(FILES),
                "proj": rng.choice(PROJECTS),
                "task": rng.choice(TASKS),
                "cmd": rng.choice(CMDS),
                "topic": rng.choice(TOPICS),
                "subject": rng.choice(SUBJECTS),
                "hobby": rng.choice(HOBBIES),
                "slug": rng.choice(SLUGS),
                "num": rng.randint(1, 999),
            }
            ts = base_dt + timedelta(minutes=idx * 7 + rng.randint(0, 4))
            # Group 2 adjacent samples into same session occasionally to rigorously test session-grouped splits!
            sess_group = idx // 2
            title = tpl["title"].format(**fmt)
            url_path = tpl.get("path", "").format(**fmt) if tpl.get("path") else None
            domain = tpl.get("domain")

            rec = validate_sample(
                {
                    "sample_id": f"boot_{idx:05d}",
                    "session_id": f"bootsess_{sess_group:05d}",
                    "timestamp": ts.isoformat().replace("+00:00", "Z"),
                    "app_name": tpl["app"],
                    "process_name": tpl["proc"],
                    "app_category": tpl["cat"],
                    "window_title": title,
                    "domain": domain,
                    "domain_category": tpl.get("dcat"),
                    "page_title": title if domain else None,
                    "url_path": url_path,
                    "duration_seconds": rng.choice([15, 30, 60, 180, 300, 600, 1200, 1800]),
                    "prev_app_category": rng.choice(PREV_CATS),
                    "hour_utc": ts.hour,
                    "activity_label": class_name,
                    "personal_productivity": tpl["prod"],
                    "label_status": "synthetic_bootstrap",
                    "source": "synthetic_bootstrap_v1",
                    "reviewed_at": None,
                    "notes": "Synthetic bootstrap record — replace/augment with real user_confirmed sessions",
                }
            )
            records.append(rec)
            idx += 1

    rng.shuffle(records)
    df = pd.DataFrame(records)
    out_parquet = PROCESSED_DIR / "bootstrap_activities.parquet"
    df.to_parquet(out_parquet, index=False)

    train_df, val_df, test_df = session_grouped_split(df, val_ratio=0.15, test_ratio=0.15, random_state=seed)
    chrono_train, chrono_test = chronological_split(df, test_ratio=0.20)

    train_df.to_parquet(SPLITS_DIR / "bootstrap_train.parquet", index=False)
    val_df.to_parquet(SPLITS_DIR / "bootstrap_val.parquet", index=False)
    test_df.to_parquet(SPLITS_DIR / "bootstrap_test.parquet", index=False)
    chrono_train.to_parquet(SPLITS_DIR / "bootstrap_chrono_train.parquet", index=False)
    chrono_test.to_parquet(SPLITS_DIR / "bootstrap_chrono_test.parquet", index=False)

    summary = {
        "warning": "SYNTHETIC BOOTSTRAP DATA ONLY — NOT real personal user telemetry.",
        "total_rows": int(len(df)),
        "unique_sessions": int(df["session_id"].nunique()),
        "num_classes": int(df["activity_label"].nunique()),
        "session_grouped_splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "train_val_session_overlap": len(set(train_df["session_id"]) & set(val_df["session_id"])),
            "train_test_session_overlap": len(set(train_df["session_id"]) & set(test_df["session_id"])),
            "val_test_session_overlap": len(set(val_df["session_id"]) & set(test_df["session_id"])),
        },
        "chronological_splits": {
            "train": int(len(chrono_train)),
            "test": int(len(chrono_test)),
        },
        "class_distribution": {str(k): int(v) for k, v in df["activity_label"].value_counts().sort_index().items()},
    }
    (PROCESSED_DIR / "bootstrap_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] Generated {len(df)} SYNTHETIC BOOTSTRAP records across {summary['num_classes']} classes")
    print(f"[OK] Session-grouped overlaps: {summary['session_grouped_splits']}")
    return summary


if __name__ == "__main__":
    generate_bootstrap_dataset()
