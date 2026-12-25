# Labeling Guide — Dual-Label Annotation

Every manually reviewed sample stores **two independent labels**:

1. **`activity_label` (11-class objective schema):** What type of activity is happening?
2. **`personal_productivity` (4-state subjective label):** `productive`, `unproductive`, `needs_review`, or `excluded`.

## Activity Classes

| ID | Class | Examples |
|---:|---|---|
| `0` | `software_development` | Coding, debugging, git, tests, terminal, IDE build |
| `1` | `technical_learning` | PyTorch/Python docs, ML courses, coding tutorials |
| `2` | `academic_study` | DSA notes, assignments, lecture slides, exam prep |
| `3` | `research_and_reading` | arXiv papers, technical blogs, Wikipedia reference |
| `4` | `writing_and_planning` | Reports, READMEs, roadmaps, Notion/Obsidian planning |
| `5` | `communication` | Relevant email, Slack/Discord/Teams study or work chats |
| `6` | `entertainment` | Gaming, movies, anime, random videos, memes |
| `7` | `social_media` | Casual Instagram, X/Twitter, Reddit scrolling |
| `8` | `shopping_and_browsing` | Amazon/Flipkart browsing, random unrelated surfing |
| `9` | `system_and_idle` | Settings, File Explorer idle, lock screen, idle desktop |
| `10` | `uncertain_or_mixed` | Insufficient context or ambiguous window |

## Hard Annotation Rule

Prioritize **same-app, different-activity** examples so the classifier never memorizes `app_name`:
- `Code.exe` writing `train.py` → `software_development` / `productive`
- `Code.exe` browsing random themes/extensions → `uncertain_or_mixed` or `shopping_and_browsing` / `unproductive`
- `chrome.exe` on `pytorch.org/docs` → `technical_learning` / `productive`
- `chrome.exe` on casual entertainment → `entertainment` / `unproductive`
- `notion.exe` editing DSA notes → `academic_study` / `productive`
- `notion.exe` idle blank page → `system_and_idle` / `excluded`
