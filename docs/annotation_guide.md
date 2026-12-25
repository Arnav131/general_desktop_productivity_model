# Human Annotation Guide (Dual-Label Workflow)

> **Core Rule:** Model predictions are **never** treated as confirmed ground-truth labels. Every training sample must be explicitly reviewed by the user, and **general activity** and **personal productivity** are annotated as two independent dimensions.

---

## 1. Two Independent Label Dimensions

### Dimension A — General Activity (`activity_label`, 11 classes)
1. `software_development` — coding, debugging, IDE work, git, terminals for development
2. `technical_learning` — tutorials, official docs, ML/CS courses, technical videos
3. `academic_study` — university notes, textbooks, exam prep, assignments
4. `research_and_reading` — papers (arXiv), deep articles, literature review, exploratory reading
5. `writing_and_planning` — docs, specs, Obsidian/Notion planning, journaling, task boards
6. `communication` — Slack, Teams, Discord, email, chat coordination
7. `entertainment` — movies, series, music videos, gaming, casual streams
8. `social_media` — feeds, reels, timelines, forums browsed socially
9. `shopping_and_browsing` — e-commerce, product comparison, casual browsing
10. `system_and_idle` — lock screen, settings, Explorer overlays, idle periods
11. `uncertain_or_mixed` — genuinely ambiguous or mixed sessions

### Dimension B — Personal Productivity (`personal_productivity`)
- `productive`
- `unproductive`
- `needs_review`
- `excluded` *(excluded from training exports & active totals)*

> Never auto-assume `technical_learning = productive` or `entertainment = unproductive`. Label what was actually true for that session.

---

## 2. Review API Workflow

### Step 1 — Fetch Unreviewed Queue
```http
GET /api/v1/feedback/review-queue?limit=25&include_skipped=false
```
Each item includes:
- Session context (`session_id`, `start_time`, `end_time`, `duration_seconds`, `app_name`, `process_name`, `window_title`, `domain`, `page_title`, `url_path`, `activity_source`)
- Current prediction (`predicted_activity`, `prediction_confidence`, `decision_status`, `decision_reason`, `model_version`)

### Step 2 — Submit Explicit Action (`POST /api/v1/feedback`)
| Action | Meaning | Stored `label_status` | Included in Training Export? |
|---|---|---|---|
| `confirm` | Agrees with predicted activity | `user_confirmed` | Yes (unless `personal_productivity="excluded"`) |
| `correct` | Replaces predicted activity (original prediction preserved!) | `user_confirmed` | Yes |
| `mark_uncertain` | Forces `activity_label="uncertain_or_mixed"` | `user_confirmed` | Yes |
| `exclude` | Marks session irrelevant/private (`personal_productivity="excluded"`) | `excluded` | **No** (stored separately in `excluded.jsonl`) |
| `skip` | Defers review for later | `skipped` | **No** (hidden from default queue; visible with `include_skipped=true`) |

### Step 3 — Audit Immutable History & Privacy Controls
- View immutable annotation history (original prediction + confidence + model version + user correction):
  ```http
  GET /api/v1/feedback/history?session_id=<id>
  ```
- Export reviewed records locally:
  ```http
  GET /api/v1/privacy/export
  ```
- Delete a derived session + associated prediction/feedback rows:
  ```http
  DELETE /api/v1/sessions/<session_id>
  ```

---

## 3. Integrity Guarantees
- Original `predicted_activity`, `prediction_confidence`, and `model_version` are **never overwritten** when you submit a correction.
- Every review event is appended immutably to SQLite `annotation_history` and `data/reviewed/reviewed_activities.jsonl`.
- Duplicate training examples are collapsed at dataset build time (latest review per `session_id` wins).
