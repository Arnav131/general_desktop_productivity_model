# **Desktop & Browser Productivity Classifier — Complete Development Plan**

The goal is to build a **local-first machine learning system that understands what you're actually doing on your computer**, rather than simply deciding whether an application is productive or unproductive.

For example:

- VS Code + writing Python code → productive.
- VS Code + randomly browsing extensions → potentially unproductive.
- Chrome + reading PyTorch documentation → productive.
- Chrome + watching random entertainment → unproductive.
- Notion + studying DSA notes → productive.
- Notion + staring at a blank dashboard → not necessarily productive.

**The central design principle:** classify the *activity and its context*, not just the application.

I recommend building this as a separate project called **Desktop Productivity Classifier**, then integrating it with your existing **YouTube Productivity Classifier** through a common productivity decision engine.

One important distinction: this should initially be an activity-classification system, not a surveillance system. It should collect only the metadata needed to understand activity—no screenshots, keystrokes, passwords, or page contents by default.

## **1. What we are building**

## **Productivity Intelligence System**

**Desktop & Browser Activity Collection**

Active window · App · Window title · Browser tab metadata · Time · Activity state

**Desktop Collector**

Windows foreground application and window-title events

**Browser Collector**

Chrome tabs, URLs, domains and navigation events

**Context Builder & Feature Extraction**

Normalize events · Combine signals · Remove sensitive data · Build activity sessions

**Desktop Activity ML Classifier**

Predict the activity category and confidence

**Personal Productivity Decision Engine**

Apply your own productivity rules and confirmed feedback

**Unified Productivity Timeline & Analytics**

Desktop activity + Browser activity + YouTube watch sessions

The system should have two separate ML responsibilities:

1. **Activity classification:** What kind of activity is happening?
2. **Personal productivity classification:** Does this activity count as productive according to your definition?

Do not merge these into one model. Reading a cooking tutorial might be educational, but whether it contributes to your personal goals is a separate decision.

## **2. Dataset strategy — the most important ML decision**

There is no reason to assume that a public computer-usage dataset already knows what *you* consider productive. Most datasets record computer behaviour, not personal productivity.

I would use public datasets for experimentation and build your own reviewed activity dataset for the actual model.

### **Public datasets worth investigating**

[佳软分享：ActivityWatch：时间追踪与管理的得力助手_办公软件_什么值得买](https://images.openai.com/static-rsc-4/LH-D9cr2A8P95xxiTOV_hw7WKpk49F-qyacefjXLJK5xQ_MjIOdA7rXjo6P9vjRk9Um4e3SEyp8dW_B_geN68wu-e3lAJm0nbf4GwFHgP2RPJ4mI3owGzNQSgl0xi7XN5i5WHA6C_ZOS4VHqNGulYAD2AYiFq0T5j6PrKEiVbZI?purpose=inline)

**1. CSSAD — Computer Science Student Activity Dataset**

Useful starting point

- 520,920 ActivityWatch events.
- Includes application, window title, URL, start and end times.
- Includes manually recorded academic learning sessions.
- It was collected around one student's academic activity, so it is not a general-purpose productivity dataset.

Source: [Academic Time Tracker research paper](https://miguelrochefort.com/Rochefort_2021_Academic_Time_Tracker.pdf?utm_source=chatgpt.com#page=5).

[User Experience Research — Ashley McCorkle Portfolio](https://images.openai.com/static-rsc-4/g9zioAq_qQJk83FkCXg-B_gk2qrWAb6v1Zr59rv6xX_RA575KcYaSCDiZ4LvNlBK2IUY-tyGqIoE8CjCFI77-K0SvkXdtwb2OYOUHtiV0VzLNOAQYj2qo2G1LTEissBz0KVLZzblJaPisxXmb3w1CuEzfq13A9gtzDm5-yd4Ehw?purpose=inline)

**2. BEHACOM**

Useful for behaviour features

- 12 users, observed over 55 days.
- Application usage, computer resource usage, and mouse/keyboard activity statistics.
- One-minute activity windows.
- Does not provide your desired productive/unproductive semantic labels.

Source: [Download BEHACOM dataset](https://data.mendeley.com/datasets/cg4br62535/2?utm_source=chatgpt.com) · [Research paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7270191/?utm_source=chatgpt.com).

**My recommendation:** use CSSAD to explore application/window-title/URL patterns and BEHACOM to study temporal behaviour. Do not blindly combine their labels with your own labels. BEHACOM is behavioural data, not a productivity ground-truth dataset.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://miguelrochefort.com\&sz=32)

miguelrochefort.com+2



### **Your own dataset: the actual foundation**

Create a dataset from your own desktop and browser sessions. This is where the system learns the difference between your real activities.

Use these initial activity classes:

| ID  | Activity class          | Examples                             |
| --- | ----------------------- | ------------------------------------ |
| 0   | `software_development`  | Coding, debugging, testing           |
| 1   | `technical_learning`    | Documentation, ML courses, tutorials |
| 2   | `academic_study`        | DSA, assignments, lecture notes      |
| 3   | `research_and_reading`  | Papers, technical articles, wikis    |
| 4   | `writing_and_planning`  | Reports, documentation, planning     |
| 5   | `communication`         | Relevant email, work discussions     |
| 6   | `entertainment`         | Random videos, gaming, memes         |
| 7   | `social_media`          | Casual social feeds and browsing     |
| 8   | `shopping_and_browsing` | Shopping, random browsing            |
| 9   | `system_and_idle`       | Settings, idle, background processes |
| 10  | `uncertain_or_mixed`    | Ambiguous or insufficient context    |

These are **activity categories**, not final productivity labels.

For example, `research_and_reading` could be productive when reading an ML paper and unproductive when browsing unrelated topics.

### **Keep two labels for every reviewed sample**

**Example activity record**

Illustrative sample, not a real prediction

## **Reading PyTorch documentation**

Activity class

technical_learning

Personal productivity

productive

Confidence in human label\
**Confirmed**

**Another example**

## **Watching a motivational video**

Activity class

entertainment / other

Personal productivity

Your decision

The activity classifier should not automatically decide that motivation is productive or unproductive.

**Initial dataset target**

- 300–500 manually reviewed activity samples for the first baseline.
- 1,000–2,000 reviewed samples as the next milestone.
- Collect examples across different applications, websites, titles and activity types.
- Include ambiguous examples, not just obvious coding-versus-entertainment examples.
- Store the source, timestamp, label status and review history.
- Do not count automatic predictions as confirmed training labels.

These are project milestones, not claims that a particular sample count guarantees model quality.

## **3. System architecture — separate collection, intelligence and storage**

I recommend Python for the local backend, a small Windows collector, and a Chrome Manifest V3 extension.

## **Detailed component architecture**

**A. Data collection layer**

- Windows foreground-window collector
- Chrome browser extension
- Idle/focus detection
- Privacy and exclusion filters

**B. Local ingestion layer**

- FastAPI localhost service
- Event validation and normalization
- Deduplication
- Session builder

**C. Feature engineering**

- Application identity
- Window title tokens
- Domain and URL path category
- Time and duration
- Activity transitions
- Context consistency

**D1. Activity model**

11-class activity classification

**D2. Personal policy**

Rules + reviewed personal labels

**E. Productivity decision engine**

- Confidence and uncertainty handling
- User overrides
- Session-level aggregation
- Unified event output

**F. Analytics and feedback**

- Timeline
- Daily and weekly productivity
- Activity breakdown
- Corrections and review queue
- Model evaluation and retraining

### **A. Windows desktop collector**

Its job is to identify which application is currently in the foreground.

**Collect:**

- Process executable name, such as `Code.exe`.
- Application name.
- Foreground window title.
- Window focus change timestamp.
- Window active duration.
- Whether the computer is idle.
- Whether the application is minimized or the session is locked, where detectable.

**Recommended implementation:**

- Python.
- `pywin32` for Windows foreground-window and process information.
- `GetForegroundWindow()` to identify the foreground window.
- `GetWindowText()` to obtain the title.
- `GetWindowThreadProcessId()` to associate the window with a process.
- Windows last-input/idle information for idle detection.

Do not poll continuously at extremely high frequency. Use a low-frequency heartbeat (for example, every 5 seconds) and record focus transitions. Merge consecutive identical events into sessions.

**Example event:**

```json
{
  "event_id": "evt_001",
  "source": "desktop",
  "timestamp": "2026-12-25T15:30:00Z",
  "app_name": "Visual Studio Code",
  "process_name": "Code.exe",
  "window_title": "train_model.py - desktop-classifier",
  "event_type": "foreground_active",
  "idle_seconds": 0
}
```

This is an illustrative schema. The actual collector should normalize timestamps to UTC and store them consistently.

### **B. Chrome browser extension**

The browser extension is essential because an application name alone cannot tell you what you are doing inside Chrome.

**Collect:**

- Active tab ID.
- Page title.
- Domain.
- URL path where necessary.
- Navigation events.
- Tab activation.
- Window focus.
- Tab visibility.
- Active tab duration.

Use Chrome's `tabs` and `windows` APIs. Chrome documents that access to sensitive tab properties such as URLs and titles requires the relevant `"tabs"` permission. Request only the permissions the extension actually needs.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://developer.chrome.com\&sz=32)

Chrome for Developers+2



Official documentation:

- [Chrome Tabs API](https://developer.chrome.com/docs/extensions/reference/api/tabs?utm_source=chatgpt.com)
- [Chrome Windows API](https://developer.chrome.com/docs/extensions/reference/api/windows?utm_source=chatgpt.com)
- [Chrome Extensions API reference](https://developer.chrome.com/docs/extensions/reference/api?utm_source=chatgpt.com)

**Example:**

```json
{
  "event_id": "evt_002",
  "source": "browser",
  "timestamp": "2026-12-25T15:31:00Z",
  "browser": "chrome",
  "domain": "pytorch.org",
  "page_title": "PyTorch Documentation",
  "url_path": "/docs/stable/index.html",
  "tab_active": true,
  "window_focused": true
}
```

**Important browser rules:**

- Ignore or exclude incognito activity by default.
- Never collect passwords, form values, page text or screenshots.
- Strip URL query parameters and fragments by default.
- Redact potentially sensitive URL paths.
- Allow the user to block domains and applications.
- Never treat a background tab as active browsing time.
- Do not count time when Chrome is open but another application has focus.

### **C. Connecting the browser and desktop collectors**

There are two possible approaches:

| Approach                | Advantages                              | Disadvantages                          |
| ----------------------- | --------------------------------------- | -------------------------------------- |
| Local HTTP API          | Simple, easy to debug                   | Must secure localhost requests         |
| Chrome Native Messaging | Stronger browser-to-desktop integration | More setup and installation complexity |

**Recommended MVP:** local FastAPI service bound only to `127.0.0.1`, with a random local authentication token, strict origin validation, and request validation. Add Native Messaging only if the MVP requires it.

The backend should never bind to `0.0.0.0` or be exposed publicly.

## **4. Session builder — turn raw events into meaningful activities**

This is one of the most important parts of the system.

A raw event says:

> Chrome was active at 10:05.

A useful activity session says:

> The user spent 18 minutes reading Python documentation, switching between documentation pages and a local coding environment.

The session builder should group related events into meaningful time intervals.

### **Session-building logic**

1. Start a session when the foreground application or active browser tab changes.
2. Continue the session while the same activity remains active.
3. Update its duration using actual foreground/focus time.
4. End or pause it when the user switches applications, locks the computer, or becomes idle.
5. Merge short transitions where appropriate, but do not merge unrelated activities.
6. Keep desktop and browser events linked when they belong to the same browsing session.

For example:

| Time  | Event                        | Result                   |
| ----- | ---------------------------- | ------------------------ |
| 10:00 | Chrome: Python documentation | Start session            |
| 10:04 | Chrome: Python tutorial      | Continue related session |
| 10:08 | VS Code: `main.py`           | New desktop session      |
| 10:20 | Chrome: YouTube              | New browser session      |
| 10:25 | Computer idle                | Pause activity tracking  |

Do not assume that a browser tab being open means it is being used.

### **How to combine desktop and browser events**

Suppose your foreground application is Chrome. The browser extension tells you the active domain and title. The backend can combine these into one enriched activity record.

If the foreground application is VS Code, use its process name and window title.

Use a shared event timestamp and session ID so the two collectors can be reconciled without counting the same time twice.

**Critical rule:** one second of real computer time can contribute to only one foreground activity session. Background applications and inactive tabs must not inflate the total.

## **5. Feature engineering — what the model should learn**

This model should not simply learn that `Code.exe = productive`.

It should learn from multiple feature groups.

### **Feature groups**

| Feature group | Example             | Purpose                   |
| ------------- | ------------------- | ------------------------- |
| Application   | `Code.exe`          | Identify software         |
| Window title  | `main.py - VS Code` | Understand current task   |
| Domain        | `docs.python.org`   | Identify website          |
| Page title    | `Python Tutorial`   | Understand page context   |
| URL category  | `/tutorial/`        | Identify page type        |
| Duration      | 420 seconds         | Understand session length |
| Time context  | Weekday, evening    | Optional temporal pattern |
| Transitions   | Chrome → VS Code    | Understand workflow       |
| Idle state    | 0 seconds idle      | Exclude inactive time     |

### **Text preprocessing**

Create a text field from useful metadata:

```plaintext
app: visual studio code
process: code.exe
window: main.py desktop classifier
domain:
page:
```

For a browser event:

```plaintext
app: google chrome
process: chrome.exe
window: pytorch documentation
domain: pytorch.org
page: pytorch documentation
path: docs stable
```

Normalize the text:

- Lowercase.
- Remove volatile timestamps and session IDs.
- Remove usernames and personal file paths.
- Strip random hashes and identifiers.
- Normalize common application names.
- Remove URL query parameters.
- Preserve meaningful programming terms, technical terms and page titles.

**Do not remove all programming keywords as stop words.** Terms like `python`, `debugging`, `neural network`, `documentation`, `assignment`, and `research` may be useful signals.

### **Domain and application features**

Use a mapping table for known applications and domains.

Example:

```python
APPLICATIONS = {
    "code.exe": "development_environment",
    "pycharm64.exe": "development_environment",
    "devenv.exe": "development_environment",
    "chrome.exe": "web_browser",
    "notepad.exe": "text_editor"
}
```

Do not hardcode a domain's final productivity status into this mapping. A domain can host several different types of content.

Use a separate domain-category feature:

```python
DOMAIN_CATEGORIES = {
    "github.com": "development_platform",
    "stackoverflow.com": "technical_community",
    "pytorch.org": "technical_documentation",
    "wikipedia.org": "reference_knowledge"
}
```

The classifier should still consider the title and activity context.

### **Contextual features**

Later, add features that consider what happened immediately before and after the current event:

- Was the user reading documentation and then opening VS Code?
- Did the user switch between a research paper and a code editor?
- Did the user spend a long time on a page without interacting with it?
- Did the user move between several unrelated entertainment pages?

These signals can improve activity understanding, but they should not be treated as proof of productivity. For the first version, use only lightweight session-transition features.

## **6. Model architecture and training strategy**

My recommendation is to start with a traditional ML model, not an LLM or deep neural network.

You already have experience with TF-IDF and calibrated LinearSVC in your YouTube classifier. This project has similar text-classification components, so reuse the proven approach where appropriate.

### **Model pipeline**

**Input event**

Application + window title + domain + page title + optional context

**Feature extraction**

**Text features**

Word TF-IDF (1,2), character TF-IDF (3,4)

**Structured features**

App category, domain category, duration, time context

**Feature combination**

**Calibrated LinearSVC**

Predict one of the 11 activity classes

**Activity class + probabilities + confidence**

**Personal productivity policy**

### **Models to experiment with**

| Model                       | Why test it?                 | Priority |
| --------------------------- | ---------------------------- | -------- |
| Multinomial Naive Bayes     | Fast text baseline           | 1        |
| Logistic Regression         | Interpretable probabilities  | 2        |
| LinearSVC + calibration     | Strong sparse text baseline  | 3        |
| SGDClassifier               | Fast incremental experiments | 4        |
| Random Forest / Extra Trees | Structured feature baseline  | 5        |

You do not need to train all these models immediately. Start with three: Naive Bayes, Logistic Regression, and calibrated LinearSVC.

### **Recommended baseline**

**Model:** word + character TF-IDF with calibrated LinearSVC.

Suggested initial configuration:

```python
word_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 4),
    min_df=2,
    sublinear_tf=True
)

classifier = LinearSVC(
    C=1.0,
    class_weight="balanced"
)
```

Combine the word and character representations with `FeatureUnion` or `ColumnTransformer`-based preprocessing. Combine text features with structured features through a carefully designed pipeline.

Calibrate the classifier using a validation set that is separate from the model's fitting data. Compare sigmoid and isotonic calibration rather than assuming either is better.

**Important:** Do not copy the exact YouTube model and expect the same results. Desktop activity has different sources of noise, overlapping categories and temporal context.

### **What about the personal productivity model?**

Keep this separate from the 11-class activity classifier.

The first version should use a transparent policy engine:

```python
def decide_productivity(activity, user_rules):
    if activity.is_idle:
        return "excluded"

    if activity.is_user_confirmed:
        return activity.personal_label

    if activity.category in user_rules.always_productive:
        return "productive"

    if activity.category in user_rules.always_unproductive:
        return "unproductive"

    return "needs_review"
```

This is conceptual pseudocode; implement the actual policy using validated data structures and explicit precedence rules.

After collecting enough personally reviewed labels, train a separate binary classifier:

- `productive`
- `unproductive`

Keep `needs_review` and `excluded` outside the binary training labels.

This prevents the model from learning from its own guesses.

## **7. Training dataset design and annotation workflow**

Create an append-only record of raw events and a separate dataset of reviewed activity sessions.

### **Recommended annotation format**

```json
{
  "sample_id": "sample_0001",
  "session_id": "session_0001",
  "app_name": "Visual Studio Code",
  "process_name": "Code.exe",
  "window_title": "main.py - desktop-classifier",
  "domain": null,
  "page_title": null,
  "duration_seconds": 420,
  "activity_label": "software_development",
  "personal_productivity": "productive",
  "label_status": "user_confirmed",
  "reviewed_at": "2026-12-25T15:45:00Z"
}
```

Use explicit nulls for unavailable fields.

### **Annotation workflow**

1. Collector records events locally.
2. Session builder groups events.
3. ML model predicts the activity category.
4. Low-confidence and ambiguous sessions enter a review queue.
5. You correct the activity label and personal productivity label independently.
6. Confirmed records are appended to the training dataset.
7. Training runs only after the configured number of new reviewed samples is reached.

### **Suggested annotation priorities**

Start with these difficult cases:

- VS Code: coding versus unrelated window activity.
- Chrome: technical research versus entertainment.
- Notion: studying versus idle dashboard.
- YouTube: technical tutorials versus entertainment.
- GitHub: reading code versus browsing randomly.
- PDFs: academic papers versus unrelated reading.
- Search engines: useful research versus random searches.

You should intentionally collect examples where the application is the same but the activity is different. Those examples teach the model why application identity alone is insufficient.

## **8. Evaluation — how to know whether the model is actually good**

Do not use random row-level splitting as the only evaluation method. Adjacent events from the same session can look almost identical and leak information across training and test sets.

Use:

- Session-grouped train/validation/test splits.
- A chronological holdout to simulate future usage.
- Domain/application holdouts to test generalization.
- A separate manually reviewed personal test set.

### **Metrics to record**

| Metric                     | Why it matters                                |
| -------------------------- | --------------------------------------------- |
| Accuracy                   | Overall correct predictions                   |
| Macro F1                   | Prevents dominant classes hiding weak classes |
| Per-class precision/recall | Shows which activities are confused           |
| Confusion matrix           | Identifies category overlap                   |
| Log loss                   | Evaluates probability quality                 |
| Brier score                | Measures probability accuracy                 |
| Calibration error          | Checks confidence reliability                 |
| Unknown/review rate        | Shows how often the model abstains            |

### **Suggested development targets**

These are goals for experimentation, not promised performance:

- Activity classifier: aim for macro F1 above 0.85 on a genuinely unseen-session test set.
- Personal classifier: prioritize precision for the productive class so clearly unproductive activities are not casually counted as productive.
- High-confidence predictions: evaluate separately from all predictions.
- Uncertain predictions: route to manual review rather than forcing a decision.

Do not optimize only for accuracy. A model that confidently labels random browsing as productive can make the entire analytics system misleading.

### **Important evaluation reports**

Every training run should save:

```plaintext
evaluation/
├── metrics.json
├── classification_report.json
├── confusion_matrix.png
├── calibration_report.json
├── per_application_metrics.json
├── per_domain_metrics.json
└── experiment_notes.md
```

Also track model performance on applications and domains that were absent during training.

## **9. Continuous learning and model versioning**

This system must improve from your corrections without corrupting its own training data.

Use four separate data sources:

| File                  | Contains                                | Used for training?    |
| --------------------- | --------------------------------------- | --------------------- |
| `raw_events.jsonl`    | Original collected events               | No, not directly      |
| `predictions.jsonl`   | Model outputs                           | No                    |
| `user_feedback.jsonl` | Confirmed user corrections              | Yes, after validation |
| `golden_test.jsonl`   | Fixed, manually reviewed evaluation set | Never                 |

The golden test set should never be added to training.

### **Retraining pipeline**

**New confirmed feedback**

Validate schema, duplicates and label quality

Add approved records to training data

Train candidate model

Evaluate against fixed validation and golden test sets

**Pass**

Promote and version

**Fail**

Reject and retain previous model

Use a configurable feedback threshold, for example 100 new confirmed samples, before suggesting a retraining run. Do not retrain after every single correction.

Each model version should have:

- Model artifact.
- Feature pipeline artifact.
- Training dataset version.
- Label mapping.
- Evaluation metrics.
- Training timestamp.
- Previous model version.
- Promotion status.

Support rollback to the previous model.

## **10. Backend API design**

Use FastAPI for the local service.

Suggested API routes:

| Method | Endpoint                        | Purpose                      |
| ------ | ------------------------------- | ---------------------------- |
| GET    | `/health`                       | Backend health               |
| POST   | `/api/v1/desktop/event`         | Receive desktop events       |
| POST   | `/api/v1/browser/event`         | Receive browser events       |
| GET    | `/api/v1/activity/current`      | Current activity             |
| GET    | `/api/v1/activity/history`      | Historical activity          |
| GET    | `/api/v1/activity/sessions`     | Session records              |
| POST   | `/api/v1/activity/classify`     | Classify an activity         |
| POST   | `/api/v1/feedback`              | Submit user corrections      |
| GET    | `/api/v1/feedback/review-queue` | Pending reviews              |
| GET    | `/api/v1/analytics/daily`       | Daily analytics              |
| GET    | `/api/v1/analytics/weekly`      | Weekly analytics             |
| GET    | `/api/v1/models/status`         | Model versions and status    |
| POST   | `/api/v1/training/retrain`      | Start controlled retraining  |
| GET    | `/api/v1/training/history`      | Training experiment history  |
| POST   | `/api/v1/settings/exclusions`   | Manage excluded apps/domains |

### **Example classification response**

```json
{
  "session_id": "session_001",
  "activity_class": "technical_learning",
  "activity_confidence": 0.91,
  "personal_productivity": "needs_review",
  "decision_source": "policy_engine",
  "model_version": "desktop_general_v1"
}
```

The activity probability and personal productivity decision must remain separate. Never present the 0.91 activity confidence as a 91% probability that the session was productive.

### **Storage architecture**

For the initial version, use SQLite rather than PostgreSQL.

Why?

- This is a local desktop application.
- No remote database is required.
- Easy backups and migrations.
- Good enough for an individual user's event history.
- You can later migrate to PostgreSQL if the project grows.

Use SQLite for structured data and JSONL for append-only raw event and feedback logs.

Suggested tables:

- `activity_events`
- `activity_sessions`
- `predictions`
- `user_feedback`
- `model_versions`
- `training_runs`
- `domain_rules`
- `application_rules`
- `user_settings`

Use SQLAlchemy and Alembic for database access and migrations.

## **11. Frontend and productivity dashboard**

Do not build a huge dashboard immediately. First make sure the event collection and predictions are correct.

The dashboard should eventually contain:

**Active time**

# **5h 42m**

Illustrative UI value

**Productive time**

# **3h 48m**

Illustrative UI value

**Desktop**

# **2h 15m**

Illustrative UI value

**Browser**

# **3h 27m**

Illustrative UI value

The actual interface should include:

1. **Live activity:** current application, page, predicted category and confidence.
2. **Timeline:** chronological sessions, duration and classification.
3. **Daily analytics:** productive time, unproductive time, idle time and excluded time.
4. **Category breakdown:** development, learning, research, entertainment, etc.
5. **Review queue:** correct a classification or productivity decision.
6. **Settings:** pause monitoring, exclude apps/domains, delete history, export data.
7. **Model status:** version, evaluation performance, number of reviewed samples.

These numbers are mock design examples, not real user statistics.

## **12. Final integration with the YouTube model**

This is where the two projects become one system.

Do not merge the training datasets or force both classifiers to use the same features. YouTube uses video metadata and desktop activity uses application/browser context.

Instead, create a common event contract.

## **Unified Productivity Intelligence**

**YouTube Classifier**

Video title · Channel · Playback state · Watch duration

**Desktop Classifier**

Application · Window title · Domain · Active session

**Unified Event Normalizer**

Common timestamps, session IDs, source, duration, category and personal label

**Productivity Decision Engine**

Personal rules, confirmed labels, confidence and conflict resolution

**Unified Productivity Timeline**

One source of truth for desktop, browser and YouTube activity

For example, if you are watching a YouTube programming tutorial while Chrome is active:

- The desktop collector records Chrome as the foreground application.
- The browser collector records YouTube as the active tab.
- The YouTube classifier classifies the video.
- The desktop classifier classifies the browser activity.
- The unified engine links the two records into one session.

**Do not count the same time twice.** The YouTube classifier should provide the more specific content classification for that browser session, while the desktop model provides the surrounding application context.

## **13. Recommended project folder structure**

Use a separate repository for this model.

```plaintext
desktop-productivity-classifier/
│
├── collectors/
│   ├── windows/
│   │   ├── foreground.py
│   │   ├── process_info.py
│   │   ├── idle_detector.py
│   │   └── collector.py
│   │
│   └── chrome-extension/
│       ├── manifest.json
│       ├── background.js
│       ├── tab_tracker.js
│       ├── event_sender.js
│       ├── popup.html
│       ├── popup.js
│       └── popup.css
│
├── backend/
│   ├── main.py
│   ├── api/
│   │   ├── desktop.py
│   │   ├── browser.py
│   │   ├── activity.py
│   │   ├── feedback.py
│   │   ├── analytics.py
│   │   └── training.py
│   │
│   ├── ingestion/
│   │   ├── validator.py
│   │   ├── normalizer.py
│   │   └── deduplicator.py
│   │
│   ├── sessions/
│   │   ├── builder.py
│   │   └── aggregator.py
│   │
│   ├── ml/
│   │   ├── preprocessing.py
│   │   ├── features.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── predict.py
│   │   ├── calibration.py
│   │   └── registry.py
│   │
│   ├── policy/
│   │   ├── productivity_rules.py
│   │   └── decision_engine.py
│   │
│   ├── storage/
│   │   ├── database.py
│   │   ├── models.py
│   │   └── repositories.py
│   │
│   └── schemas/
│       ├── events.py
│       ├── sessions.py
│       └── predictions.py
│
├── data/
│   ├── external/
│   ├── raw/
│   ├── processed/
│   ├── reviewed/
│   └── splits/
│
├── models/
│   ├── general/
│   └── personal/
│
├── evaluation/
│   ├── golden_test.jsonl
│   └── reports/
│
├── tests/
│   ├── collectors/
│   ├── api/
│   ├── sessions/
│   ├── ml/
│   └── integration/
│
├── dashboard/
│
├── docs/
│   ├── architecture.md
│   ├── dataset.md
│   ├── labeling_guide.md
│   ├── ml_experiments.md
│   ├── privacy.md
│   └── development_log.md
│
├── scripts/
├── requirements.txt
├── .gitignore
└── README.md
```

The dashboard can be implemented later. Do not let frontend work delay the collector, session builder or model.

## **14. Development roadmap — build it in phases**

I strongly recommend that Antigravity works on one phase at a time. Don't ask it to implement the entire system in one go.

1. **Phase 0 — Repository inspection and technical design**

   Deliverables:
   - Inspect the existing repository.
   - Identify existing reusable components.
   - Confirm Windows environment and Python version.
   - Create architecture and implementation documents.
   - Identify missing dependencies and risks.

   **No implementation yet.**

   Completion: architecture approved
2. **Phase 1 — Windows activity collector**

   Implement:
   - Foreground application detection.
   - Window-title collection.
   - Process identification.
   - Idle detection.
   - Event timestamps.
   - Local JSONL event storage.
   - Pause/resume functionality.

   Test using VS Code, Chrome, Notepad, and other applications.

   Completion: reliable desktop events
3. **Phase 2 — Chrome extension**

   Implement:
   - Manifest V3 extension.
   - Active-tab detection.
   - Tab switching and navigation events.
   - Domain/title collection.
   - Browser focus and visibility tracking.
   - Local backend communication.
   - Privacy exclusions.

   Completion: reliable browser events
4. **Phase 3 — Backend and session management**

   Implement:
   - FastAPI.
   - Event validation.
   - Normalization.
   - Deduplication.
   - SQLite storage.
   - Session builder.
   - Correct foreground-duration accounting.

   Completion: accurate activity timeline
5. **Phase 4 — Dataset preparation and annotation**

   Implement:
   - CSSAD and BEHACOM data exploration.
   - Dataset documentation and licensing checks.
   - Unified event schema.
   - Label mapping.
   - Annotation interface or review workflow.
   - Train/validation/test split strategy.
   - Golden test set.

   Completion: trustworthy training dataset
6. **Phase 5 — General activity classifier**

   Implement:
   - Text and structured feature extraction.
   - Naive Bayes baseline.
   - Logistic Regression baseline.
   - Calibrated LinearSVC.
   - Model comparison.
   - Confusion matrix.
   - Calibration evaluation.
   - Model serialization and inference API.

   Completion: evaluated general model v1
7. **Phase 6 — Personal productivity engine**

   Implement:
   - Personal productivity rules.
   - Confirmed user feedback.
   - Manual corrections.
   - Review queue.
   - Uncertain prediction handling.
   - Separate binary classifier once enough reviewed labels exist.

   Completion: personalized decisions
8. **Phase 7 — Continuous learning**

   Implement:
   - Feedback threshold.
   - Training pipeline.
   - Model versioning.
   - Regression testing.
   - Promotion and rollback.
   - Experiment tracking.

   Completion: controlled retraining
9. **Phase 8 — Dashboard and analytics**

   Implement:
   - Current activity.
   - Timeline.
   - Daily/weekly analytics.
   - Category breakdown.
   - Review queue.
   - Model status.
   - Privacy and exclusion settings.

   Completion: usable desktop application
10. **Phase 9 — YouTube integration**

    Implement:
    - Common event contract.
    - Cross-source session linking.
    - Duplicate-duration prevention.
    - Unified productivity engine.
    - Combined daily and weekly analytics.

    Completion: unified productivity intelligence

# **15. Instructions for Antigravity**

This is the master development specification. Give this to Antigravity after creating the new repository.

I would use it as the project's main `AGENTS.md` or save it as `docs/MASTER_DEVELOPMENT_PLAN.md`.

# Desktop Productivity Classifier

## Master Engineering Specification for Antigravity

## 1. Project Objective

Build a local-first machine learning system that monitors and classifies desktop and browser activity to understand what the user is doing on their computer.

The system must distinguish actual activities rather than assigning productivity based solely on application names.

Examples:

- VS Code + Python development = software development.
- VS Code + unrelated browsing = potentially another activity.
- Chrome + technical documentation = technical learning.
- Chrome + entertainment = entertainment.
- Notion + academic notes = academic study.
- Notion + inactive dashboard = idle or uncertain.

The system will eventually integrate with an existing YouTube Productivity Classifier to create a unified Productivity Intelligence System.

Project name: Desktop Productivity Classifier.

Repository name: `desktop-productivity-classifier`.

## 2. Non-Negotiable Engineering Rules

1. Inspect the complete existing repository before modifying anything.
2. Do not assume that any file, module, API or dependency exists.
3. Do not overwrite existing working code without explaining why.
4. Preserve the existing coding conventions and naming style.
5. Do not generate the entire project in one operation.
6. Implement only the currently approved development phase.
7. Before modifying files, explain the intended changes.
8. Work in small, independently testable increments.
9. Run relevant tests after each implementation step.
10. Never claim a test passed without actually executing it.
11. Do not silently remove functionality to make tests pass.
12. Update documentation alongside implementation.
13. Maintain a development log.
14. Record architectural decisions and explain trade-offs.
15. Ask for clarification when an important design decision cannot be reasonably inferred.
16. Never fabricate dataset contents, labels, evaluation metrics or results.

All conceptual explanations and implementation decisions should be explained in Hinglish. Code, identifiers, technical documentation and exam-style definitions can remain in English.

## 3. Technology Stack

### Desktop collector

- Python
- pywin32
- Windows foreground-window APIs
- Windows idle detection

### Browser collector

- Chrome Manifest V3
- JavaScript
- Chrome Tabs API
- Chrome Windows API
- Chrome navigation events

### Backend

- FastAPI
- Pydantic
- Uvicorn
- SQLAlchemy
- SQLite
- Alembic

### Machine Learning

- Python
- NumPy
- Pandas
- Scikit-learn
- TF-IDF
- LinearSVC
- Logistic Regression
- MultinomialNB
- Joblib
- Pytest

### Dashboard

Choose a lightweight frontend stack after inspecting the repository. Do not introduce unnecessary infrastructure.

No cloud deployment is required for the initial version.

## 4. Architecture

Implement independent modules:

A. Windows activity collector\
B. Chrome browser collector\
C. Local ingestion API\
D. Event normalization and validation\
E. Activity session builder\
F. Feature engineering\
G. General activity classifier\
H. Personal productivity decision engine\
I. Feedback and annotation system\
J. Training and evaluation pipeline\
K. Model version registry\
L. Analytics and dashboard\
M. YouTube integration layer

Keep the collectors independent from the ML models.

The system must continue collecting valid events even if the ML model is unavailable.

## 5. Activity Taxonomy

Use these initial classes:

0. software_development
1. technical_learning
2. academic_study
3. research_and_reading
4. writing_and_planning
5. communication
6. entertainment
7. social_media
8. shopping_and_browsing
9. system_and_idle
10. uncertain_or_mixed

Activity classification and personal productivity classification must be separate.

Personal productivity labels:

- productive
- unproductive
- needs_review
- excluded

Never automatically convert an activity class into a personal productivity label without an explicit rule or user-confirmed label.

## 6. Dataset Strategy

Investigate:

- CSSAD Computer Science Student Activity Dataset.
- BEHACOM computer activity dataset.
- Additional datasets only after checking relevance, licensing and availability.

For each dataset:

- Document the source.
- Document the license.
- Inspect the schema.
- Inspect missing values.
- Inspect label quality.
- Identify potential leakage.
- Document limitations.

Do not assume these datasets contain the desired personal productivity labels.

Preserve external labels separately from personal labels.

Create a reviewed dataset from real local activity sessions.

Initial target:

- 300–500 reviewed samples.
- Expand toward 1,000–2,000 reviewed samples.

These are milestones, not minimum guarantees of model quality.

Never use automatic predictions as confirmed training labels.

## 7. Desktop Collector

Implement:

- Foreground window detection.
- Process executable identification.
- Application normalization.
- Window-title collection.
- Event timestamps.
- Idle detection.
- Pause/resume functionality.
- Local event persistence.

Use Windows APIs through pywin32.

Do not collect:

- Keystrokes.
- Passwords.
- Form values.
- Clipboard content.
- Screenshots.
- Microphone or camera input.
- Private document contents.

Collect only the metadata required for activity classification.

Implement efficient polling and event-change detection.

Avoid excessive CPU and memory usage.

## 8. Browser Extension

Use Manifest V3.

Implement:

- Active tab detection.
- Tab activation events.
- Navigation events.
- Page title.
- Domain.
- Sanitized URL path.
- Browser window focus.
- Tab visibility.
- Active-tab duration.
- Backend communication.
- Monitoring pause/resume.

Privacy:

- Exclude incognito activity by default.
- Strip URL query strings and fragments.
- Never read form values or page contents.
- Never take screenshots.
- Support domain exclusions.
- Request minimum necessary Chrome permissions.

Do not count inactive tabs as active time.

## 9. Event Ingestion

Use FastAPI bound to 127.0.0.1.

Implement:

- Authentication token.
- Request validation.
- Timestamp normalization.
- Event deduplication.
- Source identification.
- Error handling.
- Structured logging.

Use a common event contract.

Every event should contain:

- event_id
- source
- timestamp
- application information where available
- browser information where available
- event type
- relevant activity metadata

Validate all incoming events with Pydantic.

Never expose the local API publicly.

## 10. Session Builder

Convert raw events into meaningful activity sessions.

Rules:

- Start a session on a genuine foreground activity change.
- Track actual active duration.
- Pause when the system becomes idle.
- Pause when another application becomes foreground.
- Exclude inactive browser tabs.
- Handle browser navigation.
- Handle duplicate events.
- Handle system lock and unlock.
- Prevent overlapping active-time accounting.

Use a configurable inactivity threshold.

Store session start, end and active duration separately.

## 11. Feature Engineering

Text features:

- Application name.
- Process name.
- Window title.
- Browser domain.
- Page title.
- Sanitized URL path.

Structured features:

- Application category.
- Domain category.
- Session duration.
- Time features.
- Activity transitions.
- Idle state.

Use:

- Word TF-IDF (1,2).
- Character TF-IDF (3,4).
- Structured feature encoding.

Normalize text while preserving meaningful technical vocabulary.

Avoid including personal usernames, random identifiers or sensitive file paths.

Do not use user identity or channel-like identifiers as model features.

## 12. ML Training

Start with:

1. MultinomialNB.
2. LogisticRegression.
3. Calibrated LinearSVC.

Compare models using:

- Macro F1.
- Weighted F1.
- Per-class precision and recall.
- Accuracy.
- Confusion matrix.
- Log loss.
- Brier score.
- Calibration error.

Use session-grouped splits and chronological holdouts.

Also evaluate generalization to unseen applications and domains.

Prevent leakage between related events.

Use a fixed golden test set that is never used for training.

Do not optimize only for accuracy.

Save all experiment results.

## 13. Personal Productivity Engine

Implement a transparent rule engine first.

It should support:

- Always productive categories.
- Always unproductive categories.
- Application-specific overrides.
- Domain-specific overrides.
- User-confirmed labels.
- Uncertain decisions.

User overrides must take precedence over model guesses.

Later, train a separate binary personal productivity classifier using confirmed user labels.

Keep the general activity classifier and personal classifier independently versioned.

## 14. Feedback and Continuous Learning

Implement:

- Prediction review queue.
- Manual correction.
- Separate activity and productivity feedback.
- Append-only feedback records.
- Duplicate prevention.
- Configurable retraining threshold.

Do not train on unverified predictions.

Before promoting a new model:

- Run tests.
- Compare validation metrics.
- Evaluate against the golden test set.
- Check class-specific regressions.
- Check calibration.
- Preserve the previous model.

Support rollback.

## 15. Storage

Use SQLite for structured records.

Use append-only JSONL for raw events and feedback logs.

Create separate storage for:

- Raw events.
- Activity sessions.
- Predictions.
- User feedback.
- Reviewed training data.
- Golden test data.
- Model versions.
- Training history.

Do not store raw sensitive browser information unnecessarily.

Implement export and deletion functionality.

## 16. API Endpoints

Implement:

- GET /health
- POST /api/v1/desktop/event
- POST /api/v1/browser/event
- GET /api/v1/activity/current
- GET /api/v1/activity/history
- GET /api/v1/activity/sessions
- POST /api/v1/activity/classify
- POST /api/v1/feedback
- GET /api/v1/feedback/review-queue
- GET /api/v1/analytics/daily
- GET /api/v1/analytics/weekly
- GET /api/v1/models/status
- POST /api/v1/training/retrain
- GET /api/v1/training/history

All request and response structures must be documented.

## 17. Testing

Create automated tests for:

Desktop:

- Foreground application changes.
- Window-title changes.
- Idle detection.
- Pause and resume.
- Invalid process information.

Browser:

- Tab switching.
- Navigation.
- Background tabs.
- Browser focus.
- Incognito exclusion.
- Backend disconnection.

Backend:

- Invalid events.
- Duplicate events.
- Timestamp handling.
- Authentication.
- Database persistence.

Sessions:

- Duration calculation.
- Idle exclusion.
- Session merging.
- Overlapping event prevention.

ML:

- Data preprocessing.
- Feature extraction.
- Model training.
- Model serialization.
- Inference.
- Unknown categories.
- Calibration.
- Golden test evaluation.

Continuous learning:

- Feedback validation.
- Retraining threshold.
- Model promotion.
- Rejected candidate.
- Rollback.

## 18. Development Phases

Work in the following exact order:

Phase 0: Repository inspection and architecture.\
Phase 1: Windows collector.\
Phase 2: Chrome extension.\
Phase 3: Backend and session management.\
Phase 4: Dataset preparation and annotation.\
Phase 5: General activity classifier.\
Phase 6: Personal productivity engine.\
Phase 7: Continuous learning.\
Phase 8: Dashboard and analytics.\
Phase 9: YouTube integration.

Do not start a later phase until the current phase has passed its acceptance tests.

## 19. Documentation

Maintain:

- README.md
- docs/architecture.md
- docs/dataset.md
- docs/labeling_guide.md
- docs/ml_experiments.md
- docs/privacy.md
- docs/development_log.md

Create Mermaid diagrams for:

- Overall architecture.
- Event collection flow.
- Session-building process.
- ML training pipeline.
- Continuous learning lifecycle.
- YouTube integration.

Update documentation whenever architecture or implementation changes.

## 20. Agent Workflow

At the beginning of every phase:

1. Explain the phase objective.
2. Inspect relevant files.
3. Explain the implementation plan.
4. List files to create or modify.
5. Identify technical risks.
6. Ask questions only when genuinely necessary.

During implementation:

1. Implement one logical component.
2. Explain its purpose in Hinglish.
3. Run relevant tests.
4. Fix regressions.
5. Update documentation.
6. Record completed tasks.
7. Continue to the next component only after validation.

At the end of each phase, report:

- What was implemented.
- Files created.
- Files modified.
- Tests executed.
- Tests passed/failed.
- Known limitations.
- Decisions made.
- Remaining tasks.
- Recommended next step.

Maintain a phase completion checklist in `docs/development_log.md`.

## 21. First Action

START WITH PHASE 0 ONLY.

Do not write the collector, extension, API or ML model yet.

Inspect the repository and environment.

Then produce:

1. Existing repository structure.
2. Missing components.
3. Recommended architecture.
4. Dependencies and compatibility risks.
5. Phase-wise implementation plan.
6. Proposed event schema.
7. Proposed database schema.
8. Dataset acquisition and licensing plan.
9. Testing strategy.
10. Privacy and security assessment.

Wait for my approval before implementing Phase 1.

## **16. My final technical recommendations**

There are five decisions I would be strict about:

1\. **Do not start with the ML model.** First make the data collector and session builder reliable. Bad activity data will produce a bad classifier regardless of the algorithm.

2\. **Do not train only on application names.** The same application can support completely different activities. Combine application, title, domain and session context.

3\. **Do not treat public datasets as personal ground truth.** Use them for initial experimentation, then learn from your manually confirmed activity records.

4\. **Do not build a deep-learning model unnecessarily.** A TF-IDF + calibrated LinearSVC pipeline is a sensible first choice for this kind of sparse metadata classification.

5\. **Do not mix activity classification with productivity decisions.** Keep them separate so that you can change your personal definition of productivity without retraining the general activity model.

### **What I would build first**

Recommended starting point

**Phase 0 → Phase 1 → Phase 2 → Phase 3.**

Get reliable Windows and Chrome tracking working before spending time on training.

Your first meaningful milestone should be:

> Open VS Code, work on a Python project, switch to Chrome documentation, visit YouTube, switch to Notion, and leave the computer idle. The system should correctly record each activity, calculate its active duration, and produce a unified timeline without double-counting.

Once that works, you have a real foundation for the ML model.

The long-term result will be much more interesting than a simple screen-time tracker: a local productivity system that understands your work context and gradually learns your personal definition of productive activity. 🚀