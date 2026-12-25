# Privacy & Security Specification

## Non-Negotiable Collection Rules

**Allowed metadata ONLY:**
- Executable / process name (e.g., `Code.exe`, `chrome.exe`, `Antigravity.exe`)
- Normalized application name & sanitized foreground window title
- Browser active tab domain & sanitized URL path (query strings & `#fragments` stripped)
- Focus state, tab visibility, idle duration, lock-screen state, UTC timestamp

**Strictly NEVER collected:**
- Screenshots or video frames
- Keystrokes or typing content
- Passwords, credentials, or form values
- Clipboard contents
- Microphone or camera input
- Page body text or private document contents
- Incognito / private browsing tabs (excluded by default)

## Local-Only Security

- FastAPI binds strictly to **`127.0.0.1:8001`** (never `0.0.0.0`).
- Random local bearer/header token (`X-Local-Token`) required for write & training endpoints when configured.
- CORS restricted to `chrome-extension://*` and `http://127.0.0.1:*` / `http://localhost:*`.
- User-editable exclusion lists for sensitive apps (`keepass.exe`, `1password.exe`, `bitwarden.exe`) and domains (`accounts.google.com`, `mail.google.com`, `login.microsoftonline.com`).
- Window-title sanitizer strips usernames, email addresses, local user folder paths (`C:\Users\<name>\`), API tokens, and long hex/UUID strings before storage or training.

## Git Hygiene

All `data/*` directories, `evaluation/golden_test.jsonl`, `*.sqlite*`, `*.db`, `.env*`, and `models/personal/*` are strictly excluded in `.gitignore`.
