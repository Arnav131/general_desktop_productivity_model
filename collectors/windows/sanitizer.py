"""
Privacy-preserving normalization & sanitization helpers for desktop metadata.

Strips local usernames/paths, emails, API-token patterns, and long hex/UUID
identifiers while keeping useful technical vocabulary intact (e.g., train.py,
FastAPI, PyTorch, debugging).
"""

from __future__ import annotations

import re

USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\/:*?\"<>|\r\n]+", re.IGNORECASE)
POSIX_HOME_RE = re.compile(r"/(?:home|Users)/[^/\s]+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SECRET_TOKEN_RE = re.compile(r"\b(?:sk|pk|ghp|gho|glpat|xoxb|AIza)[A-Za-z0-9_\-]{12,}\b")
UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
LONG_HEX_RE = re.compile(r"\b[0-9a-f]{24,}\b", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")

APP_DISPLAY_NAMES = {
    "code.exe": "Visual Studio Code",
    "antigravity.exe": "Antigravity",
    "cursor.exe": "Cursor",
    "pycharm64.exe": "PyCharm",
    "idea64.exe": "IntelliJ IDEA",
    "devenv.exe": "Visual Studio",
    "windowsterminal.exe": "Windows Terminal",
    "powershell.exe": "PowerShell",
    "pwsh.exe": "PowerShell",
    "cmd.exe": "Command Prompt",
    "obsidian.exe": "Obsidian",
    "notion.exe": "Notion",
    "winword.exe": "Microsoft Word",
    "excel.exe": "Microsoft Excel",
    "powerpnt.exe": "Microsoft PowerPoint",
    "notepad.exe": "Notepad",
    "acrobat.exe": "Adobe Acrobat",
    "sumatrapdf.exe": "SumatraPDF",
    "chrome.exe": "Google Chrome",
    "brave.exe": "Brave",
    "msedge.exe": "Microsoft Edge",
    "firefox.exe": "Firefox",
    "discord.exe": "Discord",
    "slack.exe": "Slack",
    "whatsapp.exe": "WhatsApp",
    "teams.exe": "Microsoft Teams",
    "steam.exe": "Steam",
    "valorant.exe": "Valorant",
    "epicgameslauncher.exe": "Epic Games Launcher",
    "explorer.exe": "File Explorer",
    "snippingtool.exe": "Snipping Tool",
    "lockapp.exe": "Windows Lock Screen",
    "logonui.exe": "Windows Logon",
    "settings.exe": "Windows Settings",
}


def sanitize_window_title(title: str | None, max_len: int = 300) -> str:
    if not title:
        return ""
    value = str(title)
    value = USER_PATH_RE.sub(r"<USER_HOME>", value)
    value = POSIX_HOME_RE.sub(r"<USER_HOME>", value)
    value = EMAIL_RE.sub("<EMAIL>", value)
    value = SECRET_TOKEN_RE.sub("<REDACTED_TOKEN>", value)
    value = UUID_RE.sub("<UUID>", value)
    value = LONG_HEX_RE.sub("<ID>", value)
    value = WHITESPACE_RE.sub(" ", value).strip()
    return value[:max_len]


def normalize_app_name(process_name: str | None) -> str:
    if not process_name:
        return "Unknown"
    key = process_name.strip().lower()
    if key in APP_DISPLAY_NAMES:
        return APP_DISPLAY_NAMES[key]
    stem = key[:-4] if key.endswith(".exe") else key
    return stem.replace("_", " ").replace("-", " ").title() or "Unknown"


def is_excluded_app(process_name: str | None, excluded_apps: list[str] | set[str]) -> bool:
    if not process_name:
        return False
    lower = process_name.strip().lower()
    excluded_lower = {a.strip().lower() for a in excluded_apps if a}
    return lower in excluded_lower
