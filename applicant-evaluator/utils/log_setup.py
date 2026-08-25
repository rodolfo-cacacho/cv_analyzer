"""
Logging configuration for the Applicant Evaluator.

Sets up:
  - Colored console handler (ANSI codes, no extra deps)
  - Rotating file handler writing to data/logs/YYYYMMDD_HHMMSS.log
  - Both handlers on the root "applicant_evaluator" logger

Call setup_logging() once at app startup.
get_run_log_path() returns the current log file path for display in the UI.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

# ── ANSI colour codes ────────────────────────────────────────────────────────
_RESET  = "\033[0m"
_BOLD   = "\033[1m"
_DIM    = "\033[2m"
_RED    = "\033[91m"
_YELLOW = "\033[93m"
_GREEN  = "\033[92m"
_CYAN   = "\033[96m"
_BLUE   = "\033[94m"
_GREY   = "\033[90m"

_LEVEL_COLOUR = {
    "DEBUG":    _DIM + _GREY,
    "INFO":     _CYAN,
    "WARNING":  _YELLOW,
    "ERROR":    _RED,
    "CRITICAL": _BOLD + _RED,
}

_EMOJI_HINTS = {
    "📋": _BLUE,
    "🧮": _CYAN,
    "✍":  _CYAN,
    "✅": _GREEN,
    "❌": _RED,
    "⏭":  _GREY,
    "📨": _BLUE,
    "📄": _BLUE,
    "🔤": _BLUE,
    "⚠":  _YELLOW,
    "[LLM]": _DIM + _GREY,
}


def _colourise(msg: str) -> str:
    """Apply a colour hint based on the message prefix emoji/keyword."""
    for hint, colour in _EMOJI_HINTS.items():
        if hint in msg:
            return colour + msg + _RESET
    return msg


class _ConsoleFormatter(logging.Formatter):
    """Compact coloured formatter for stderr."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S.%f")[:-3]
        level = record.levelname
        colour = _LEVEL_COLOUR.get(level, "")
        level_tag = f"{colour}{level[0]}{_RESET}"  # single letter: I W E
        msg = record.getMessage()
        coloured_msg = _colourise(msg)
        name = f"{_DIM}{record.name.replace('applicant_evaluator.','')}{_RESET}"
        return f"{_GREY}[{ts}]{_RESET} {level_tag} {name}  {coloured_msg}"


class _FileFormatter(logging.Formatter):
    """Plain-text formatter for log files (no ANSI codes)."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        return f"{ts}  {record.levelname:<8}  {record.name:<45}  {record.getMessage()}"


# Module-level state ──────────────────────────────────────────────────────────
_run_log_path: Path | None = None
_configured = False


def setup_logging(
    log_dir: str | Path | None = None,
    level: int = logging.DEBUG,
) -> Path:
    """
    Configure the 'applicant_evaluator' logger (and its children).

    Args:
        log_dir: Directory for log files. Defaults to data/logs/ next to this file.
        level:   Minimum log level (default DEBUG → everything).

    Returns:
        Path to the newly created log file.
    """
    global _run_log_path, _configured
    if _configured:
        return _run_log_path  # type: ignore[return-value]

    if log_dir is None:
        log_dir = Path(__file__).parent.parent / "data" / "logs"
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"eval_{timestamp}.log"

    root = logging.getLogger("applicant_evaluator")
    root.setLevel(level)
    root.propagate = False  # don't bubble up to the Streamlit root logger

    # Console
    console_h = logging.StreamHandler(sys.stderr)
    console_h.setLevel(level)
    console_h.setFormatter(_ConsoleFormatter())
    root.addHandler(console_h)

    # File
    file_h = logging.FileHandler(log_file, encoding="utf-8")
    file_h.setLevel(level)
    file_h.setFormatter(_FileFormatter())
    root.addHandler(file_h)

    _run_log_path = log_file
    _configured = True

    root.info("=" * 70)
    root.info("Applicant Evaluator — log started  %s", timestamp)
    root.info("Log file: %s", log_file)
    root.info("=" * 70)

    return log_file


def get_run_log_path() -> Path | None:
    """Return the path of the current run's log file (None if not yet configured)."""
    return _run_log_path


def reset_for_testing() -> None:
    """Reset module state — used in tests only."""
    global _configured, _run_log_path
    _configured = False
    _run_log_path = None
    logging.getLogger("applicant_evaluator").handlers.clear()
