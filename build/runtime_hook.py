"""
build/runtime_hook.py
=====================
PyInstaller runtime hook — executes inside the frozen bundle before
any application code runs.
"""

import os
import sys

_BUNDLE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))

if _BUNDLE not in sys.path:
    sys.path.insert(0, _BUNDLE)

_IS_MAC = sys.platform == "darwin"
_IS_WIN = sys.platform == "win32"

# ── Tesseract ─────────────────────────────────────────────────────────────
_tess_name = "tesseract.exe" if _IS_WIN else "tesseract"
_tess_path = os.path.join(_BUNDLE, _tess_name)

if os.path.isfile(_tess_path):
    os.environ["TESSERACT_CMD"] = _tess_path
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = _tess_path
    except ImportError:
        pass

_tessdata = os.path.join(_BUNDLE, "tessdata")
if os.path.isdir(_tessdata):
    os.environ["TESSDATA_PREFIX"] = _BUNDLE

# ── spaCy model ───────────────────────────────────────────────────────────
# The model directory is bundled at _BUNDLE/en_core_web_lg/.
# We register it with spaCy's language registry so both spacy.load("en_core_web_lg")
# AND spacy.load(path) work correctly inside the frozen bundle.
_model_dir = os.path.join(_BUNDLE, "en_core_web_lg")
if os.path.isdir(_model_dir):
    # Add bundle root to sys.path so the model is importable as a package
    if _BUNDLE not in sys.path:
        sys.path.insert(0, _BUNDLE)
    # Set environment variable that engine/models.py checks
    os.environ["SPACY_MODEL_PATH"] = _model_dir

# ── Log directory ─────────────────────────────────────────────────────────
if _IS_MAC:
    _log_dir = os.path.expanduser("~/Library/Logs/PIIRedactor")
elif _IS_WIN:
    _log_dir = os.path.join(
        os.environ.get("APPDATA", os.path.expanduser("~")),
        "PIIRedactor", "Logs",
    )
else:
    _log_dir = os.path.expanduser("~/.local/share/PIIRedactor/logs")

os.makedirs(_log_dir, exist_ok=True)
os.environ["PII_REDACTOR_LOG_DIR"] = _log_dir
