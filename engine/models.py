"""
engine/models.py
================
Singleton holders for heavyweight models that must be loaded once and
shared across every scan/detect call.
"""

from faker import Faker

fake = Faker("en_US")
Faker.seed(0)

_nlp = None


def load_spacy(model: str = "en_core_web_lg") -> None:
    """
    Load the spaCy model.

    Frozen bundle strategy:
        The model is copied NEXT TO the executable (not inside _internal/)
        so spaCy can load it as a normal filesystem directory.
        We check sys.executable's parent directory first, then _MEIPASS.

    Development:
        Load by name from site-packages.
    """
    global _nlp
    if _nlp is not None:
        return

    import sys
    from pathlib import Path
    import spacy

    if getattr(sys, "frozen", False):
        # Look next to the .exe first — this is where the GitHub Actions
        # workflow copies the model after PyInstaller runs.
        exe_dir = Path(sys.executable).parent
        candidates = [
            exe_dir / model,                              # next to .exe
            exe_dir / "_internal" / model,               # inside _internal
            Path(getattr(sys, "_MEIPASS", "")) / model,  # PyInstaller temp
        ]

        for path in candidates:
            if path.is_dir() and (path / "config.cfg").is_file():
                print(f"Loading spaCy model from {path}…", flush=True)
                _nlp = spacy.load(path)
                print("spaCy model ready.", flush=True)
                return

        paths_checked = "\n  ".join(str(p) for p in candidates)
        raise OSError(
            f"Could not find spaCy model '{model}'.\n"
            f"Checked:\n  {paths_checked}"
        )

    # Development
    print(f"Loading spaCy model '{model}'…", flush=True)
    _nlp = spacy.load(model)
    print("spaCy model ready.", flush=True)


def get_nlp():
    global _nlp
    if _nlp is None:
        load_spacy()
    return _nlp
