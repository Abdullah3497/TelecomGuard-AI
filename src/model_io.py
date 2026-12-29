"""Safe loading of saved models.

Pickled scikit-learn / XGBoost objects are only guaranteed to load with the library versions
that created them.  If loading fails we raise one clear error that tells the user how to fix it
(re-create the models with `python -m src.train`) instead of an obscure traceback.
"""
import hashlib
import json

import joblib

from src import config


class ModelLoadError(RuntimeError):
    """Raised when a saved model cannot be loaded (usually a library-version mismatch)."""


def library_versions() -> str:
    import sklearn, xgboost
    return f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}"


def load_model(slug: str):
    path = config.MODELS_DIR / f"{slug}.joblib"
    if not path.exists():
        raise ModelLoadError(f"Model file {path.name} not found. Run: python -m src.train")
    try:
        return joblib.load(path)
    except Exception as exc:  # corrupt file or version mismatch
        raise ModelLoadError(
            f"Could not load '{path.name}' with this environment ({library_versions()}): "
            f"{type(exc).__name__}: {exc}. The saved models were created with different library versions. "
            "Re-create them for your environment with:  python -m src.train") from exc


def model_fingerprint(slug: str) -> str:
    """Short hash of a saved model file. Cached results store it, so they are rebuilt after retraining."""
    return hashlib.sha256((config.MODELS_DIR / f"{slug}.joblib").read_bytes()).hexdigest()[:16]


def check_all_models() -> str:
    """Return '' if all five models load, otherwise the error message."""
    cfg_path = config.PREPROC_DIR / "decision_config.json"
    if not cfg_path.exists():
        return "Trained models were not found."
    cfg = json.loads(cfg_path.read_text())
    try:
        for slug in cfg["slugs"].values():
            load_model(slug)
        joblib.load(config.PREPROC_DIR / "calibrators.joblib")
    except ModelLoadError as exc:
        return str(exc)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return ""
