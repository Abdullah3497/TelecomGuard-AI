"""Model Lab: retrain an algorithm with user-chosen hyper-parameters and score it fairly.

Every run uses the same 5 stratified folds of the TRAINING data as src/train.py, so results are directly
comparable with the saved models. The test set is never used here: choosing settings by looking at test
results would make the final test score too optimistic.
"""
import time

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src import config
from src import evaluate as ev
from src.calibration import PlattCalibrator
from src.preprocessing import build_pipeline
from src.train import model_specs


def build_model(name: str, params: dict, y_train):
    """Unfitted pipeline of one algorithm with the chosen settings (names without the 'clf__' prefix)."""
    pos_weight = float((np.asarray(y_train) == 0).sum() / (np.asarray(y_train) == 1).sum())
    pipe = build_pipeline(clone(model_specs(pos_weight)[name]["estimator"]))
    pipe.set_params(**{f"clf__{k}": v for k, v in params.items()})
    if name == "SVM":
        pipe.set_params(clf__probability=True)
    return pipe


def train_configuration(name: str, params: dict, X_train, y_train, n_jobs: int = -1) -> dict:
    """Cross-validate, calibrate, tune the threshold and fit the final pipeline on all training rows."""
    t0 = time.time()
    y = np.asarray(y_train)
    pipe = build_model(name, params, y)
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    oof = cross_val_predict(pipe, X_train, y, cv=cv, method="predict_proba", n_jobs=n_jobs)[:, 1]
    cal = PlattCalibrator().fit(oof, y)
    p = cal.predict(oof)
    metrics = ev.compute_metrics(y, p, ev.best_f1_threshold(y, p))
    metrics["Balance score"] = float(np.mean([metrics[m] for m in ("Recall", "Precision", "F1", "ROC_AUC")]))
    pipe.fit(X_train, y)
    return {"model": name, "params": params, "metrics": metrics, "pipeline": pipe, "calibrator": cal,
            "seconds": time.time() - t0}
