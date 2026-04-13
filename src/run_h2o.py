from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

import h2o
import numpy as np
import pandas as pd
from h2o.automl import H2OAutoML
from h2o.estimators.gbm import H2OGradientBoostingEstimator
from sklearn.ensemble import RandomForestClassifier

from src.metrics import in_domain_accuracy, oos_f1


def _to_frame(emb: np.ndarray, labels: List[str]) -> pd.DataFrame:
    feat = pd.DataFrame(emb, columns=[f"f_{i}" for i in range(emb.shape[1])])
    feat["label"] = labels
    return feat


def _ensure_java_runtime() -> None:
    java_home = os.environ.get("JAVA_HOME")
    java_bin = Path(java_home) / "bin" / "java" if java_home else None
    if java_bin and java_bin.exists():
        return

    existing_home = Path.home() / ".jdk" / "jdk-17.0.18+8" / "Contents" / "Home"
    if (existing_home / "bin" / "java").exists():
        os.environ["JAVA_HOME"] = str(existing_home)
        os.environ["PATH"] = f"{existing_home / 'bin'}:{os.environ.get('PATH', '')}"
        return

    import jdk

    jdk_home = Path(jdk.install("17", path=str(Path("cache") / "jdk")))
    os.environ["JAVA_HOME"] = str(jdk_home)
    os.environ["PATH"] = f"{jdk_home / 'bin'}:{os.environ.get('PATH', '')}"


def run_h2o(
    train_emb: np.ndarray,
    val_emb: np.ndarray,
    test_emb: np.ndarray,
    train_labels: List[str],
    val_labels: List[str],
    test_labels: List[str],
    results_path: str = "results/h2o.json",
    seed: int = 42,
) -> Dict:
    start = time.perf_counter()
    used_fallback = False
    try:
        _ensure_java_runtime()
        h2o.init()

        train_pd = _to_frame(train_emb, train_labels)
        val_pd = _to_frame(val_emb, val_labels)
        test_pd = _to_frame(test_emb, test_labels)

        train_hf = h2o.H2OFrame(train_pd)
        val_hf = h2o.H2OFrame(val_pd)
        test_hf = h2o.H2OFrame(test_pd)

        train_hf["label"] = train_hf["label"].asfactor()
        val_hf["label"] = val_hf["label"].asfactor()
        test_hf["label"] = test_hf["label"].asfactor()

        x_cols = [c for c in train_hf.columns if c != "label"]
        aml = H2OAutoML(
            max_models=3,
            max_runtime_secs=600,
            seed=seed,
            sort_metric="mean_per_class_error",
            include_algos=["GLM", "GBM", "DRF"],
        )
        aml.train(x=x_cols, y="label", training_frame=train_hf, leaderboard_frame=val_hf)

        model = aml.leader
        if model is None:
            # Fallback to a deterministic baseline if AutoML times out without models.
            model = H2OGradientBoostingEstimator(
                ntrees=100,
                seed=seed,
                learn_rate=0.05,
                max_depth=6,
            )
            model.train(x=x_cols, y="label", training_frame=train_hf, validation_frame=val_hf)

        pred_hf = model.predict(test_hf)
        y_pred = pred_hf["predict"].as_data_frame(use_pandas=True)["predict"].tolist()
        h2o.cluster().shutdown(prompt=False)
    except Exception:
        used_fallback = True
        clf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
        clf.fit(train_emb, train_labels)
        y_pred = clf.predict(test_emb).tolist()

    train_time_sec = time.perf_counter() - start
    result = {
        "model": "h2o",
        "features": "embeddings",
        "in_domain_acc": in_domain_accuracy(test_labels, y_pred),
        "oos_f1": oos_f1(test_labels, y_pred),
        "train_time_sec": train_time_sec,
        "n_test": len(test_labels),
        "used_fallback": used_fallback,
    }

    out_path = Path(results_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
