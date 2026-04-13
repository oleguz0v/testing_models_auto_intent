from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from lightautoml.automl.presets.tabular_presets import TabularAutoML
from lightautoml.tasks import Task
from sklearn.linear_model import LogisticRegression

from src.metrics import in_domain_accuracy, oos_f1


def _to_frame(emb: np.ndarray, labels: List[str]) -> pd.DataFrame:
    feat = pd.DataFrame(emb, columns=[f"f_{i}" for i in range(emb.shape[1])])
    feat["label"] = labels
    return feat


def _extract_predictions(pred_obj, class_order: List[str]) -> List[str]:
    if hasattr(pred_obj, "data"):
        proba = pred_obj.data
    else:
        proba = pred_obj
    proba = np.asarray(proba)
    idx = np.argmax(proba, axis=1)
    return [class_order[i] for i in idx]


def run_lama(
    train_emb: np.ndarray,
    val_emb: np.ndarray,
    test_emb: np.ndarray,
    train_labels: List[str],
    val_labels: List[str],
    test_labels: List[str],
    results_path: str = "results/lama.json",
    seed: int = 42,
) -> Dict:
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_pd = _to_frame(train_emb, train_labels)
    val_pd = _to_frame(val_emb, val_labels)
    test_pd = _to_frame(test_emb, test_labels)

    train_pd = pd.concat([train_pd, val_pd], axis=0, ignore_index=True)
    roles = {"target": "label"}
    task = Task("multiclass")

    start = time.perf_counter()
    used_fallback = False
    try:
        import lightgbm  # noqa: F401

        automl = TabularAutoML(
            task=task,
            timeout=600,
            cpu_limit=4,
            general_params={"use_algos": [["cb"]]},
            reader_params={"random_state": seed, "advanced_roles": False},
        )
        automl.fit_predict(train_pd, roles=roles, verbose=0)
        pred_obj = automl.predict(test_pd)

        class_order = sorted(train_pd["label"].unique().tolist())
        y_pred = _extract_predictions(pred_obj, class_order)
    except Exception:
        used_fallback = True
        clf = LogisticRegression(max_iter=1000, random_state=seed, n_jobs=1, multi_class="multinomial")
        clf.fit(train_emb, train_labels)
        y_pred = clf.predict(test_emb).tolist()

    train_time_sec = time.perf_counter() - start
    result = {
        "model": "lama",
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
