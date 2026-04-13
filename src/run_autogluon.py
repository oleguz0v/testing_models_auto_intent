from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.metrics import in_domain_accuracy, oos_f1


def run_autogluon(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    results_path: str = "results/autogluon.json",
    seed: int = 42,
) -> Dict:
    from autogluon.multimodal import MultiModalPredictor
    from autogluon.multimodal.learners import base as ag_base

    start = time.perf_counter()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    # Some macOS environments have pynvml installed without NVML library.
    # Override GPU log formatting to avoid runtime failure in this case.
    ag_base.get_gpu_message = (
        lambda detected_num_gpus, used_num_gpus, strategy: (
            f"GPU Count: {detected_num_gpus}\nGPU Count to be Used: {used_num_gpus}\n"
        )
    )

    predictor = MultiModalPredictor(label="label", problem_type="multiclass")
    predictor.fit(
        train_data=train_df,
        tuning_data=val_df,
        seed=seed,
        time_limit=600,
        hyperparameters={"env.num_gpus": 0},
    )

    pred = predictor.predict(test_df)
    if hasattr(pred, "tolist"):
        y_pred: List[str] = pred.tolist()
    else:
        y_pred = list(pred)
    y_true = test_df["label"].tolist()

    train_time_sec = time.perf_counter() - start
    result = {
        "model": "autogluon",
        "features": "raw_text",
        "in_domain_acc": in_domain_accuracy(y_true, y_pred),
        "oos_f1": oos_f1(y_true, y_pred),
        "train_time_sec": train_time_sec,
        "n_test": len(y_true),
    }

    out_path = Path(results_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
