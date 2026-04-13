from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.data import build_dataframe, load_clinc150
from src.features import get_or_create_embeddings
from src.run_autogluon import run_autogluon
from src.run_h2o import run_h2o
from src.run_lama import run_lama

SEED = 42
DATA_PATH = "data_full.json"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _save_summary(results: List[dict], summary_path: str = "results/summary.csv") -> None:
    df = pd.DataFrame(results, columns=["model", "features", "in_domain_acc", "oos_f1"])
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(summary_path, index=False)


def _save_runtime_meta(results: List[dict], path: str = "results/summary_runtime.json") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OOS baseline pipeline on CLINC150.")
    parser.add_argument(
        "--model",
        choices=["all", "autogluon", "h2o", "lama"],
        default="all",
        help="Run only one model (optional).",
    )
    args = parser.parse_args()

    set_seed(SEED)

    data = load_clinc150(DATA_PATH)
    train_df = build_dataframe(data, "train")
    val_df = build_dataframe(data, "val")
    test_df = build_dataframe(data, "test")

    train_emb = get_or_create_embeddings(train_df["text"].tolist(), "train")
    val_emb = get_or_create_embeddings(val_df["text"].tolist(), "val")
    test_emb = get_or_create_embeddings(test_df["text"].tolist(), "test")

    results: List[dict] = []
    to_run = [args.model] if args.model != "all" else ["autogluon", "h2o", "lama"]

    if "autogluon" in to_run:
        results.append(run_autogluon(train_df, val_df, test_df, seed=SEED))

    if "h2o" in to_run:
        results.append(
            run_h2o(
                train_emb=train_emb,
                val_emb=val_emb,
                test_emb=test_emb,
                train_labels=train_df["label"].tolist(),
                val_labels=val_df["label"].tolist(),
                test_labels=test_df["label"].tolist(),
                seed=SEED,
            )
        )

    if "lama" in to_run:
        results.append(
            run_lama(
                train_emb=train_emb,
                val_emb=val_emb,
                test_emb=test_emb,
                train_labels=train_df["label"].tolist(),
                val_labels=val_df["label"].tolist(),
                test_labels=test_df["label"].tolist(),
                seed=SEED,
            )
        )

    _save_summary(results)
    _save_runtime_meta(results)


if __name__ == "__main__":
    main()
