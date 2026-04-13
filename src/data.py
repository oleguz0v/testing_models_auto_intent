from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

CLINC_SPLITS = ("train", "val", "test")
OOS_LABEL = "oos"


def load_clinc150(path: str) -> Dict[str, List[Tuple[str, str]]]:
    """Load CLINC150 JSON and merge in-domain + OOS for each split."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    merged: Dict[str, List[Tuple[str, str]]] = {}
    for split in CLINC_SPLITS:
        in_domain = [(text, label) for text, label in raw[split]]
        oos = [(text, OOS_LABEL) for text, _label in raw[f"oos_{split}"]]
        merged[split] = in_domain + oos

    return merged


def build_dataframe(data: Dict[str, List[Tuple[str, str]]], split: str) -> pd.DataFrame:
    """Build a DataFrame with columns [text, label] for a split."""
    if split not in data:
        raise ValueError(f"Unknown split '{split}'. Expected one of: {list(data.keys())}")

    df = pd.DataFrame(data[split], columns=["text", "label"])
    if df.empty:
        raise ValueError(f"Split '{split}' is empty.")
    return df
