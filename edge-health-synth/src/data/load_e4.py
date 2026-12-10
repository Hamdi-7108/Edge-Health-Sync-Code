from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

E4_FILES = ("ACC.csv", "BVP.csv", "EDA.csv", "TEMP.csv", "HR.csv", "IBI.csv")


def _load_e4_stream(path: Path) -> np.ndarray:
    """Load a standard Empatica E4 CSV stream.

    E4 CSVs usually place start timestamp and sampling rate in the first two
    rows for dense streams. IBI uses a different sparse-event format. This
    function intentionally returns raw numeric values only; alignment and label
    support are future work.
    """

    return pd.read_csv(path, header=None).to_numpy(dtype=np.float32)


def load_e4_session(session_dir: str | Path) -> dict[str, np.ndarray]:
    """Best-effort demo loader for future Empatica E4 support.

    This is optional for the first milestone and does not provide labels.
    """

    root = Path(session_dir)
    if not root.exists():
        raise FileNotFoundError(f"E4 session directory not found: {root}")

    streams: dict[str, np.ndarray] = {}
    for filename in E4_FILES:
        path = root / filename
        if path.exists():
            streams[path.stem.upper()] = _load_e4_stream(path)
        else:
            LOGGER.info("Optional E4 file missing: %s", path)
    if not streams:
        raise FileNotFoundError(f"No standard E4 CSV files found under {root}")
    return streams

