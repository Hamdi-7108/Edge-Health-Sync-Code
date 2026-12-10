from __future__ import annotations

import os
import tempfile
from pathlib import Path


_CONFIGURED = False


def configure_headless_runtime() -> None:
    """Configure stable CPU/headless defaults for experiment scripts."""

    global _CONFIGURED

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("MPLBACKEND", "Agg")

    config_dir = os.environ.setdefault(
        "MPLCONFIGDIR",
        os.path.join(tempfile.gettempdir(), "edge-health-synth-matplotlib"),
    )
    Path(config_dir).mkdir(parents=True, exist_ok=True)

    if _CONFIGURED:
        return

    import matplotlib

    matplotlib.use("Agg", force=True)

    try:
        import torch
    except ImportError:
        pass
    else:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    _CONFIGURED = True
