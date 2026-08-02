"""Checkpoint resolution for local runs and hosted deployments.

The trained U-Net is roughly 90-100 MB, which sits right at GitHub's file-size
limit, so it is not committed to the repository. Instead it is resolved at run
time, in this order:

1. an explicit path passed by the caller (the sidebar field), if it exists;
2. the ``FOREST_MODEL_PATH`` environment variable, if set and present;
3. any of the conventional local locations in ``LOCAL_CANDIDATES``;
4. a download from the Hugging Face Hub (cached after the first call).

That ordering means the same code runs unchanged on a laptop with the checkpoint
sitting next to the notebook output, and on Hugging Face Spaces where the weights
come from the Hub.
"""

from __future__ import annotations

import os
from pathlib import Path

# Hugging Face Hub location of the trained weights.
# Override with the HF_MODEL_REPO / HF_MODEL_FILE environment variables.
HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "raiizel/forest-cover-unet-eltarf")
HF_MODEL_FILE = os.environ.get("HF_MODEL_FILE", "model_2.1_Single_Wilaya_ElTarf.pth")

# Conventional local locations, tried in order.
LOCAL_CANDIDATES = [
    "model_2.1_Single_Wilaya_ElTarf.pth",
    "weights/model_2.1_Single_Wilaya_ElTarf.pth",
    "02_Results_files/2.1_Single_Wilaya_ElTarf/model_2.1_Single_Wilaya_ElTarf.pth",
]


class CheckpointNotFound(FileNotFoundError):
    """Raised when the weights cannot be resolved locally or from the Hub."""


def find_local_checkpoint(explicit_path: str | None = None) -> str | None:
    """Return the first checkpoint that exists locally, or None."""
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    env_path = os.environ.get("FOREST_MODEL_PATH")
    if env_path:
        candidates.append(env_path)
    candidates.extend(LOCAL_CANDIDATES)

    for path in candidates:
        if path and Path(path).is_file():
            return str(path)
    return None


def download_from_hub(repo_id: str = None, filename: str = None) -> str:
    """Fetch the checkpoint from the Hugging Face Hub and return its local path.

    The Hub caches the file, so this only downloads once per environment.
    """
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=repo_id or HF_MODEL_REPO,
        filename=filename or HF_MODEL_FILE,
    )


def resolve_checkpoint(explicit_path: str | None = None,
                       allow_download: bool = True) -> str:
    """Resolve the checkpoint path, downloading from the Hub if necessary.

    Raises
    ------
    CheckpointNotFound
        If no local file matches and the download is disabled or fails.
    """
    local = find_local_checkpoint(explicit_path)
    if local:
        return local

    if not allow_download:
        raise CheckpointNotFound(
            "No local checkpoint found and downloading is disabled."
        )

    try:
        return download_from_hub()
    except Exception as exc:                      # network, auth, missing repo
        raise CheckpointNotFound(
            f"Could not find the model locally, and the download from "
            f"'{HF_MODEL_REPO}' failed ({exc}). Either place the .pth file next "
            f"to app.py, set FOREST_MODEL_PATH, or enable Demo proxy in the "
            f"sidebar to explore the interface without weights."
        ) from exc
