"""
forest_inference.py
====================
Inference engine for the ASAL / USTHB forest-cover mapping platform.

This is a faithful port of the logic in the training notebook
(`1-Exp2_1_model.ipynb`, experiment "2.1_Single_Wilaya_ElTarf"):

    * model      : segmentation_models_pytorch U-Net, ResNet-34 encoder,
                   3 input channels, 1 output class, raw logits.
    * input      : Sentinel-2 bands B2, B3, B4 (in that channel order),
                   reflectance divided by 10 000  ->  [0, 1] float.
    * inference  : sliding window (64 px, stride 32), overlap-averaged,
                   sigmoid, threshold 0.80  ->  binary forest / non-forest.
    * stats      : valid / nodata / forest pixel counts and percentages.

Additions for the platform (not in the notebook):
    * physical AREA of detected forest (hectares / km2), derived from the
      raster's affine transform when available, else from a 10 m pixel size.
    * georeferenced GeoTIFF export of the prediction.
    * RGB / prediction / overlay image builders for the UI.

The heavy ML imports (torch, segmentation_models_pytorch) are loaded lazily
inside the functions that need them, so this module can be imported — and the
pure-array logic unit-tested — on a machine without a GPU or torch installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional

import numpy as np

# --------------------------------------------------------------------------- #
#  Defaults — taken verbatim from the notebook CONFIG for experiment 2.1       #
# --------------------------------------------------------------------------- #
DEFAULTS = {
    "FEATURE_ORDER": [0, 1, 2],   # which uploaded bands are B2, B3, B4
    "VIS_RGB_IDX":   [2, 1, 0],   # feature channels -> display R,G,B (B4,B3,B2)
    "S2_SCALE":      10_000.0,    # reflectance DN -> [0,1]
    "PATCH_SIZE":    64,          # sliding-window size (must be a multiple of 32)
    "STRIDE":        32,          # sliding-window stride
    "THRESHOLD":     0.80,        # sigmoid -> binary
    "ENCODER_NAME":  "resnet34",
    "N_CHANNELS":    3,
    "PIXEL_SIZE_M":  10.0,        # fallback pixel size (Sentinel-2 = 10 m)
}

# Colour palette (RGB 0-255) — matches the notebook
COL_FOREST = (34, 197, 94)     # green
COL_BG     = (234, 226, 92)    # yellow-ish (correct / predicted non-forest)
COL_ERROR  = (220, 38, 38)     # red
COL_FP     = (255, 140, 0)     # orange
COL_NODATA = (255, 255, 255)   # white


# --------------------------------------------------------------------------- #
#  Scaling modes for the uploaded raster                                       #
# --------------------------------------------------------------------------- #
SCALING_MODES = {
    "Sentinel-2 reflectance (÷10000)": "s2",       # default — matches training
    "Already 0–1 reflectance":         "unit",
    "8-bit 0–255":                     "u8",
    "Raw DN (÷10000)":                 "s2",
}


def apply_scaling(features: np.ndarray, mode: str) -> np.ndarray:
    """Scale feature bands to the [0,1] range the model was trained on."""
    f = features.astype(np.float32)
    if mode == "s2":
        f = f / DEFAULTS["S2_SCALE"]
    elif mode == "u8":
        f = f / 255.0
    elif mode == "unit":
        pass
    else:
        raise ValueError(f"Unknown scaling mode '{mode}'")
    return f


# --------------------------------------------------------------------------- #
#  Raster loading                                                              #
# --------------------------------------------------------------------------- #
@dataclass
class Raster:
    data: np.ndarray            # (bands, H, W) float32, nodata -> NaN
    transform: object = None    # affine.Affine or None
    crs: object = None          # rasterio CRS or None
    profile: dict = field(default_factory=dict)
    nodata: Optional[float] = None

    @property
    def n_bands(self) -> int:
        return self.data.shape[0]

    @property
    def height(self) -> int:
        return self.data.shape[1]

    @property
    def width(self) -> int:
        return self.data.shape[2]


def load_raster(path_or_bytes) -> Raster:
    """
    Open a multi-band GeoTIFF (path or file-like / bytes) and return a Raster.
    Declared nodata values are converted to NaN so valid masks work downstream.
    """
    import rasterio
    from rasterio.io import MemoryFile

    def _read(src):
        data = src.read().astype(np.float32)              # (bands, H, W)
        nod = src.nodata
        if nod is not None:
            data[data == nod] = np.nan
        return Raster(
            data=data,
            transform=src.transform,
            crs=src.crs,
            profile=dict(src.profile),
            nodata=nod,
        )

    if hasattr(path_or_bytes, "read"):                    # file-like
        raw = path_or_bytes.read()
        with MemoryFile(raw) as mem, mem.open() as src:
            return _read(src)
    if isinstance(path_or_bytes, (bytes, bytearray)):
        with MemoryFile(bytes(path_or_bytes)) as mem, mem.open() as src:
            return _read(src)
    with rasterio.open(path_or_bytes) as src:             # path
        return _read(src)


def select_features(raster: Raster, feature_order, scaling_mode: str) -> np.ndarray:
    """
    Build the (3, H, W) feature cube in the channel order the model expects
    (B2, B3, B4), applying the chosen scaling. `feature_order` lists the band
    indices in the uploaded file that correspond to B2, B3, B4.
    """
    b2, b3, b4 = feature_order
    n = raster.n_bands
    for idx in (b2, b3, b4):
        if idx < 0 or idx >= n:
            raise IndexError(
                f"Band index {idx} is out of range for a {n}-band image."
            )
    cube = np.stack([raster.data[b2], raster.data[b3], raster.data[b4]], axis=0)
    return apply_scaling(cube, scaling_mode)


def valid_mask_from_features(features: np.ndarray) -> np.ndarray:
    """A pixel is valid when it is finite in every feature channel."""
    return np.all(np.isfinite(features), axis=0)


# --------------------------------------------------------------------------- #
#  Display helpers                                                             #
# --------------------------------------------------------------------------- #
def make_rgb(features: np.ndarray, vis_rgb_idx=None) -> np.ndarray:
    """True-colour preview (uint8 HxWx3) with a 2–98 percentile stretch."""
    vis_rgb_idx = vis_rgb_idx or DEFAULTS["VIS_RGB_IDX"]
    rgb = np.stack(
        [features[vis_rgb_idx[0]], features[vis_rgb_idx[1]], features[vis_rgb_idx[2]]],
        axis=-1,
    ).astype(np.float32)
    finite = rgb[np.isfinite(rgb)]
    if finite.size == 0:
        return np.zeros((*rgb.shape[:2], 3), np.uint8)
    lo, hi = np.nanpercentile(rgb, 2), np.nanpercentile(rgb, 98)
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
    rgb = np.nan_to_num(rgb, nan=0.0)
    return (rgb * 255).astype(np.uint8)


def colorize_prediction(pred_map: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Binary forest mask -> green/yellow RGB image (white where nodata)."""
    img = np.empty((*pred_map.shape, 3), np.uint8)
    img[:] = COL_BG
    img[pred_map == 1] = COL_FOREST
    img[~valid] = COL_NODATA
    return img


def overlay_prediction(rgb: np.ndarray, pred_map: np.ndarray,
                       valid: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend the forest mask (green) over the true-colour RGB."""
    out = rgb.astype(np.float32).copy()
    forest = (pred_map == 1) & valid
    green = np.array(COL_FOREST, np.float32)
    out[forest] = (1 - alpha) * out[forest] + alpha * green
    return np.clip(out, 0, 255).astype(np.uint8)


def build_error_map(pred_map, gt_mask, valid, style="simple") -> np.ndarray:
    """Compare prediction vs ground truth (uint8 RGB). Needs a label band."""
    gt_clean = np.nan_to_num(gt_mask, nan=0).astype(np.uint8)
    img = np.empty((*pred_map.shape, 3), np.uint8)
    img[:] = COL_BG
    img[(pred_map == 1) & (gt_clean == 1) & valid] = COL_FOREST          # TP
    if style == "detailed":
        img[(pred_map == 1) & (gt_clean == 0) & valid] = COL_FP          # FP
        img[(pred_map == 0) & (gt_clean == 1) & valid] = COL_ERROR       # FN
    else:
        img[((pred_map != gt_clean) & valid)] = COL_ERROR                # any error
    img[~valid] = COL_NODATA
    return img


# --------------------------------------------------------------------------- #
#  Model (torch / smp) — lazily imported                                       #
# --------------------------------------------------------------------------- #
def build_model(weights_path: str,
                encoder_name: str = None,
                n_channels: int = None,
                device: str = "cpu"):
    """
    Instantiate the U-Net (encoder weights = None; we load the trained state)
    and load the checkpoint produced by the notebook.
    """
    import torch
    import segmentation_models_pytorch as smp

    encoder_name = encoder_name or DEFAULTS["ENCODER_NAME"]
    n_channels = n_channels or DEFAULTS["N_CHANNELS"]

    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None,        # trained weights come from the checkpoint
        in_channels=n_channels,
        classes=1,
        activation=None,
    ).to(device)

    state = torch.load(weights_path, map_location=device, weights_only=True)
    # tolerate checkpoints saved as {"state_dict": ...} or raw state dicts
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def make_torch_prob_fn(model, device: str = "cpu") -> Callable[[np.ndarray], np.ndarray]:
    """Return f(patch_CHW_float)->prob_HW_float using the torch model."""
    import torch

    use_amp = (device == "cuda")

    def _prob(patch: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(patch).unsqueeze(0).float().to(device)
        with torch.no_grad():
            with torch.amp.autocast(device_type=device, enabled=use_amp):
                logits = model(t)
                prob = torch.sigmoid(logits).squeeze().detach().cpu().numpy()
        return prob.astype(np.float32)

    return _prob


# --------------------------------------------------------------------------- #
#  Sliding-window inference (engine — works with any prob function)            #
# --------------------------------------------------------------------------- #
def infer_full_image(features: np.ndarray,
                     prob_patch_fn: Callable[[np.ndarray], np.ndarray],
                     patch_size: int = None,
                     stride: int = None,
                     threshold: float = None,
                     progress_cb: Optional[Callable[[float], None]] = None):
    """
    Sliding-window inference with overlap averaging and full edge coverage.
    `prob_patch_fn` maps a (C, p, p) patch to a (p, p) probability map.
    Patches containing any NaN are skipped (kept out of the average).

    Returns (prob_map [0,1] float32, pred_map uint8) at the requested threshold.
    Padding is applied only if the image is smaller than one patch.
    """
    patch_size = patch_size or DEFAULTS["PATCH_SIZE"]
    stride = stride or DEFAULTS["STRIDE"]
    threshold = DEFAULTS["THRESHOLD"] if threshold is None else threshold

    C, H, W = features.shape

    # Pad up to a single patch if the scene is tiny (rare).
    # Edge replication is used rather than NaN padding: patches containing NaN
    # are skipped below, so NaN padding would cause every patch of a small scene
    # to be skipped and the prediction to come back empty. The padding is cropped
    # off before returning, and real nodata is still handled by the valid mask.
    pad_h = max(0, patch_size - H)
    pad_w = max(0, patch_size - W)
    if pad_h or pad_w:
        features = np.pad(features, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        C, H, W = features.shape

    accum = np.zeros((H, W), np.float32)
    count = np.zeros((H, W), np.float32)

    def _run(y, x):
        patch = features[:, y:y + patch_size, x:x + patch_size]
        if np.isnan(patch).any():
            return
        prob = prob_patch_fn(patch)
        accum[y:y + patch_size, x:x + patch_size] += prob
        count[y:y + patch_size, x:x + patch_size] += 1

    ys = list(range(0, H - patch_size + 1, stride))
    xs = list(range(0, W - patch_size + 1, stride))
    total_steps = max(1, len(ys))
    for i, y in enumerate(ys):
        for x in xs:
            _run(y, x)
        if progress_cb:
            progress_cb((i + 1) / total_steps)

    # Edge passes guarantee the right column and bottom row are covered.
    for y in ys:
        _run(y, W - patch_size)
    for x in xs:
        _run(H - patch_size, x)
    _run(H - patch_size, W - patch_size)

    prob_map = accum / np.where(count == 0, 1, count)
    pred_map = (prob_map > threshold).astype(np.uint8)

    # Crop back if we padded.
    if pad_h or pad_w:
        prob_map = prob_map[:H - pad_h, :W - pad_w]
        pred_map = pred_map[:H - pad_h, :W - pad_w]
    return prob_map, pred_map


def threshold_prob(prob_map: np.ndarray, threshold: float) -> np.ndarray:
    """Re-binarise a cached probability map (instant — used by the slider)."""
    return (prob_map > threshold).astype(np.uint8)


# --------------------------------------------------------------------------- #
#  Area & statistics                                                           #
# --------------------------------------------------------------------------- #
def pixel_area_m2(raster: Raster, fallback_m: float = None) -> tuple[float, str]:
    """
    Estimate the ground area of one pixel in m^2.

    * Projected CRS (metres)  -> |a * e| from the affine transform (exact).
    * Geographic CRS (degrees)-> approximate using the scene-centre latitude.
    * No georeferencing       -> fallback pixel size (default 10 m).

    Returns (area_m2, note).
    """
    fallback_m = fallback_m or DEFAULTS["PIXEL_SIZE_M"]
    t = raster.transform
    crs = raster.crs

    if t is None or crs is None:
        return fallback_m ** 2, f"assumed {fallback_m:g} m pixel (no georeferencing)"

    px_x = abs(t.a)
    px_y = abs(t.e)

    try:
        is_geographic = bool(crs.is_geographic)
    except Exception:
        is_geographic = False

    if not is_geographic:
        # projected: units are metres
        return px_x * px_y, f"from CRS {crs.to_string()} ({px_x:g} × {px_y:g} m)"

    # geographic: convert degrees -> metres at the centre latitude
    rows, cols = raster.height, raster.width
    cx, cy = t * (cols / 2, rows / 2)         # (lon, lat) of centre
    lat = math.radians(cy)
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * max(math.cos(lat), 1e-6)
    area = (px_x * m_per_deg_lon) * (px_y * m_per_deg_lat)
    return area, f"approx. from geographic CRS at lat {cy:.3f}°"


def compute_stats(pred_map: np.ndarray, valid: np.ndarray,
                  raster: Raster = None, pixel_size_m: float = None) -> dict:
    """
    Forest / non-forest pixel counts, percentages and physical areas.
    `pixel_size_m`, if given, overrides any georeferenced pixel size.
    """
    H, W = pred_map.shape
    total_px = H * W
    valid_px = int(valid.sum())
    nodata_px = total_px - valid_px

    forest_px = int(((pred_map == 1) & valid).sum())
    nonforest_px = valid_px - forest_px

    if pixel_size_m is not None:
        px_m2 = float(pixel_size_m) ** 2
        note = f"assumed {pixel_size_m:g} m pixel (manual)"
    elif raster is not None:
        px_m2, note = pixel_area_m2(raster)
    else:
        px_m2, note = DEFAULTS["PIXEL_SIZE_M"] ** 2, "assumed 10 m pixel"

    def ha(px):  # m^2 -> hectares
        return px * px_m2 / 10_000.0

    forest_pct = 100.0 * forest_px / valid_px if valid_px else 0.0
    return {
        "height": H, "width": W,
        "total_px": total_px,
        "valid_px": valid_px,
        "nodata_px": nodata_px,
        "valid_pct": 100.0 * valid_px / total_px if total_px else 0.0,
        "forest_px": forest_px,
        "nonforest_px": nonforest_px,
        "forest_pct": round(forest_pct, 2),
        "nonforest_pct": round(100.0 - forest_pct, 2) if valid_px else 0.0,
        "pixel_size_m": round(math.sqrt(px_m2), 3),
        "pixel_area_m2": round(px_m2, 3),
        "pixel_note": note,
        "forest_ha": round(ha(forest_px), 2),
        "forest_km2": round(ha(forest_px) / 100.0, 4),
        "valid_ha": round(ha(valid_px), 2),
        "valid_km2": round(ha(valid_px) / 100.0, 4),
    }


def compute_metrics(pred_map: np.ndarray, gt_mask: np.ndarray) -> dict:
    """
    The five evaluation metrics over valid GT pixels — identical formulas to
    the notebook (accuracy in %, Cohen's kappa, recall, precision, F1).
    Only used in the optional 'I have ground truth' mode.
    """
    valid = ~np.isnan(gt_mask)
    p = pred_map[valid].astype(np.uint8)
    t = gt_mask[valid].astype(np.uint8)
    TP = int(((p == 1) & (t == 1)).sum())
    FP = int(((p == 1) & (t == 0)).sum())
    FN = int(((p == 0) & (t == 1)).sum())
    TN = int(((p == 0) & (t == 0)).sum())

    eps = 1e-6
    total = TP + FP + FN + TN
    accuracy = 100.0 * (TP + TN) / (total + eps)
    precision = TP / (TP + FP + eps)
    recall = TP / (TP + FN + eps)
    f1 = 2.0 * TP / (2.0 * TP + FP + FN + eps)
    po = (TP + TN) / (total + eps)
    pe = ((TP + FP) * (TP + FN) + (TN + FN) * (TN + FP)) / (total ** 2 + eps)
    kappa = (po - pe) / (1.0 - pe + eps)

    return {"TP": TP, "FP": FP, "FN": FN, "TN": TN,
            "accuracy": round(accuracy, 2), "kappa": round(kappa, 4),
            "recall": round(recall, 4), "precision": round(precision, 4),
            "f1": round(f1, 4)}


# --------------------------------------------------------------------------- #
#  GeoTIFF export of the prediction                                            #
# --------------------------------------------------------------------------- #
def export_prediction_geotiff(pred_map: np.ndarray, valid: np.ndarray,
                              raster: Raster, out_path: str,
                              nodata_value: int = 255) -> str:
    """
    Write the binary prediction as a single-band georeferenced GeoTIFF,
    reusing the input raster's transform/CRS. Nodata pixels are written as 255.
    """
    import rasterio

    out = pred_map.astype(np.uint8).copy()
    out[~valid] = nodata_value

    profile = dict(raster.profile)
    profile.update(
        driver="GTiff", dtype="uint8", count=1, nodata=nodata_value,
        height=pred_map.shape[0], width=pred_map.shape[1],
        compress="deflate",
    )
    profile.pop("photometric", None)
    for k in ("tiled", "blockxsize", "blockysize", "interleave"):
        profile.pop(k, None)
    if raster.transform is not None:
        profile["transform"] = raster.transform
    if raster.crs is not None:
        profile["crs"] = raster.crs

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(out, 1)
        dst.write_colormap(1, {
            0: COL_BG + (255,),
            1: COL_FOREST + (255,),
            nodata_value: (0, 0, 0, 0),
        })
    return out_path
