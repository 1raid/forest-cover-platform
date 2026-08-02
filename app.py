"""
app.py — Forest Cover Mapping Platform (USTHB · ASAL)
=====================================================
A web interface around the trained U-Net (experiment 2.1, El-Tarf).

The user uploads a Sentinel-2 GeoTIFF (bands B2, B3, B4); the platform runs the
trained model and returns:
  * a true-colour preview, a forest / non-forest map and an overlay,
  * forest percentage and physical AREA (hectares / km2),
  * an optional accuracy report when a ground-truth band is provided,
  * downloadable georeferenced GeoTIFF, PNGs and a JSON report.

Design notes
------------
* The expensive sliding-window inference runs ONCE per image+settings and the
  resulting probability map is cached in session state.  Moving the decision
  threshold only re-binarises that cached map, so the precision/recall trade-off
  is fully interactive.
* The trained model is loaded with @st.cache_resource.
* If no checkpoint is available the app can run a clearly-labelled vegetation
  proxy so the interface is demonstrable — this is NOT the trained U-Net and
  must not be used for thesis results.

Run:  streamlit run app.py
"""

import hashlib
import io
import json
import os
import tempfile

import numpy as np
import streamlit as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import forest_inference as fi
import model_loader

# --------------------------------------------------------------------------- #
#  Page setup & styling                                                        #
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Forest Cover Mapping — USTHB · ASAL",
    page_icon="🌲",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1300px; }
      .app-header {
        background: linear-gradient(120deg, #14532d 0%, #166534 45%, #1f6f43 100%);
        color: #f0fdf4; padding: 1.1rem 1.4rem; border-radius: 14px; margin-bottom: 1.1rem;
      }
      .app-header h1 { margin: 0; font-size: 1.55rem; }
      .app-header p  { margin: .25rem 0 0; opacity: .9; font-size: .95rem; }
      .metric-card {
        background: #ffffff; border: 1px solid #e5e7eb; border-left: 5px solid #16a34a;
        border-radius: 12px; padding: .85rem 1rem; box-shadow: 0 1px 2px rgba(0,0,0,.04);
      }
      .metric-card .v { font-size: 1.7rem; font-weight: 700; color: #14532d; line-height: 1.1; }
      .metric-card .l { font-size: .82rem; color: #6b7280; text-transform: uppercase; letter-spacing:.03em;}
      .legend span { display:inline-block; width:13px; height:13px; border-radius:3px; margin-right:6px; vertical-align:middle;}
      .legend div  { display:inline-block; margin-right:18px; font-size:.9rem; }
      .muted { color:#6b7280; font-size:.86rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="app-header">
      <h1>🌲 Forest Cover Mapping Platform</h1>
      <p>Binary forest / non-forest detection from Sentinel-2 imagery — U-Net (ResNet-34) ·
      Université des Sciences et de la Technologie Houari Boumediene & Agence Spatiale Algérienne</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def card(value, label):
    st.markdown(f'<div class="metric-card"><div class="v">{value}</div>'
                f'<div class="l">{label}</div></div>', unsafe_allow_html=True)


def np_to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


GEE_SNIPPET = r"""// Google Earth Engine — export a 10 m Sentinel-2 B2/B3/B4 GeoTIFF for an AOI.
// 1) Draw a polygon on the map and name it `aoi` (or paste coordinates below).
// 2) Run, then start the task in the 'Tasks' tab. Upload the result to the app.

var aoi = aoi;  // your drawn polygon

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi)
  .filterDate('2025-04-01', '2025-05-31')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 1));

var img = s2.median().select(['B2', 'B3', 'B4']);  // order matters: B2,B3,B4

Export.image.toDrive({
  image: img.toFloat(),     // reflectance DN (the app divides by 10000)
  description: 'S2_RGB_AOI',
  region: aoi,
  scale: 10,                // 10 m
  crs: 'EPSG:32631',        // a metric/UTM CRS gives correct areas
  maxPixels: 1e13
});
"""


def render_help():
    st.markdown("#### What the model expects")
    st.markdown(
        "- A **Sentinel-2 GeoTIFF** containing bands **B2, B3, B4** (10 m). "
        "Values are surface-reflectance DN; the app divides them by 10000.\n"
        "- This is the **same data the model was trained on**. Feeding it ordinary "
        "Google-Maps / satellite *screenshots* will give unreliable results — those "
        "are a different sensor, are contrast-stretched, carry no calibration, and "
        "vary with zoom. Use real Sentinel-2 imagery.\n"
        "- A metric/UTM CRS (e.g. EPSG:32631) lets the platform compute **areas** "
        "exactly. A 10 m pixel = 100 m² = 0.01 ha."
    )
    st.markdown("#### Get an image for any area (Google Earth Engine)")
    st.markdown("Draw your area in the [Earth Engine Code Editor](https://code.earthengine.google.com) "
                "and run this — then upload the exported file:")
    st.code(GEE_SNIPPET, language="javascript")
    st.markdown("#### Using the decision threshold (defense tip)")
    st.markdown(
        "- The slider is a genuine **decision tool**: raising it removes uncertain "
        "forest (fewer false positives → higher **precision**); lowering it keeps "
        "more (fewer misses → higher **recall**). The thesis default is **0.80**.\n"
        "- For an accuracy report, tick *My file has a forest-mask band* and give its "
        "index — the platform then reproduces the confusion matrix and the five "
        "metrics on the **forest class**."
    )


# --------------------------------------------------------------------------- #
#  Cached model loader                                                         #
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model…")
def load_model_cached(weights_path: str, encoder: str, n_channels: int, device: str):
    return fi.build_model(weights_path, encoder_name=encoder,
                          n_channels=n_channels, device=device)


def greenness_proxy(patch: np.ndarray) -> np.ndarray:
    """
    DEMO ONLY — not the trained model. A crude 'green dominance' index on the
    RGB channels so the interface is demonstrable without a checkpoint.
    patch channels are [B2(blue), B3(green), B4(red)] in [0,1].
    """
    blue, green, red = patch[0], patch[1], patch[2]
    exg = 2 * green - red - blue                      # excess-green
    p = (exg - exg.min()) / ((exg.max() - exg.min()) + 1e-6)
    return p.astype(np.float32)


# --------------------------------------------------------------------------- #
#  Sidebar — configuration                                                     #
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Settings")

    st.subheader("Model")
    weights_path = st.text_input(
        "Checkpoint path (.pth) — optional",
        value="",
        help="Leave empty to resolve automatically: the app looks for the "
             "checkpoint next to app.py, then downloads it from the Hugging "
             "Face Hub. Set a path here only to use a specific file.",
    )
    _found = model_loader.find_local_checkpoint(weights_path or None)
    if _found:
        st.caption(f"✅ Using local checkpoint: `{_found}`")
    else:
        st.caption("☁️ No local checkpoint — will download from the Hugging Face Hub.")
    encoder = st.text_input("Encoder", value=fi.DEFAULTS["ENCODER_NAME"])
    device = st.selectbox("Device", ["cpu", "cuda"], index=0,
                          help="Use 'cuda' if you have a GPU + CUDA-enabled torch.")
    demo_mode = st.toggle(
        "Demo proxy (no model)", value=False,
        help="Run a vegetation-index placeholder so the UI works without weights. "
             "NOT the trained U-Net — do not use for thesis results.",
    )

    st.subheader("Input bands")
    st.caption("Which band **index** in your file is each Sentinel-2 band "
               "(0-based). Default matches the training GeoTIFFs.")
    c1, c2, c3 = st.columns(3)
    b2 = c1.number_input("B2", min_value=0, value=0, step=1)
    b3 = c2.number_input("B3", min_value=0, value=1, step=1)
    b4 = c3.number_input("B4", min_value=0, value=2, step=1)
    scaling_label = st.selectbox("Pixel value scaling", list(fi.SCALING_MODES.keys()), index=0)
    scaling_mode = fi.SCALING_MODES[scaling_label]
    if scaling_mode != "s2":
        st.warning("The model was trained on Sentinel-2 reflectance ÷10000. "
                   "Other inputs may shift the result.", icon="⚠️")

    with st.expander("Advanced"):
        patch_size = st.select_slider("Window size (px)", options=[32, 64, 96, 128, 256], value=64)
        stride = st.select_slider("Window stride (px)", options=[16, 32, 64, 128, 256], value=32)
        px_override = st.number_input(
            "Pixel size override (m, 0 = auto from CRS)", min_value=0.0, value=0.0, step=1.0,
            help="Leave 0 to read pixel size from the GeoTIFF; set 10 for Sentinel-2 if the "
                 "file has no georeferencing.")
        st.caption("Window size must be a multiple of 32 for the ResNet encoder.")

    st.subheader("Ground truth (optional)")
    has_gt = st.toggle("My file has a forest-mask band", value=False)
    gt_band = st.number_input("Ground-truth band index", min_value=0, value=7, step=1,
                              disabled=not has_gt)
    err_style = st.radio("Error-map style", ["simple", "detailed"], index=1,
                         horizontal=True, disabled=not has_gt)

px_override = px_override if px_override and px_override > 0 else None

# --------------------------------------------------------------------------- #
#  File upload                                                                 #
# --------------------------------------------------------------------------- #
up = st.file_uploader(
    "Upload a Sentinel-2 GeoTIFF (10 m). Bands must include B2, B3, B4.",
    type=["tif", "tiff"],
)

if up is None:
    st.info(
        "**How to get an image to test.** This model reads *Sentinel-2 surface "
        "reflectance*, not Google-Maps screenshots (different sensor & calibration). "
        "Export a 10 m B2/B3/B4 GeoTIFF for any area with the Google Earth Engine "
        "snippet in the **Help** tab, then upload it here.",
        icon="🛰️",
    )

# --------------------------------------------------------------------------- #
#  Inference (cached in session state; threshold applied separately)           #
# --------------------------------------------------------------------------- #
def run_pipeline(file_bytes: bytes):
    raster = fi.load_raster(file_bytes)
    feats = fi.select_features(raster, [int(b2), int(b3), int(b4)], scaling_mode)
    valid = fi.valid_mask_from_features(feats)
    rgb = fi.make_rgb(feats)

    gt = None
    if has_gt:
        gi = int(gt_band)
        if gi < raster.n_bands:
            gt = raster.data[gi].copy()
        else:
            st.warning(f"Ground-truth band {gi} is out of range — skipping accuracy report.")

    # choose the per-patch probability function
    if demo_mode:
        prob_fn = greenness_proxy
    else:
        resolved = model_loader.resolve_checkpoint(weights_path or None)
        model = load_model_cached(resolved, encoder, fi.DEFAULTS["N_CHANNELS"], device)
        prob_fn = fi.make_torch_prob_fn(model, device)

    bar = st.progress(0.0, text="Running sliding-window inference…")
    prob, _ = fi.infer_full_image(
        feats, prob_fn, patch_size=int(patch_size), stride=int(stride),
        threshold=0.5, progress_cb=lambda f: bar.progress(min(f, 1.0)),
    )
    bar.empty()
    return raster, feats, rgb, valid, gt, prob


if up is not None:
    file_bytes = up.getvalue()
    sig = hashlib.md5(
        file_bytes + str((b2, b3, b4, scaling_mode, patch_size, stride,
                          demo_mode, weights_path, encoder, device, has_gt, gt_band)).encode()
    ).hexdigest()

    if st.session_state.get("sig") != sig:
        try:
            (raster, feats, rgb, valid, gt, prob) = run_pipeline(file_bytes)
        except FileNotFoundError as e:
            st.error(
                f"**Could not load the model.**\n\n{e}\n\n"
                f"Options: place `model_2.1_Single_Wilaya_ElTarf.pth` next to `app.py`, "
                f"set the `FOREST_MODEL_PATH` environment variable, paste a full path in "
                f"the sidebar, or switch on **Demo proxy** to preview the interface "
                f"without weights.",
                icon="🚫",
            )
            st.stop()
        except ModuleNotFoundError as e:
            st.error(f"Missing dependency: `{e.name}`. Install requirements "
                     f"(`pip install -r requirements.txt`), or use Demo proxy.", icon="🚫")
            st.stop()
        except Exception as e:
            st.exception(e)
            st.stop()
        st.session_state.update(
            sig=sig, rgb=rgb, valid=valid, gt=gt, prob=prob,
            crs=str(raster.crs) if raster.crs else None,
            raster_profile=raster.profile, raster_transform=raster.transform,
            raster_crs=raster.crs,
        )

    # pull cached arrays
    rgb = st.session_state["rgb"]
    valid = st.session_state["valid"]
    gt = st.session_state["gt"]
    prob = st.session_state["prob"]

    # ---- threshold: re-binarise the cached probability map (instant) -------- #
    st.markdown("##### Decision threshold")
    tcol1, tcol2 = st.columns([3, 2])
    threshold = tcol1.slider(
        "Forest probability cut-off", 0.05, 0.95, fi.DEFAULTS["THRESHOLD"], 0.05,
        help="Higher → fewer false forests (more precision, less recall). "
             "Lower → catches more forest (more recall, less precision). "
             "The thesis default is 0.80.",
    )
    tcol2.markdown(
        f'<div class="muted">↑ threshold favours <b>precision</b> (commission ↓)<br>'
        f'↓ threshold favours <b>recall</b> (omission ↓)</div>', unsafe_allow_html=True)

    pred = fi.threshold_prob(prob, threshold)

    # rebuild a lightweight raster handle for area + export
    rmeta = fi.Raster(data=np.empty((1, *pred.shape), np.float32),
                      transform=st.session_state["raster_transform"],
                      crs=st.session_state["raster_crs"],
                      profile=st.session_state["raster_profile"])
    stats = fi.compute_stats(pred, valid, raster=rmeta, pixel_size_m=px_override)
    metrics = fi.compute_metrics(pred, gt) if gt is not None else None

    # ---- tabs --------------------------------------------------------------- #
    tab_map, tab_analysis, tab_dl, tab_help = st.tabs(
        ["🗺️ Maps", "📊 Analysis", "⬇️ Downloads", "❓ Help"])

    # ---------- Maps ---------- #
    with tab_map:
        cols = st.columns(3 if gt is None else 2)
        cols[0].image(rgb, caption="True colour (B4·B3·B2)", use_container_width=True)
        pred_img = fi.colorize_prediction(pred, valid)
        cols[1].image(pred_img, caption=f"Prediction @ threshold {threshold:.2f}",
                      use_container_width=True)
        overlay = fi.overlay_prediction(rgb, pred, valid, alpha=0.45)
        if gt is None:
            cols[2].image(overlay, caption="Overlay", use_container_width=True)
        else:
            c3, c4 = st.columns(2)
            c3.image(overlay, caption="Overlay", use_container_width=True)
            emap = fi.build_error_map(pred, gt, valid, style=err_style)
            c4.image(emap, caption=f"Error map ({err_style})", use_container_width=True)

        st.markdown(
            '<div class="legend">'
            '<div><span style="background:#22c55e;"></span>Forest</div>'
            '<div><span style="background:#eae25c;"></span>Non-forest</div>'
            + ('<div><span style="background:#dc2626;"></span>Error</div>'
               '<div><span style="background:#ff8c00;"></span>False positive</div>'
               if (gt is not None and err_style == "detailed") else
               ('<div><span style="background:#dc2626;"></span>Error</div>' if gt is not None else ''))
            + '<div><span style="background:#ffffff;border:1px solid #ccc;"></span>No data</div>'
            '</div>', unsafe_allow_html=True)

    # ---------- Analysis ---------- #
    with tab_analysis:
        m1, m2, m3, m4 = st.columns(4)
        with m1: card(f"{stats['forest_pct']:.1f}%", "Forest cover")
        with m2: card(f"{stats['forest_ha']:,.0f}", "Forest area (ha)")
        with m3: card(f"{stats['forest_km2']:,.2f}", "Forest area (km²)")
        with m4: card(f"{stats['valid_km2']:,.2f}", "Analysed area (km²)")

        st.caption(f"Pixel size: {stats['pixel_size_m']:g} m "
                   f"({stats['pixel_area_m2']:g} m²/px) — {stats['pixel_note']}. "
                   f"Valid pixels: {stats['valid_px']:,} of {stats['total_px']:,} "
                   f"({stats['valid_pct']:.1f}%).")

        gcol, tcol = st.columns([1, 1])
        with gcol:
            fig, ax = plt.subplots(figsize=(3.6, 3.6))
            vals = [stats["forest_px"], stats["nonforest_px"]]
            ax.pie(vals, labels=["Forest", "Non-forest"],
                   colors=["#22c55e", "#eae25c"], autopct="%1.1f%%",
                   startangle=90, wedgeprops=dict(width=0.42, edgecolor="white"))
            ax.set_aspect("equal")
            st.pyplot(fig, use_container_width=True)
        with tcol:
            st.markdown("**Breakdown**")
            st.dataframe({
                "Class": ["Forest", "Non-forest", "No-data"],
                "Pixels": [stats["forest_px"], stats["nonforest_px"], stats["nodata_px"]],
                "Area (ha)": [stats["forest_ha"],
                              round(stats["valid_ha"] - stats["forest_ha"], 2), "—"],
                "% of valid": [stats["forest_pct"], stats["nonforest_pct"], "—"],
            }, hide_index=True, use_container_width=True)

        if metrics is not None:
            st.markdown("#### Accuracy vs ground truth")
            a1, a2, a3, a4, a5 = st.columns(5)
            a1.metric("Accuracy", f"{metrics['accuracy']:.2f}%")
            a2.metric("Kappa", f"{metrics['kappa']:.3f}")
            a3.metric("Recall", f"{metrics['recall']:.3f}")
            a4.metric("Precision", f"{metrics['precision']:.3f}")
            a5.metric("F1 / Dice", f"{metrics['f1']:.3f}")
            cm = np.array([[metrics["TN"], metrics["FP"]],
                           [metrics["FN"], metrics["TP"]]])
            fig2, ax2 = plt.subplots(figsize=(4.2, 3.4))
            im = ax2.imshow(cm, cmap="Greens")
            for (i, j), v in np.ndenumerate(cm):
                ax2.text(j, i, f"{v:,}", ha="center", va="center",
                         color="white" if v > cm.max() / 2 else "black", fontsize=10)
            ax2.set_xticks([0, 1], ["Pred: Non-forest", "Pred: Forest"])
            ax2.set_yticks([0, 1], ["GT: Non-forest", "GT: Forest"])
            ax2.set_title("Confusion matrix")
            fig2.colorbar(im, ax=ax2, fraction=0.046)
            st.pyplot(fig2, use_container_width=True)
            st.caption("Note: reported here on the **forest (positive) class**. "
                       "Keep the metric definition identical across models when comparing.")

    # ---------- Downloads ---------- #
    with tab_dl:
        st.write("Export the current result (at the selected threshold).")
        tmpdir = tempfile.mkdtemp()
        tif_path = os.path.join(tmpdir, "forest_prediction.tif")
        georef_ok = st.session_state["raster_transform"] is not None
        try:
            fi.export_prediction_geotiff(pred, valid, rmeta, tif_path)
            with open(tif_path, "rb") as fh:
                st.download_button(
                    "⬇️ Prediction GeoTIFF (georeferenced)" if georef_ok
                    else "⬇️ Prediction GeoTIFF",
                    fh.read(), file_name="forest_prediction.tif",
                    mime="image/tiff")
        except Exception as e:
            st.warning(f"GeoTIFF export unavailable: {e}")

        st.download_button("⬇️ Prediction map (PNG)",
                           np_to_png_bytes(fi.colorize_prediction(pred, valid)),
                           file_name="forest_prediction.png", mime="image/png")
        st.download_button("⬇️ Overlay (PNG)",
                           np_to_png_bytes(fi.overlay_prediction(rgb, pred, valid)),
                           file_name="forest_overlay.png", mime="image/png")

        report = {
            "threshold": threshold,
            "model": "U-Net ResNet-34 (smp), 3-band B2/B3/B4, ÷10000",
            "demo_proxy_used": bool(demo_mode),
            "window_px": int(patch_size), "stride_px": int(stride),
            "crs": st.session_state["crs"],
            "statistics": stats,
            "accuracy_vs_ground_truth": metrics,
        }
        st.download_button("⬇️ Report (JSON)",
                           json.dumps(report, indent=2).encode(),
                           file_name="forest_report.json", mime="application/json")
        if demo_mode:
            st.warning("Demo proxy is ON — these outputs are NOT from the trained U-Net.",
                       icon="⚠️")

    # ---------- Help ---------- #
    with tab_help:
        render_help()

else:
    # show Help even before an upload
    with st.expander("❓ Help — input requirements & getting imagery", expanded=True):
        render_help()
