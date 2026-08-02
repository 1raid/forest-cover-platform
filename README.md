---
title: Forest Cover Mapping Platform
emoji: 🌲
colorFrom: green
colorTo: green
sdk: streamlit
app_file: app.py
pinned: false
license: mit
---

# 🌲 Forest Cover Mapping Platform

An interactive web application that maps **forest vs. non-forest** from Sentinel-2
imagery using a trained U-Net (ResNet-34). Upload a GeoTIFF and get a forest map,
the forest area in hectares and km², an optional accuracy report, and downloadable
georeferenced outputs.

This is the deployment half of my MSc thesis on forest-cover mapping in Algeria.
The research, experiments, and results live in the companion repository:
**[forest-cover-segmentation](https://github.com/1raid/forest-cover-segmentation)**.

![Platform screenshot](docs/preview.png)

---

## What it does

- **Upload** a multi-band Sentinel-2 GeoTIFF (bands B2, B3, B4 at 10 m).
- **Detect** forest with the trained U-Net using sliding-window, overlap-averaged
  inference.
- **Adjust the decision threshold** with a slider that re-binarises a *cached*
  probability map, so the precision/recall trade-off is explored instantly with no
  re-inference.
- **Analyse** — forest percentage, area in hectares and km², a class breakdown, and
  a donut chart.
- **Validate (optional)** — supply a ground-truth mask band and the app reports the
  confusion matrix plus accuracy, Cohen's κ, recall, precision, and F1.
- **Export** — a georeferenced prediction GeoTIFF that opens in QGIS/ArcGIS, PNGs,
  and a JSON report.

## Engineering notes

A few decisions worth calling out, since they are what make this a tool rather than
a script:

**Inference is cached, thresholding is not.** The expensive sliding-window pass runs
once per image and settings combination, keyed by a hash of the file plus the
configuration. Moving the threshold slider only re-thresholds the stored probability
map, which keeps the interaction instant.

**The ML stack is imported lazily.** `forest_inference.py` defers `torch` and
`segmentation_models_pytorch` imports into the functions that need them, so the
array logic can be imported and tested on a machine with no GPU and no ML
dependencies at all. CI takes advantage of this: the test job installs only numpy,
rasterio, and pytest.

**Nodata is explicit.** Declared nodata becomes NaN on load, propagates to a
validity mask, and is excluded from areas, metrics, and the averaged prediction, so
masked scenes don't silently report deflated forest percentages.

**Areas come from the raster, not an assumption.** Pixel area is read from the
affine transform when the CRS is projected, approximated at the scene-centre
latitude when it is geographic, and falls back to a 10 m pixel otherwise. The
active assumption is always displayed in the UI.

## Run it locally

```bash
git clone https://github.com/1raid/forest-cover-platform.git
cd forest-cover-platform

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

The app opens at `http://localhost:8501`.

**Model weights.** The checkpoint is ~100 MB, so it is not committed to git. The app
resolves it automatically: it checks for a local file first, then downloads from the
Hugging Face Hub and caches it. To use your own checkpoint, drop
`model_2.1_Single_Wilaya_ElTarf.pth` next to `app.py`, set `FOREST_MODEL_PATH`, or
paste a path in the sidebar.

**No weights at hand?** Toggle **Demo proxy** in the sidebar to explore the interface
with a vegetation-index placeholder. It is clearly labelled throughout and is *not*
the trained model — it exists only so the UI is explorable.

## Getting imagery

The model reads **Sentinel-2 surface reflectance**, not basemap screenshots. Map
screenshots come from a different sensor, are contrast-stretched, carry no
radiometric calibration, and change with zoom level, so they produce unreliable
masks. The correct workflow:

1. Open the [Earth Engine Code Editor](https://code.earthengine.google.com).
2. Draw your area and run [`scripts/export_sentinel2_aoi.js`](scripts/export_sentinel2_aoi.js).
3. Start the task and download the GeoTIFF from Drive.
4. Upload it here.

Exporting with a metric/UTM CRS (e.g. `EPSG:32631`) makes the area figures exact:
a 10 m pixel is 100 m² = 0.01 ha.

### Input format

| Requirement | Value |
|---|---|
| File type | GeoTIFF (`.tif` / `.tiff`) |
| Bands | B2, B3, B4 (default indices 0, 1, 2 — configurable in the sidebar) |
| Values | Sentinel-2 reflectance DN (divided by 10000 internally) |
| Resolution | 10 m (other sizes: set a pixel-size override) |
| Nodata | declared nodata is honoured and excluded from areas and metrics |
| Ground truth | optional extra band holding a 0/1 forest mask |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

42 tests cover scaling and band ordering, validity masking, the sliding-window
engine (tiling, edge coverage, overlap averaging, NaN handling, threshold
monotonicity), area conversion, and the five accuracy metrics including the
degenerate cases. The inference engine accepts any probability function, so it is
tested end-to-end with deterministic fakes rather than the network — no GPU or
checkpoint required. CI runs the suite on Python 3.10 and 3.12.

## Fidelity to the thesis

The inference path mirrors the training notebook so the platform reproduces the
thesis results rather than approximating them.

| Step | Thesis | Platform |
|---|---|---|
| Bands / order | B2, B3, B4 = `[0,1,2]` | same (configurable) |
| Scaling | ÷10000 | same (default) |
| Model | smp U-Net, ResNet-34, 1 class, logits | same |
| Inference | sliding window 64 px / stride 32, overlap-averaged, sigmoid | same |
| Threshold | 0.80 | 0.80 default, adjustable |
| Metrics | accuracy, κ, recall, precision, F1 (forest class) | same formulas |

## Limitations

- The demo proxy is **not** the model; only the U-Net path produces valid results.
- The model was trained on El-Tarf; out-of-region inputs degrade, as documented in
  the thesis.
- Area accuracy depends on the input CRS; a geographic (degrees) CRS is approximated.
- Single-date input — the model is not multi-temporal.

## License

MIT — see [LICENSE](LICENSE).

## Author

**Raid Zella** — [@1raid](https://github.com/1raid)
MSc thesis, USTHB & the Algerian Space Agency (ASAL).
