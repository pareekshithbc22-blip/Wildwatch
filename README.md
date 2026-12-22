# WildWatch — Multimodal Biodiversity Intelligence Platform

Ooty Hacks 2026 · Mission 02: *Beyond the Canopy*

This folder is the **WildWatch website** (the prototype). The sensor-network simulation blueprint is a separate
app in the sibling folder `canopyos-simulation`, with its own run command.

WildWatch analyses wildlife acoustic recordings, camera-trap imagery and heterogeneous ecological datasets. It
routes every observation into one of four open-set buckets: **Known Species**, **Unknown / Novel Species**,
**Environmental Noise** or **Ambiguous (Needs Review)**, so it never force-classifies an unseen
animal. Unknowns are clustered for discovery, every detection is checked against range, habitat and activity
time, and the most unusual observations are ranked for scientists.

The app runs fully offline: the Edge Impulse adapter has a local fallback until your models are attached, every
ecological brief and plausibility check is generated locally from the species metadata and ChromaDB, and
~300 seed observations with ground truth are loaded on first start.

---

## 1. Run it on Windows (PowerShell)

Open PowerShell in this folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

(or double-click `run.bat`). It installs Python 3.13 and Node.js LTS with winget if they are missing, installs
all packages, starts the backend and frontend in their own windows and opens the browser.
Website: **http://localhost:5173** (landing page, then *Launch Workspace*) · API: http://127.0.0.1:8000/docs

Later runs skip the installs. If the internet drops during the first install, run the same command again: it
waits for the connection, retries and continues. Close the two console windows to stop. The first start of
the backend is quiet for up to a minute while libraries load.

---

## 2. What is in the app

Open **http://localhost:5173**: the landing page. *Start Identifying* opens the workspace. The sidebar has six tabs
plus Settings.

| Tab | What it does |
|---|---|
| **Identify** (main) | Drop in an **image**, an **audio** file, a **video** (`.mp4`) or a **paired image + audio**. Optional context: Nilgiri zone or GPS, elevation, habitat, time of day. For video, the backend samples 8 frames, picks the sharpest as the key frame and extracts the audio track (bundled ffmpeg from `imageio-ffmpeg`). The result shows the 4-bucket verdict, certainty and prototype similarity, Visual XAI (bounding box + Grad-CAM overlay), Acoustic XAI (playback + Mel-spectrogram), the Ecological Plausibility card (habitat, elevation, time of day, IUCN) and a local ecological brief. **Batch CSV / folder import** opens the bulk importer in a side panel. |
| **Overview** | Summary stats, bucket distribution, detections over 30 days, recent detections, threatened species. |
| **Discovery Map** | 2D UMAP of every ChromaDB embedding with HDBSCAN unknown clusters (tag a cluster to create a learned prototype) and the interactive Nilgiri sensor map. |
| **Priority Queue** | Ranked triage of Unknown, endangered and Ambiguous observations with keyboard review (J/K, Enter, X) and bulk actions. |
| **Species Atlas** | Every species with a real Wikimedia Commons photograph, range, habitat, activity and IUCN status. |
| **Spectrogram** | Archive of every identified observation with its interactive 3D spectrogram and a list of past detections. Photos without sound get a marked stand-in. |
| **Settings** (gear, bottom of sidebar) | The four open-set threshold sliders and model / vector-store status. |

Also: **Ctrl+K** command palette, shareable observation pages and a printable **field report** for any observation.

---

## 3. Result card additions

- **3D Audio Spectrogram.** `GET /api/observations/{id}/surface` returns a 120 x 56 time-by-frequency matrix of the recording.
  Its own card, shown whenever there is a recording, draws it as a surface you can rotate, zoom and hover, and as a flat 2D image when WebGL is missing.
- **4-way triage** (`services/triage.py`): Known, Ambiguous, Unfamiliar / Novel, Environmental Noise. It weighs model
  confidence, prototype similarity, the share of confidence on non-animal sounds, HPSS, spectral entropy, cadence, blur
  and occlusion. A Known result is never demoted for a poor reading, it gets a caution instead. All buckets are stored.
  In the Species Atlas, unfamiliar animals have their own card and noise sits under *Noise classes*.
- **`modality_status` and `conflict_resolution`** (`services/modality.py`) say which files were used and why. If one of
  two files cannot be decoded, the other one is still analysed.
- **Export Evidence** downloads a Markdown or JSON field report (`GET /api/observations/{id}/evidence?format=md|json`).
- **Self-supervised adapter** (`services/ssl_adapter.py`): a small network trained without labels on 45 to 50% of the
  stored observations (fewer when there are under ten), topped up with synthetic views while there are few. It learns to
  undo small changes to a file, and each class the frozen model names gets a prototype that follows new observations as
  a moving average (EMA, in `data/ssl_prototypes.json`). The weights are saved as `backend/models/ssl_adapter.npz` and
  the ONNX models never change. It gives `ssl_consistency_score` and a refined novelty distance, and has a 25% part in
  the grouping for `GET /clusters`. Train it on the Settings page, or in `backend` with
  `python -m services.ssl_adapter`. Delete the file to switch it off. No new package is needed.
- **Confidence check, test-time augmentation** (`services/tta.py`): the model also looks at slightly changed copies (3
  versions of a recording, 4 of a photo). `raw_confidence` is unchanged and `tta_calibrated_confidence` is the averaged,
  temperature-scaled value with a 5% part for prototype agreement once there are 5 prototypes. It never changes the name
  or the bucket. Switch it off with `TTA_ENABLED=false` in `backend/.env`, or per upload with the form field `tta=false`.
  `python -m services.tta_eval --audio-dir ... --csv ... --fold 5` measures it again and saves the result in
  `backend/models/tta_calibration.json`.
- **Embedding Space** uses PCA below ten observations, because UMAP needs more, and says why HDBSCAN shows no cluster.
  The page asks for new data every 8 seconds, so new observations appear in the plot, the counts and the lists. Clusters
  compare unfamiliar photos (or sounds) by the model's class scores, and can form from four that are alike.
- **One Species Atlas card per animal** (`services/atlas.py`, `GET /api/atlas`). "Lion", a reviewer's "lion" and
  "Panthera leo" count towards one card. No observation is merged or deleted. The card shows your own photo or video
  frame first, then a reference photo, then artwork, and says which one it is.
- **Reference photos** (`services/species_media.py`): for an animal without a photo of yours or a bundled one, one openly
  licensed photo is fetched from iNaturalist and kept with its credit in `data/species_media`. Only the scientific name
  is sent. `WEB_LOOKUP=false` switches it off.
- **Taxonomy** places every animal detection. `services/lineages.py` holds the classification of the trained classes outside
  the 15 reference species. Without an exact place, a detection goes under *Unknown / Undetermined* in the closest group.
- **Spectrogram archive** (`services/spectrogram_archive.py`, `data/spectrogram_archive/`). A completed `POST /api/analyze`
  adds one entry. Observations saved earlier are imported once, at the first start. Browsing, polling, reviews and new
  thresholds never change an entry, so it keeps the result from when it was identified. *Reset & re-seed* clears it.
  Files named `*.recorded.json` hold numbers measured from a recording. Files named `*.image_proxy.json`
  hold the brightness of a photo that had no sound: `is_recorded_sound` is false and there are no seconds, hertz or decibels.

Measured on the 400 ESC-50 fold-5 clips that the audio model did not train on:

| Check | Result |
|---|---|
| Non-animal clips (304) | 294 Environmental Noise, 10 Ambiguous, 0 Known |
| Animal clips (96) | 53 Known, 35 Ambiguous, 5 Environmental Noise, 3 Unfamiliar / Novel |
| Adapter, cluster pair-F1, trained from a pool of 48 animal clips | 0.536 without it, 0.519 with it |
| Adapter, novelty AUROC, same setup | 0.839 without it, 0.840 with it |

So the adapter has **not** been shown to improve clusters or novelty. Differences this small are within the spread between
test splits. The first version was just as close on 96 photos.

Test-time augmentation on the same 400 clips. Calibration numbers come from clips that were not used to fit it:

| | Raw model | With copies, calibrated |
|---|---|---|
| Right class | 83.25% | 83.25% (6 corrected, 6 spoiled) |
| Calibration error (ECE) | 0.077 | 0.059 |
| Brier score | 0.113 | 0.106 |

So it makes the confidence a little more honest, not the model more accurate. Photos are averaged but not calibrated:
there is no labelled test set that the photo model is known not to have seen.

---

## 4. How the science maps to the code

| Literature limitation | What WildWatch does | Where |
|---|---|---|
| Closed-set classifiers force unseen animals into a known class (NCM agreement, OpenOOD v1.5) | Combined certainty = 0.45·classifier + 0.35·prototype similarity (Nearest Class Mean in ChromaDB) + 0.20·signal quality, then strict routing to 4 buckets | `services/open_set.py` |
| Full-spectrum covariate shift (blur, IR night, low SNR) | Image QC (Laplacian sharpness, saturation, exposure) and audio QC (SNR, temporal modulation) feed an **Ambiguous** bucket | `image_processor.quality`, `audio_processor.analyse` |
| Noise floods reviewer queues | Rain / wind / chainsaw / empty-frame detection; spectral-gating mask visible in the spectrogram | `audio_processor.analyse`, `AcousticPanel.tsx` |
| Single-modality pipelines (SmartWilds) | Image only, audio only, or both; one empty/noisy sensor falls back to the other; confident disagreement = **Cross-Modal Conflict** | `open_set.fuse` |
| Black-box predictions (ecological XAI, Whombat) | Bounding box + Grad-CAM-style overlay (saliency proxy until the model exposes activations); librosa Mel-spectrogram synced with playback and biological band overlays; "why this bucket" reasons | `VisualPanel.tsx`, `AcousticPanel.tsx` |
| No path from "unknown" to "new taxon" | HDBSCAN clusters unknown embeddings; an ecologist tags a cluster and a **learned prototype** is written to ChromaDB, so the next matching call routes to that working taxon | `clustering.py`, `POST /api/clusters/{id}/tag` |
| Metadata gap (BioCLIP ignores where/when) | Range, habitat and activity checks against GPS/elevation/habitat/time, plus IUCN risk, drive the Priority Queue | `ecology.plausibility`, `ecology.priority` |

**Priority score** = 0.45·novelty + 0.35·IUCN risk + 0.20·ecological anomaly (+0.10 for unknown discoveries).
Verified records drop down the queue.

**Try the active-learning loop:** Discovery Map → *Unknown Cluster #1* → tag it (e.g. "Raorchestes sp. Avalanche trill")
→ Identify → *Unknown species* sample. It now routes to **Known** via the learned prototype.

---

## 5. Plugging in your own models

You said you will build the AI models yourself. The website does not depend on them: it works with the mock.
To connect yours, set `USE_LIVE_MODELS=true` and the Edge Impulse URLs or `.eim` paths in `backend/.env`
(copy `.env.example`), or replace `classify_audio` / `classify_image` in `backend/services/edge_impulse.py`
with your own model calls. They only need to return ranked `{label, prob}` lists and an embedding; everything
downstream (open-set routing, clustering, plausibility, priority, evaluation) stays the same.

---

## 6. API reference (selected)

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/analyze` | multipart: `image`, `audio`, `video`, `lat`, `lon`, `elevation`, `habitat`, `time_of_day`, `site`, `annotation` |
| POST | `/api/ingest/profile` · GET `/api/ingest/sample.csv` | clean a CSV field dataset, data-quality report |
| GET | `/api/evaluation` | scores against ground truth |
| GET | `/api/observations` · `/api/observations/{id}` · `/spectrogram` · `/media/{kind}` | records, Mel JSON, media |
| POST | `/api/observations/{id}/review` | `confirm`, `relabel`, `mark_unknown`, `mark_noise`, `new_taxon` |
| GET | `/api/discovery` · POST `/api/clusters/recluster` · POST `/api/clusters/{id}/tag` | discovery |
| GET | `/api/audit` · `/api/export?format=csv\|json` | dataset insight, export |
| GET | `/api/observations/{id}/surface` · `/api/observations/{id}/evidence?format=json\|md` | 3D spectrogram data, evidence report |
| GET | `/api/spectrogram-archive` · `/api/spectrogram-archive/{id}` | saved entries of the Spectrogram tab |
| GET | `/clusters` · `/api/ssl/status` · POST `/api/ssl/train` | groups of unfamiliar observations, adapter status and training |
| GET | `/api/system` · PUT `/api/settings` | status, thresholds (re-routes stored records) |
| POST | `/api/reset?confirm=true` | wipe and re-seed |

---

## 7. Notes and honest limits

- **Demo media is synthetic.** Sample camera-trap frames are drawn procedurally and calls are synthesised, so
  the demo works offline with no licensing questions. Upload your own recordings and photos for real tests.
- In mock mode, arbitrary uploads get a signal-driven guess (dominant frequency, noise heuristics, saliency).
  It is deliberately humble, so most real uploads land in Ambiguous or Unknown until live models are connected.
- Species ranges and IUCN categories in `ecology.py` are seed reference values. Verify them against the IUCN
  Red List and regional checklists before field use.
- To reset everything: stop the API and delete `backend/data/`, or use *Reset & re-seed* on the Settings page.
