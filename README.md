<div align="center">

# 🌿 WildWatch

### See it. Hear it. Identify it. And admit when we don't know.

**Multimodal biodiversity intelligence from photos, sound and video**

`🏆 Ooty Hacks 2026` &nbsp; `🧠 2 trained models` &nbsp; `💻 Runs on a normal CPU`

*Mission 02: Beyond the Canopy*

</div>

---

## 🐾 About

Most classifiers must pick an animal, even when they have never seen it before.
**WildWatch doesn't force a guess.** Give it a photo, a recording, a video or a photo and sound together,
and it sorts the observation into one of four outcomes:

| Outcome | Meaning |
|---|---|
| 🟢 **Known** | Matches a species or class it recognises |
| 🟡 **Ambiguous** | Not certain enough, so a person should review it |
| 🟣 **Unfamiliar / Novel** | Looks like an animal, but unlike what it knows |
| ⚪ **Environmental Noise** | Rain, wind, engines, door knocks and similar |

---

## 🧠 We trained two models

> [!IMPORTANT]
> WildWatch is powered by **two models we trained ourselves**: one that **sees** and one that **hears**.
> Both are exported to ONNX and run locally on a normal CPU.

| | 👁️ Image model | 👂 Audio model |
|---|---|---|
| **File** | `wildwatch_image_model.onnx` | `wildwatch_audio_model.onnx` |
| **Job** | Recognise animals in photos and video frames | Recognise animal calls and background sounds |
| **Input** | RGB image | First 5 seconds, 16 kHz mono |
| **Features** | ImageNet-normalised pixels | Log-mel + delta + delta-delta spectrogram |
| **Architecture** | Image classifier | ResNet-34 |
| **Covers** | Mammals, birds, reptiles, insects, marine life | 50 ESC-50 sound classes |
| **Held-out accuracy** | Not measured yet | **83.25%** on 400 ESC-50 fold-5 clips |

```mermaid
flowchart LR
    P["📷 Photo or video frame"] --> IP["Resize and normalise"] --> IM["👁️ Image model"]
    S["🎙️ Recording"] --> SP["Mel spectrogram, 3 channels"] --> AM["👂 Audio model"]
    IM --> F["🔀 Fusion"]
    AM --> F
    F --> R["Species, confidence and reasons"]

    style IM fill:#2e7d32,color:#fff
    style AM fill:#1565c0,color:#fff
    style F fill:#ff8f00,color:#fff
```

---

## 🗺️ How it works

```mermaid
flowchart TD
    A["📥 Photo, audio, video or a pair"] --> B{"What was uploaded?"}
    B -->|Photo| C["👁️ Image model"]
    B -->|Audio| D["👂 Audio model"]
    B -->|Video| E["Sharpest frame + audio track"]
    E --> C
    E --> D

    C --> G["🔍 Quality checks: blur, exposure, noise"]
    D --> G
    G --> H["🧬 Compare with species prototypes"]
    H --> I["🌍 Check place, habitat and time"]
    I --> J{"4-way triage"}

    J --> K["🟢 Known"]
    J --> L["🟡 Ambiguous"]
    J --> M["🟣 Unfamiliar / Novel"]
    J --> N["⚪ Environmental Noise"]

    K --> O["📚 Species Atlas and Taxonomy"]
    L --> O
    M --> O
    M --> Q["✨ Clusters of unknowns"]
    N --> T["Noise classes"]

    style K fill:#2e7d32,color:#fff
    style L fill:#f9a825,color:#000
    style M fill:#6a1b9a,color:#fff
    style N fill:#757575,color:#fff
```

### From unknown to discovery

```mermaid
flowchart LR
    A["🟣 Unknown sightings"] --> B["Similar ones group together"]
    B --> C["👩‍🔬 Expert names the group"]
    C --> D["New prototype is saved"]
    D --> E["🟢 Similar sightings can now match"]
```

---

## ✨ What's inside

| Page | What you can do |
|---|---|
| 🔎 **Identify** | Upload a file and see the result, the reasons behind it and an exportable evidence report |
| 🛰️ **Discovery Map** | Explore sightings on a satellite map and in embedding space |
| 🌳 **Taxonomy & Lineage** | Browse detections from class down to species |
| 📖 **Species Atlas** | One card per detected animal, with its photo and history |
| 🌊 **Spectrogram** | Rotate and zoom 3D spectrograms of past recordings |
| 👻 **Ghost Population** | Correct for survey bias and see which sites to verify |
| ⚙️ **Settings** | Adjust thresholds and check model status |

---

## 🚀 Run it on Windows

```powershell
git clone https://github.com/pareekshithbc22-blip/Wildwatch.git
cd Wildwatch
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Then open **http://localhost:5173** and choose **Start Identifying**.
API docs: **http://127.0.0.1:8001/docs**

The trained models and their labels belong in `backend/models/`:

```text
backend/models/
├── wildwatch_image_model.onnx
├── image_labels.json
├── wildwatch_audio_model.onnx
└── audio_labels.json
```

---

## 🛠️ Tech stack

| Layer | Tools |
|---|---|
| **Frontend** | React, TypeScript, Vite, Tailwind CSS |
| **Backend** | Python, FastAPI |
| **Models** | ONNX Runtime |
| **Audio** | librosa, SciPy |
| **Discovery** | ChromaDB, UMAP, HDBSCAN |

---

## 📊 Results

Measured on 400 ESC-50 fold-5 clips held out from audio training:

| Test | Result |
|---|---|
| Audio model, correct class | **83.25%** |
| Non-animal clips sent to Noise | **294 of 304** |
| Non-animal clips wrongly called Known | **0 of 304** |
| Animal clips called Known | 53 of 96, with 50 named correctly |

The noise cutoff was checked on these same clips, so new recordings may do slightly worse.

---

## 🔬 Honest limits

- The audio model listens to the first 5 seconds of a recording only.
- The box drawn on a photo is a contrast-based guess, not a trained object detector.
- For a photo without sound, the Spectrogram page shows a labelled stand-in, not a real recording.
- Verify results with an expert before using them for conservation decisions.

## 🔒 Privacy

Both models run on your computer. Optional lookups to GBIF and iNaturalist can send a species name and
coordinates rounded to about 1 km. Set `WEB_LOOKUP=false` in `backend/.env` to turn them off.

---

<div align="center">

**Built for Ooty Hacks 2026** 🌄

*The forest is talking. WildWatch helps us listen.*

</div>
