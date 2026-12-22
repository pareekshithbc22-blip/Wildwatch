# WildWatch — Research & Dataset Archive

Research documentation, literature PDFs (`w1.pdf`–`w10.pdf`), dataset notes (`Dataset.txt`), and referenced open-source repositories (`Refference.txt`) for **WildWatch**.

> Application code, UI files, and ONNX/PyTorch model weights are kept outside this repository.

## What Makes WildWatch Unique
- **Multimodal framing:** Combines visual/image identification and bioacoustic/audio classification workflows.
- **Swap-friendly ONNX export:** Supports upgrading individual models (such as the ResNet-34 audio export) without rewriting the API contract.
- **Conservation context:** Connects species identification with taxonomy/lineage and Ghost Population monitoring concepts.

## Contents
- `w1.pdf` – `w10.pdf`: Reference papers (document per-paper limitations in a dedicated review note once read).
- `Dataset.txt`: Image and audio dataset lists and quotas used during experimentation.
- `Refference.txt`: Referenced open-source tools and benchmarks (not copied).
# WildWatch — Research, Datasets & Literature Archive

Research documentation for **WildWatch** (multimodal wildlife image + bioacoustic identification). Application code, UI files, and ONNX/PyTorch weights stay outside this repository.

## What Makes WildWatch Unique
- **Multimodal intelligence:** Combines image/visual classification with bioacoustic/audio workflows rather than relying on a single modality.
- **Upgradeable ONNX path:** Keeps inference modular so exported models (such as the ResNet-34 audio export) can be swapped without rewriting the API contract.
- **Conservation framing:** Connects species identification with taxonomy/lineage and Ghost Population monitoring concepts.

## Research Papers (`w1.pdf` – `w10.pdf`)
- [w1.pdf](w1.pdf) | [w2.pdf](w2.pdf) | [w3.pdf](w3.pdf) | [w4.pdf](w4.pdf) | [w5.pdf](w5.pdf)
- [w6.pdf](w6.pdf) | [w7.pdf](w7.pdf) | [w8.pdf](w8.pdf) | [w9.pdf](w9.pdf) | [w10.pdf](w10.pdf)
- *Limitations note:* Add per-paper limitations from each PDF here once reviewed (mark anything not stated in a PDF as "Not specified in PDF").

## Datasets Used ([Dataset.txt](Dataset.txt))
### Image Datasets (Kaggle)
- Animal Image Dataset (90 Different Animals) — https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals (quota: 90)
- Wildlife Animals Images — https://www.kaggle.com/datasets/anshulmehtakaggl/wildlife-animals-images (quota: 20)
- Wild Animals Images — `whenamancodes/wild-animals-images` (quota: 20; verify in Kaggle UI)
- Reptiles and Amphibians Image Dataset — https://www.kaggle.com/datasets/vencerlanz09/reptiles-and-amphibians-image-dataset/code (quota: 25)
- Indian Snake — `aishanikaggle/indian-snake` (quota: 20; verify in Kaggle UI)
- 165 Different Snakes Species — `goelyash/165-different-snakes-species` (quota: 25; verify in Kaggle UI)
- 200k images of birds (iNaturalist) — https://www.kaggle.com/datasets/sharansmenon/inatbirds100k (quota: 35)

### Audio Datasets (Kaggle)
- Animal Condition Classification Dataset
- Animal Sound Archive Berlin
- Animal Sounds Classification (ASC24)
- BirdCLEF+ 2025 SED models p
- BirdCLEF+ 2025 Species Images
- BirdCLEF+ 2025, MelSPECS (5 sec)
- Esc-50 / ESC-50 / ESC-50 Environmental Sound Classification
- Sound Classification of Animal Voice
- Sounds of Animals
- UrbanSound8K

## Referenced Open-Source Projects ([Refference.txt](Refference.txt))
*(Reference only — not copied)*
- ESC-50: https://github.com/karolpiczak/esc-50
- BirdCLEF Baseline: https://github.com/kahst/BirdCLEF-Baseline
- Microsoft MegaDetector Acoustic: https://microsoft.github.io/MegaDetector-Acoustic/
- BirdCLEF Audio Classification Reference: https://github.com/NecmiKural/birdclef-2026-audio-classification/blob/main/README.md
