# AI-UGC Realism Detection

An explainable evaluation layer for AI-generated user-generated-content (UGC) videos of people. It reads a finished video, scores how closely the person's appearance and movement resemble real phone-shot footage, shows what looks artificial, and turns that into advice for the generation prompt. It does not generate videos and works with any generator.

Industry project sponsored by **Website Vikreta** (mentor: **Shubham Gujarathi**), built at **Vishwakarma Institute of Technology (VIT), Pune** under the guidance of **Prof. Jyoti Madake**. Testing on Website Vikreta's videos shaped two features: a prompt rewrite that keeps your original prompt word for word, and a 2-second minimum clip length.

Team: **Anurag Gupta**, **Amey Wani**

### 1. Video upload interface
![Video upload](reports/screenshots/front-end-video-upload_.png)

### 2. Realism score & verdict
![Result page](reports/screenshots/video-socre-prediction-look_.png)

### 3. Feature & timeline analysis
![Analyzed features](reports/screenshots/features-analyzed-video_.png)

## What it does
- **Verdict and score:** likely AI-generated / uncertain / likely real, with a realism score out of 10 and sub-scores out of 5 (Face, Gesture, Body, Camera and background; Eye is hidden because it is too weak).
- **Explanation:** which features pushed the score towards AI (TreeSHAP) and which body parts mattered (occlusion).
- **Timeline and frame view:** 5-second windows coloured green / yellow / red, with the frame numbers that look unreal (accurate to about 1 s).
- **Prompt advice:** rule-based fixes that follow the direction of each defect, plus an optional Gemini rewrite that keeps your original prompt word for word and appends a short realism paragraph.
- **Web app:** upload, progress bar, Stop button, video player, history, JSON and text report downloads.
- Accepts videos from 2 seconds (clips under 5 seconds use XGBoost only and are less reliable).

## How it works
video, then frames (5 per second), then MediaPipe face and body landmarks, then 26 motion and appearance features (XGBoost) and a 95-point skeleton graph (ST-GCN), then fusion (0.2 ST-GCN), a calibrated score, explanations, timeline and prompt advice.

## Results (cross-validated, grouped 5-fold)
| Model (clip set) | AUC | Balanced accuracy |
|---|---|---|
| XGBoost (all 2,236 training clips) | 0.888 | 0.805 |
| XGBoost (705 clips, face in every frame) | 0.900 | - |
| ST-GCN (same 705 clips) | 0.824 | - |
| Fusion (same 705 clips) | 0.907 | 0.830 |

Real clips wrongly called AI rise with motion: for XGBoost alone from 7% (calmest quarter) to 55% (busiest). The fusion gain over XGBoost is small and not conclusive. The score shows closeness to the training clips, not a human rating. The full tables are in the project report.

## Pilot phase (100 clips)
Before the full system, a pilot on 100 clips checked the pipeline end to end by predicting a 1 to 5 human realism rating (see `pilot_100/README.md`).

| Model | R2 | Within 1 point |
|---|---|---|
| XGBoost (baseline) | 0.630 | 84.2% |
| GNN (94 samples) | 0.038 | 66.7% |

The GNN was too small a sample at pilot scale, which led to the full-scale real-versus-AI system above.

## Quick start
1. Create an environment and install the packages: `pip install -r requirements.txt` (install PyTorch for your CUDA version first).
2. Set `UGC_BASE` (your data and models folder), `UGC_SCRIPTS` (the `full_scale/scripts` folder) and `UGC_APP` (the `product/final_app` folder), and optionally `GEMINI_API_KEY` for the prompt rewrite (see `.env.example`).
3. Prepare data with `full_scale/scripts/frame_extraction.py`, `full_scale/scripts/feature_extraction_w25.py` and `full_scale/scripts/extra_features_w25.py`, then run `full_scale/notebooks/stage5_final_system.ipynb` (Restart and Run All).
4. Analyse one video in notebook section 10, or start the web app in section 11 and open http://127.0.0.1:8001.

## Project structure
```
pilot_100/          pilot phase on 100 clips: notebooks, features, pilot models
full_scale/         final system (the model)
  scripts/            data scripts and ugc_extract_hook.py
  notebooks/          stage notebooks and the final system (history/ holds the earlier XGBoost notebooks)
  data_preparation/   data-collection, renaming and audit notebooks
  data/features/      per-clip feature tables
  models/             trained models (final_system holds the final system)
  results/            cross-validation result tables
product/            web apps
  final_app/          final web app: app_server.py and index.html
  pilot_v0_1/         pilot web app (backend and frontend)
reports/            screenshots, life cycle report and code explanation
videos_import/      data-collection scripts and notebook (API keys come from environment variables)
```

## Data and models
Included: the per-clip feature tables (`full_scale/data/features`) and the trained models (`full_scale/models`). Not included: the videos, the frames, the landmark files and the private file-name mapping, because the videos come from other creators and AI tools. To rebuild from scratch, collect your own real and AI clips (3 to 15 seconds, a person visible) and run the scripts in `full_scale/scripts`, then the notebooks.

## Limitations
- Moderate accuracy (balanced accuracy about 0.80 to 0.83); fast-moving real clips are more often called AI.
- Not tested on AI generators outside the training data.
- The ST-GCN applies only when the face is visible in every frame (about 31% of clips); only the first 5 seconds are scored.
- Clips of 2 to 5 seconds are not validated. Audio and lip-sync are not judged.
- The timeline and the prompt advice are experimental and not validated against hand labels or before-and-after tests.
- A new text-to-video generation can still change the person; use the generator's character or reference option.

## Authors
Anurag Gupta, Amey Wani

## Licence
Not decided yet (to be agreed with the sponsor and supervisor). Until a licence file is added, all rights are reserved.
