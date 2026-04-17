# ProTruth: Bespoke Multimodal Fake News Detection System

## Overview

ProTruth is an independently engineered system designed to detect fake news with a specific focus on medical misinformation. It utilizes a novel **Gated Cross-Modal Fusion** network and treating **LLM Verification** as a first-class feature.

## Project Structure

```
project/
 ├─ backend/
 │  ├─ data_loader/    # Custom Dataset logic
 │  ├─ text_model/     # RoBERTa wrapper
 │  ├─ image_model/    # CLIP wrapper
 │  ├─ fusion/         # Gated Cross-Attention (Novelty)
 │  ├─ llm_verifier/   # RAG-Lite Logic
 │  ├─ explainability/ # SHAP/Attention Engine
 │  ├─ api/            # FastAPI Service
 │  └─ train.py        # Training Loop
 ├─ frontend/          # React + Tailwind Dashboard
 ├─ ProTruth_Evaluation.ipynb # Google Colab Notebook for Metrics
 └─ run_project.bat    # One-click launcher
```

## How to Run

1. **Windows**: Double-click `run_project.bat`.
2. **Manual**:
   - Backend: `uvicorn backend.api.main:app --reload`
   - Frontend: `npm run dev`

## Evaluation

Open `ProTruth_Evaluation.ipynb` in Google Colab or Jupyter to view the rigorous evaluation suite:

- Accuracy, F1, AUC
- Medical vs General Domain Robustness
- Ablation Studies (Fusion vs No-Fusion)

## Novelty

- **Medical Bias**: We deliberately bias the Neural Network towards text evidence when medical keywords are detected (`backend/fusion/gated_fusion.py`).
- **Logical Injection**: LLM consistency scores are fed directly into the Dense Classification Head (`backend/api/combined_model.py`).
