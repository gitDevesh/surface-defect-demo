# Industrial Surface Defect Segmentation

Browser-based deployment of Devesh Acharya's DLGenAI 26T3 project (22f3001402).

## Saved inference recipe

This app uses `9_scratch_mitb2_v2`, extracted from the submitted notebook:

| Member | Probability weight | Pinned W&B artifact |
|---|---:|---|
| Residual Scratch U-Net with scSE decoder | 0.15 | `optimized-scratch-calibrated-inference:v0` |
| Full-resolution MiT-B2 U-Net | 0.50 | `shared-mit_b2_fullres-inference:v0` |
| Full-resolution ResNet34 U-Net | 0.35 | `fullres-resnet34-v2:v0` |

Artifact project: `deveshacharya-indian-institute-of-technology-madras/22f3001402-t32026`.

All models receive grayscale values divided by 255 at 128 × 800 resolution. Architecture-specific normalisation is inside each model. Four independent sigmoid outputs use the order defect_a, defect_b, defect_c, defect_d. The MiT-B2 member uses horizontal/vertical/four-view TTA if enabled in its checkpoint configuration; the other members use horizontal TTA. Each member's probabilities are averaged across its views before weighted ensemble averaging. Classification-head presence probabilities are averaged across the members providing those heads, with their weights renormalised.

| Setting | A | B | C | D |
|---|---:|---:|---:|---:|
| Pixel threshold (`>=`) | 0.40 | 0.40 | 0.45 | 0.50 |
| Minimum component area (pixels) | 96 | 128 | 192 | 256 |
| Presence gate | 0.03 | 0.00 | 0.02 | 0.00 |

Component filtering uses four-neighbour connectivity. Gates suppress a class when its ensemble presence probability is below the saved gate. No scores are claimed for arbitrary uploaded images.

## Deploy without local installation

1. On Streamlit Community Cloud, select this repository, branch `main`, entrypoint `app.py`, Python **3.12**.
2. In Advanced settings → Secrets, enter your W&B key as a top-level TOML entry:
   ```toml
   WANDB_API_KEY = "YOUR_PRIVATE_KEY"
   ```
   Do not commit the real key to GitHub. Use a service account with limited read access if available.
3. Deploy. Use the synthetic-strip checkbox for an initial execution test, then test an image you are permitted to upload.
4. Compare masks with the notebook on the same image to validate numerical parity. CPU float32 versus Kaggle GPU mixed precision can differ slightly near decision boundaries.

The cloud host downloads pinned checkpoints on the first prediction. Downloads remain cached on its disk; neural networks are reconstructed sequentially, one at a time, to reduce peak memory. This trades latency for lower memory consumption. Predictions are serialised across sessions. Actual CPU latency and memory fit must be measured on the chosen hosting instance. No automatic single-member fallback changes the recipe.

No training, validation split, calibration search, model selection or competition dataset is required by the app. Do not upload the competition dataset or include competition images in this repository. The synthetic example is generated from a formula and is not a dataset sample. User uploads are processed in memory and are not logged to W&B by this code.

## Files

- `app.py`: Streamlit upload, prediction and overlay interface.
- `model.py`: exact three trained architecture definitions.
- `inference.py`: pinned artifact loading, CPU TTA, mixing, gates and filtering.
- `settings.json`: explicit saved recipe and artifact versions.
- `requirements.txt`: CPU runtime dependencies.

Checkpoints are fetched only from the owner's trusted W&B project. The app does not accept uploaded PyTorch checkpoints.

## Deployment verification

Public app: https://dlgenai-devesh-surface-defects.streamlit.app/

On 30 November 2026, the cloud app loaded all three pinned artifacts with strict state-dict validation and completed CPU inference on the built-in synthetic 800 × 128 strip. The first request took 37 seconds including checkpoint downloads. This verifies execution and hosting fit for that request; it is not an accuracy measurement or a same-image GPU/CPU parity test. Runtime dependency versions are pinned to the successful build (with the host's PyArrow 24 compatibility fix).
