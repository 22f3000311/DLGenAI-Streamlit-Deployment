# DLGenAI Industrial Surface Defect Detection — Streamlit

Streamlit interface for the user's trained ResNet34 U-Net + EfficientNet-B0 U-Net ensemble.

## Files to keep in the repository

```text
app.py
model.py
inference.py
requirements.txt
weights/
  resnet34_cls_best_20ep.pth
  effnetb0_cls_best_20ep.pth
```

The two checkpoint files are intentionally not included in this starter ZIP. Copy them from your existing deployment project's `weights/` folder.

## Run locally

Activate your virtual environment, then run:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy

1. Create a GitHub repository for the demo.
2. Add the five source/configuration files and both checkpoint files in `weights/`.
3. Deploy the repository from Streamlit Community Cloud, selecting `app.py` as the main file.
4. Compare the hosted predictions with the already-tested local Gradio application.

The checkpoints are larger than GitHub's standard browser upload limit. Use Git LFS for the `.pth` files and verify that the deployed repository contains the actual LFS files, not only pointer files.

Do not upload the competition dataset, test images, W&B API key, or `.venv/`.

## Notes

- Inference is explicitly set to CPU for Streamlit Community Cloud.
- The architecture, thresholds, preprocessing, ensemble weights, and flip TTA are retained from the supplied `model.py` and `inference.py`.
- `requirements.txt` specifies CPU-only PyTorch wheels to avoid installing CUDA packages unnecessarily.
