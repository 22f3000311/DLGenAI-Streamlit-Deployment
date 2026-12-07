"""Inference pipeline based on the ensemble submission cell in the DLGenAI notebook."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch

from model import ResNet34UNet, EffNetB0UNet

DEFECT_TYPES = ["defect_a", "defect_b", "defect_c", "defect_d"]
HEIGHT, WIDTH = 128, 800
ENSEMBLE_WEIGHTS = (0.5, 0.5)
THRESHOLDS = (0.25, 0.15, 0.45, 0.30)
MIN_AREA = (100, 100, 100, 100)
CLS_THRESHOLDS = (0.05, 0.05, 0.05, 0.05)
# Palette is for visualization only; class order matches DEFECT_TYPES.
PALETTE = [(230, 65, 75), (35, 160, 135), (65, 115, 235), (238, 155, 70)]


class DefectEnsemble:
    def __init__(self, weights_dir="weights", device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        weights_dir = Path(weights_dir)
        res_path = weights_dir / "resnet34_cls_best_20ep.pth"
        eff_path = weights_dir / "effnetb0_cls_best_20ep.pth"
        missing = [str(p) for p in (res_path, eff_path) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing model checkpoint(s): " + ", ".join(missing) +
                ". Run `python download_weights.py` after setting WANDB_API_KEY."
            )
        self.resnet = ResNet34UNet(pretrained=False, with_cls=True).to(self.device)
        self.effnet = EffNetB0UNet(pretrained=False, with_cls=True).to(self.device)
        self.resnet.load_state_dict(torch.load(res_path, map_location=self.device, weights_only=True))
        self.effnet.load_state_dict(torch.load(eff_path, map_location=self.device, weights_only=True))
        self.resnet.eval()
        self.effnet.eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image):
        """Return resized input, RGB overlay, per-class masks and detection summary."""
        original = image.convert("RGB")
        model_image = original.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        array = np.asarray(model_image, dtype=np.float32) / 255.0
        x = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device)

        probability = torch.zeros((1, 4, HEIGHT, WIDTH), device=self.device)
        class_probability = torch.zeros((1, 4), device=self.device)
        for weight, model in zip(ENSEMBLE_WEIGHTS, (self.resnet, self.effnet)):
            seg, cls = model(x, return_cls=True)
            seg_flip, cls_flip = model(torch.flip(x, dims=[3]), return_cls=True)
            probability += weight * (
                torch.sigmoid(seg) + torch.sigmoid(torch.flip(seg_flip, dims=[3]))
            ) / 2.0
            class_probability += weight * (
                torch.sigmoid(cls) + torch.sigmoid(cls_flip)
            ) / 2.0

        probs = probability[0].cpu().numpy()
        cls_probs = class_probability[0].cpu().numpy()
        masks = []
        for index in range(4):
            mask = probs[index] >= THRESHOLDS[index]
            if int(mask.sum()) < MIN_AREA[index] or float(cls_probs[index]) < CLS_THRESHOLDS[index]:
                mask[:] = False
            masks.append(mask)

        overlay = model_image.convert("RGBA")
        layer = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
        layer_np = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
        for index, mask in enumerate(masks):
            layer_np[mask, :3] = PALETTE[index]
            layer_np[mask, 3] = 115
        layer = Image.fromarray(layer_np, mode="RGBA")
        overlay = Image.alpha_composite(overlay, layer).convert("RGB")

        # Add a compact legend at the bottom without changing the model output.
        draw = ImageDraw.Draw(overlay)
        legend_h = 22
        draw.rectangle((0, HEIGHT - legend_h, WIDTH, HEIGHT), fill=(255, 255, 255))
        x_pos = 8
        for index, name in enumerate(DEFECT_TYPES):
            draw.rectangle((x_pos, HEIGHT - 16, x_pos + 10, HEIGHT - 6), fill=PALETTE[index])
            x_pos += 14
            draw.text((x_pos, HEIGHT - 18), name, fill=(20, 20, 20))
            x_pos += 66

        summary = "\n".join(
            f"{name}: {'detected' if masks[i].any() else 'not detected'} "
            f"(presence probability {cls_probs[i]:.3f}; {int(masks[i].sum())} pixels)"
            for i, name in enumerate(DEFECT_TYPES)
        )
        return model_image, overlay, summary
