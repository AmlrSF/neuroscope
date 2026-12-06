"""Grad-CAM for the last conv block. It highlights regions that influenced the MODEL's score;
it is NOT evidence of medical reasoning."""
from __future__ import annotations
import base64, io
import numpy as np, torch
from PIL import Image
from ml.image.predict import load, preprocess

def _target_layer(model, arch: str):
    return model.layer4[-1] if arch.startswith("resnet") else model.features[-1]

def gradcam(data: bytes, target_class: int | None = None) -> dict:
    model, names, _, meta = load()
    img, x = preprocess(data)
    layer = _target_layer(model, meta.get("architecture", "resnet18"))
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.update(a=o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.update(g=go[0]))
    try:
        x.requires_grad_(True)
        out = model(x)
        k = int(out.argmax(1)) if target_class is None else target_class
        model.zero_grad(); out[0, k].backward()
        w = grads["g"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * acts["a"]).sum(1))[0].detach().numpy()
    finally:
        h1.remove(); h2.remove()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    heat = Image.fromarray((cam * 255).astype("uint8")).resize(img.size, Image.BILINEAR)
    import matplotlib; matplotlib.use("Agg")
    from matplotlib import colormaps
    rgb = (colormaps["jet"](np.asarray(heat) / 255.0)[..., :3] * 255).astype("uint8")
    overlay = Image.blend(img.convert("RGB"), Image.fromarray(rgb), alpha=0.4)
    buf = io.BytesIO(); overlay.save(buf, format="PNG")
    return {"target_class": names[k], "overlay_png_base64": base64.b64encode(buf.getvalue()).decode(),
            "note": "Grad-CAM is an explanatory visualization, not proof of medical reasoning."}
