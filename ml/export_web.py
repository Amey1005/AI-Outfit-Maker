"""Export everything the in-browser version of the app needs (GitHub Pages build).

    python -m ml.export_web --out frontend/public/models            # all files
    python -m ml.export_web --out frontend/public/models --skip-vision

Writes:
  fashionclip_vision.onnx   FashionCLIP image encoder -> L2-normalised 512-d embedding, MatMul weights int8-quantised (~96 MB)
  u2netp.onnx               background-removal model (copied from rembg's cache, downloading it if needed)
  clip_text.json            precomputed text embeddings: type / pattern / material labels, occasions, buy-next styles
  compat.json + compat.bin  the trained compatibility model (float16 weights) and its threshold
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

FINE_TEMPLATES = ("a photo of a {}", "a product image of a {}")
PATTERN_TEMPLATES = ("a photo of {} clothing", "a {} pattern garment")
MATERIAL_TEMPLATES = ("a photo of {} clothing", "a garment made of {}")


def b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).decode()


class VisionEncoder:
    """pixel_values [B,3,224,224] -> L2-normalised projected image embedding [B,512]."""

    @staticmethod
    def build(clip_model):
        import torch

        class M(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.vision, self.proj = m.vision_model, m.visual_projection

            def forward(self, pixel_values):
                e = self.proj(self.vision(pixel_values=pixel_values).pooler_output)
                return e / e.norm(dim=-1, keepdim=True)

        return M(clip_model).eval()


def export_vision(fc, out: Path, quantize=True):
    import torch

    enc = VisionEncoder.build(fc.model.float().cpu())
    dummy = torch.randn(1, 3, 224, 224)
    fp32 = out / "fashionclip_vision_fp32.onnx"
    torch.onnx.export(enc, (dummy,), str(fp32), input_names=["pixel_values"], output_names=["image_embeds"],
                      dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}}, opset_version=17,
                      dynamo=False)
    target = out / "fashionclip_vision.onnx"
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        # 8-bit weights for the MatMul layers only (per channel): ~96 MB and cosine ~0.99 to the full model on real
        # photos; quantising every op is smaller but drifts much further (min cosine ~0.83-0.93).
        quantize_dynamic(str(fp32), str(target), weight_type=QuantType.QUInt8, per_channel=True,
                         op_types_to_quantize=["MatMul"])
        fp32.unlink()
    else:
        fp32.replace(target)
    print(f"vision encoder: {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return enc


def label_table(fc, labels, templates):
    t = np.stack([fc.embed_texts([tpl.format(l) for tpl in templates]).mean(0) for l in labels])
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def export_text(fc, out: Path):
    from app.services.gaps import STYLES
    from ml.taxonomy import (
        CLOTHING_ASK_BELOW,
        CLOTHING_REJECT_BELOW,
        FINE_LABELS,
        MATERIALS,
        NON_CLOTHING_LABELS,
        OCCASION_PROMPTS,
        OCCASIONS,
        PATTERNS,
    )

    occ = np.stack([fc.embed_texts(OCCASION_PROMPTS[o]).mean(0) for o in OCCASIONS])
    occ /= np.linalg.norm(occ, axis=1, keepdims=True)
    catalog = [(name, fine, color) for name, fine, colors in STYLES for color in colors]
    cat_emb = fc.embed_texts([f"a product image of a {color} {name}" for name, _, color in catalog])
    data = {
        "dim": 512,
        "fine": {"labels": FINE_LABELS, "emb": b64(label_table(fc, FINE_LABELS, FINE_TEMPLATES))},
        # "is this clothing?" check: softmax over fine + these labels (same templates), see ml/taxonomy.py
        "negative": {"labels": NON_CLOTHING_LABELS, "emb": b64(label_table(fc, NON_CLOTHING_LABELS, FINE_TEMPLATES)),
                     "reject_below": CLOTHING_REJECT_BELOW, "ask_below": CLOTHING_ASK_BELOW},
        "pattern": {"labels": PATTERNS, "emb": b64(label_table(fc, PATTERNS, PATTERN_TEMPLATES))},
        "material": {"labels": MATERIALS, "emb": b64(label_table(fc, MATERIALS, MATERIAL_TEMPLATES))},
        "occasion": {"labels": OCCASIONS, "emb": b64(occ)},
        "catalog": {"items": [{"name": n, "fine": f, "color": c} for n, f, c in catalog], "emb": b64(cat_emb)},
    }
    (out / "clip_text.json").write_text(json.dumps(data), encoding="utf8")
    print(f"text embeddings: {len(catalog)} catalog styles, {len(FINE_LABELS)} types")


def export_compat(checkpoint: Path, out: Path):
    from ml.models.compat import PAIRS, load_checkpoint

    model, meta = load_checkpoint(str(checkpoint))
    parts, layout = [], []
    for k in range(len(model.heads)):
        for side in (0, 1):
            seq = model.heads[k][side]
            for name, t in (("w1", seq[0].weight), ("b1", seq[0].bias), ("w2", seq[2].weight), ("b2", seq[2].bias)):
                a = t.detach().cpu().numpy().astype(np.float16)
                layout.append({"head": k, "side": side, "name": name, "shape": list(a.shape)})
                parts.append(a.ravel())
    (out / "compat.bin").write_bytes(np.concatenate(parts).tobytes())
    manifest = {"config": model.config(), "pairs": [list(p) for p in PAIRS], "layout": layout,
                "threshold_p75": meta.get("threshold_p75"), "dtype": "float16"}
    (out / "compat.json").write_text(json.dumps(manifest), encoding="utf8")
    print(f"compat model: {(out / 'compat.bin').stat().st_size / 1e6:.1f} MB, threshold {meta.get('threshold_p75')}")


def export_u2netp(out: Path):
    from rembg.sessions.u2netp import U2netpSession

    shutil.copy2(U2netpSession.download_models(), out / "u2netp.onnx")
    print(f"background model: {(out / 'u2netp.onnx').stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="frontend/public/models")
    ap.add_argument("--checkpoint", default=str(ROOT / "ml" / "checkpoints" / "compat.pt"))
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--skip-text", action="store_true")
    ap.add_argument("--skip-compat", action="store_true")
    ap.add_argument("--no-quantize", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")   # export on CPU in fp32
    from ml.fashionclip import FashionClip

    fc = FashionClip(device="cpu", fp16=False)
    if not a.skip_vision:
        export_vision(fc, out, quantize=not a.no_quantize)
        export_u2netp(out)
    if not a.skip_text:
        export_text(fc, out)
    if not a.skip_compat:
        export_compat(Path(a.checkpoint), out)


if __name__ == "__main__":
    main()
