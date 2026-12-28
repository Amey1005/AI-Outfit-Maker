"""Upload the browser models (made by `python -m ml.export_web`) to a public Hugging Face model repo.

    hf auth login                                   # once; paste your own write token there, never in a chat
    python deploy/push_models.py YOUR_HF_NAME/outfit-maker-models

The website then loads them from https://huggingface.co/YOUR_HF_NAME/outfit-maker-models/resolve/main/
(set that as VITE_MODEL_URL on Vercel). Model repos are free and are served with CORS, so any site can fetch them.
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

FILES = ["fashionclip_vision.onnx", "u2netp.onnx", "clip_text.json", "compat.json", "compat.bin"]
CARD = """---
license: mit
tags: [onnx, fashion, clip, onnxruntime-web]
---
# Outfit Maker browser models

Files loaded by the in-browser version of [AI-Outfit-Maker](https://github.com/Amey1005/AI-Outfit-Maker):

- `fashionclip_vision.onnx` - FashionCLIP (patrickjohncyh/fashion-clip) image encoder, MatMul weights int8-quantised
- `u2netp.onnx` - U2-Net-p background removal (from rembg)
- `clip_text.json` - precomputed FashionCLIP text embeddings for labels, occasions and shopping styles
- `compat.json` + `compat.bin` - the type-aware outfit compatibility model trained on Polyvore Outfits (float16)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", help="e.g. yourname/outfit-maker-models")
    ap.add_argument("--dir", default="frontend/public/models")
    a = ap.parse_args()
    folder = Path(a.dir)
    missing = [f for f in FILES if not (folder / f).exists()]
    if missing:
        raise SystemExit(f"missing {missing} in {folder}; run `python -m ml.export_web` first")
    api = HfApi()
    api.create_repo(a.repo, repo_type="model", exist_ok=True)
    (folder / "README.md").write_text(CARD, encoding="utf8")
    api.upload_folder(repo_id=a.repo, repo_type="model", folder_path=str(folder), allow_patterns=FILES + ["README.md"],
                      commit_message="Upload Outfit Maker browser models")
    print(f"done. VITE_MODEL_URL=https://huggingface.co/{a.repo}/resolve/main/")


if __name__ == "__main__":
    main()
