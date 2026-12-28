# In-browser version (free, always-on hosting)

Live: https://ai-outfit-maker-lac.vercel.app (models hosted at https://huggingface.co/Ameykushare/outfit-maker-models)

The normal app needs the Python backend (FastAPI + PyTorch, about 2 GB of RAM), so it cannot run on free static
hosting. The in-browser version runs the same models **inside the visitor's browser** with
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), so the site is just static files and can be hosted
on Vercel for free.

| | Server version | In-browser version |
|---|---|---|
| Models run on | the backend (PyTorch) | the visitor's device (ONNX Runtime Web, WebAssembly) |
| Wardrobe stored in | SQLite / Postgres | the visitor's own browser (IndexedDB) |
| Hosting | needs a server that stays on | any static host (Vercel, GitHub Pages) |
| First visit | instant | one ~110 MB model download, cached afterwards |

## What changed to make it work

- `ml/export_web.py` exports the models:
  - **FashionCLIP image encoder → ONNX, int8 weights.** Only the MatMul layers are quantised (per channel), which
    takes the file from ~350 MB to 96 MB. On the real 59-item wardrobe the embeddings keep a cosine similarity of
    0.99 with the full PyTorch model.
  - **u2netp** (background removal) is copied from rembg as is.
  - **Text side of FashionCLIP is precomputed.** Every label, occasion prompt and shopping style is embedded once,
    so the browser never needs the text model.
  - **Compatibility model → float16 weights in a binary file.** The browser runs it in plain JavaScript; it is
    two small matrix multiplications per item.
- `frontend/src/local/` is a port of the backend:
  - `pipeline.js`: background removal, crop, pad, embedding, zero-shot tags, LAB k-means colours.
  - `engine.js`: outfit generation, occasion and weather rules, taste vector, buy-next.
  - `store.js`: IndexedDB storage.
  - `api.js`: answers the same REST paths in the browser, so the React pages did not change.
- Image resizing copies Pillow's Lanczos filter. The browser's own canvas scaling changed some background-removal
  masks by ~10% of the pixels, because u2netp is sensitive to how its input is scaled.
- The site is served with `Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` headers. This makes the
  page "cross-origin isolated", so ONNX Runtime can use 4 threads (background removal 3.2 s → 1.5 s).

## Checked against the Python app (59 real photos)

| Check | Result |
|---|---|
| Image embedding cosine (browser vs Python) | min 0.983, mean 0.990 |
| Clothing type (auto-tagged items) | 53/53 match what the Python app predicts today |
| Main colour | 56/57 |
| Pairwise compatibility scores | identical to 4 decimals |
| Top-6 outfits, 4 occasions × 3 weather cases | 12/12 identical |
| Buy-next picks per category | identical |
| Time per photo (laptop, 4 threads) | about 2 s |

## Run it locally

```bash
python -m ml.export_web --out frontend/public/models   # once; needs ml/checkpoints/compat.pt
cd frontend
npm install
npm run dev:web                                          # http://localhost:5173
```

## Deploy for free

1. **Host the model files on Hugging Face** (a model repo is free and serves files with CORS):
   ```bash
   hf auth login                                   # paste your own write token in the terminal
   python deploy/push_models.py YOUR_HF_NAME/outfit-maker-models
   ```
2. **Create the site on Vercel:** import the GitHub repo and set:
   - Root Directory: `frontend`
   - Environment variable `VITE_MODEL_URL` = `https://huggingface.co/YOUR_HF_NAME/outfit-maker-models/resolve/main/`

   `frontend/vercel.json` already sets the build command (`npm run build:web`) and the headers.
3. Every push to `main` redeploys automatically.

## Limits (worth saying in an interview)

- **First visit downloads ~110 MB.** After that the models load from the browser cache.
- **Speed depends on the device.** Older phones take several seconds per photo. Safari does not support
  `credentialless` isolation, so there it runs on one thread (slower, but it still works).
- **Data stays in one browser.** It is private, but clearing site data deletes the wardrobe, and it does not sync
  between devices.
- **int8 model, small drift.** The quantised model is very close but not identical: 0.99 cosine, and a few
  borderline tags (e.g. shirt vs t-shirt at 51/49) can flip.
