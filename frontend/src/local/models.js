// Loads the exported models (see ml/export_web.py) and runs them in the browser with ONNX Runtime Web.
//   fashionclip_vision.onnx  image -> 512-d embedding (int8 weights, ~96 MB)
//   u2netp.onnx              background removal (~4.6 MB)
//   clip_text.json           precomputed FashionCLIP text embeddings (labels, occasions, buy-next styles)
//   compat.json + compat.bin the trained compatibility model (float16 weights), scored in plain JavaScript
// Files are kept in the Cache Storage API, so only the first visit downloads them.
import * as ort from "onnxruntime-web/wasm";

// The runtime's .wasm file is bundled with the site by Vite. Several threads need a cross-origin-isolated page
// (COOP/COEP headers, set in vite.config.js and vercel.json); without them it quietly runs on one thread.
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

export const MODEL_URL = (import.meta.env.VITE_MODEL_URL || "/models/").replace(/\/?$/, "/");
const CACHE = "outfit-models-v1";
const listeners = new Set();
const progress = {};

export function onProgress(fn) {
  listeners.add(fn);
  fn({ ...progress });
  return () => listeners.delete(fn);
}
function report(name, loaded, total) {
  progress[name] = { loaded, total };
  listeners.forEach((fn) => fn({ ...progress }));
}

// `version` changes the cache key, so visitors who cached an older copy of a file download the new one.
async function fetchCached(name, version) {
  const url = MODEL_URL + name + (version ? `?v=${version}` : "");
  const cache = "caches" in window ? await caches.open(CACHE).catch(() => null) : null;
  if (cache && version) await cache.delete(MODEL_URL + name).catch(() => {});   // the unversioned old copy
  const hit = cache && (await cache.match(url));
  if (hit) {
    const buf = await hit.arrayBuffer();
    report(name, buf.byteLength, buf.byteLength);
    return buf;
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download ${name} (${res.status}).`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    report(name, loaded, total || loaded);
  }
  const buf = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  report(name, loaded, loaded);
  if (cache) await cache.put(url, new Response(buf, { headers: { "content-type": "application/octet-stream" } })).catch(() => {});
  return buf.buffer;
}

function decodeF32(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

function f16ToF32(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    out[i] = e === 0 ? s * 2 ** -14 * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + f / 1024);
  }
  return out;
}

// ---------------------------------------------------------------- text tables
let textPromise;
export function loadText() {
  textPromise ??= fetchCached("clip_text.json", 2).then((buf) => {   // v2: adds the non-clothing labels
    const d = JSON.parse(new TextDecoder().decode(buf));
    const table = (t) => ({ labels: t.labels, emb: decodeF32(t.emb) });
    return {
      fine: table(d.fine),
      // absent from clip_text.json files exported before the clothing check: the check is then skipped
      negative: d.negative && { ...table(d.negative), rejectBelow: d.negative.reject_below, askBelow: d.negative.ask_below },
      pattern: table(d.pattern), material: table(d.material), occasion: table(d.occasion),
      catalog: { items: d.catalog.items, emb: decodeF32(d.catalog.emb) },
    };
  }).catch((e) => { textPromise = null; throw e; });
  return textPromise;
}

// ---------------------------------------------------------------- compatibility model
let compatPromise;
export function loadCompat() {
  compatPromise ??= Promise.all([fetchCached("compat.json"), fetchCached("compat.bin")]).then(([j, bin]) => {
    const meta = JSON.parse(new TextDecoder().decode(j));
    const all = f16ToF32(new Uint16Array(bin));
    const heads = [];
    let off = 0;
    for (const l of meta.layout) {
      const size = l.shape.reduce((a, b) => a * b, 1);
      ((heads[l.head] ??= [{}, {}])[l.side])[l.name] = { data: all.subarray(off, off + size), shape: l.shape };
      off += size;
    }
    return new CompatModel(meta, heads);
  }).catch((e) => { compatPromise = null; throw e; });
  return compatPromise;
}

export const COARSE_TYPES = ["top", "bottom", "shoes", "outerwear", "allbody"];

class CompatModel {
  constructor(meta, heads) {
    this.heads = heads;
    this.threshold = meta.threshold_p75;                       // raw cosine space
    this.lookup = COARSE_TYPES.map(() => new Array(COARSE_TYPES.length));
    meta.pairs.forEach(([a, b], k) => { this.lookup[a][b] = this.lookup[b][a] = k; });
  }

  // Linear(512->256) -> ReLU -> Linear(256->128) -> L2 normalise. Weights are [out, in] like torch.
  project(x, head, side) {
    const { w1, b1, w2, b2 } = this.heads[head][side];
    const [hid, inn] = w1.shape, [out] = w2.shape;
    const h = new Float32Array(hid);
    for (let o = 0; o < hid; o++) {
      let s = b1.data[o];
      const row = o * inn;
      for (let i = 0; i < inn; i++) s += w1.data[row + i] * x[i];
      h[o] = s > 0 ? s : 0;
    }
    const y = new Float32Array(out);
    let n = 0;
    for (let o = 0; o < out; o++) {
      let s = b2.data[o];
      const row = o * hid;
      for (let i = 0; i < hid; i++) s += w2.data[row + i] * h[i];
      y[o] = s;
      n += s * s;
    }
    n = Math.sqrt(n) || 1;
    for (let o = 0; o < out; o++) y[o] /= n;
    return y;
  }

  // Pairwise matrix in [0,1] (cosine mapped by (s+1)/2), diagonal 1 — same as ModelPairScorer.matrix.
  matrix(items) {
    const n = items.length;
    const typ = items.map((it) => COARSE_TYPES.indexOf(it.coarse_type));
    const cache = new Map();
    const proj = (i, head, side) => {
      const key = `${i}:${head}:${side}`;
      let v = cache.get(key);
      if (!v) { v = this.project(items[i].embedding, head, side); cache.set(key, v); }
      return v;
    };
    const M = Array.from({ length: n }, (_, i) => { const r = new Float32Array(n); r[i] = 1; return r; });
    for (let a = 0; a < n; a++) {
      for (let b = a + 1; b < n; b++) {
        const [lo, hi] = typ[a] > typ[b] ? [b, a] : [a, b];
        const head = this.lookup[typ[a]][typ[b]];
        const p = proj(lo, head, 0), q = proj(hi, head, 1);
        let s = 0;
        for (let k = 0; k < p.length; k++) s += p[k] * q[k];
        M[a][b] = M[b][a] = (s + 1) / 2;
      }
    }
    return M;
  }

  mappedThreshold() {
    return this.threshold == null ? null : (this.threshold + 1) / 2;
  }
}

// ---------------------------------------------------------------- image models
let visionPromise, u2netPromise;
const sessionFrom = (name) => fetchCached(name).then((buf) => ort.InferenceSession.create(buf, { executionProviders: ["wasm"] }));

export function loadVision() {
  visionPromise ??= sessionFrom("fashionclip_vision.onnx").catch((e) => { visionPromise = null; throw e; });
  return visionPromise;
}
export function loadU2net() {
  u2netPromise ??= sessionFrom("u2netp.onnx").catch((e) => { u2netPromise = null; throw e; });
  return u2netPromise;
}

export async function runSession(session, data, dims) {
  const out = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", data, dims) });
  return out[session.outputNames[0]].data;
}

// Everything the app needs, in parallel (used to show one "downloading models" bar).
export const loadAll = () => Promise.all([loadVision(), loadU2net(), loadText(), loadCompat()]);
