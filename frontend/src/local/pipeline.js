// Photo in, tags out — the browser port of backend/app/services/tagging.py + imaging.py and ml/color.py:
// remove the background (u2netp), crop and pad to a white square, embed with FashionCLIP, zero-shot tag
// type / pattern / material, and find the main colors with k-means in LAB space.
import { loadText, loadU2net, loadVision, runSession } from "./models.js";

export const FINE_TO_COARSE = {
  "t-shirt": "top", shirt: "top", hoodie: "top", sweater: "top",
  jacket: "outerwear", coat: "outerwear", "track jacket": "outerwear",
  jeans: "bottom", trousers: "bottom", "track pants": "bottom", shorts: "bottom", skirt: "bottom",
  dress: "allbody", sneakers: "shoes", "formal shoes": "shoes", sandals: "shoes", boots: "shoes",
};
const WOMENSWEAR_ONLY = new Set(["dress", "skirt"]);
const SPORT_LABELS = new Set(["track pants", "track jacket"]);
const SPORT_MIN_CONFIDENCE = 0.9;

export const NAMED_COLORS = {
  black: [20, 20, 20], white: [245, 245, 245], grey: [128, 128, 128], beige: [222, 204, 170], brown: [110, 70, 40],
  red: [200, 30, 40], orange: [235, 130, 30], yellow: [240, 210, 50], green: [50, 140, 70], blue: [50, 100, 200],
  navy: [25, 40, 90], "light blue": [150, 180, 215], teal: [0, 128, 128], maroon: [110, 25, 40],
  purple: [120, 60, 150], pink: [240, 150, 180],
};

const WORK_MAX = 1024;      // long side the photo is scaled to before processing (phone photos are 4000+ px)
const SIZE = 224;           // model input
const DISPLAY_SIZE = 640;   // background-removed photo shown in the app
const CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD = [0.26862954, 0.26130258, 0.27577711];
const U2_MEAN = [0.485, 0.456, 0.406];
const U2_STD = [0.229, 0.224, 0.225];

// ---------------------------------------------------------------- colors
function srgbToLab(r, g, b) {
  const lin = (c) => { c /= 255; return c > 0.04045 ? ((c + 0.055) / 1.055) ** 2.4 : c / 12.92; };
  const R = lin(r), G = lin(g), B = lin(b);
  const x = (0.4124564 * R + 0.3575761 * G + 0.1804375 * B) / 0.95047;
  const y = 0.2126729 * R + 0.7151522 * G + 0.072175 * B;
  const z = (0.0193339 * R + 0.119192 * G + 0.9503041 * B) / 1.08883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x), fy = f(y), fz = f(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}
const NAMED_LAB = Object.entries(NAMED_COLORS).map(([n, rgb]) => [n, srgbToLab(...rgb)]);
const dist2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;

export function nearestNamedColor(rgb) {
  const lab = srgbToLab(...rgb);
  let best = null, bd = Infinity;
  for (const [n, l] of NAMED_LAB) { const d = dist2(lab, l); if (d < bd) { bd = d; best = n; } }
  return best;
}

function rng(seed) { // mulberry32: a small deterministic random generator so colors are repeatable
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sample(n, k, rand) {
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = 0; i < k; i++) { const j = i + Math.floor(rand() * (n - i)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  return idx.slice(0, k);
}

// pixels: flat [r,g,b,...] of foreground pixels. -> [{rgb, fraction}] largest first (dominant_colors, k=3).
export function dominantColors(pixels, k = 3, maxPixels = 4000) {
  let n = pixels.length / 3;
  if (n === 0) return [{ rgb: [128, 128, 128], fraction: 1 }];
  const rand = rng(0);
  let px = [];
  const pick = n > maxPixels ? sample(n, maxPixels, rand) : Array.from({ length: n }, (_, i) => i);
  for (const i of pick) px.push([pixels[3 * i], pixels[3 * i + 1], pixels[3 * i + 2]]);
  n = px.length;
  const lab = px.map((p) => srgbToLab(...p));
  k = Math.min(k, n);
  let centers = sample(n, k, rand).map((i) => [...lab[i]]);
  let labels = new Int32Array(n);
  const assign = () => {
    for (let i = 0; i < n; i++) {
      let bi = 0, bd = Infinity;
      for (let c = 0; c < k; c++) { const d = dist2(lab[i], centers[c]); if (d < bd) { bd = d; bi = c; } }
      labels[i] = bi;
    }
  };
  for (let it = 0; it < 20; it++) {
    assign();
    const sum = centers.map(() => [0, 0, 0, 0]);
    for (let i = 0; i < n; i++) { const s = sum[labels[i]]; s[0] += lab[i][0]; s[1] += lab[i][1]; s[2] += lab[i][2]; s[3]++; }
    const next = sum.map((s, c) => (s[3] ? [s[0] / s[3], s[1] / s[3], s[2] / s[3]] : centers[c]));
    const moved = next.some((c, i) => dist2(c, centers[i]) > 1e-10);
    centers = next;
    if (!moved) break;
  }
  assign();
  const out = [];
  for (let c = 0; c < k; c++) {
    let r = 0, g = 0, b = 0, m = 0;
    for (let i = 0; i < n; i++) if (labels[i] === c) { r += px[i][0]; g += px[i][1]; b += px[i][2]; m++; }
    if (m) out.push({ rgb: [Math.trunc(r / m), Math.trunc(g / m), Math.trunc(b / m)], fraction: m / n });
  }
  return out.sort((a, b) => b.fraction - a.fraction);
}

// ---------------------------------------------------------------- pixels + Lanczos resize
// Images are { w, h, c, data } with c = 3 (RGB) or 1 (mask), 8-bit. The resize copies Pillow's LANCZOS filter
// (separable, horizontal pass first, rounded to 8 bits in between): u2netp is sensitive to how its input was
// scaled, and the browser's own canvas scaling changed some masks by ~10% of the pixels.
const img = (w, h, c) => ({ w, h, c, data: new Uint8ClampedArray(w * h * c) });
const sinc = (x) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));
const lanczos = (x) => (x > -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0);

function coeffs(inSize, outSize) {
  const scale = inSize / outSize, fscale = Math.max(scale, 1), support = 3 * fscale;
  const out = [];
  for (let i = 0; i < outSize; i++) {
    const center = (i + 0.5) * scale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize);
    const k = [];
    let sum = 0;
    for (let x = xmin; x < xmax; x++) { const w = lanczos((x - center + 0.5) / fscale); k.push(w); sum += w; }
    out.push({ xmin, k: k.map((w) => (sum ? w / sum : 0)) });
  }
  return out;
}

function resize(src, w, h) {
  if (src.w === w && src.h === h) return src;
  const { c } = src;
  let cur = src;
  if (src.w !== w) {
    const cf = coeffs(src.w, w), out = img(w, src.h, c);
    for (let y = 0; y < src.h; y++) for (let x = 0; x < w; x++) {
      const { xmin, k } = cf[x];
      for (let ch = 0; ch < c; ch++) {
        let s = 0;
        for (let j = 0; j < k.length; j++) s += k[j] * src.data[(y * src.w + xmin + j) * c + ch];
        out.data[(y * w + x) * c + ch] = Math.round(s);
      }
    }
    cur = out;
  }
  if (cur.h !== h) {
    const cf = coeffs(cur.h, h), out = img(w, h, c);
    for (let y = 0; y < h; y++) {
      const { xmin, k } = cf[y];
      for (let x = 0; x < w; x++) for (let ch = 0; ch < c; ch++) {
        let s = 0;
        for (let j = 0; j < k.length; j++) s += k[j] * cur.data[((xmin + j) * w + x) * c + ch];
        out.data[(y * w + x) * c + ch] = Math.round(s);
      }
    }
    cur = out;
  }
  return cur;
}

export async function loadPhoto(file) {
  let bmp;
  try {
    bmp = await createImageBitmap(file, { imageOrientation: "from-image" });   // respects the phone's EXIF rotation
  } catch {
    throw new Error("could not read that file as an image");
  }
  const cv = document.createElement("canvas");
  cv.width = bmp.width; cv.height = bmp.height;
  const ctx = cv.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  bmp.close?.();
  const rgba = ctx.getImageData(0, 0, cv.width, cv.height).data;
  const out = img(cv.width, cv.height, 3);
  for (let i = 0, n = cv.width * cv.height; i < n; i++) {
    out.data[3 * i] = rgba[4 * i]; out.data[3 * i + 1] = rgba[4 * i + 1]; out.data[3 * i + 2] = rgba[4 * i + 2];
  }
  const scale = Math.min(1, WORK_MAX / Math.max(out.w, out.h));     // phone photos: work at most 1024 px wide
  return scale < 1 ? resize(out, Math.max(1, Math.round(out.w * scale)), Math.max(1, Math.round(out.h * scale))) : out;
}

function toCanvas(im) {
  const cv = document.createElement("canvas");
  cv.width = im.w; cv.height = im.h;
  const ctx = cv.getContext("2d");
  const d = ctx.createImageData(im.w, im.h);
  for (let i = 0, n = im.w * im.h; i < n; i++) {
    d.data[4 * i] = im.data[3 * i]; d.data[4 * i + 1] = im.data[3 * i + 1]; d.data[4 * i + 2] = im.data[3 * i + 2];
    d.data[4 * i + 3] = 255;
  }
  ctx.putImageData(d, 0, 0);
  return cv;
}

// ---------------------------------------------------------------- background removal
// rembg's u2netp recipe: 320x320 Lanczos, divide by the max pixel, ImageNet mean/std; min-max the first output,
// x255 to 8 bits, Lanczos back to the photo size, keep pixels > 128.
export async function u2netMask(photo) {
  const session = await loadU2net();
  const S = 320;
  const px = resize(photo, S, S).data;
  let max = 1e-6;
  for (let i = 0; i < px.length; i++) max = Math.max(max, px[i]);
  const input = new Float32Array(3 * S * S);
  for (let i = 0; i < S * S; i++)
    for (let c = 0; c < 3; c++) input[c * S * S + i] = (px[3 * i + c] / max - U2_MEAN[c]) / U2_STD[c];
  const pred = await runSession(session, input, [1, 3, S, S]);
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < S * S; i++) { lo = Math.min(lo, pred[i]); hi = Math.max(hi, pred[i]); }
  const small = img(S, S, 1);
  for (let i = 0; i < S * S; i++) small.data[i] = Math.trunc(((pred[i] - lo) / (hi - lo || 1)) * 255);
  const big = resize(small, photo.w, photo.h).data;
  const mask = new Uint8Array(photo.w * photo.h);
  for (let i = 0; i < mask.length; i++) mask[i] = big[i] > 128 ? 1 : 0;
  return mask;
}

// Fallback for plain backgrounds: pixels that differ from the median border color are foreground.
function borderMask(photo) {
  const W = photo.w, H = photo.h, d = photo.data;
  const b = Math.max(1, Math.round((Math.min(W, H) * 8) / 256));
  const ch = [[], [], []];
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    if (y < b || y >= H - b || x < b || x >= W - b) for (let c = 0; c < 3; c++) ch[c].push(d[3 * (y * W + x) + c]);
  }
  const med = ch.map((v) => v.sort((p, q) => p - q)[v.length >> 1]);
  const bg = srgbToLab(...med);
  const mask = new Uint8Array(W * H);
  let on = 0;
  for (let i = 0; i < W * H; i++) {
    if (Math.sqrt(dist2(srgbToLab(d[3 * i], d[3 * i + 1], d[3 * i + 2]), bg)) > 12) { mask[i] = 1; on++; }
  }
  if (on / mask.length < 0.01 || on / mask.length > 0.97) mask.fill(1);
  return mask;
}

// -> { clean: 224x224 RGB on white, fg: flat foreground RGB pixels, display: 640x640 RGB with a margin }
export async function preprocess(photo) {
  const W = photo.w, H = photo.h, src = photo.data;
  let mask = null;
  try { mask = await u2netMask(photo); } catch (e) { console.warn("background removal failed", e); }
  const frac = (m) => m.reduce((s, v) => s + v, 0) / m.length;
  if (!mask || frac(mask) < 0.01) mask = borderMask(photo);
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (mask[y * W + x]) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) { mask.fill(1); x0 = 0; y0 = 0; x1 = W - 1; y1 = H - 1; }
  const w = x1 - x0 + 1, h = y1 - y0 + 1, side = Math.max(w, h);
  const pad = Math.trunc(side * 0.06), fs = side + 2 * pad;
  const sq = img(side, side, 3), framed = img(fs, fs, 3);
  sq.data.fill(255); framed.data.fill(255);
  const ox = (side - w) >> 1, oy = (side - h) >> 1;
  const fg = [];
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    if (!mask[i]) continue;
    const r = src[3 * i], g = src[3 * i + 1], b = src[3 * i + 2];
    fg.push(r, g, b);
    const sx = x - x0 + ox, sy = y - y0 + oy;
    const o = 3 * (sy * side + sx), f = 3 * ((sy + pad) * fs + sx + pad);
    sq.data[o] = framed.data[f] = r; sq.data[o + 1] = framed.data[f + 1] = g; sq.data[o + 2] = framed.data[f + 2] = b;
  }
  return { clean: resize(sq, SIZE, SIZE), fg, display: resize(framed, DISPLAY_SIZE, DISPLAY_SIZE) };
}

// ---------------------------------------------------------------- FashionCLIP
async function embed(clean) {
  const session = await loadVision();
  const px = clean.data;
  const input = new Float32Array(3 * SIZE * SIZE);
  for (let i = 0; i < SIZE * SIZE; i++)
    for (let c = 0; c < 3; c++) input[c * SIZE * SIZE + i] = (px[3 * i + c] / 255 - CLIP_MEAN[c]) / CLIP_STD[c];
  return Float32Array.from(await runSession(session, input, [1, 3, SIZE, SIZE]));   // already L2-normalised
}

// Softmax over 100 * cosine(image, label text) for the given labels (rows of a precomputed table).
function zeroShot(emb, table, labels = table.labels) {
  const logits = labels.map((l) => {
    const r = table.labels.indexOf(l) * 512;
    let s = 0;
    for (let k = 0; k < 512; k++) s += table.emb[r + k] * emb[k];
    return 100 * s;
  });
  const m = Math.max(...logits);
  const e = logits.map((z) => Math.exp(z - m));
  const sum = e.reduce((a, b) => a + b, 0);
  const p = e.map((v) => v / sum);
  const i = p.indexOf(Math.max(...p));
  return { label: labels[i], conf: p[i], probs: p };
}

// Zero-shot over the clothing labels AND the non-clothing ones; returns the summed probability of the clothing
// labels. Without the negatives softmax must pick some clothing label, so a photo of a cat became "jacket".
function clothingProb(emb, text) {
  const n = text.fine.labels.length;
  const both = { labels: [...text.fine.labels, ...text.negative.labels], emb: new Float32Array(text.fine.emb.length + text.negative.emb.length) };
  both.emb.set(text.fine.emb);
  both.emb.set(text.negative.emb, text.fine.emb.length);
  return zeroShot(emb, both).probs.slice(0, n).reduce((a, b) => a + b, 0);
}

export class NotClothing extends Error {
  constructor(prob, sure) {
    super(sure ? "This doesn't look like a clothing item. If it is, pick its type and upload it again."
      : "Not sure this photo shows a clothing item.");
    this.code = sure ? "not_clothing" : "unsure";
    this.prob = prob;
  }
}

export function toJpeg(im, quality = 0.9) {
  return new Promise((resolve) => toCanvas(im).toBlob(resolve, "image/jpeg", quality));
}

// The whole upload pipeline. `typeHint` overrides the predicted type (and skips the clothing check); menswear is
// never tagged dress/skirt. Throws NotClothing for photos that don't look like clothing, unless `confirmed`
// and only borderline.
export async function tagPhoto(file, typeHint, wear, confirmed = false) {
  if (typeHint && !(typeHint in FINE_TO_COARSE)) throw new Error(`unknown type '${typeHint}'`);
  const [photo, text] = await Promise.all([loadPhoto(file), loadText()]);
  const { clean, fg, display } = await preprocess(photo);
  const emb = await embed(clean);
  if (!typeHint && text.negative) {
    const prob = clothingProb(emb, text);
    if (prob < text.negative.rejectBelow) throw new NotClothing(prob, true);
    if (prob < text.negative.askBelow && !confirmed) throw new NotClothing(prob, false);
  }
  const labels = text.fine.labels.filter((l) => !(wear === "menswear" && WOMENSWEAR_ONLY.has(l)));
  let { label: fine, conf, probs } = zeroShot(emb, text.fine, labels);
  if (SPORT_LABELS.has(fine) && conf < SPORT_MIN_CONFIDENCE) {
    // zero-shot confuses ordinary trousers/jackets with track wear: only accept a sport tag when very sure
    let k = -1;
    labels.forEach((l, i) => { if (!SPORT_LABELS.has(l) && (k < 0 || probs[i] > probs[k])) k = i; });
    fine = labels[k]; conf = probs[k];
  }
  if (typeHint) { fine = typeHint; conf = 1; }
  const colors = dominantColors(fg, 3).map(({ rgb, fraction }) => ({
    name: nearestNamedColor(rgb), rgb, fraction: Math.round(fraction * 1000) / 1000,
  }));
  return {
    fine_type: fine, coarse_type: FINE_TO_COARSE[fine], type_confidence: conf,
    pattern: zeroShot(emb, text.pattern).label, material: zeroShot(emb, text.material).label,
    colors, embedding: emb, image: await toJpeg(display),
  };
}
