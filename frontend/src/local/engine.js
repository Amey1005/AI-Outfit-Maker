// Outfit ranking, occasion + weather rules, taste vector and buy-next analysis — the browser port of
// backend/app/services/{recommender,weather,personalization,gaps}.py. Items here are plain objects with
// fine_type, coarse_type, material, wear, colors and a Float32Array embedding.
import { COARSE_TYPES } from "./models.js";
import { FINE_TO_COARSE } from "./pipeline.js";

export const OCCASIONS = ["college", "party", "formal", "gym"];
const TEMPLATES = [
  ["top", "bottom", "shoes"], ["top", "bottom", "shoes", "outerwear"],
  ["allbody", "shoes"], ["allbody", "shoes", "outerwear"],
];
const OCCASION_WEIGHT = 0.5, PERSONAL_WEIGHT = 0.3, DISCOURAGED_PENALTY = 0.3;
const OCCASION_ALLOWED = { gym: new Set(["t-shirt", "hoodie", "sweater", "track jacket", "track pants", "shorts", "sneakers"]) };
const OCCASION_BANNED = {
  college: new Set(), party: new Set(["track jacket", "track pants"]),
  formal: new Set(["hoodie", "track jacket", "track pants", "shorts", "sandals"]),
};
const OCCASION_DISCOURAGED = { formal: new Set(["t-shirt", "sneakers"]) };
const occasionAllows = (fine, occ) => (OCCASION_ALLOWED[occ] ? OCCASION_ALLOWED[occ].has(fine) : !OCCASION_BANNED[occ]?.has(fine));

// ---------------------------------------------------------------- weather (Open-Meteo, no API key)
const WARM = ["jacket", "coat", "hoodie", "sweater", "track jacket"];
const RULES = {
  hot_above_c: 28, cold_below_c: 15, hot_banned_fine: new Set(WARM), cold_banned_fine: new Set(["shorts", "sandals"]),
  cold_required_fine: new Set(WARM), rain_banned_fine: new Set(["sandals"]), rain_banned_material: new Set(["suede", "canvas"]),
};
const RAIN_CODES = new Set([...Array.from({ length: 17 }, (_, i) => 51 + i), 80, 81, 82, 95, 96, 99]);
const weatherCache = new Map();

export async function fetchWeather(lat, lon) {
  const key = `${lat.toFixed(2)},${lon.toFixed(2)}`;
  const hit = weatherCache.get(key);
  if (hit && Date.now() - hit.t < 30 * 60 * 1000) return hit.data;
  try {
    const url = `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}&current=temperature_2m,precipitation,weathercode`;
    const r = await fetch(url, { signal: AbortSignal.timeout(5000) });
    if (!r.ok) return null;
    const cur = (await r.json()).current;
    const data = { temp_c: Number(cur.temperature_2m), rain: Number(cur.precipitation || 0) > 0.1 || RAIN_CODES.has(Number(cur.weathercode || 0)) };
    weatherCache.set(key, { t: Date.now(), data });
    return data;
  } catch {
    return null;
  }
}

export function condition(w) {
  if (!w) return "unknown";
  const parts = [w.temp_c > RULES.hot_above_c ? "hot" : w.temp_c < RULES.cold_below_c ? "cold" : "mild"];
  if (w.rain) parts.push("rain");
  return parts.join("+");
}

function outfitAllowed(items, w, requireLayer) {
  if (!w) return true;
  const fines = new Set(items.map((i) => i.fine_type)), mats = new Set(items.map((i) => i.material));
  const any = (set, s) => [...set].some((x) => s.has(x));
  if (w.temp_c > RULES.hot_above_c && (any(fines, RULES.hot_banned_fine) || mats.has("knit"))) return false;
  if (w.temp_c < RULES.cold_below_c && (any(fines, RULES.cold_banned_fine) || (requireLayer && !any(fines, RULES.cold_required_fine)))) return false;
  if (w.rain && (any(fines, RULES.rain_banned_fine) || any(mats, RULES.rain_banned_material))) return false;
  return true;
}

// ---------------------------------------------------------------- vectors
const dot = (a, b) => { let s = 0; for (let k = 0; k < a.length; k++) s += a[k] * b[k]; return s; };
const norm = (a) => Math.sqrt(dot(a, a));
function meanEmb(items, combo) {
  const m = new Float32Array(512);
  for (const i of combo) { const e = items[i].embedding; for (let k = 0; k < 512; k++) m[k] += e[k]; }
  for (let k = 0; k < 512; k++) m[k] /= combo.length;
  return m;
}

// Taste vector: p += 0.15 * mean(outfit) on like, -= on dislike; norm capped at 1.
export function updatePref(pref, embs, liked, step = 0.15) {
  const mean = new Float32Array(512);
  for (const e of embs) for (let k = 0; k < 512; k++) mean[k] += e[k] / embs.length;
  const n = Math.max(norm(mean), 1e-8);
  const p = pref ? Float32Array.from(pref) : new Float32Array(512);
  for (let k = 0; k < 512; k++) p[k] += ((liked ? step : -step) * mean[k]) / n;
  const pn = norm(p);
  if (pn > 1) for (let k = 0; k < 512; k++) p[k] /= pn;
  return p;
}

// ---------------------------------------------------------------- candidate generation
function product(lists) {
  let out = [[]];
  for (const l of lists) { const next = []; for (const c of out) for (const x of l) next.push([...c, x]); out = next; }
  return out;
}

// -> [{combos, base}] per template; base = mean pairwise score. `force` keeps only outfits containing that item.
export function generate(items, M, allowed = null, force = null) {
  const pool = allowed ?? items.map((_, i) => i);
  const by = Object.fromEntries(COARSE_TYPES.map((c) => [c, pool.filter((i) => items[i].coarse_type === c)]));
  const out = [];
  for (const tpl of TEMPLATES) {
    const lists = tpl.map((c) => by[c]);
    if (force != null) {
      const at = tpl.indexOf(items[force].coarse_type);
      if (at < 0) continue;
      lists[at] = [force];
    }
    if (lists.some((l) => !l.length)) continue;
    const combos = product(lists);
    const base = combos.map((c) => {
      let s = 0, n = 0;
      for (let x = 0; x < c.length; x++) for (let y = x + 1; y < c.length; y++) { s += M[c[x]][c[y]]; n++; }
      return s / n;
    });
    out.push({ combos, base });
  }
  return out;
}

function occasionProb(text, outfitMean, occasion) {
  const t = text.occasion, n = norm(outfitMean) || 1;
  const z = t.labels.map((_, r) => { let s = 0; for (let k = 0; k < 512; k++) s += t.emb[r * 512 + k] * outfitMean[k]; return (100 * s) / n; });
  const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), sum = e.reduce((a, b) => a + b, 0);
  return e[t.labels.indexOf(occasion)] / sum;
}

function rank(items, M, occasion, weather, pref, text, allowed, requireLayer) {
  const disc = OCCASION_DISCOURAGED[occasion] || new Set();
  const prefNorm = pref ? norm(pref) : 0;
  const rows = [];
  for (const { combos, base } of generate(items, M, allowed)) {
    combos.forEach((c, j) => {
      const its = c.map((i) => items[i]);
      if (!outfitAllowed(its, weather, requireLayer)) return;
      if (its.some((i) => i.wear === "menswear") && its.some((i) => i.wear === "womenswear")) return;
      const mean = meanEmb(items, c);
      const occ = occasionProb(text, mean, occasion);
      const pers = prefNorm > 0 ? dot(mean, pref) / (norm(mean) * prefNorm + 1e-8) : 0;
      const d = its.filter((i) => disc.has(i.fine_type)).length / its.length;
      rows.push({ final: base[j] + OCCASION_WEIGHT * occ + PERSONAL_WEIGHT * pers - DISCOURAGED_PENALTY * d, combo: c, base: base[j], occ, pers });
    });
  }
  return rows.sort((a, b) => b.final - a.final);
}

const SLOT_NAMES = { top: "tops", bottom: "bottoms", shoes: "shoes", outerwear: "layers", allbody: "one-pieces" };

function missingNote(items, allowed, occasion) {
  const have = new Set(allowed.map((k) => items[k].coarse_type));
  if (["top", "bottom", "shoes"].every((c) => have.has(c)) || (have.has("allbody") && have.has("shoes"))) return null;
  const missing = ["top", "bottom", "shoes"].filter((c) => !have.has(c));
  let hint = "";
  if (OCCASION_ALLOWED[occasion]) {
    const ok = [...OCCASION_ALLOWED[occasion]].filter((f) => missing.includes(FINE_TO_COARSE[f])).sort();
    if (ok.length) hint = ` (for example ${ok.join(", ")})`;
  }
  return `Your wardrobe has no ${occasion}-suitable ${missing.map((c) => SLOT_NAMES[c]).join(" or ")}${hint}. ` +
    "Add some, or fix an item's type on the Wardrobe page if it was tagged wrongly.";
}

// -> { outfits: [{items: [index...], score, compatibility, occasion, taste}], notes }
export function suggest(items, M, occasion, weather, pref, text, topK = 10, maxRepeat = 2) {
  if (!OCCASIONS.includes(occasion)) throw new Error(`occasion must be one of ${OCCASIONS.join(", ")}`);
  const allowed = items.map((it, k) => (occasionAllows(it.fine_type, occasion) ? k : -1)).filter((k) => k >= 0);
  const notes = [];
  let rows = rank(items, M, occasion, weather, pref, text, allowed, true);
  if (!rows.length && weather && weather.temp_c < RULES.cold_below_c) {
    rows = rank(items, M, occasion, weather, pref, text, allowed, false);
    if (rows.length) notes.push(`It is cold, but you have no warm layer that suits ${occasion} ` +
      "(a hoodie, sweater or track jacket). Wear something warm over these.");
  }
  if (!rows.length) notes.push(missingNote(items, allowed, occasion) ||
    "No outfit passes the weather rules with this wardrobe - try adding layers or other items.");
  // the diversity cap only applies where there is a choice (slots with 3+ suitable items)
  const perSlot = {};
  for (const k of allowed) perSlot[items[k].coarse_type] = (perSlot[items[k].coarse_type] || 0) + 1;
  const capped = new Set(allowed.filter((k) => perSlot[items[k].coarse_type] >= 3));
  const used = {}, out = [];
  for (const r of rows) {
    if (r.combo.some((i) => capped.has(i) && (used[i] || 0) >= maxRepeat)) continue;
    for (const i of r.combo) used[i] = (used[i] || 0) + 1;
    out.push({ items: r.combo, score: r.final, compatibility: r.base, occasion: r.occ, taste: r.pers });
    if (out.length === topK) break;
  }
  return { outfits: out, notes };
}

export function matchesFor(items, M, index, limit = 8) {
  const me = items[index];
  return items.map((it, j) => ({ j, score: M[index][j] }))
    .filter(({ j }) => j !== index && items[j].coarse_type !== me.coarse_type)
    .sort((a, b) => b.score - a.score).slice(0, limit);
}

// ---------------------------------------------------------------- buy next
const WOMENSWEAR_STYLES = new Set(["dress", "midi skirt", "blouse", "crop top", "heels", "ballet flats"]);
const CATEGORY_ORDER = ["top", "bottom", "outerwear", "shoes", "allbody"];
const CATEGORY_LABEL = { top: "Tops", bottom: "Bottoms", outerwear: "Jackets & layers", shoes: "Shoes", allbody: "One-pieces" };

function shopUrl(color, name, style) {
  const who = { menswear: " men", womenswear: " women" }[style] || "";
  return "https://www.google.com/search?tbm=shop&q=" + encodeURIComponent(`${color} ${name}${who}`).replace(/%20/g, "+");
}

export function wardrobeGaps(items, compat, text, style = "all", perCategory = 3, top = 5) {
  const n = items.length;
  const owned = Object.fromEntries(COARSE_TYPES.map((c) => [c, items.filter((i) => i.coarse_type === c).length]));
  const wanted = (c) => (style === "menswear" ? !WOMENSWEAR_STYLES.has(c.style)
    : style === "womenswear" ? true : !WOMENSWEAR_STYLES.has(c.style) || owned.allbody > 0);
  const catalog = text.catalog.items.map((c, k) => ({
    style: c.name, color_name: c.color, fine_type: c.fine, coarse_type: FINE_TO_COARSE[c.fine], material: "cotton",
    wear: "unisex", embedding: text.catalog.emb.subarray(k * 512, (k + 1) * 512),
  })).filter(wanted);
  const everything = [...items, ...catalog];
  const M = compat.matrix(everything);
  const wardrobe = items.map((_, i) => i);
  let thr = compat.mappedThreshold();
  if (thr == null) {
    const own = generate(items, M).flatMap((g) => g.base).sort((a, b) => a - b);
    thr = own.length ? own[Math.floor(0.75 * (own.length - 1))] : 0.5;
  }
  const scored = catalog.map((c, k) => {
    const unlocked = generate(everything, M, [...wardrobe, n + k], n + k)
      .reduce((s, g) => s + g.base.filter((b) => b > thr).length, 0);
    return { name: c.style, color: c.color_name, fine_type: c.fine_type, category: c.coarse_type, new_outfits: unlocked,
      shop_url: shopUrl(c.color_name, c.style, style) };
  }).sort((a, b) => b.new_outfits - a.new_outfits);

  const by_category = [];
  for (const cat of CATEGORY_ORDER) {
    const picks = [], seen = new Set();
    for (const r of scored) {
      if (r.category === cat && !seen.has(r.name) && r.new_outfits > 0) { picks.push(r); seen.add(r.name); }
      if (picks.length === perCategory) break;
    }
    if (picks.length) by_category.push({ category: cat, label: CATEGORY_LABEL[cat], owned: owned[cat], picks });
  }
  const overall = [], per = {};
  for (const r of scored) {
    if ((per[r.category] || 0) < 2 && r.new_outfits > 0 && overall.every((o) => o.name !== r.name)) {
      overall.push(r); per[r.category] = (per[r.category] || 0) + 1;
    }
    if (overall.length === top) break;
  }
  return { threshold: thr, style, suggestions: overall, by_category };
}
