// The backend's REST API, answered inside the browser. Same paths and JSON shapes as backend/app/routers, so the
// pages work unchanged: `api()` in src/api.js calls `localApi()` when the site is built with VITE_LOCAL=1.
import * as store from "./store.js";
import { loadCompat, loadText } from "./models.js";
import { FINE_TO_COARSE, NAMED_COLORS, NotClothing, tagPhoto } from "./pipeline.js";
import { condition, fetchWeather, matchesFor, suggest, updatePref, wardrobeGaps } from "./engine.js";

const WEAR = ["menswear", "womenswear", "unisex"];
const urls = new Map();   // item id -> object URL of its photo (made once per page load)

class HttpError extends Error {}
const fail = (msg) => { throw new HttpError(msg); };

function itemJson(it) {
  if (!urls.has(it.id)) urls.set(it.id, URL.createObjectURL(it.image));
  return { id: it.id, image_url: urls.get(it.id), type: it.fine_type, coarse_type: it.coarse_type, colors: it.colors,
    pattern: it.pattern, material: it.material, type_confidence: Math.round(it.type_confidence * 1000) / 1000,
    wear: it.wear || "unisex" };
}

const sorted = async () => (await store.allItems()).sort((a, b) => a.id - b.id);

let matrixKey = "", matrixVal = null;
async function pairMatrix(items) {
  const key = items.map((i) => `${i.id}:${i.coarse_type}`).join(",");
  if (key !== matrixKey) { matrixVal = (await loadCompat()).matrix(items); matrixKey = key; }
  return matrixVal;
}

async function upload(form) {
  const file = form.get("file");
  const wear = form.get("wear") || "unisex";
  if (!WEAR.includes(wear)) fail(`wear must be one of ${WEAR.join(", ")}`);
  if (file.size > 15 * 1024 * 1024) fail("image too large");
  const t = await tagPhoto(file, form.get("type") || null, wear, form.get("confirm") === "true");
  const item = { ...t, wear, created: Date.now() };
  item.id = await store.addItem(item);
  return itemJson(item);
}

async function patch(id, body) {
  const item = await store.getItem(id);
  if (!item) fail("item not found");
  if (body.type != null) {
    if (!(body.type in FINE_TO_COARSE)) fail(`unknown type '${body.type}'`);
    Object.assign(item, { fine_type: body.type, coarse_type: FINE_TO_COARSE[body.type], type_confidence: 1 });
  }
  if (body.wear != null) {
    if (!WEAR.includes(body.wear)) fail(`wear must be one of ${WEAR.join(", ")}`);
    item.wear = body.wear;
  }
  if (body.color != null) {
    if (!(body.color in NAMED_COLORS)) fail(`unknown color '${body.color}'`);
    const main = { name: body.color, rgb: NAMED_COLORS[body.color], fraction: 1, manual: true };
    item.colors = [main, ...item.colors.filter((c) => c.name !== body.color && !c.manual)];
  }
  await store.putItem(item);
  return itemJson(item);
}

async function suggestRoute(body) {
  const items = await sorted();
  if (items.length < 3) fail("add at least 3 items to your wardrobe first");
  let weather = null;
  if (body.temp_c != null) weather = { temp_c: Number(body.temp_c), rain: !!body.rain };
  else if (body.lat != null && body.lon != null) weather = await fetchWeather(body.lat, body.lon);
  const [text, M, pref] = await Promise.all([loadText(), pairMatrix(items), store.getMeta("pref")]);
  const res = suggest(items, M, body.occasion, weather, pref || null, text, body.top_k || 10);
  return {
    scorer: "compatibility_model",
    weather: weather ? { ...weather, condition: condition(weather) } : null,
    notes: res.notes,
    outfits: res.outfits.map((o) => ({ ...o, items: o.items.map((i) => itemJson(items[i])), item_ids: o.items.map((i) => items[i].id) })),
  };
}

async function ownItems(ids) {
  const all = await store.allItems();
  const found = all.filter((i) => ids.includes(i.id));
  if (found.length !== new Set(ids).size) fail("one or more items not found");
  return found;
}

async function gaps() {
  const items = await sorted();
  if (items.length < 3) fail("add at least 3 items first");
  const wears = new Set(items.map((i) => i.wear));
  const style = wears.has("menswear") && !wears.has("womenswear") ? "menswear"
    : wears.has("womenswear") && !wears.has("menswear") ? "womenswear" : "all";
  const [compat, text] = await Promise.all([loadCompat(), loadText()]);
  return wardrobeGaps(items, compat, text, style);
}

export async function localApi(path, { method = "GET", json, form } = {}) {
  try {
    const [p] = path.split("?");
    let m;
    if (p === "/wardrobe/items" && method === "GET") return (await sorted()).map(itemJson);
    if (p === "/wardrobe/items" && method === "POST") return await upload(form);
    if ((m = p.match(/^\/wardrobe\/items\/(\d+)$/))) {
      const id = Number(m[1]);
      if (method === "PATCH") return await patch(id, json || {});
      if (method === "DELETE") {
        if (!(await store.getItem(id))) fail("item not found");
        await store.deleteItem(id);
        if (urls.has(id)) { URL.revokeObjectURL(urls.get(id)); urls.delete(id); }
        return null;
      }
    }
    if ((m = p.match(/^\/wardrobe\/items\/(\d+)\/matches$/))) {
      const items = await sorted();
      const idx = items.findIndex((i) => i.id === Number(m[1]));
      if (idx < 0) fail("item not found");
      return matchesFor(items, await pairMatrix(items), idx).map(({ j, score }) => ({ item_id: items[j].id, score, item: itemJson(items[j]) }));
    }
    if (p === "/wardrobe/gaps") return await gaps();
    if (p === "/outfits/suggest") return await suggestRoute(json || {});
    if (p === "/feedback") {
      if (!json?.item_ids || json.item_ids.length < 2) fail("pick at least 2 items");
      const items = await ownItems(json.item_ids);
      await store.setMeta("pref", updatePref(await store.getMeta("pref"), items.map((i) => i.embedding), !!json.liked));
      await store.pushMeta("feedback", { item_ids: json.item_ids, liked: !!json.liked, occasion: json.occasion, at: Date.now() });
      return { ok: true };
    }
    if (p === "/wear") {
      await ownItems(json?.item_ids || []);
      await store.pushMeta("wear", { item_ids: json.item_ids, at: Date.now() });
      return { ok: true };
    }
    if (p === "/users/me/data" && method === "DELETE") {
      await store.wipe();
      urls.forEach((u) => URL.revokeObjectURL(u));
      urls.clear();
      matrixKey = "";
      return null;
    }
    fail(`unknown request ${method} ${p}`);
  } catch (e) {
    if (e instanceof HttpError) throw new Error(e.message);
    if (e instanceof NotClothing) throw Object.assign(new Error(e.message), { code: e.code, clothingProb: e.prob });
    console.error(e);
    throw new Error(e.message || "Something went wrong in the browser.");
  }
}
