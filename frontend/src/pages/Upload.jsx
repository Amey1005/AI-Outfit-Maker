import { useEffect, useState } from "react";
import { api, imageSrc, TYPES, WEAR } from "../api.js";

const WEAR_HINT = {
  menswear: "Never tagged as a dress or skirt",
  womenswear: "Can be tagged as any type",
  unisex: "Fits into any outfit",
};

export default function Upload({ goTo }) {
  const [type, setType] = useState("");
  const [busy, setBusy] = useState(false);
  const [added, setAdded] = useState([]);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(null); // files waiting for the menswear/womenswear answer
  const [unsure, setUnsure] = useState([]); // photos the clothing check was unsure about: {key, file, wear, type, prob, url}

  useEffect(() => {
    if (!pending) return;
    const onKey = (e) => e.key === "Escape" && setPending(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [pending]);

  async function send(file, wear, forcedType, confirm = false) {
    const form = new FormData();
    form.append("file", file);
    if (forcedType) form.append("type", forcedType);
    form.append("wear", wear);
    if (confirm) form.append("confirm", "true");
    const item = await api("/wardrobe/items", { method: "POST", form });
    setAdded((a) => [item, ...a]);
  }

  async function upload(files, wear) {
    setPending(null);
    setBusy(true);
    setError("");
    const errors = [];
    for (const file of files) {
      try {
        await send(file, wear, type);
      } catch (e) {
        if (e.code === "unsure") {
          const entry = { key: `${file.name}-${Date.now()}-${Math.random()}`, file, wear, type, prob: e.clothingProb, url: URL.createObjectURL(file) };
          setUnsure((u) => [...u, entry]);
        } else errors.push(`${file.name}: ${e.message}`);
      }
    }
    setError(errors.join("\n"));
    setType(""); // a forced type applies to this batch only, never silently to the next photos
    setBusy(false);
  }

  function dropUnsure(entry) {
    URL.revokeObjectURL(entry.url);
    setUnsure((u) => u.filter((x) => x.key !== entry.key));
  }

  async function addAnyway(entry) {
    setBusy(true);
    try {
      await send(entry.file, entry.wear, entry.type, true);
      dropUnsure(entry);
    } catch (e) {
      setError(`${entry.file.name}: ${e.message}`);
    }
    setBusy(false);
  }

  return (
    <section className="space-y-6">
      <div className="note">
        <b>Tip:</b> lay each item flat on a plain background (a sheet or a table), in daylight, shot from directly above — one
        item per photo. Messy backgrounds make tagging less accurate.
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <label className="text-sm text-charcoal/70">
          Item type{" "}
          <select value={type} onChange={(e) => setType(e.target.value)} className="field ml-1">
            <option value="">Auto-detect</option>
            {TYPES.map((t) => <option key={t}>{t}</option>)}
          </select>
        </label>
        <label className={`btn-primary cursor-pointer ${busy ? "pointer-events-none opacity-60" : ""}`}>
          {busy ? "Tagging…" : "Choose photos"}
          <input
            type="file"
            accept="image/*"
            multiple
            hidden
            disabled={busy}
            onChange={(e) => {
              const files = [...e.target.files];
              e.target.value = "";
              if (files.length) setPending(files);
            }}
          />
        </label>
        {added.length > 0 && (
          <button onClick={() => goTo("wardrobe")} className="link text-sm">
            View wardrobe →
          </button>
        )}
      </div>
      {error && <p className="error whitespace-pre-line">{error}</p>}
      {unsure.length > 0 && (
        <div className="space-y-3">
          <p className="text-sm font-semibold">Is this clothing? The AI isn&apos;t sure about {unsure.length === 1 ? "this photo" : "these photos"}.</p>
          <ul className="grid gap-3 sm:grid-cols-2">
            {unsure.map((u) => (
              <li key={u.key} className="card flex items-center gap-3 p-3">
                <img src={u.url} alt={u.file.name} className="h-16 w-16 shrink-0 rounded-lg object-cover" />
                <div className="min-w-0 flex-1 text-sm">
                  <p className="truncate font-medium">{u.file.name}</p>
                  <p className="text-charcoal/60">Looks {Math.round((u.prob ?? 0) * 100)}% like clothing</p>
                  <div className="mt-2 flex gap-2">
                    <button disabled={busy} onClick={() => addAnyway(u)} className="btn-primary px-3 py-1 text-xs">Add anyway</button>
                    <button disabled={busy} onClick={() => dropUnsure(u)} className="text-xs text-charcoal/60 hover:text-charcoal">Skip</button>
                  </div>
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}
      <ul className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4">
        {added.map((it) => (
          <li key={it.id} className="card card-hover group">
            <div className="overflow-hidden">
              <img src={imageSrc(it.image_url)} alt={it.type} className="photo" />
            </div>
            <div className="p-3 text-sm">
              <div className="flex items-center justify-between gap-2">
                <p className="font-semibold capitalize">{it.type}</p>
                <span className="badge">{it.wear}</span>
              </div>
              <p className="text-charcoal/60">
                {it.colors.map((c) => c.name).join(", ")} · {it.pattern} · {it.material}
              </p>
              {it.type_confidence < 0.5 && <p className="mt-1 text-xs font-medium text-tomato">Low confidence — check the type.</p>}
            </div>
          </li>
        ))}
      </ul>

      {pending && (
        <div className="fixed inset-0 z-30 flex items-center justify-center bg-charcoal/40 p-4" onClick={() => setPending(null)}>
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="wear-title"
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-md rounded-2xl bg-cream p-6 ring-1 ring-warmgrey"
          >
            <p id="wear-title" className="text-lg font-semibold">Who is this for?</p>
            <p className="mt-1 text-sm text-charcoal/70">
              {pending.length === 1 ? "1 photo" : `${pending.length} photos`} — the answer applies to all of them. Outfits never mix menswear
              with womenswear.
            </p>
            <div className="mt-5 grid gap-2">
              {WEAR.map(([value, label], i) => (
                <button
                  key={value}
                  autoFocus={i === 0}
                  onClick={() => upload(pending, value)}
                  className="group flex items-center justify-between rounded-xl bg-white px-4 py-3 text-left ring-1 ring-warmgrey transition duration-200 hover:ring-2 hover:ring-tomato focus:ring-2 focus:ring-tomato focus:outline-none"
                >
                  <span>
                    <span className="block font-semibold">{label}</span>
                    <span className="block text-xs text-charcoal/60">{WEAR_HINT[value]}</span>
                  </span>
                  <span className="text-tomato opacity-0 transition group-hover:opacity-100">→</span>
                </button>
              ))}
            </div>
            <button onClick={() => setPending(null)} className="mt-4 w-full text-sm text-charcoal/60 hover:text-charcoal">
              Cancel
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
