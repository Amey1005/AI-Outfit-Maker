import { useEffect, useState } from "react";
import { loadAll, onProgress } from "./models.js";

// Banner for the in-browser build: downloads the AI models once (they are cached afterwards) and shows progress.
export default function ModelStatus() {
  const [p, setP] = useState({});
  const [state, setState] = useState("loading");
  const [error, setError] = useState("");

  useEffect(() => {
    const off = onProgress(setP);
    loadAll().then(() => setState("ready")).catch((e) => { setState("error"); setError(e.message); });
    return off;
  }, []);

  if (state === "ready") return null;
  const files = Object.values(p);
  const loaded = files.reduce((s, f) => s + f.loaded, 0);
  const total = Math.max(files.reduce((s, f) => s + f.total, 0), 110e6);
  const pct = Math.min(100, Math.round((loaded / total) * 100));
  const mb = (b) => (b / 1e6).toFixed(0);

  if (state === "error") {
    return (
      <div className="error mb-5">
        Could not load the AI models: {error}{" "}
        <button className="underline" onClick={() => location.reload()}>Try again</button>
      </div>
    );
  }
  return (
    <div className="note mb-5 space-y-2" role="status">
      <p>
        <b>Getting the AI models ready</b> — about {mb(total)} MB, downloaded once and then kept in this browser.
        Everything runs on your device; your photos never leave it.
      </p>
      <div className="h-2 overflow-hidden rounded-full bg-white ring-1 ring-warmgrey">
        <div className="h-full bg-tomato transition-all" style={{ width: `${pct}%` }} />
      </div>
      <p className="text-xs text-charcoal/60">{loaded >= total ? "Starting the models…" : `${mb(loaded)} / ${mb(total)} MB`}</p>
    </div>
  );
}
