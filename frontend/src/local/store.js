// Browser storage for the in-browser version: the wardrobe lives in this browser's IndexedDB, never on a server.
//   items  - one record per clothing item (tags, colors, 512-d embedding, background-removed photo as a JPEG Blob)
//   meta   - small values: the taste vector, feedback and "wore it" history

const DB_NAME = "outfit-maker";
const VERSION = 1;
let dbPromise;

function open() {
  if (!dbPromise) {
    dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains("items")) db.createObjectStore("items", { keyPath: "id", autoIncrement: true });
        if (!db.objectStoreNames.contains("meta")) db.createObjectStore("meta");
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }
  return dbPromise;
}

async function run(store, mode, fn) {
  const db = await open();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(store, mode);
    const req = fn(tx.objectStore(store));
    tx.oncomplete = () => resolve(req?.result);
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error || new Error("Browser storage is full or blocked."));
  });
}

export const allItems = () => run("items", "readonly", (s) => s.getAll());
export const getItem = (id) => run("items", "readonly", (s) => s.get(id));
export const addItem = (item) => run("items", "readwrite", (s) => s.add(item));   // resolves to the new id
export const putItem = (item) => run("items", "readwrite", (s) => s.put(item));
export const deleteItem = (id) => run("items", "readwrite", (s) => s.delete(id));
export const getMeta = (key) => run("meta", "readonly", (s) => s.get(key));
export const setMeta = (key, value) => run("meta", "readwrite", (s) => s.put(value, key));

export async function pushMeta(key, entry) {
  const list = (await getMeta(key)) || [];
  list.push(entry);
  await setMeta(key, list);
}

export async function wipe() {
  await run("items", "readwrite", (s) => s.clear());
  await run("meta", "readwrite", (s) => s.clear());
}
