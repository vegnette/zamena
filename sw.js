/* Тяжёлые файлы модели кэшируются один раз: дальше приложение работает офлайн за секунды.
   Заголовки COOP/COEP нужны, чтобы включить многопоточность WebAssembly (ускоряет обработку). */
const CACHE = "zamena-v1";
const HEAVY = /\.(onnx|wasm|mjs)$/;

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE)
      .then((cache) => cache.add("assets/bg.jpg").catch(() => {}))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

// Возвращаем ответ как есть, но с заголовками изоляции.
// Тело в SW уже распаковано, поэтому content-encoding/content-length убираем.
function isolated(response) {
  if (!response || response.status === 0 || response.type === "opaque") return response;
  const headers = new Headers(response.headers);
  headers.delete("content-encoding");
  headers.delete("content-length");
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "credentialless");
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET" || new URL(request.url).origin !== location.origin) return;

  const heavy = HEAVY.test(new URL(request.url).pathname);

  if (heavy) {
    // Модель и wasm не меняются: отдаём из кэша сразу.
    event.respondWith(
      caches.match(request).then(
        (hit) =>
          (hit && isolated(hit)) ||
          fetch(request).then((response) => {
            if (response.ok) {
              const copy = response.clone();
              caches.open(CACHE).then((cache) => cache.put(request, copy));
            }
            return isolated(response);
          })
      )
    );
    return;
  }

  // Остальное: свежая версия из сети, при обрыве — из кэша.
  event.respondWith(
    fetch(request)
      .then((response) => {
        if (response.ok) {
          const copy = response.clone();
          caches.open(CACHE).then((cache) => cache.put(request, copy));
        }
        return isolated(response);
      })
      .catch(async () => isolated(await caches.match(request)))
  );
});
