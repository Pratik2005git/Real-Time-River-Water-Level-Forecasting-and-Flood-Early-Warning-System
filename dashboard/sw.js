/* HydroAudit-Hybrid Offline-First Service Worker (Step 5 Modular PWA) */
const SHELL_CACHE = "hydroaudit-shell-v2";
const API_CACHE = "hydroaudit-api-v1";

const PRECACHE_URLS = [
  "/",
  "/manifest.json",
  "/icons/icon-192.png",
  "/icons/icon-512.png",
  "/static/css/hydroaudit.css",
  "/static/js/platform-data.js",
  "/static/js/api-client.js",
  "/static/js/app.js",
  "/static/js/realtime.js",
  "/static/js/pwa.js"
];

const CACHEABLE_API_PREFIXES = [
  "/shadow/latest",
  "/health",
  "/audit/status",
  "/monitoring/alerts",
  "/simulations/list",
  "/db/stats"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(SHELL_CACHE).then((cache) => cache.addAll(PRECACHE_URLS)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys
          .filter((k) => k !== SHELL_CACHE && k !== API_CACHE)
          .map((k) => caches.delete(k))
      )
    )
  );
  self.clients.claim();
});

function isCacheableApi(pathname) {
  return CACHEABLE_API_PREFIXES.some((prefix) => pathname.startsWith(prefix));
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // Never intercept live Server-Sent Events stream
  if (url.pathname.startsWith("/stream/")) return;

  // Network-first with cached fallback for read-only telemetry APIs
  if (isCacheableApi(url.pathname)) {
    event.respondWith(
      fetch(req)
        .then((resp) => {
          if (resp && resp.ok) {
            const clone = resp.clone();
            caches.open(API_CACHE).then((cache) => cache.put(req, clone)).catch(() => {});
          }
          return resp;
        })
        .catch(() =>
          caches.match(req).then((cached) => {
            if (cached) return cached;
            return new Response(
              JSON.stringify({ available: false, offline: true, detail: "Offline and no cached data yet." }),
              { status: 503, headers: { "Content-Type": "application/json" } }
            );
          })
        )
    );
    return;
  }

  // Network-first with shell cache fallback for HTML & modular static assets
  event.respondWith(
    fetch(req)
      .then((resp) => {
        if (resp && resp.ok) {
          const clone = resp.clone();
          caches.open(SHELL_CACHE).then((cache) => cache.put(req, clone)).catch(() => {});
        }
        return resp;
      })
      .catch(() => caches.match(req).then((cached) => cached || caches.match("/")))
  );
});
