"""Thread-safe in-memory TTL cache with hit/miss telemetry and prefix invalidation."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, TypeVar

T = TypeVar("T")


class TTLCache:
    """Lightweight thread-safe TTL cache for API read endpoints."""

    def __init__(self, default_ttl_s: float = 30.0, max_entries: int = 256):
        self.default_ttl_s = float(default_ttl_s)
        self.max_entries = int(max_entries)
        self._store: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, key: str, now: float | None = None) -> tuple[bool, Any]:
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return False, None
            expires_at, val = entry
            if t >= expires_at:
                del self._store[key]
                self._evictions += 1
                self._misses += 1
                return False, None
            self._hits += 1
            return True, val

    def set(self, key: str, value: Any, ttl_s: float | None = None, now: float | None = None) -> None:
        t = time.monotonic() if now is None else float(now)
        ttl = self.default_ttl_s if ttl_s is None else float(ttl_s)
        if ttl <= 0:
            return
        with self._lock:
            if len(self._store) >= self.max_entries and key not in self._store:
                expired = [k for k, (exp, _) in self._store.items() if t >= exp]
                for k in expired:
                    del self._store[k]
                    self._evictions += 1
                if len(self._store) >= self.max_entries:
                    oldest_key = min(self._store, key=lambda k: self._store[k][0])
                    del self._store[oldest_key]
                    self._evictions += 1
            self._store[key] = (t + ttl, value)

    def get_or_set(self, key: str, loader: Callable[[], T], ttl_s: float | None = None) -> T:
        hit, val = self.get(key)
        if hit:
            return val
        val = loader()
        self.set(key, val, ttl_s=ttl_s)
        return val

    def invalidate(self, key: str) -> bool:
        with self._lock:
            return self._store.pop(key, None) is not None

    def invalidate_prefix(self, prefix: str) -> int:
        with self._lock:
            keys = [k for k in self._store if k.startswith(prefix)]
            for k in keys:
                del self._store[k]
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "entries": len(self._store),
                "max_entries": self.max_entries,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
            }


api_cache = TTLCache(default_ttl_s=30.0, max_entries=256)
