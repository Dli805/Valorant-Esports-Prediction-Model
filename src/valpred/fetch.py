"""Polite, cached HTTP access to vlr.gg.

Every page is cached on disk, so re-parsing never re-downloads, and a backfill
that is interrupted resumes cheaply. Requests are rate limited and retried on
transient errors.
"""

from __future__ import annotations

import hashlib
import logging
import random
import time
from pathlib import Path
from typing import Optional

import requests

log = logging.getLogger(__name__)

BASE_URL = "https://www.vlr.gg"
DEFAULT_CACHE_DIR = Path(".cache/vlr")
USER_AGENT = (
    "valpred/0.1 (Valorant esports results research; "
    "https://github.com/Dli805/Valorant-Esports-Prediction-Model)"
)


class FetchError(RuntimeError):
    pass


class VlrClient:
    """Fetches vlr.gg pages with an on-disk cache and a request delay."""

    def __init__(
        self,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        delay: float = 1.5,
        timeout: float = 30.0,
        max_retries: int = 4,
        use_cache: bool = True,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.delay = delay
        self.timeout = timeout
        self.max_retries = max_retries
        self.use_cache = use_cache
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        self._last_request = 0.0
        self.stats = {"cache_hits": 0, "downloads": 0}

    # -- cache ---------------------------------------------------------------

    def _cache_path(self, url: str) -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]
        return self.cache_dir / digest[:2] / f"{digest}.html"

    def _read_cache(self, url: str) -> Optional[str]:
        path = self._cache_path(url)
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="replace")
        return None

    def _write_cache(self, url: str, html: str) -> None:
        path = self._cache_path(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")

    # -- fetching ------------------------------------------------------------

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request
        wait = self.delay - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def get(self, path_or_url: str, refresh: bool = False) -> str:
        """Return the HTML for a vlr path ("/matches/results") or absolute URL."""
        url = path_or_url
        if url.startswith("/"):
            url = BASE_URL + url
        if not url.startswith("http"):
            raise ValueError(f"not a vlr path or URL: {path_or_url!r}")

        if self.use_cache and not refresh:
            cached = self._read_cache(url)
            if cached is not None:
                self.stats["cache_hits"] += 1
                log.debug("cache hit %s", url)
                return cached

        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                log.debug("GET %s (attempt %d)", url, attempt)
                response = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as exc:  # network-level failure
                last_error = exc
            else:
                if response.status_code == 200:
                    html = response.text
                    if self.use_cache:
                        self._write_cache(url, html)
                    self.stats["downloads"] += 1
                    return html
                if response.status_code == 404:
                    raise FetchError(f"404 Not Found: {url}")
                if response.status_code in (429, 500, 502, 503, 504):
                    last_error = FetchError(f"HTTP {response.status_code}: {url}")
                else:
                    raise FetchError(f"HTTP {response.status_code}: {url}")

            backoff = min(60.0, 2.0**attempt) + random.uniform(0, 1.0)
            log.warning("retrying %s in %.1fs (%s)", url, backoff, last_error)
            time.sleep(backoff)

        raise FetchError(f"giving up on {url}: {last_error}")
