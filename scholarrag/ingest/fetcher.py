"""Polite HTTP fetching: robots.txt, per-domain rate limit, clear user agent, disk cache.

Design notes
- Cache first: a URL with a cached copy in data/raw/ never touches the network again
  (delete the files to force a refresh).
- robots.txt follows RFC 9309: 2xx -> obey rules; 4xx -> no restrictions; 5xx or
  unreachable -> treat the whole site as disallowed. Crawl-delay is honoured when it
  is longer than our own minimum delay.
- Every request (robots.txt included) goes through a per-domain slot that is held for
  the whole request and spaced at least `min_delay` seconds from the previous start,
  so we never send more than 1 request/second or two concurrent requests to a domain.
- Redirects are followed by hand so each hop gets the robots check and rate limit for
  its own domain.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx

from scholarrag.config import ROBOTS_AGENT_TOKEN

log = logging.getLogger(__name__)

HTML_TYPES = ("text/html", "application/xhtml+xml")
REDIRECT_CODES = (301, 302, 303, 307, 308)


def domain_of(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def origin_of(url: str) -> str:
    p = urlparse(url)
    return f"{p.scheme}://{p.netloc.lower()}"


@dataclass
class FetchResult:
    url: str
    final_url: str | None = None
    status: int | None = None
    content_type: str | None = None
    html: str | None = None
    fetched_at: str | None = None
    from_cache: bool = False
    error: str | None = None
    blocked_by_robots: bool = False

    @property
    def ok(self) -> bool:
        return self.html is not None and self.error is None

    @property
    def is_dead(self) -> bool:
        """The link itself is broken (as opposed to blocked by robots or not HTML)."""
        if self.ok or self.blocked_by_robots:
            return False
        return not (self.error or "").startswith("non_html")


class DomainRateLimiter:
    def __init__(
        self,
        min_delay: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.min_delay = min_delay
        self._clock = clock
        self._sleep = sleep
        self._locks: dict[str, threading.Lock] = {}
        self._last_start: dict[str, float] = {}
        self._guard = threading.Lock()

    def _lock(self, domain: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(domain, threading.Lock())

    @contextmanager
    def slot(self, domain: str, delay: float | None = None) -> Iterator[None]:
        delay = max(self.min_delay, delay or 0.0)
        with self._lock(domain):
            last = self._last_start.get(domain)
            if last is not None:
                wait = last + delay - self._clock()
                if wait > 0:
                    self._sleep(wait)
            self._last_start[domain] = self._clock()
            yield


class RobotsCache:
    def __init__(self, client: httpx.Client, limiter: DomainRateLimiter, user_agent: str,
                 agent_token: str = ROBOTS_AGENT_TOKEN, timeout: float = 20.0):
        self.client = client
        self.limiter = limiter
        self.user_agent = user_agent
        self.agent_token = agent_token
        self.timeout = timeout
        self._parsers: dict[str, RobotFileParser] = {}
        self._unreachable: dict[str, str] = {}  # origin -> reason (site down, not a robots rule)
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _parser(self, url: str) -> RobotFileParser:
        origin = origin_of(url)
        with self._guard:
            if origin in self._parsers:
                return self._parsers[origin]
            lock = self._locks.setdefault(origin, threading.Lock())
        with lock:
            if origin not in self._parsers:
                self._parsers[origin] = self._load(origin)
            return self._parsers[origin]

    def _load(self, origin: str) -> RobotFileParser:
        rp = RobotFileParser(origin + "/robots.txt")
        try:
            with self.limiter.slot(domain_of(origin)):
                resp = self.client.get(
                    origin + "/robots.txt",
                    headers={"User-Agent": self.user_agent},
                    follow_redirects=True,
                    timeout=self.timeout,
                )
        except httpx.TimeoutException:
            self._unreachable[origin] = "timeout"
            rp.disallow_all = True
            return rp
        except httpx.HTTPError as e:
            log.info("robots.txt unreachable for %s (%s): site treated as down", origin, e)
            self._unreachable[origin] = f"connection_error:{type(e).__name__}"
            rp.disallow_all = True
            return rp
        if resp.status_code >= 500:
            self._unreachable[origin] = f"site_error:robots_http_{resp.status_code}"
            rp.disallow_all = True
        elif resp.status_code >= 400:
            rp.allow_all = True
        else:
            rp.parse(resp.text.splitlines())
        return rp

    def allowed(self, url: str) -> bool:
        return self._parser(url).can_fetch(self.agent_token, url)

    def unreachable_reason(self, url: str) -> str | None:
        """Why the site counts as down (we never fetch from it), or None if it is up."""
        self._parser(url)
        return self._unreachable.get(origin_of(url))

    def crawl_delay(self, url: str) -> float | None:
        rp = self._parser(url)
        if rp.allow_all or rp.disallow_all:
            return None
        d = rp.crawl_delay(self.agent_token)
        return float(d) if d is not None else None


class HtmlCache:
    """data/raw/<sha256>.html + .json sidecar. Only successful HTML responses are cached."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(url: str) -> str:
        return hashlib.sha256(url.encode()).hexdigest()[:32]

    def get(self, url: str) -> FetchResult | None:
        k = self.key(url)
        meta_p, html_p = self.root / f"{k}.json", self.root / f"{k}.html"
        if not (meta_p.exists() and html_p.exists()):
            return None
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        return FetchResult(
            url=url,
            final_url=meta.get("final_url"),
            status=meta.get("status"),
            content_type=meta.get("content_type"),
            html=html_p.read_text(encoding="utf-8"),
            fetched_at=meta.get("fetched_at"),
            from_cache=True,
        )

    def put(self, res: FetchResult) -> None:
        k = self.key(res.url)
        html_tmp = self.root / f"{k}.html.tmp"
        meta_tmp = self.root / f"{k}.json.tmp"
        html_tmp.write_text(res.html or "", encoding="utf-8")
        meta = {k2: v for k2, v in asdict(res).items() if k2 not in ("html", "from_cache")}
        meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        html_tmp.replace(self.root / f"{k}.html")
        meta_tmp.replace(self.root / f"{k}.json")  # sidecar last: its presence means complete


class PoliteFetcher:
    def __init__(
        self,
        cache_dir: Path | None,
        user_agent: str,
        min_delay: float = 1.0,
        timeout: float = 20.0,
        max_redirects: int = 5,
        max_bytes: int = 5_000_000,
        offline: bool = False,
        client: httpx.Client | None = None,
        limiter: DomainRateLimiter | None = None,
    ):
        self.user_agent = user_agent
        self.timeout = timeout
        self.max_redirects = max_redirects
        self.max_bytes = max_bytes
        self.offline = offline
        self.client = client or httpx.Client(
            headers={
                "User-Agent": user_agent,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
                "Accept-Language": "en",
            },
            timeout=timeout,
            follow_redirects=False,
        )
        self.limiter = limiter or DomainRateLimiter(min_delay)
        self.robots = RobotsCache(self.client, self.limiter, user_agent, timeout=timeout)
        self.cache = HtmlCache(cache_dir) if cache_dir is not None else None  # None: always fetch fresh
        self.stats = {"cache_hits": 0, "network_fetches": 0, "robots_blocked": 0, "errors": 0}
        self._stats_lock = threading.Lock()

    def _bump(self, key: str) -> None:
        with self._stats_lock:
            self.stats[key] += 1

    def fetch(self, url: str) -> FetchResult:
        cached = self.cache.get(url) if self.cache is not None else None
        if cached is not None:
            self._bump("cache_hits")
            return cached
        if self.offline:
            return FetchResult(url=url, error="offline_not_cached")

        current = url
        for _ in range(self.max_redirects + 1):
            down = self.robots.unreachable_reason(current)
            if down:  # RFC 9309 says don't crawl; for the sheet this is a dead link
                self._bump("errors")
                return FetchResult(url=url, final_url=current, error=down)
            if not self.robots.allowed(current):
                self._bump("robots_blocked")
                return FetchResult(url=url, final_url=current, blocked_by_robots=True,
                                   error="robots_disallowed")
            try:
                with self.limiter.slot(domain_of(current), self.robots.crawl_delay(current)):
                    resp = self.client.get(current, headers={"User-Agent": self.user_agent},
                                           follow_redirects=False, timeout=self.timeout)
                self._bump("network_fetches")
            except httpx.TimeoutException:
                self._bump("errors")
                return FetchResult(url=url, final_url=current, error="timeout")
            except httpx.HTTPError as e:
                self._bump("errors")
                return FetchResult(url=url, final_url=current, error=f"connection_error:{type(e).__name__}")

            if resp.status_code in REDIRECT_CODES and "location" in resp.headers:
                current = urljoin(current, resp.headers["location"])
                continue
            return self._finish(url, current, resp)

        self._bump("errors")
        return FetchResult(url=url, final_url=current, error="too_many_redirects")

    def _finish(self, url: str, final_url: str, resp: httpx.Response) -> FetchResult:
        ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        res = FetchResult(url=url, final_url=final_url, status=resp.status_code, content_type=ctype)
        if resp.status_code >= 400:
            self._bump("errors")
            res.error = f"http_{resp.status_code}"
            return res
        if ctype and not ctype.startswith(HTML_TYPES):
            res.error = f"non_html:{ctype}"
            return res
        if len(resp.content) > self.max_bytes:
            res.error = "too_large"
            return res
        res.html = resp.text
        res.fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if self.cache is not None:
            self.cache.put(res)
        return res

    def close(self) -> None:
        self.client.close()
