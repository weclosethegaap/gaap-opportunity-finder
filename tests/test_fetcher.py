import httpx

from scholarrag.ingest.fetcher import DomainRateLimiter, PoliteFetcher

UA = "ScholarRAG-test/0.1"


class FakeClock:
    def __init__(self):
        self.t = 100.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def make_fetcher(web, tmp_path, clock=None, **kw):
    clock = clock or FakeClock()
    limiter = DomainRateLimiter(1.0, clock=clock, sleep=clock.sleep)
    return PoliteFetcher(tmp_path / "raw", UA, client=web.client(), limiter=limiter, **kw), clock


def test_fetch_ok_sets_user_agent_and_caches(fake_site, tmp_path):
    f, _ = make_fetcher(fake_site, tmp_path)
    r = f.fetch("https://stellar.example.org/")
    assert r.ok and not r.from_cache
    assert "Stellar Summer Science" in r.html
    assert all(req.headers["user-agent"] == UA for req in fake_site.requests)
    assert len(list((tmp_path / "raw").glob("*.html"))) == 1

    n_before = len(fake_site.requests)
    r2 = f.fetch("https://stellar.example.org/")
    assert r2.from_cache and r2.html == r.html
    assert len(fake_site.requests) == n_before  # no network on cache hit


def test_cache_survives_new_fetcher_instance(fake_site, tmp_path):
    f1, _ = make_fetcher(fake_site, tmp_path)
    f1.fetch("https://stellar.example.org/")
    n = len(fake_site.requests)
    f2, _ = make_fetcher(fake_site, tmp_path)
    assert f2.fetch("https://stellar.example.org/").from_cache
    assert len(fake_site.requests) == n


def test_robots_disallow_respected(fake_site, tmp_path):
    f, _ = make_fetcher(fake_site, tmp_path)
    r = f.fetch("https://stellar.example.org/private/deadlines")
    assert r.blocked_by_robots and not r.ok and not r.is_dead
    assert "https://stellar.example.org/private/deadlines" not in fake_site.urls()

    r = f.fetch("https://blocked.example.org/")
    assert r.blocked_by_robots
    assert fake_site.urls().count("https://blocked.example.org/robots.txt") == 1


def test_robots_fetched_once_per_origin(fake_site, tmp_path):
    f, _ = make_fetcher(fake_site, tmp_path)
    f.fetch("https://stellar.example.org/")
    f.fetch("https://stellar.example.org/faq")
    assert fake_site.urls().count("https://stellar.example.org/robots.txt") == 1


def test_robots_5xx_means_disallow_and_4xx_means_allow(tmp_path):
    from tests.conftest import FakeWeb, page
    web = FakeWeb({
        "https://down.org/robots.txt": (503, {}, ""),
        "https://down.org/": (200, {}, page("x", "y")),
        "https://open.org/robots.txt": (403, {}, ""),
        "https://open.org/": (200, {}, page("x", "y")),
    })
    f, _ = make_fetcher(web, tmp_path)
    r = f.fetch("https://down.org/")
    assert not r.ok and r.is_dead and r.error == "site_error:robots_http_503"
    assert "https://down.org/" not in web.urls()  # never crawled
    assert f.fetch("https://open.org/").ok


def test_unresolvable_domain_is_dead_not_blocked(tmp_path):
    def no_dns(request):
        raise httpx.ConnectError("nodename nor servname provided", request=request)

    f = PoliteFetcher(tmp_path, UA, client=httpx.Client(transport=httpx.MockTransport(no_dns)),
                      limiter=DomainRateLimiter(0))
    r = f.fetch("https://no-such-site.invalid/apply")
    assert r.is_dead and not r.blocked_by_robots
    assert r.error == "connection_error:ConnectError"


def test_dead_links(fake_site, tmp_path):
    f, _ = make_fetcher(fake_site, tmp_path)
    r = f.fetch("https://dead.example.org/program")
    assert r.is_dead and r.status == 404 and r.error == "http_404"
    assert not list((tmp_path / "raw").glob("*.html"))  # failures are not cached


def test_connection_error_is_dead(tmp_path):
    def boom(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        raise httpx.ConnectError("nope", request=request)

    limiter = DomainRateLimiter(0)
    f = PoliteFetcher(tmp_path, UA, client=httpx.Client(transport=httpx.MockTransport(boom)), limiter=limiter)
    r = f.fetch("https://nowhere.org/")
    assert r.is_dead and r.error.startswith("connection_error")


def test_redirect_followed_with_final_url(fake_site, tmp_path):
    f, _ = make_fetcher(fake_site, tmp_path)
    r = f.fetch("https://stellar.example.org/apply")
    assert r.ok and r.final_url == "https://stellar.example.org/apply-now"


def test_non_html_is_not_dead(tmp_path):
    from tests.conftest import FakeWeb
    web = FakeWeb({"https://p.org/rules.pdf": (200, {"content-type": "application/pdf"}, "%PDF")})
    f, _ = make_fetcher(web, tmp_path)
    r = f.fetch("https://p.org/rules.pdf")
    assert not r.ok and not r.is_dead and r.error == "non_html:application/pdf"


def test_rate_limit_one_per_second_per_domain(fake_site, tmp_path):
    f, clock = make_fetcher(fake_site, tmp_path)
    for path in ["", "eligibility", "faq"]:
        f.fetch(f"https://stellar.example.org/{path}")
    # robots + 3 pages = 4 requests to one domain -> 3 waits of ~1s
    assert len(clock.sleeps) == 3
    assert all(abs(s - 1.0) < 1e-9 for s in clock.sleeps)


def test_rate_limit_is_per_domain(fake_site, tmp_path):
    f, clock = make_fetcher(fake_site, tmp_path)
    f.fetch("https://stellar.example.org/")   # robots + page: one wait
    f.fetch("https://dead.example.org/program")  # different domain: robots + page: one wait
    assert len(clock.sleeps) == 2


def test_crawl_delay_honoured(tmp_path):
    from tests.conftest import FakeWeb, page
    web = FakeWeb({
        "https://slow.org/robots.txt": (200, {"content-type": "text/plain"}, "User-agent: *\nCrawl-delay: 5\n"),
        "https://slow.org/a": (200, {}, page("a", "a")),
        "https://slow.org/b": (200, {}, page("b", "b")),
    })
    f, clock = make_fetcher(web, tmp_path)
    f.fetch("https://slow.org/a")
    f.fetch("https://slow.org/b")
    assert clock.sleeps[-1] == 5.0


def test_offline_mode_never_hits_network(fake_site, tmp_path):
    f, _ = make_fetcher(fake_site, tmp_path, offline=True)
    r = f.fetch("https://stellar.example.org/")
    assert r.error == "offline_not_cached"
    assert fake_site.requests == []
