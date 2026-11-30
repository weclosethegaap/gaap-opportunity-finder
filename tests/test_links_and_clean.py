from scholarrag.ingest import clean
from scholarrag.ingest.clean import html_to_text
from scholarrag.ingest.links import canonical, pick_relevant_links, same_site, score_link
from tests.conftest import LOREM, page


def test_same_site():
    assert same_site("https://www.x.org/a", "https://x.org/b")
    assert same_site("https://apply.x.org/", "https://www.x.org/")
    assert not same_site("https://x.org/", "https://notx.org/")
    assert not same_site("https://x.org/", "https://other.org/")


def test_canonical_drops_fragment_and_trailing_slash():
    assert canonical("https://X.org/apply/#form") == "https://x.org/apply"


def test_scoring():
    assert score_link("https://x.org/eligibility", "Who can apply") > score_link("https://x.org/apply", "")
    assert score_link("https://x.org/about", "About") == 0
    assert score_link("https://x.org/login", "Apply - sign in") == 0


def test_pick_relevant_links(fake_site):
    html = fake_site.routes["https://stellar.example.org/"][2]
    picks = pick_relevant_links(html, "https://stellar.example.org/", max_links=5)
    urls = [p.url for p in picks]
    assert "https://stellar.example.org/eligibility" in urls
    assert "https://stellar.example.org/faq" in urls
    assert "https://stellar.example.org/apply" in urls          # fragment stripped
    assert not any("other.org" in u for u in urls)              # other domain
    assert not any(u.endswith(".pdf") for u in urls)            # binary
    assert not any("donate" in u for u in urls)                 # negative keyword
    assert not any(u.endswith("/about") for u in urls)          # irrelevant


def test_program_nav_words_and_child_pages():
    """Sites whose nav says 'Competition' / 'Get started' rather than 'Eligibility'."""
    html = page("Programs", "x", links=[
        ("/programs/clubs", "Learn more"),        # child of /programs -> bonus
        ("/competition/", "Competition"),
        ("/college-loops", "Get Started"),
        ("/about-us", "Read more"),
        ("/mediakit", "Media Kit"),
        ("/cdn-cgi/content?id=abc", ""),
    ])
    urls = [c.url for c in pick_relevant_links(html, "https://x.org/programs")]
    assert set(urls) == {"https://x.org/programs/clubs", "https://x.org/competition",
                         "https://x.org/college-loops"}


def test_pick_respects_max():
    links = [(f"/faq-{i}", f"FAQ {i}") for i in range(10)]
    picks = pick_relevant_links(page("x", "y", links), "https://x.org/", max_links=5)
    assert len(picks) == 5
    assert picks[0].url == "https://x.org/faq-0"  # ties keep page order


def test_html_to_text_drops_boilerplate():
    html = page("Stellar", LOREM, links=[("/faq", "FAQ")])
    r = html_to_text(html, "https://x.org/")
    assert r.method == "trafilatura"
    assert "ages of 14 and 17" in r.text
    assert "Copyright" not in r.text


def test_readability_fallback(monkeypatch):
    monkeypatch.setattr(clean, "_trafilatura", lambda html, url: ("", ""))
    r = html_to_text(page("Stellar", LOREM), "https://x.org/")
    assert r.method == "readability"
    assert "travel stipend" in r.text


def test_empty_html_gives_none():
    r = html_to_text("<html><body></body></html>")
    assert r.text == "" and r.method == "none"
