import pytest
import requests

from valpred.fetch import FetchError, VlrClient
from valpred.ingest import ingest_stubs, iter_results_stubs
from valpred.models import MatchStub
from valpred.store import Store


class FakeResponse:
    def __init__(self, status_code=200, text="<html></html>"):
        self.status_code = status_code
        self.text = text


class FakeSession:
    """Stands in for requests.Session so tests never touch the network."""

    def __init__(self, pages: dict[str, FakeResponse]):
        self.pages = pages
        self.headers: dict[str, str] = {}
        self.calls: list[str] = []

    def get(self, url, timeout=None):
        self.calls.append(url)
        if url not in self.pages:
            return FakeResponse(404)
        return self.pages[url]


def make_client(tmp_path, pages, **kwargs):
    session = FakeSession(pages)
    client = VlrClient(cache_dir=tmp_path / "cache", delay=0, session=session, **kwargs)
    return client, session


def test_cache_prevents_a_second_download(tmp_path):
    url = "https://www.vlr.gg/matches/results"
    client, session = make_client(tmp_path, {url: FakeResponse(text="<p>hi</p>")})
    assert client.get("/matches/results") == "<p>hi</p>"
    assert client.get("/matches/results") == "<p>hi</p>"
    assert session.calls == [url]
    assert client.stats == {"cache_hits": 1, "downloads": 1}


def test_refresh_bypasses_cache(tmp_path):
    url = "https://www.vlr.gg/matches/results"
    client, session = make_client(tmp_path, {url: FakeResponse(text="<p>hi</p>")})
    client.get("/matches/results")
    client.get("/matches/results", refresh=True)
    assert session.calls == [url, url]


def test_404_raises(tmp_path):
    client, _ = make_client(tmp_path, {})
    with pytest.raises(FetchError, match="404"):
        client.get("/999999999/nope")


def test_transient_error_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr("valpred.fetch.time.sleep", lambda _s: None)
    url = "https://www.vlr.gg/matches/results"

    class FlakySession(FakeSession):
        def get(self, url, timeout=None):
            self.calls.append(url)
            if len(self.calls) == 1:
                raise requests.ConnectionError("boom")
            if len(self.calls) == 2:
                return FakeResponse(503)
            return FakeResponse(text="<p>ok</p>")

    client = VlrClient(cache_dir=tmp_path / "c", delay=0, session=FlakySession({}))
    assert client.get("/matches/results") == "<p>ok</p>"
    assert len(client.session.calls) == 3
    del url


def test_rejects_non_vlr_target(tmp_path):
    client, _ = make_client(tmp_path, {})
    with pytest.raises(ValueError):
        client.get("matches/results")


def test_iter_results_stubs_stops_without_next_page(tmp_path, results_html):
    last_page = results_html.replace('class="btn mod-page"', 'class="btn"')
    pages = {
        "https://www.vlr.gg/matches/results": FakeResponse(text=last_page),
    }
    client, session = make_client(tmp_path, pages)
    stubs = list(iter_results_stubs(client, pages=5))
    assert len(stubs) == 50
    assert len(session.calls) == 1


def test_ingest_skips_stored_matches_and_survives_a_bad_page(
    tmp_path, match_html, results_html
):
    pages = {
        "https://www.vlr.gg/793744/a": FakeResponse(text=match_html),
        "https://www.vlr.gg/1/broken": FakeResponse(text="<html>no header</html>"),
    }
    client, _ = make_client(tmp_path, pages)
    stubs = [
        MatchStub(match_id=793744, url="/793744/a"),
        MatchStub(match_id=1, url="/1/broken"),
    ]
    with Store(tmp_path / "t.sqlite") as store:
        counts = ingest_stubs(client, store, stubs)
        assert counts == {
                "stored": 1,
                "skipped": 0,
                "failed": 1,
                "maps": 2,
                "players": 30,
                "out_of_window": 0,
            }
        # second run: the finished match is already stored, so it is skipped
        counts = ingest_stubs(client, store, stubs)
        assert counts["skipped"] == 1
        assert counts["stored"] == 0


def test_ingest_honours_limit(tmp_path, match_html):
    pages = {f"https://www.vlr.gg/{i}/a": FakeResponse(text=match_html) for i in (1, 2, 3)}
    client, _ = make_client(tmp_path, pages)
    stubs = [MatchStub(match_id=i, url=f"/{i}/a") for i in (1, 2, 3)]
    with Store(tmp_path / "t.sqlite") as store:
        counts = ingest_stubs(client, store, stubs, limit=2)
    assert counts["stored"] == 2
