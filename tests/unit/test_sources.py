import httpx
import pytest
import respx

from argus.core.errors import ToolError
from argus.core.models import SourceKind
from argus.sources.arxiv import ArxivConnector, parse_atom
from argus.sources.base import SourceQuery
from argus.sources.fixture import FixtureConnector
from argus.sources.github import GitHubConnector
from argus.tools.rate_limit import TokenBucket

ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2612.00001v1</id>
    <published>2099-12-01T00:00:00Z</published>
    <title>  A Paper
      About Agents </title>
    <summary>We study agents.  They work.</summary>
    <author><name>Ada Lovelace</name></author>
    <author><name>Alan Turing</name></author>
    <category term="cs.AI"/>
  </entry>
  <entry><title>no id, skipped</title></entry>
</feed>"""


def test_parse_atom_normalises_whitespace_and_fields() -> None:
    [doc] = parse_atom(ATOM)
    assert doc.title == "A Paper About Agents"
    assert doc.summary == "We study agents. They work."
    assert doc.authors == ("Ada Lovelace", "Alan Turing")
    assert doc.metadata["categories"] == ["cs.AI"]
    assert doc.kind is SourceKind.PAPER


def test_parse_atom_rejects_garbage() -> None:
    with pytest.raises(ToolError):
        parse_atom("<feed")


@respx.mock
async def test_arxiv_connector_builds_query() -> None:
    route = respx.get("https://export.arxiv.org/api/query").mock(
        return_value=httpx.Response(200, text=ATOM)
    )
    connector = ArxivConnector(
        "https://export.arxiv.org/api/query", bucket=TokenBucket(100, burst=10)
    )
    docs = await connector.search(SourceQuery(text="tool using agents", limit=5))
    params = route.calls.last.request.url.params
    assert params["search_query"] == "all:tool AND all:using AND all:agents"
    assert params["max_results"] == "5"
    assert len(docs) == 1
    await connector.aclose()


@respx.mock
async def test_github_connector_maps_repositories() -> None:
    respx.get("https://api.github.com/search/repositories").mock(
        return_value=httpx.Response(
            200,
            json={
                "items": [
                    {
                        "full_name": "org/repo",
                        "html_url": "https://github.com/org/repo",
                        "description": "An agent framework",
                        "stargazers_count": 1200,
                        "forks_count": 80,
                        "pushed_at": "2026-12-01T10:00:00Z",
                        "owner": {"login": "org"},
                        "topics": ["agents"],
                        "language": "Python",
                    }
                ]
            },
        )
    )
    connector = GitHubConnector("https://api.github.com", token="t", bucket=TokenBucket(100, 10))
    [doc] = await connector.search(SourceQuery(text="agents"))
    assert doc.id == "github:org/repo"
    assert doc.metadata["stars"] == 1200
    assert doc.kind is SourceKind.REPOSITORY
    await connector.aclose()


@respx.mock
async def test_github_connector_wraps_http_errors() -> None:
    respx.get("https://api.github.com/search/repositories").mock(
        return_value=httpx.Response(403, json={"message": "rate limited"})
    )
    connector = GitHubConnector("https://api.github.com", bucket=TokenBucket(100, 10))
    with pytest.raises(ToolError, match="github"):
        await connector.search(SourceQuery(text="agents"))
    await connector.aclose()


async def test_fixture_connector_filters_by_kind_terms_and_lookback() -> None:
    papers = FixtureConnector(SourceKind.PAPER)
    docs = await papers.search(SourceQuery(text="speculative decoding", limit=3))
    assert docs and all(d.kind is SourceKind.PAPER for d in docs)
    assert "Speculative" in docs[0].title
    assert await papers.search(SourceQuery(text="speculative decoding", lookback_days=1)) == []
    assert await papers.search(SourceQuery(text="zzzz qqqq")) == []
