from datetime import UTC, datetime, timedelta

from argus.core.models import Document, SignalScore, SourceKind
from argus.scoring import SignalScorer

NOW = datetime(2026, 12, 1, tzinfo=UTC)


def make(
    i: int, summary: str, *, age: float = 1, kind: SourceKind = SourceKind.PAPER, **meta: object
) -> Document:
    return Document(
        id=f"d{i}",
        kind=kind,
        title=f"Title {i}",
        url=f"https://example.org/{i}",
        summary=summary,
        source="t",
        published_at=NOW - timedelta(days=age),
        metadata=dict(meta),
    )


def test_composite_punishes_a_single_weak_axis() -> None:
    balanced = SignalScore(relevance=0.6, novelty=0.6, momentum=0.6, credibility=0.6)
    lopsided = SignalScore(relevance=1.0, novelty=1.0, momentum=1.0, credibility=0.01)
    assert balanced.composite > lopsided.composite


def test_recency_decays_with_half_life() -> None:
    scorer = SignalScorer(half_life_days=10, now=NOW)
    assert scorer.recency(make(1, "x", age=0)) == 1.0
    assert abs(scorer.recency(make(1, "x", age=10)) - 0.5) < 1e-6


def test_relevance_tracks_topic_overlap() -> None:
    scorer = SignalScorer(now=NOW)
    on_topic = make(1, "Speculative decoding reduces inference latency.")
    off_topic = make(2, "Protein folding with diffusion models.")
    topic = "speculative decoding latency"
    assert scorer.relevance(topic, on_topic) > scorer.relevance(topic, off_topic)


def test_repository_momentum_uses_recent_stars() -> None:
    hot = make(1, "x", kind=SourceKind.REPOSITORY, stars=1000, stars_last_30d=600)
    cold = make(2, "x", kind=SourceKind.REPOSITORY, stars=1000, stars_last_30d=5)
    assert SignalScorer.momentum(hot) > SignalScorer.momentum(cold)


def test_near_duplicates_lose_novelty() -> None:
    scorer = SignalScorer(now=NOW)
    text = "Critic loops reduce hallucinated citations in research agents by a wide margin."
    docs = [
        make(1, text, citations=50, venue_score=0.8),
        make(2, text, citations=50, venue_score=0.8),
    ]
    ranked = scorer.rank("critic hallucinated citations", docs)
    novelties = sorted(r.score.novelty for r in ranked)
    assert novelties[0] < novelties[1] * 0.6


def test_rank_orders_by_composite() -> None:
    scorer = SignalScorer(now=NOW)
    docs = [
        make(1, "Agents and tool use planning results.", citations=80, venue_score=0.9),
        make(2, "Unrelated topic about gardening.", age=40, citations=1, venue_score=0.2),
    ]
    ranked = scorer.rank("agents tool use planning", docs)
    assert [r.document.id for r in ranked] == ["d1", "d2"]
    assert scorer.rank("anything", []) == []


def test_idf_downweights_terms_common_to_the_whole_feed() -> None:
    scorer = SignalScorer(now=NOW)
    docs = [make(i, f"Agents paper {i} about planning and tools.") for i in range(6)]
    docs.append(make(99, "Agents face prompt injection from retrieved content."))
    ranked = {
        r.document.id: r.score.relevance for r in scorer.rank("prompt injection agents", docs)
    }
    assert ranked["d99"] > 2 * ranked["d0"]
