"""In-process metrics with a Prometheus text exposition.

Counters and histograms are enough for what we need to watch (LLM latency,
token spend, tool failures, queue depth). Keeping it in-house avoids a hard
dependency on ``prometheus_client`` while emitting the same wire format.
"""

from __future__ import annotations

import bisect
import threading
from collections import defaultdict
from collections.abc import Mapping

Labels = tuple[tuple[str, str], ...]

_DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


def _labels(labels: Mapping[str, str] | None) -> Labels:
    return tuple(sorted((labels or {}).items()))


def _fmt_labels(labels: Labels, extra: Mapping[str, str] | None = None) -> str:
    items = list(labels) + list((extra or {}).items())
    if not items:
        return ""
    body = ",".join(f'{k}="{v}"' for k, v in items)
    return "{" + body + "}"


class Metrics:
    def __init__(self, buckets: tuple[float, ...] = _DEFAULT_BUCKETS) -> None:
        self._lock = threading.Lock()
        self._buckets = buckets
        self._counters: dict[str, dict[Labels, float]] = defaultdict(dict)
        self._gauges: dict[str, dict[Labels, float]] = defaultdict(dict)
        self._hist: dict[str, dict[Labels, list[float]]] = defaultdict(dict)
        self._hist_sum: dict[str, dict[Labels, float]] = defaultdict(dict)

    def inc(self, name: str, value: float = 1.0, labels: Mapping[str, str] | None = None) -> None:
        key = _labels(labels)
        with self._lock:
            series = self._counters[name]
            series[key] = series.get(key, 0.0) + value

    def set_gauge(self, name: str, value: float, labels: Mapping[str, str] | None = None) -> None:
        with self._lock:
            self._gauges[name][_labels(labels)] = value

    def observe(self, name: str, value: float, labels: Mapping[str, str] | None = None) -> None:
        key = _labels(labels)
        with self._lock:
            counts = self._hist[name].setdefault(key, [0.0] * (len(self._buckets) + 1))
            counts[bisect.bisect_left(self._buckets, value)] += 1
            self._hist_sum[name][key] = self._hist_sum[name].get(key, 0.0) + value

    def counter(self, name: str, labels: Mapping[str, str] | None = None) -> float:
        return self._counters.get(name, {}).get(_labels(labels), 0.0)

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            for name, series in sorted(self._counters.items()):
                lines.append(f"# TYPE {name} counter")
                lines += [f"{name}{_fmt_labels(k)} {v}" for k, v in series.items()]
            for name, series in sorted(self._gauges.items()):
                lines.append(f"# TYPE {name} gauge")
                lines += [f"{name}{_fmt_labels(k)} {v}" for k, v in series.items()]
            for name, hseries in sorted(self._hist.items()):
                lines.append(f"# TYPE {name} histogram")
                for key, counts in hseries.items():
                    cumulative = 0.0
                    for bound, count in zip((*self._buckets, float("inf")), counts, strict=True):
                        cumulative += count
                        le = "+Inf" if bound == float("inf") else str(bound)
                        lines.append(f"{name}_bucket{_fmt_labels(key, {'le': le})} {cumulative}")
                    lines.append(f"{name}_count{_fmt_labels(key)} {cumulative}")
                    lines.append(f"{name}_sum{_fmt_labels(key)} {self._hist_sum[name][key]}")
        return "\n".join(lines) + "\n"

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._hist.clear()
            self._hist_sum.clear()


metrics = Metrics()
