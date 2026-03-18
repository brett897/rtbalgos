"""
Per-(segment, partner) metric accumulation with exponential moving averages.

Tracks:
  - request count & win count → win rate
  - bid values → average bid CPM
  - clearing prices → average clearing CPM
  - latency → average latency
  - gross / net revenue per request (RPM proxy)

EMA decay is configurable; smaller alpha = longer memory.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import time


@dataclass
class PartnerSegmentStats:
    """Running statistics for one (partner, segment) pair."""

    requests: int = 0
    wins: int = 0
    timeouts: int = 0

    # EMA accumulators (updated on every observation)
    ema_bid_cpm: float = 0.0
    ema_win_rate: float = 0.0
    ema_clearing_cpm: float = 0.0
    ema_net_rpm: float = 0.0     # net revenue per mille of requests
    ema_latency_ms: float = 0.0

    # Variance estimation (Welford online algorithm)
    _M2_bid: float = 0.0
    _mean_bid: float = 0.0

    last_updated: float = field(default_factory=time.time)

    def win_rate(self) -> float:
        return self.wins / self.requests if self.requests > 0 else 0.0

    def expected_net_rpm(self) -> float:
        """EMA estimate of net revenue per 1000 requests sent."""
        return self.ema_net_rpm

    def bid_std(self) -> float:
        """Standard deviation of raw bids (for UCB width estimate)."""
        if self.wins < 2:
            return 1.0  # default uncertainty
        variance = self._M2_bid / (self.wins - 1)
        return max(variance ** 0.5, 1e-6)


class MetricsTracker:
    """
    Tracks performance for every (partner_id, segment_id) pair.

    alpha: EMA smoothing factor per observation (0 < alpha <= 1).
           Higher = more weight on recent observations.
           Typical: 0.05–0.2 for stable signals; 0.3+ for fast-moving markets.
    """

    def __init__(self, alpha: float = 0.1):
        if not (0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._stats: Dict[Tuple[str, str], PartnerSegmentStats] = {}

    def _key(self, partner_id: str, segment_id: str) -> Tuple[str, str]:
        return (partner_id, segment_id)

    def get(self, partner_id: str, segment_id: str) -> PartnerSegmentStats:
        key = self._key(partner_id, segment_id)
        if key not in self._stats:
            self._stats[key] = PartnerSegmentStats()
        return self._stats[key]

    def record(
        self,
        partner_id: str,
        segment_id: str,
        bid_cpm: float,
        won: bool,
        clearing_cpm: float,
        net_revenue_cpm: float,
        latency_ms: float,
        timed_out: bool = False,
    ) -> None:
        """
        Update stats with one auction outcome.

        bid_cpm          : gross bid in CPM (0 if no bid)
        clearing_cpm     : price paid (0 if not won)
        net_revenue_cpm  : clearing minus supply cost, in CPM (0 if not won)
        """
        s = self.get(partner_id, segment_id)
        a = self.alpha

        s.requests += 1
        if timed_out:
            s.timeouts += 1
        if won:
            s.wins += 1

        # EMA updates
        s.ema_bid_cpm    = (1 - a) * s.ema_bid_cpm    + a * bid_cpm
        s.ema_win_rate   = (1 - a) * s.ema_win_rate   + a * float(won)
        s.ema_latency_ms = (1 - a) * s.ema_latency_ms + a * latency_ms

        if won:
            s.ema_clearing_cpm = (1 - a) * s.ema_clearing_cpm + a * clearing_cpm
            # net RPM = net_revenue_cpm * win_rate (expected net per request * 1000)
            # Track directly as: net RPM = net_revenue when won, 0 when lost
            s.ema_net_rpm = (1 - a) * s.ema_net_rpm + a * net_revenue_cpm
            # Welford online variance for bids
            s.wins  # already incremented
            delta = bid_cpm - s._mean_bid
            s._mean_bid += delta / s.wins
            delta2 = bid_cpm - s._mean_bid
            s._M2_bid += delta * delta2
        else:
            # No win → net_rpm contribution is 0 this round
            s.ema_net_rpm = (1 - a) * s.ema_net_rpm

        s.last_updated = time.time()

    def summary(self) -> Dict[Tuple[str, str], Dict]:
        """Return a snapshot of key metrics for all tracked pairs."""
        out = {}
        for key, s in self._stats.items():
            out[key] = {
                "requests": s.requests,
                "wins": s.wins,
                "win_rate": s.win_rate(),
                "ema_bid_cpm": round(s.ema_bid_cpm, 4),
                "ema_clearing_cpm": round(s.ema_clearing_cpm, 4),
                "ema_net_rpm": round(s.ema_net_rpm, 4),
                "ema_latency_ms": round(s.ema_latency_ms, 2),
            }
        return out
