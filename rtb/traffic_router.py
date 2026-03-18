"""
Algorithm 1: QPS-Aware Traffic Router
======================================
Decides which demand partner(s) to send each bid request to, subject to per-partner
QPS caps and a global QPS budget, while maximising expected net revenue.

Strategy: Upper Confidence Bound (UCB1) bandit
----------------------------------------------
Each (partner, segment) pair is treated as a bandit arm.  The UCB score balances:
  - exploitation: the EMA net RPM already observed for this pair
  - exploration:  a confidence bonus that shrinks as we gather more data

QPS budget is then allocated proportionally to UCB scores, subject to each
partner's hard cap.  A token-bucket enforces the per-partner QPS limit in real time.

Rebalancing
-----------
Call `rebalance()` periodically (e.g. every 60 s or every N auctions) to recompute
QPS allocations from the latest metrics snapshot.

Usage example
-------------
    router = TrafficRouter(partners, segments, total_qps=5000)
    router.rebalance(metrics)

    # per incoming request:
    partner = router.select_partner(segment)
    if partner is not None:
        floor = router.get_floor(partner, segment)
        # ... fire bid request ...
        router.record_result(result)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .models import BidResult, DemandPartner, TrafficSegment
from .metrics import MetricsTracker


# ---------------------------------------------------------------------------
# Token bucket – enforces per-partner QPS in real time
# ---------------------------------------------------------------------------

@dataclass
class TokenBucket:
    """
    Leaky-token bucket for QPS rate limiting.

    `capacity` tokens accumulate at `rate` tokens/second up to `capacity`.
    Consuming a token (one bid request) succeeds iff at least one token is available.
    """
    rate: float          # tokens per second (= allowed QPS)
    capacity: float      # burst capacity (set equal to rate for strict 1-second windows)
    _tokens: float = field(init=False)
    _last_refill: float = field(init=False)

    def __post_init__(self):
        self._tokens = self.capacity
        self._last_refill = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last_refill = now

    def advance(self, dt_seconds: float) -> None:
        """Advance the bucket by a specified amount of virtual time (for simulation)."""
        self._tokens = min(self.capacity, self._tokens + dt_seconds * self.rate)
        self._last_refill = time.monotonic()  # anchor so real-time drift is ignored

    def consume(self, n: float = 1.0) -> bool:
        """Returns True and deducts a token if budget is available."""
        self._refill()
        if self._tokens >= n:
            self._tokens -= n
            return True
        return False

    def available(self) -> float:
        self._refill()
        return self._tokens

    def set_rate(self, rate: float) -> None:
        self._refill()   # preserve current tokens before changing rate
        self.rate = rate
        self.capacity = rate  # keep capacity = 1-second burst


# ---------------------------------------------------------------------------
# Traffic Router
# ---------------------------------------------------------------------------

class TrafficRouter:
    """
    Routes supply traffic to demand partners to maximise net revenue
    within QPS constraints.

    Parameters
    ----------
    partners        : list of DemandPartner
    segments        : list of TrafficSegment
    total_qps       : total QPS budget available on the supply side
    ucb_c           : exploration constant for UCB (higher = more exploration)
    min_obs_before_exploit : minimum observations before trusting a partner's score
    """

    def __init__(
        self,
        partners: List[DemandPartner],
        segments: List[TrafficSegment],
        total_qps: float,
        ucb_c: float = 0.5,
        min_obs_before_exploit: int = 30,
    ):
        self.partners = {p.id: p for p in partners}
        self.segments = {s.id: s for s in segments}
        self.total_qps = total_qps
        self.ucb_c = ucb_c
        self.min_obs_before_exploit = min_obs_before_exploit

        # Token buckets – initialise at even split
        initial_qps = total_qps / max(len(partners), 1)
        self._buckets: Dict[str, TokenBucket] = {
            p.id: TokenBucket(
                rate=min(initial_qps, p.max_qps),
                capacity=min(initial_qps, p.max_qps),
            )
            for p in partners
        }

        # Allocated QPS per partner (updated by rebalance)
        self._allocations: Dict[str, float] = {
            p.id: min(initial_qps, p.max_qps) for p in partners
        }

        self._metrics = MetricsTracker(alpha=0.1)
        self._total_requests: int = 0

    # ------------------------------------------------------------------
    # Core selection logic
    # ------------------------------------------------------------------

    def select_partner(self, segment: TrafficSegment) -> Optional[DemandPartner]:
        """
        Pick the best demand partner for this segment, respecting QPS budgets.

        Returns None if all partners are QPS-exhausted or have no capacity.
        """
        best_partner: Optional[DemandPartner] = None
        best_score = -math.inf

        for pid, partner in self.partners.items():
            # Skip if token bucket is dry for this partner
            if self._buckets[pid].available() < 1.0:
                continue

            score = self._ucb_score(pid, segment.id)
            if score > best_score:
                best_score = score
                best_partner = partner

        if best_partner is not None:
            self._buckets[best_partner.id].consume()
            self._total_requests += 1

        return best_partner

    def select_partners_ranked(
        self, segment: TrafficSegment, top_n: int = 3
    ) -> List[DemandPartner]:
        """
        Return up to `top_n` partners ranked by UCB score (for parallel/waterfall routing).
        Each selected partner has its QPS token consumed.
        """
        scored = []
        for pid, partner in self.partners.items():
            if self._buckets[pid].available() >= 1.0:
                scored.append((self._ucb_score(pid, segment.id), partner))

        scored.sort(key=lambda x: x[0], reverse=True)
        selected = []
        for _, partner in scored[:top_n]:
            self._buckets[partner.id].consume()
            selected.append(partner)

        self._total_requests += len(selected)
        return selected

    # ------------------------------------------------------------------
    # UCB score computation
    # ------------------------------------------------------------------

    def _ucb_score(self, partner_id: str, segment_id: str) -> float:
        """
        UCB1 score for (partner, segment):

            score = ema_net_rpm + c * sqrt(log(N) / n_ij)

        where N = total requests across all arms, n_ij = requests for this arm.
        For under-observed arms we return +inf to force initial exploration.
        """
        stats = self._metrics.get(partner_id, segment_id)
        n = stats.requests

        if n < self.min_obs_before_exploit:
            # Force exploration for cold arms; add small random tiebreak
            import random
            return math.inf + random.random()

        N = max(self._total_requests, 1)
        exploitation = stats.ema_net_rpm
        exploration = self.ucb_c * math.sqrt(math.log(N) / n)
        return exploitation + exploration

    # ------------------------------------------------------------------
    # QPS rebalancing
    # ------------------------------------------------------------------

    def rebalance(self) -> Dict[str, float]:
        """
        Recompute QPS allocations across all partners based on current metrics.

        Strategy:
          1. Compute a "value score" per partner = weighted average net RPM across
             all segments (weighted by segment request share).
          2. Normalise scores to sum to 1 → proportional QPS allocation.
          3. Clamp to each partner's [min_qps, max_qps] range.
          4. Re-distribute any leftover QPS from clamped partners.

        Returns the new allocation dict {partner_id: qps}.
        """
        scores: Dict[str, float] = {}
        for pid, partner in self.partners.items():
            seg_scores = []
            for sid in self.segments:
                stats = self._metrics.get(pid, sid)
                if stats.requests >= self.min_obs_before_exploit:
                    seg_scores.append(stats.ema_net_rpm)
            # Fall back to a flat score of 1.0 for unexplored partners
            scores[pid] = sum(seg_scores) / len(seg_scores) if seg_scores else 1.0

        allocations = self._proportional_allocation(scores)
        self._apply_allocations(allocations)
        self._allocations = allocations
        return allocations

    def _proportional_allocation(
        self, scores: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Distribute `total_qps` proportionally to scores, respecting partner caps.

        Handles clamping iteratively: partners that hit their cap release excess
        budget back to the uncapped pool.
        """
        # Shift scores so minimum is 0, then add small epsilon to avoid 0-weight
        min_score = min(scores.values(), default=0.0)
        adjusted = {pid: max(s - min_score + 1e-6, 1e-6) for pid, s in scores.items()}

        remaining_qps = self.total_qps
        uncapped = set(self.partners.keys())
        allocation: Dict[str, float] = {}

        for _ in range(len(self.partners) + 1):
            if not uncapped:
                break
            total_weight = sum(adjusted[pid] for pid in uncapped)
            new_uncapped = set()
            for pid in uncapped:
                partner = self.partners[pid]
                share = (adjusted[pid] / total_weight) * remaining_qps
                if share >= partner.max_qps:
                    allocation[pid] = partner.max_qps
                    remaining_qps -= partner.max_qps
                elif share <= partner.min_qps:
                    allocation[pid] = partner.min_qps
                    remaining_qps -= partner.min_qps
                else:
                    new_uncapped.add(pid)
            uncapped = new_uncapped

        # Final pass for uncapped remainder
        if uncapped:
            total_weight = sum(adjusted[pid] for pid in uncapped)
            for pid in uncapped:
                partner = self.partners[pid]
                share = (adjusted[pid] / total_weight) * remaining_qps
                allocation[pid] = max(partner.min_qps, min(partner.max_qps, share))

        return allocation

    def _apply_allocations(self, allocations: Dict[str, float]) -> None:
        for pid, qps in allocations.items():
            self._buckets[pid].set_rate(qps)

    # ------------------------------------------------------------------
    # Result recording
    # ------------------------------------------------------------------

    def record_result(self, result: BidResult) -> None:
        """Feed auction outcome back into the metrics tracker."""
        req = result.request
        # Express all values in CPM (per-mille) for comparability
        cpm_scale = 1000.0
        bid_cpm = result.bid_received_usd * cpm_scale
        clearing_cpm = result.clearing_price_usd * cpm_scale
        net_rev_cpm = result.net_revenue_usd * cpm_scale
        timed_out = result.latency_ms >= req.partner.timeout_ms

        self._metrics.record(
            partner_id=req.partner.id,
            segment_id=req.segment.id,
            bid_cpm=bid_cpm,
            won=result.won,
            clearing_cpm=clearing_cpm,
            net_revenue_cpm=net_rev_cpm,
            latency_ms=result.latency_ms,
            timed_out=timed_out,
        )

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    def current_allocations(self) -> Dict[str, float]:
        return dict(self._allocations)

    def metrics_summary(self) -> Dict:
        return self._metrics.summary()

    def qps_available(self) -> Dict[str, float]:
        return {pid: self._buckets[pid].available() for pid in self.partners}

    def tick(self, dt_seconds: float) -> None:
        """
        Advance all token buckets by `dt_seconds` of virtual time.
        Call this in simulation loops to decouple QPS enforcement from wall-clock speed.
        """
        for bucket in self._buckets.values():
            bucket.advance(dt_seconds)
