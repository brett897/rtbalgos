"""
Monte Carlo RTB Simulator
==========================
Simulates the RTB auction loop so both algorithms can be tested and tuned
offline before touching live traffic.

Each demand partner has a synthetic bid distribution parameterized by
(mu_cpm, sigma_cpm, fill_rate).  Bids are drawn from a log-normal
distribution; each partner fills only `fill_rate` fraction of requests
(the rest return no-bid).

The simulator drives a full episode:
  1. Generate a bid request for a random (or specified) segment.
  2. The TrafficRouter selects a partner.
  3. The simulator draws a synthetic bid.
  4. The BidResult is fed back to both algorithms.
  5. The FloorMarginOptimizer reoptimizes every `reopt_interval` auctions.
  6. The TrafficRouter rebalances every `rebalance_interval` auctions.

Summary statistics are collected and returned at the end of each episode.
"""
from __future__ import annotations

import math
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .models import BidRequest, BidResult, DemandPartner, TrafficSegment
from .traffic_router import TrafficRouter
from .floor_optimizer import FloorMarginOptimizer


@dataclass
class PartnerProfile:
    """Synthetic bid distribution for a demand partner × segment combination."""
    partner_id: str
    segment_id: str
    mu_cpm: float       # mean bid (lognormal mu in CPM space)
    sigma_cpm: float    # std dev of log-normal in CPM space
    fill_rate: float    # P(partner returns a bid at all)
    latency_mean_ms: float = 80.0
    latency_std_ms: float = 20.0

    def sample_bid(self) -> Tuple[float, float]:
        """
        Return (bid_cpm, latency_ms).
        bid_cpm = 0 represents a no-bid.
        """
        latency = max(1.0, random.gauss(self.latency_mean_ms, self.latency_std_ms))
        if random.random() > self.fill_rate:
            return 0.0, latency
        # Log-normal parameterised by desired mean and std
        # mu_ln, sigma_ln derived from CPM-space mean/std
        sigma_cpm = max(self.sigma_cpm, 1e-6)
        sigma_ln = math.sqrt(math.log(1 + (sigma_cpm / self.mu_cpm) ** 2))
        mu_ln = math.log(self.mu_cpm) - 0.5 * sigma_ln ** 2
        bid = np.random.lognormal(mu_ln, sigma_ln)
        return float(max(bid, 0.0)), latency


@dataclass
class EpisodeStats:
    """Aggregate stats for one simulation run."""
    total_requests: int = 0
    total_wins: int = 0
    total_no_bids: int = 0
    total_gross_revenue_cpm_sum: float = 0.0    # sum of clearing CPMs on wins
    total_net_revenue_cpm_sum: float = 0.0
    rebalances: int = 0
    reoptimizations: int = 0
    partner_wins: Dict[str, int] = field(default_factory=dict)
    partner_revenue: Dict[str, float] = field(default_factory=dict)
    wall_time_s: float = 0.0

    @property
    def fill_rate(self) -> float:
        return self.total_wins / self.total_requests if self.total_requests else 0.0

    @property
    def avg_clearing_cpm(self) -> float:
        return self.total_gross_revenue_cpm_sum / self.total_wins if self.total_wins else 0.0

    @property
    def avg_net_rpm(self) -> float:
        """Average net revenue per mille of requests sent."""
        return (self.total_net_revenue_cpm_sum / self.total_requests * 1000.0
                if self.total_requests else 0.0)

    def report(self) -> str:
        lines = [
            "=== Episode Summary ===",
            f"  Requests       : {self.total_requests:,}",
            f"  Wins           : {self.total_wins:,}  ({self.fill_rate:.1%})",
            f"  No-bids        : {self.total_no_bids:,}",
            f"  Avg clearing   : ${self.avg_clearing_cpm:.3f} CPM",
            f"  Avg net RPM    : ${self.avg_net_rpm:.3f}",
            f"  Rebalances     : {self.rebalances}",
            f"  Reoptimizations: {self.reoptimizations}",
            f"  Wall time      : {self.wall_time_s:.2f}s",
            "",
            "  Partner breakdown:",
        ]
        for pid, wins in sorted(self.partner_wins.items(), key=lambda x: -x[1]):
            rev = self.partner_revenue.get(pid, 0.0)
            lines.append(f"    {pid}: {wins:,} wins, ${rev:.4f} net revenue")
        return "\n".join(lines)


class Simulator:
    """
    Runs the RTB auction loop against synthetic bid distributions.

    Parameters
    ----------
    partners            : DemandPartner list
    segments            : TrafficSegment list
    profiles            : PartnerProfile list (bid distributions)
    total_qps           : supply-side QPS budget
    rebalance_interval  : rebalance traffic router every N auctions
    reopt_interval      : re-run floor/margin optimizer every N auctions
    ucb_c               : exploration constant for TrafficRouter
    min_margin_cpm      : minimum margin passed to FloorMarginOptimizer
    target_margin_pct   : target margin fraction
    """

    def __init__(
        self,
        partners: List[DemandPartner],
        segments: List[TrafficSegment],
        profiles: List[PartnerProfile],
        total_qps: float = 1000.0,
        rebalance_interval: int = 500,
        reopt_interval: int = 200,
        ucb_c: float = 0.5,
        min_margin_cpm: float = 0.10,
        target_margin_pct: float = 0.20,
    ):
        self.partners = partners
        self.segments = segments
        self.total_qps = total_qps
        self.rebalance_interval = rebalance_interval
        self.reopt_interval = reopt_interval

        # Build lookup: (partner_id, segment_id) → PartnerProfile
        self._profiles: Dict[Tuple[str, str], PartnerProfile] = {
            (p.partner_id, p.segment_id): p for p in profiles
        }

        self.router = TrafficRouter(
            partners=partners,
            segments=segments,
            total_qps=total_qps,
            ucb_c=ucb_c,
        )
        self.optimizer = FloorMarginOptimizer(
            partners=partners,
            segments=segments,
            min_margin_usd_cpm=min_margin_cpm,
            target_margin_pct=target_margin_pct,
        )

    def run_episode(
        self,
        n_auctions: int = 10_000,
        segment_weights: Optional[Dict[str, float]] = None,
        seed: Optional[int] = None,
        supply_qps: Optional[float] = None,
    ) -> EpisodeStats:
        """
        Simulate `n_auctions` bid requests and return aggregate stats.

        segment_weights : optional dict of segment_id → relative weight for
                          choosing which segment to serve each request.
        supply_qps      : simulated supply-side arrival rate (requests/second).
                          Drives the virtual clock so token buckets refill correctly
                          regardless of wall-clock speed.  Defaults to total_qps.
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        seg_ids = [s.id for s in self.segments]
        if segment_weights:
            total_w = sum(segment_weights.get(sid, 1.0) for sid in seg_ids)
            weights = [segment_weights.get(sid, 1.0) / total_w for sid in seg_ids]
        else:
            weights = [1.0 / len(seg_ids)] * len(seg_ids)

        stats = EpisodeStats()
        t0 = time.monotonic()

        seg_map = {s.id: s for s in self.segments}
        # Virtual time: each auction represents 1/supply_qps seconds elapsed
        effective_supply_qps = supply_qps if supply_qps is not None else self.total_qps
        dt_per_auction = 1.0 / max(effective_supply_qps, 1.0)

        for i in range(n_auctions):
            # Advance virtual clock so token buckets refill at the correct simulated rate
            self.router.tick(dt_per_auction)
            # Pick a segment for this request
            sid = random.choices(seg_ids, weights=weights, k=1)[0]
            segment = seg_map[sid]

            # Router selects a partner (respects QPS budgets)
            partner = self.router.select_partner(segment)
            if partner is None:
                # All partners QPS-exhausted; skip this request
                continue

            # Get the floor the optimizer recommends for this pair
            floor_cpm = self.optimizer.get_floor(partner.id, segment.id)
            floor_usd = floor_cpm / 1000.0

            # Build bid request
            req = BidRequest(
                request_id=str(uuid.uuid4()),
                segment=segment,
                partner=partner,
                floor_sent_usd=floor_usd,
            )

            # Simulate partner response
            profile_key = (partner.id, segment.id)
            profile = self._profiles.get(profile_key)
            bid_cpm, latency_ms = (
                profile.sample_bid() if profile else (0.0, 80.0)
            )
            bid_usd = bid_cpm / 1000.0

            # Determine auction outcome
            won = bid_usd >= floor_usd and bid_cpm > 0
            clearing_usd = floor_usd if won else 0.0  # first-price floor model

            result = BidResult(
                request=req,
                bid_received_usd=bid_usd,
                won=won,
                clearing_price_usd=clearing_usd,
                latency_ms=latency_ms,
            )

            # Feed back to both algorithms
            self.router.record_result(result)
            self.optimizer.record_bid(
                partner.id, segment.id, bid_cpm, segment.supply_floor_usd * 1000.0
            )
            if bid_cpm == 0:
                self.optimizer.record_no_bid(partner.id, segment.id)

            # Accumulate stats
            stats.total_requests += 1
            if won:
                stats.total_wins += 1
                stats.total_gross_revenue_cpm_sum += result.clearing_price_usd * 1000.0
                stats.total_net_revenue_cpm_sum += result.net_revenue_usd * 1000.0
                stats.partner_wins[partner.id] = stats.partner_wins.get(partner.id, 0) + 1
                stats.partner_revenue[partner.id] = (
                    stats.partner_revenue.get(partner.id, 0.0) + result.net_revenue_usd
                )
            else:
                if bid_cpm == 0:
                    stats.total_no_bids += 1

            # Periodic rebalance / reoptimize
            if (i + 1) % self.reopt_interval == 0:
                self.optimizer.reoptimize_all()
                stats.reoptimizations += 1

            if (i + 1) % self.rebalance_interval == 0:
                self.router.rebalance()
                stats.rebalances += 1

        stats.wall_time_s = time.monotonic() - t0
        return stats
