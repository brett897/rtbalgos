"""
Algorithm 2: Floor Price & Margin Optimizer
============================================
Finds the floor price and margin for each (partner, segment) pair that maximises
net revenue (or profit), given an empirical bid distribution built from observed auctions.

Core insight
------------
Revenue from a floor f given bid distribution F(b):
    R(f) = f * P(b >= f) = f * (1 - F(f))

Differentiating and setting to zero gives the optimal floor:
    f* = (1 - F(f*)) / pdf(f*)      [implicit equation]

We solve this numerically by scanning a grid over the empirical distribution.

Margin optimization
-------------------
We earn margin m on each won impression.  If we raise our effective floor to
account for a margin requirement:
    effective_floor = supply_cost + min_margin_usd
    OR
    effective_floor = supply_cost * (1 + min_margin_pct)

Higher margins reduce competitiveness (fewer wins) but increase profit per win.
We optimise:
    Profit(m) = (clearing_price - supply_cost) * win_rate(floor(m))

where win_rate(floor) is estimated from the empirical bid CDF.

Bid landscape model
-------------------
Bids are stored in a histogram per (partner, segment).  We estimate the CCDF
P(bid >= f) from the histogram and scan floors on a log-scale grid.

Usage
-----
    opt = FloorMarginOptimizer(partners, segments)
    opt.record_bid(partner_id, segment_id, bid_cpm, supply_floor_cpm)
    new_floor, new_margin = opt.optimize(partner_id, segment_id)
    opt.reoptimize_all()          # batch update all pairs
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .models import DemandPartner, TrafficSegment


# ---------------------------------------------------------------------------
# Bid landscape per (partner, segment)
# ---------------------------------------------------------------------------

@dataclass
class BidLandscape:
    """
    Empirical bid distribution maintained as a histogram.

    Bids are stored in CPM ($/1000).  The histogram covers
    [0, max_cpm] in `n_bins` equal-width buckets.
    """
    max_cpm: float = 50.0   # clip bids above this (outlier protection)
    n_bins: int = 200

    _counts: np.ndarray = field(init=False)
    _edges: np.ndarray = field(init=False)
    _total: int = field(default=0, init=False)

    def __post_init__(self):
        self._edges = np.linspace(0.0, self.max_cpm, self.n_bins + 1)
        self._counts = np.zeros(self.n_bins, dtype=np.float64)

    def record(self, bid_cpm: float, weight: float = 1.0) -> None:
        """Add a bid observation (weight allows importance-weighting)."""
        bid_cpm = min(bid_cpm, self.max_cpm)
        if bid_cpm <= 0:
            return
        idx = int(bid_cpm / self.max_cpm * self.n_bins)
        idx = min(idx, self.n_bins - 1)
        self._counts[idx] += weight
        self._total += 1

    def ccdf(self, floor_cpm: float) -> float:
        """
        P(bid >= floor_cpm)  – fraction of bids that clear the floor.
        Returns 0 if no observations.
        """
        if self._total == 0:
            return 0.0
        floor_cpm = max(0.0, floor_cpm)
        idx = int(floor_cpm / self.max_cpm * self.n_bins)
        idx = min(idx, self.n_bins)
        above = self._counts[idx:].sum()
        return float(above / self._counts.sum()) if self._counts.sum() > 0 else 0.0

    def mean_bid_above(self, floor_cpm: float) -> float:
        """E[bid | bid >= floor_cpm] – average clearing price above floor."""
        idx = int(floor_cpm / self.max_cpm * self.n_bins)
        idx = min(idx, self.n_bins)
        mask = self._counts[idx:]
        if mask.sum() == 0:
            return 0.0
        midpoints = (self._edges[idx:-1] + self._edges[idx + 1:]) / 2
        return float(np.dot(midpoints, mask) / mask.sum())

    def observations(self) -> int:
        return self._total

    def decay(self, factor: float = 0.95) -> None:
        """Age-weight older observations (call periodically to track market shifts)."""
        self._counts *= factor
        # Recompute total from counts
        self._total = int(self._counts.sum())


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

class FloorMarginOptimizer:
    """
    Optimizes floor prices and margins per (partner, segment) pair.

    Parameters
    ----------
    partners            : list of DemandPartner
    segments            : list of TrafficSegment
    min_margin_usd_cpm  : absolute minimum margin per mille (hard constraint)
    target_margin_pct   : soft target margin as % of clearing price (0–1)
    decay_period        : how many observations between landscape decay calls
    floor_grid_points   : resolution of the floor-scan grid
    """

    def __init__(
        self,
        partners: List[DemandPartner],
        segments: List[TrafficSegment],
        min_margin_usd_cpm: float = 0.10,
        target_margin_pct: float = 0.20,
        decay_period: int = 1000,
        floor_grid_points: int = 200,
    ):
        self.partners = {p.id: p for p in partners}
        self.segments = {s.id: s for s in segments}
        self.min_margin_usd_cpm = min_margin_usd_cpm
        self.target_margin_pct = target_margin_pct
        self.decay_period = decay_period
        self.floor_grid_points = floor_grid_points

        # Bid landscapes
        self._landscapes: Dict[Tuple[str, str], BidLandscape] = {}
        self._obs_since_decay: int = 0

        # Current recommended floors (CPM) and margins (fraction)
        self._floors: Dict[Tuple[str, str], float] = {}
        self._margins: Dict[Tuple[str, str], float] = {}

    # ------------------------------------------------------------------
    # Data ingestion
    # ------------------------------------------------------------------

    def record_bid(
        self,
        partner_id: str,
        segment_id: str,
        bid_cpm: float,
        supply_floor_cpm: float = 0.0,
    ) -> None:
        """Record an observed bid for landscape estimation."""
        key = (partner_id, segment_id)
        if key not in self._landscapes:
            self._landscapes[key] = BidLandscape()
        if bid_cpm > 0:
            self._landscapes[key].record(bid_cpm)

        self._obs_since_decay += 1
        if self._obs_since_decay >= self.decay_period:
            self._decay_all()
            self._obs_since_decay = 0

    def record_no_bid(self, partner_id: str, segment_id: str) -> None:
        """Record a no-bid (zero bid).  Counted in CCDF denominator via BidLandscape."""
        # We don't add it to the landscape histogram (bid=0 is handled by CCDF returning
        # a fraction of the non-zero observations that cleared the floor).
        # But we still decay if needed.
        self._obs_since_decay += 1
        if self._obs_since_decay >= self.decay_period:
            self._decay_all()
            self._obs_since_decay = 0

    # ------------------------------------------------------------------
    # Floor optimisation
    # ------------------------------------------------------------------

    def optimal_floor(
        self,
        partner_id: str,
        segment_id: str,
        supply_floor_cpm: float = 0.0,
    ) -> float:
        """
        Find the floor f* that maximises expected gross revenue:
            R(f) = f * P(bid >= f)

        The floor is bounded below by max(supply_floor_cpm, min_margin_floor).

        Returns the optimal floor in CPM, or supply_floor_cpm if insufficient data.
        """
        key = (partner_id, segment_id)
        landscape = self._landscapes.get(key)
        if landscape is None or landscape.observations() < 20:
            # Not enough data – stay at supply floor + minimum margin
            return supply_floor_cpm + self.min_margin_usd_cpm

        min_floor = max(supply_floor_cpm + self.min_margin_usd_cpm, 0.0)
        max_floor = landscape.max_cpm

        grid = np.linspace(min_floor, max_floor, self.floor_grid_points)
        revenues = np.array([f * landscape.ccdf(f) for f in grid])

        best_idx = int(np.argmax(revenues))
        return float(grid[best_idx])

    # ------------------------------------------------------------------
    # Margin optimisation
    # ------------------------------------------------------------------

    def optimal_margin(
        self,
        partner_id: str,
        segment_id: str,
        supply_floor_cpm: float = 0.0,
    ) -> float:
        """
        Find the margin m* (as a fraction of clearing price) that maximises
        expected profit:
            Profit(m) = (clearing_price(f(m)) - supply_floor) * P(bid >= f(m))

        where f(m) = supply_floor_cpm / (1 - m)  is the floor needed to guarantee
        margin m on every cleared impression.

        Returns a margin fraction in [0, 1).
        """
        key = (partner_id, segment_id)
        landscape = self._landscapes.get(key)
        if landscape is None or landscape.observations() < 20:
            return self.target_margin_pct

        # Scan margin grid from 0 to some max practical margin
        margin_grid = np.linspace(0.01, 0.80, self.floor_grid_points)
        best_profit = -math.inf
        best_margin = self.target_margin_pct

        for m in margin_grid:
            # Floor needed to guarantee at least margin m
            effective_floor = supply_floor_cpm / (1.0 - m) if m < 1.0 else math.inf
            effective_floor = max(effective_floor, self.min_margin_usd_cpm)

            fill_rate = landscape.ccdf(effective_floor)
            if fill_rate <= 0:
                continue
            avg_clearing = landscape.mean_bid_above(effective_floor)
            profit_per_mille = (avg_clearing - supply_floor_cpm) * fill_rate
            if profit_per_mille > best_profit:
                best_profit = profit_per_mille
                best_margin = float(m)

        return best_margin

    # ------------------------------------------------------------------
    # Combined optimisation
    # ------------------------------------------------------------------

    def optimize(
        self,
        partner_id: str,
        segment_id: str,
        supply_floor_cpm: float = 0.0,
    ) -> Tuple[float, float]:
        """
        Return (optimal_floor_cpm, optimal_margin_fraction) for this pair.
        Caches the result in _floors / _margins.
        """
        floor = self.optimal_floor(partner_id, segment_id, supply_floor_cpm)
        margin = self.optimal_margin(partner_id, segment_id, supply_floor_cpm)

        # Reconcile: the floor implied by the margin might exceed the revenue-optimal floor.
        # We take the max so both constraints are satisfied.
        margin_floor = supply_floor_cpm / (1.0 - margin) if margin < 1.0 else floor
        final_floor = max(floor, margin_floor)

        key = (partner_id, segment_id)
        self._floors[key] = final_floor
        self._margins[key] = margin
        return final_floor, margin

    def reoptimize_all(self) -> Dict[Tuple[str, str], Tuple[float, float]]:
        """
        Re-run optimize() for every (partner, segment) pair that has data.
        Returns a dict of {(partner_id, segment_id): (floor_cpm, margin)}.
        """
        results = {}
        for (pid, sid) in list(self._landscapes.keys()):
            supply_floor = 0.0
            seg = self.segments.get(sid)
            if seg is not None:
                supply_floor = seg.supply_floor_usd * 1000.0  # to CPM
            results[(pid, sid)] = self.optimize(pid, sid, supply_floor)
        return results

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get_floor(self, partner_id: str, segment_id: str) -> float:
        """Return the last computed floor CPM, or the partner's global floor."""
        key = (partner_id, segment_id)
        if key in self._floors:
            return self._floors[key]
        partner = self.partners.get(partner_id)
        return partner.bid_floor_usd * 1000.0 if partner else 0.0

    def get_margin(self, partner_id: str, segment_id: str) -> float:
        """Return the last computed margin fraction."""
        key = (partner_id, segment_id)
        return self._margins.get(key, self.target_margin_pct)

    # ------------------------------------------------------------------
    # Revenue / profit projection
    # ------------------------------------------------------------------

    def projected_revenue(
        self,
        partner_id: str,
        segment_id: str,
        floor_cpm: Optional[float] = None,
        qps: float = 1.0,
    ) -> Dict[str, float]:
        """
        Project gross revenue, net profit, and fill rate at given floor and QPS.
        Useful for scenario analysis before applying a new floor.
        """
        key = (partner_id, segment_id)
        landscape = self._landscapes.get(key)
        if landscape is None or landscape.observations() < 5:
            return {"fill_rate": 0.0, "gross_rpm": 0.0, "net_rpm": 0.0}

        if floor_cpm is None:
            floor_cpm = self.get_floor(partner_id, segment_id)

        seg = self.segments.get(segment_id)
        supply_cpm = (seg.supply_floor_usd * 1000.0) if seg else 0.0

        fill_rate = landscape.ccdf(floor_cpm)
        avg_clearing = landscape.mean_bid_above(floor_cpm)
        gross_rpm = avg_clearing * fill_rate
        net_rpm = (avg_clearing - supply_cpm) * fill_rate

        return {
            "fill_rate": round(fill_rate, 4),
            "gross_rpm": round(gross_rpm, 4),
            "net_rpm": round(net_rpm, 4),
            "impressions_per_second": round(fill_rate * qps, 2),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _decay_all(self) -> None:
        for landscape in self._landscapes.values():
            landscape.decay(0.95)
