"""Tests for the FloorMarginOptimizer (Algorithm 2)."""
import pytest
import numpy as np
from rtb.models import DemandPartner, TrafficSegment
from rtb.floor_optimizer import BidLandscape, FloorMarginOptimizer


# ---------------------------------------------------------------------------
# BidLandscape
# ---------------------------------------------------------------------------

class TestBidLandscape:
    def test_ccdf_all_above_zero(self):
        bl = BidLandscape()
        for _ in range(100):
            bl.record(3.0)
        assert bl.ccdf(0.0) == pytest.approx(1.0, abs=0.01)
        assert bl.ccdf(2.0) > 0.9
        assert bl.ccdf(10.0) == 0.0

    def test_ccdf_decreases_with_floor(self):
        bl = BidLandscape()
        np.random.seed(1)
        for _ in range(200):
            bl.record(np.random.uniform(0.5, 5.0))
        floors = [0.5, 1.0, 2.0, 4.0]
        ccdfs = [bl.ccdf(f) for f in floors]
        for i in range(len(ccdfs) - 1):
            assert ccdfs[i] >= ccdfs[i + 1]

    def test_mean_bid_above_increases_with_floor(self):
        bl = BidLandscape()
        np.random.seed(2)
        for _ in range(300):
            bl.record(np.random.uniform(0.1, 10.0))
        m1 = bl.mean_bid_above(1.0)
        m5 = bl.mean_bid_above(5.0)
        assert m5 > m1

    def test_decay_reduces_total(self):
        bl = BidLandscape()
        for _ in range(100):
            bl.record(2.0)
        before = bl.observations()
        bl.decay(0.5)
        after = bl.observations()
        assert after < before

    def test_no_data_returns_zero_ccdf(self):
        bl = BidLandscape()
        assert bl.ccdf(1.0) == 0.0


# ---------------------------------------------------------------------------
# FloorMarginOptimizer
# ---------------------------------------------------------------------------

def make_partners():
    return [DemandPartner(id="p1", name="P1", max_qps=100)]

def make_segments():
    return [TrafficSegment(id="s1", supply_floor_usd=0.0005)]


class TestFloorMarginOptimizer:
    def _opt(self):
        return FloorMarginOptimizer(make_partners(), make_segments(),
                                    min_margin_usd_cpm=0.05, target_margin_pct=0.20)

    def _warm_up(self, opt, bid_mean=3.0, n=200):
        np.random.seed(42)
        for _ in range(n):
            bid = float(np.random.lognormal(np.log(bid_mean), 0.4))
            opt.record_bid("p1", "s1", bid, supply_floor_cpm=0.5)

    def test_floor_above_supply_floor(self):
        opt = self._opt()
        self._warm_up(opt)
        floor = opt.optimal_floor("p1", "s1", supply_floor_cpm=0.5)
        assert floor > 0.5

    def test_floor_with_no_data_returns_minimum(self):
        opt = self._opt()
        floor = opt.optimal_floor("p1", "s1", supply_floor_cpm=1.0)
        # Should return supply_floor + min_margin
        assert floor == pytest.approx(1.0 + 0.05, abs=0.01)

    def test_optimal_margin_in_range(self):
        opt = self._opt()
        self._warm_up(opt)
        margin = opt.optimal_margin("p1", "s1", supply_floor_cpm=0.5)
        assert 0.0 < margin < 1.0

    def test_optimize_returns_tuple(self):
        opt = self._opt()
        self._warm_up(opt)
        floor, margin = opt.optimize("p1", "s1", supply_floor_cpm=0.5)
        assert isinstance(floor, float)
        assert isinstance(margin, float)
        assert floor > 0.0
        assert 0.0 < margin < 1.0

    def test_reoptimize_all_covers_all_pairs(self):
        opt = self._opt()
        self._warm_up(opt)
        results = opt.reoptimize_all()
        assert ("p1", "s1") in results

    def test_get_floor_returns_cached_value(self):
        opt = self._opt()
        self._warm_up(opt)
        opt.optimize("p1", "s1", supply_floor_cpm=0.5)
        floor = opt.get_floor("p1", "s1")
        assert floor > 0.0

    def test_projected_revenue_positive_after_warmup(self):
        opt = self._opt()
        self._warm_up(opt)
        opt.optimize("p1", "s1", supply_floor_cpm=0.5)
        proj = opt.projected_revenue("p1", "s1", qps=100.0)
        assert proj["fill_rate"] > 0.0
        assert proj["gross_rpm"] > 0.0
        assert proj["net_rpm"] >= 0.0

    def test_higher_floor_lowers_fill_rate(self):
        opt = self._opt()
        self._warm_up(opt, bid_mean=5.0, n=500)
        low = opt.projected_revenue("p1", "s1", floor_cpm=1.0)
        high = opt.projected_revenue("p1", "s1", floor_cpm=8.0)
        assert low["fill_rate"] >= high["fill_rate"]
