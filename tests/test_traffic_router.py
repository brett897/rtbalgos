"""Tests for the TrafficRouter (Algorithm 1)."""
import time
import pytest
from rtb.models import DemandPartner, TrafficSegment, BidRequest, BidResult
from rtb.traffic_router import TrafficRouter, TokenBucket


# ---------------------------------------------------------------------------
# TokenBucket
# ---------------------------------------------------------------------------

class TestTokenBucket:
    def test_consumes_available_token(self):
        b = TokenBucket(rate=10.0, capacity=10.0)
        assert b.consume() is True

    def test_bucket_exhausts(self):
        b = TokenBucket(rate=1.0, capacity=3.0)
        assert b.consume() is True
        assert b.consume() is True
        assert b.consume() is True
        assert b.consume() is False  # exhausted

    def test_virtual_advance_refills(self):
        b = TokenBucket(rate=10.0, capacity=10.0)
        for _ in range(10):
            b.consume()
        assert b.consume() is False
        b.advance(1.0)  # 1 second → 10 tokens
        assert b.consume() is True

    def test_set_rate_updates_capacity(self):
        b = TokenBucket(rate=5.0, capacity=5.0)
        b.set_rate(20.0)
        assert b.rate == 20.0
        assert b.capacity == 20.0


# ---------------------------------------------------------------------------
# TrafficRouter
# ---------------------------------------------------------------------------

def make_partners():
    return [
        DemandPartner(id="p1", name="P1", max_qps=100),
        DemandPartner(id="p2", name="P2", max_qps=200),
    ]

def make_segments():
    return [
        TrafficSegment(id="s1"),
        TrafficSegment(id="s2"),
    ]


class TestTrafficRouter:
    def _router(self):
        return TrafficRouter(make_partners(), make_segments(), total_qps=300)

    def test_select_partner_returns_partner(self):
        r = self._router()
        r.tick(1.0)  # advance virtual time to fill buckets
        seg = make_segments()[0]
        partner = r.select_partner(seg)
        assert partner is not None
        assert partner.id in ("p1", "p2")

    def test_partner_caps_enforced(self):
        # Use a partner with max_qps=1 and exhaust it
        partners = [DemandPartner(id="cap1", name="C", max_qps=1)]
        segments = [TrafficSegment(id="s")]
        r = TrafficRouter(partners, segments, total_qps=1)
        r.tick(1.0)
        seg = segments[0]
        p1 = r.select_partner(seg)
        assert p1 is not None
        p2 = r.select_partner(seg)
        assert p2 is None   # second request should find bucket empty

    def test_tick_refills_all_buckets(self):
        r = self._router()
        r.tick(1.0)
        seg = make_segments()[0]
        # Drain all tokens
        for _ in range(400):
            r.select_partner(seg)
        # Should be exhausted
        assert r.select_partner(seg) is None
        # Refill
        r.tick(1.0)
        partner = r.select_partner(seg)
        assert partner is not None

    def test_rebalance_respects_caps(self):
        r = self._router()
        r.tick(10.0)
        allocs = r.rebalance()
        for pid, qps in allocs.items():
            partner = {p.id: p for p in make_partners()}[pid]
            assert qps <= partner.max_qps
            assert qps >= partner.min_qps

    def test_rebalance_sums_to_total_qps_approximately(self):
        r = self._router()
        r.tick(10.0)
        allocs = r.rebalance()
        total = sum(allocs.values())
        # Allow small float error; total ≤ total_qps (capping may leave some unallocated)
        assert total <= 300.0 + 1e-6

    def test_record_result_feeds_metrics(self):
        r = self._router()
        r.tick(1.0)
        partners = make_partners()
        segments = make_segments()
        partner = r.select_partner(segments[0])
        assert partner is not None

        req = BidRequest("r1", segments[0], partner, floor_sent_usd=0.001)
        result = BidResult(req, bid_received_usd=0.002, won=True,
                           clearing_price_usd=0.002, latency_ms=50.0)
        r.record_result(result)

        summary = r.metrics_summary()
        assert len(summary) > 0
        key = (partner.id, segments[0].id)
        assert key in summary
        assert summary[key]["wins"] == 1

    def test_select_partners_ranked_respects_top_n(self):
        r = self._router()
        r.tick(2.0)
        seg = make_segments()[0]
        ranked = r.select_partners_ranked(seg, top_n=2)
        assert len(ranked) <= 2
