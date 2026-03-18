"""
Core data models for RTB arbitrage system.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import time


@dataclass
class DemandPartner:
    """A DSP or demand-side buyer we route traffic to."""

    id: str
    name: str

    # QPS constraints
    max_qps: float          # hard cap imposed by or agreed with the partner
    min_qps: float = 0.0    # keep-alive minimum (some partners require warm traffic)

    # Auction mechanics
    timeout_ms: int = 150   # bid response timeout
    bid_floor_usd: float = 0.0  # global floor we apply to this partner

    # Revenue share / margin
    # net_revenue = gross_bid * (1 - revenue_share)  (for reselling traffic)
    revenue_share: float = 0.0  # fraction we pass to supply; profit = bid * (1 - rs)

    def __post_init__(self):
        if not (0.0 <= self.revenue_share < 1.0):
            raise ValueError("revenue_share must be in [0, 1)")
        if self.min_qps > self.max_qps:
            raise ValueError("min_qps cannot exceed max_qps")


@dataclass
class TrafficSegment:
    """
    A slice of supply-side traffic defined by observable attributes.
    The router and optimizer track performance per segment.
    """

    id: str

    # Typical dimensions: geo, ad format, device, site/app category
    geo: str = "US"
    format: str = "banner"          # banner | video | native
    device: str = "desktop"         # desktop | mobile | tablet | ctv
    category: str = "general"

    # Supply cost info (CPM we owe the supply partner per impression)
    supply_floor_usd: float = 0.0   # the floor the SSP imposed on us

    def key(self) -> str:
        return f"{self.geo}:{self.format}:{self.device}:{self.category}"


@dataclass
class BidRequest:
    """A single auction opportunity routed from supply to one demand partner."""

    request_id: str
    segment: TrafficSegment
    partner: DemandPartner
    floor_sent_usd: float       # floor we communicated in the bid request
    timestamp: float = field(default_factory=time.time)


@dataclass
class BidResult:
    """Outcome of a single BidRequest after the auction settles."""

    request: BidRequest
    bid_received_usd: float     # 0.0 means no bid / timeout
    won: bool                   # True if this bid cleared and we transacted
    clearing_price_usd: float   # price actually paid (second-price or floor)
    latency_ms: float           # partner response latency

    @property
    def gross_revenue_usd(self) -> float:
        """Revenue before paying supply cost."""
        return self.clearing_price_usd if self.won else 0.0

    @property
    def net_revenue_usd(self) -> float:
        """Revenue after paying supply floor (our gross profit per impression)."""
        if not self.won:
            return 0.0
        return self.clearing_price_usd - self.request.segment.supply_floor_usd

    @property
    def partner_margin_usd(self) -> float:
        """Revenue retained after the revenue share with the demand partner."""
        if not self.won:
            return 0.0
        partner = self.request.partner
        return self.clearing_price_usd * (1.0 - partner.revenue_share)
