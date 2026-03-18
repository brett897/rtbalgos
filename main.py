"""
RTB Arbitrage Optimization – Demo
==================================
Runs a 3-phase simulation that demonstrates both algorithms:

  Phase 1 – Warm-up (exploration)
    Both algorithms start cold.  The traffic router explores all partners
    uniformly; the floor optimizer collects bid data.

  Phase 2 – Optimization kicks in
    After `reopt_interval` auctions the floor/margin optimizer starts setting
    floors above the supply floor.  After `rebalance_interval` auctions the
    traffic router rebalances QPS toward higher-performing partners.

  Phase 3 – Steady-state
    The system has converged.  Compare net RPM across phases to see lift.

Run:
    python main.py
"""
import random

from rtb.models import DemandPartner, TrafficSegment
from rtb.simulator import PartnerProfile, Simulator


def build_demo_scenario():
    """
    3 demand partners × 2 traffic segments.

    Partner A  : high CPM, lower fill rate  (premium DSP)
    Partner B  : mid CPM, mid fill rate     (mid-tier DSP)
    Partner C  : low CPM, high fill rate    (remnant / open exchange)

    Segment 1  : US desktop banner (higher value)
    Segment 2  : ROW mobile banner (lower value)
    """
    partners = [
        DemandPartner(id="dsp_a", name="Premium DSP A",  max_qps=400, revenue_share=0.15),
        DemandPartner(id="dsp_b", name="Mid-Tier DSP B", max_qps=600, revenue_share=0.10),
        DemandPartner(id="dsp_c", name="Remnant DSP C",  max_qps=800, revenue_share=0.05),
    ]

    segments = [
        TrafficSegment(id="seg_us_desk", geo="US", format="banner", device="desktop",
                       supply_floor_usd=0.0005),   # $0.50 CPM supply floor
        TrafficSegment(id="seg_row_mob", geo="ROW", format="banner", device="mobile",
                       supply_floor_usd=0.0001),   # $0.10 CPM supply floor
    ]

    profiles = [
        # Premium DSP – high bids, lower fill
        PartnerProfile("dsp_a", "seg_us_desk", mu_cpm=4.5,  sigma_cpm=2.0, fill_rate=0.40),
        PartnerProfile("dsp_a", "seg_row_mob", mu_cpm=1.2,  sigma_cpm=0.6, fill_rate=0.25),
        # Mid-tier DSP
        PartnerProfile("dsp_b", "seg_us_desk", mu_cpm=2.8,  sigma_cpm=1.2, fill_rate=0.60),
        PartnerProfile("dsp_b", "seg_row_mob", mu_cpm=0.9,  sigma_cpm=0.4, fill_rate=0.55),
        # Remnant DSP – low bids, very high fill
        PartnerProfile("dsp_c", "seg_us_desk", mu_cpm=1.1,  sigma_cpm=0.5, fill_rate=0.85),
        PartnerProfile("dsp_c", "seg_row_mob", mu_cpm=0.45, sigma_cpm=0.2, fill_rate=0.80),
    ]

    return partners, segments, profiles


def run_phase(sim: Simulator, n: int, label: str, seed: int) -> None:
    stats = sim.run_episode(n_auctions=n, seed=seed)
    print(f"\n--- {label} ({n:,} auctions) ---")
    print(f"  Fill rate   : {stats.fill_rate:.1%}")
    print(f"  Avg clearing: ${stats.avg_clearing_cpm:.3f} CPM")
    print(f"  Net RPM     : ${stats.avg_net_rpm:.4f}")
    print(f"  Rebalances  : {stats.rebalances}  |  Floor reoptimizations: {stats.reoptimizations}")
    print("  Partner wins:")
    for pid, wins in sorted(stats.partner_wins.items(), key=lambda x: -x[1]):
        rev = stats.partner_revenue.get(pid, 0.0)
        pct = wins / stats.total_wins if stats.total_wins else 0
        print(f"    {pid}: {wins:,} ({pct:.0%}) – net ${rev:.4f}")

    print("\n  Current QPS allocations after phase:")
    allocs = sim.router.current_allocations()
    for pid, qps in sorted(allocs.items()):
        print(f"    {pid}: {qps:.1f} QPS")

    print("\n  Floor/margin recommendations after phase:")
    for seg in sim.segments:
        for partner in sim.partners:
            floor = sim.optimizer.get_floor(partner.id, seg.id)
            margin = sim.optimizer.get_margin(partner.id, seg.id)
            proj = sim.optimizer.projected_revenue(partner.id, seg.id, floor)
            print(
                f"    ({partner.id}, {seg.id}): "
                f"floor=${floor:.3f} CPM  margin={margin:.1%}  "
                f"proj net RPM=${proj['net_rpm']:.3f}  fill={proj['fill_rate']:.1%}"
            )


def main():
    random.seed(42)
    partners, segments, profiles = build_demo_scenario()

    sim = Simulator(
        partners=partners,
        segments=segments,
        profiles=profiles,
        total_qps=1000,
        rebalance_interval=500,
        reopt_interval=200,
        ucb_c=0.5,
        min_margin_cpm=0.05,
        target_margin_pct=0.20,
    )

    print("RTB Arbitrage Optimization – Demo")
    print("=" * 50)
    print(f"Partners: {[p.id for p in partners]}")
    print(f"Segments: {[s.id for s in segments]}")
    print(f"Total QPS budget: {sim.total_qps}")

    # Phase 1: cold start – both algos are learning
    run_phase(sim, n=2_000,  label="Phase 1 – Cold start (exploration)", seed=1)

    # Phase 2: warming up – first rebalances / reoptimizations have fired
    run_phase(sim, n=5_000,  label="Phase 2 – Warming up", seed=2)

    # Phase 3: steady state – algorithms have converged
    run_phase(sim, n=10_000, label="Phase 3 – Steady state", seed=3)

    print("\n" + "=" * 50)
    print("Done.")


if __name__ == "__main__":
    main()
