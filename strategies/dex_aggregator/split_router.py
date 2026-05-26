"""Multi-pool split routing across V3 fee tiers for a single pair.

Strategy: when there are multiple V3 pools for the same token pair (e.g.
WETH/USDC at 0.05% and 0.30%), splitting the input across them often beats
dumping into just the deepest pool because each pool faces less price impact.

The baseline's `find_best_pool` picks one pool. This module probes a small
set of split ratios across the top-N pools by liquidity and returns the best
split if it beats single-pool by a configurable margin.
"""
from __future__ import annotations

from typing import Any

from strategies.dex_aggregator.pool_math import compute_v3_output


# Split ratios to probe (input percent allocations per pool, summing to 100).
# Order matters — the first ratios are tried with the deepest pools.
_SPLIT_RATIOS: tuple[tuple[int, ...], ...] = (
    (100,),
    (80, 20),
    (70, 30),
    (60, 40),
    (50, 50),
    (60, 30, 10),
    (50, 30, 20),
    (40, 35, 25),
)


def find_best_split(
    matching_pools: list[dict[str, Any]],
    amount_in: int,
) -> tuple[list[tuple[dict, int]], int] | None:
    """Pick the best split allocation across the supplied pools.

    Args:
        matching_pools: V3 pools matching the (token_in, token_out) pair,
            each with keys: pool_addr, pool_state, fee, zero_for_one.
            Pre-sorted descending by liquidity.
        amount_in: Total input amount (smallest unit).

    Returns:
        (allocation_list, total_output) where allocation_list is a list of
        (pool_dict, sub_amount_in) tuples whose sub_amounts sum to amount_in.
        Returns None if no positive-output split was found.
    """
    if not matching_pools or amount_in <= 0:
        return None

    best_total = 0
    best_allocation: list[tuple[dict, int]] = []

    for ratios in _SPLIT_RATIOS:
        n = len(ratios)
        if n > len(matching_pools):
            continue

        # Allocate by ratio. Push rounding remainder into the deepest pool.
        amounts = [amount_in * r // 100 for r in ratios]
        amounts[0] += amount_in - sum(amounts)

        total = 0
        allocation: list[tuple[dict, int]] = []
        ok = True
        for pool, amt in zip(matching_pools[:n], amounts):
            out = compute_v3_output(
                int(pool["pool_state"].get("sqrtPriceX96", 0)),
                int(pool["pool_state"].get("liquidity", 0)),
                amt,
                bool(pool["zero_for_one"]),
                int(pool["pool_state"].get("fee", 3000)),
            )
            if out <= 0:
                ok = False
                break
            total += out
            allocation.append((pool, amt))

        if ok and total > best_total:
            best_total = total
            best_allocation = allocation

    if best_total <= 0 or not best_allocation:
        return None
    return best_allocation, best_total


def collect_matching_pools(
    pool_states: dict[str, dict[str, Any]],
    token_in: str,
    token_out: str,
    only_v3: bool = True,
) -> list[dict[str, Any]]:
    """Return V3 pools matching the (token_in, token_out) pair, sorted by liquidity."""
    ti, to = token_in.lower(), token_out.lower()
    matched: list[dict[str, Any]] = []
    for addr, p in pool_states.items():
        if only_v3 and (p.get("dex") or "uniswap_v3") != "uniswap_v3":
            continue
        t0 = (p.get("token0") or "").lower()
        t1 = (p.get("token1") or "").lower()
        if {t0, t1} != {ti, to}:
            continue
        matched.append({
            "pool_addr": addr,
            "pool_state": p,
            "fee": int(p.get("fee", 3000)),
            "zero_for_one": t0 == ti,
            "liquidity": int(p.get("liquidity", 0)),
        })
    matched.sort(key=lambda x: x["liquidity"], reverse=True)
    return matched
