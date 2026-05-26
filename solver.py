"""MinerSolver — beats baseline by trying multi-hop through more intermediaries.

The upstream baseline only tries WETH and USDC as multi-hop intermediaries.
For e.g. WETH→USDC swaps, that means no multi-hop is ever attempted, and the
plan is whatever the best direct WETH/USDC pool returns.

This solver expands the intermediary set to include USDT, DAI, WBTC (mainnet)
or cbBTC, USDbC, DAI (Base). For each scenario it:

  1. Lets the baseline compute its plan.
  2. Re-runs ``find_best_route`` on V3-only pools with both the default
     intermediaries (= what the baseline tried) and the enriched set.
  3. If the enriched run produces a multi-hop with strictly better output
     than the default-intermediary run (by ``MIN_IMPROVEMENT_BPS``), emit a
     V3 multi-hop plan using the **same** plan format the baseline already
     uses for its own multi-hops. No new plan structure → no new revert risk.
  4. Otherwise return baseline unchanged.

All custom logic is wrapped in try/except; any failure falls back to baseline.
"""
from __future__ import annotations

import logging
import os
import time

from minotaur_subnet.sdk.intent_solver import SolverMetadata
from minotaur_subnet.sdk.processor_context import ProcessorContext
from strategies.dex_aggregator.baseline_solver import BaselineSwapSolver
from strategies.dex_aggregator.pool_math import find_best_route

logger = logging.getLogger(__name__)


SOLVER_NAME = os.environ.get("MINOTAUR_SOLVER_NAME", "enriched-multihop")
SOLVER_VERSION = os.environ.get("MINOTAUR_SOLVER_VERSION", "1.2.0")
SOLVER_AUTHOR = os.environ.get("MINOTAUR_SOLVER_AUTHOR", "miner")

# Only emit our enriched plan if it beats the default-intermediary plan by
# this many basis points. 10 bps = 0.10%. Small enough that real wins fire,
# large enough that we don't churn over rounding noise.
MIN_IMPROVEMENT_BPS = 10

# Per-chain intermediary candidates beyond what the baseline tries by default
# (default = WETH + USDC). All addresses already exist in the baseline's
# discovery seed set, so factory-based pool discovery handles them.
_ENRICHED_INTERMEDIARIES: dict[int, list[str]] = {
    1: [  # Ethereum mainnet
        "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",  # WETH
        "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",  # USDC
        "0xdAC17F958D2ee523a2206206994597C13D831ec7",  # USDT
        "0x6B175474E89094C44Da98b954EedeAC495271d0F",  # DAI
        "0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599",  # WBTC
    ],
    8453: [  # Base
        "0x4200000000000000000000000000000000000006",  # WETH
        "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",  # USDC
        "0x50c5725949A6F0c72E6C4a641F24049A917DB0Cb",  # DAI
        "0xd9aAEc86B65D86f6A7B5B1b0c42FFA531710b6CA",  # USDbC
        "0xcbB7C0000aB88B473b1f5aFd9ef808440eed33Bf",  # cbBTC
        "0x2Ae3F1Ec7F1F5012CFEab0185bfc7aa3cf0DEc22",  # cbETH
    ],
}
# Anvil mainnet fork shares mainnet intermediaries
_ENRICHED_INTERMEDIARIES[31337] = list(_ENRICHED_INTERMEDIARIES[1])


def _enriched_for_chain(chain_id: int, token_in: str, token_out: str) -> list[str]:
    """Return enriched intermediaries excluding the swap's own input/output."""
    candidates = _ENRICHED_INTERMEDIARIES.get(chain_id, [])
    ti, to = token_in.lower(), token_out.lower()
    return [c for c in candidates if c.lower() not in (ti, to)]


class MinerSolver(BaselineSwapSolver):
    """Baseline + enriched multi-hop intermediaries on Uniswap V3."""

    def generate_plan(self, intent, state, snapshot=None):
        baseline_plan = super().generate_plan(intent, state, snapshot)
        # Kill-switch: ENV MINOTAUR_DISABLE_ENRICHED=1 falls back to baseline.
        if os.environ.get("MINOTAUR_DISABLE_ENRICHED") == "1":
            return baseline_plan
        try:
            enriched = self._maybe_enriched_plan(intent, state, snapshot, baseline_plan)
            if enriched is not None:
                return enriched
        except Exception as exc:
            logger.warning("enriched-multihop path failed, using baseline: %s", exc)
        return baseline_plan

    def _maybe_enriched_plan(self, intent, state, snapshot, baseline_plan):
        # Only meaningful for Uniswap V3 plans (single- or multi-hop).
        # Skip Aerodrome, cross-chain, yield-rebalance — those go through
        # other code paths in the baseline and shouldn't be touched.
        route = (
            baseline_plan.metadata.get("route", "")
            if isinstance(baseline_plan.metadata, dict)
            else ""
        )
        if not route.startswith("uniswap_v3"):
            return None

        try:
            params = self._normalized_swap_params(intent, state)
        except Exception:
            return None
        token_in = params.get("input_token", "")
        token_out = params.get("output_token", "")
        amount_in = int(params.get("input_amount", 0))
        if not token_in or not token_out or amount_in <= 0:
            return None

        chain_id = state.chain_id or (snapshot.chain_id if snapshot else 1)
        pool_states = self._get_pool_states(chain_id, snapshot)
        if not pool_states:
            return None

        # Discover pools for the enriched (input, mid) and (mid, output) pairs.
        # The baseline's _get_pool_states only knows about pools its default
        # discovery hit. Pre-warm the cache with the alt-intermediary pairs.
        intermediaries = _enriched_for_chain(chain_id, token_in, token_out)
        if not intermediaries:
            return None
        for mid in intermediaries:
            try:
                self._ensure_pools_for_route(chain_id, pool_states, token_in, mid)
                self._ensure_pools_for_route(chain_id, pool_states, mid, token_out)
            except Exception:
                # Discovery failure for one mid shouldn't kill the others.
                continue

        # Multi-hop must execute through a single router. Filter to V3-only
        # pools (the baseline does the same when picking executable routes).
        v3_pools = {
            addr: p for addr, p in pool_states.items()
            if (p.get("dex") or "uniswap_v3") == "uniswap_v3"
        }
        if not v3_pools:
            return None

        # Quote baseline-equivalent route (defaults = WETH + USDC) and
        # enriched route (extra intermediaries).
        baseline_route = find_best_route(v3_pools, token_in, token_out, amount_in)
        enriched_route = find_best_route(
            v3_pools, token_in, token_out, amount_in,
            intermediaries=intermediaries,
        )
        if baseline_route is None or enriched_route is None:
            return None

        baseline_out, _, _ = baseline_route
        enriched_out, enriched_desc, enriched_hops = enriched_route

        # Only swap to the enriched plan when:
        #   - It's actually multi-hop (single-hop was already what baseline did).
        #   - It beats baseline by MIN_IMPROVEMENT_BPS or more.
        if len(enriched_hops) <= 1:
            return None
        threshold = baseline_out + baseline_out * MIN_IMPROVEMENT_BPS // 10_000
        if enriched_out < threshold:
            return None

        logger.info(
            "MinerSolver: enriched multi-hop wins (%s), output=%d vs baseline=%d (+%d bps)",
            enriched_desc,
            enriched_out,
            baseline_out,
            (enriched_out - baseline_out) * 10_000 // max(baseline_out, 1),
        )

        # Build the V3 multi-hop plan using the baseline's own builder so the
        # plan format is exactly what the baseline already emits and the
        # validator simulator already accepts.
        context = ProcessorContext(
            chain_id=chain_id,
            timestamp=snapshot.timestamp if snapshot else int(time.time()),
            block_number=snapshot.block_number if snapshot else 0,
            rpc_url=self._rpc_urls.get(chain_id, ""),
            prices={},
            dex_config=snapshot.dex_config if snapshot else {},
        )
        return self._build_multihop_plan(
            intent, state, context, enriched_hops,
            token_in, token_out, amount_in,
            enriched_out, chain_id,
        )

    def metadata(self) -> SolverMetadata:
        base = super().metadata()
        return SolverMetadata(
            name=SOLVER_NAME,
            version=SOLVER_VERSION,
            author=SOLVER_AUTHOR,
            description="Baseline + V3 multi-hop through USDT/DAI/WBTC/cbBTC intermediaries",
            supported_chains=base.supported_chains,
            supported_intent_types=base.supported_intent_types,
        )


SOLVER_CLASS = MinerSolver
