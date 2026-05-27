"""MinerSolver — enriched-multihop with gas-aware decision.

Strategy on top of BaselineSwapSolver:

1. Lets the baseline compute its plan.
2. If the baseline's plan is a plain Uniswap V3 swap (single or multi-hop),
   re-runs ``find_best_route`` with an enriched intermediary set:
     * Ethereum: WETH, USDC, USDT, DAI, WBTC, wstETH, rETH, cbETH
     * Base:     WETH, USDC, DAI, USDbC, cbBTC, cbETH, wstETH, rETH
   The baseline only tries WETH and USDC, so paths like
   ``WBTC → USDT → USDC`` or ``WETH → wstETH → USDC`` are invisible to it.
3. Decides whether the enriched route is worth switching to by estimating
   the NET score gain (output_score gain - gas_score penalty for extra
   hops). Multi-hop adds ~150k gas which by itself costs ~0.022 from the
   gas-score component, so output gain must overcome that before we switch.
4. Skips the enriched search for tiny trades (< ~$50 USD-equivalent) since
   price impact is negligible there and direct routing is always optimal.
5. Builds the final plan via the baseline's own ``_build_multihop_plan``
   helper so the on-chain format is identical to what the baseline already
   emits when it finds a multi-hop better than direct. No new revert risk.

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


# ── Solver identity ──────────────────────────────────────────────────────────
SOLVER_NAME = os.environ.get("MINOTAUR_SOLVER_NAME", "enriched-multihop-v2")
SOLVER_VERSION = os.environ.get("MINOTAUR_SOLVER_VERSION", "1.3.0")
SOLVER_AUTHOR = os.environ.get("MINOTAUR_SOLVER_AUTHOR", "miner")


# ── Enriched intermediary candidates ─────────────────────────────────────────
# Beyond the baseline's hardcoded [WETH, USDC], we also try:
#   - USDT, DAI: stablecoin hubs (cheap stable→stable hops)
#   - WBTC/cbBTC: paired well with USDT on Ethereum
#   - wstETH, rETH, cbETH: staked-ETH derivatives. Pools that pair WETH with
#     these are some of the deepest on each chain. For "* → WETH → *" paths,
#     replacing the WETH hop with a staked-ETH hop is sometimes cheaper.
_ENRICHED_INTERMEDIARIES: dict[int, list[str]] = {
    1: [  # Ethereum mainnet
        "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",  # WETH
        "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",  # USDC
        "0xdAC17F958D2ee523a2206206994597C13D831ec7",  # USDT
        "0x6B175474E89094C44Da98b954EedeAC495271d0F",  # DAI
        "0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599",  # WBTC
        "0x7f39C581F595B53c5cb19bD0b3f8dA6c935E2Ca0",  # wstETH (Lido)
        "0xae78736Cd615f374D3085123A210448E74Fc6393",  # rETH   (Rocket Pool)
        "0xBe9895146f7AF43049ca1c1AE358B0541Ea49704",  # cbETH  (Coinbase)
    ],
    8453: [  # Base
        "0x4200000000000000000000000000000000000006",  # WETH
        "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",  # USDC
        "0x50c5725949A6F0c72E6C4a641F24049A917DB0Cb",  # DAI
        "0xd9aAEc86B65D86f6A7B5B1b0c42FFA531710b6CA",  # USDbC
        "0xcbB7C0000aB88B473b1f5aFd9ef808440eed33Bf",  # cbBTC
        "0x2Ae3F1Ec7F1F5012CFEab0185bfc7aa3cf0DEc22",  # cbETH
        "0xc1CBa3fCea344f92D9239c08C0568f6F2F0ee452",  # wstETH
        "0xB6fe221Fe9EeF5aBa221c348bA20A1Bf5e73624c",  # rETH
    ],
}
# Anvil mainnet fork shares mainnet intermediaries
_ENRICHED_INTERMEDIARIES[31337] = list(_ENRICHED_INTERMEDIARIES[1])


# ── Tiny-trade threshold (~$50 USD-equivalent) ───────────────────────────────
# Skip the enriched search for trades worth less than ~$50: price impact is
# negligible at that size, and the baseline's direct route is essentially
# optimal. Avoids wasting 30s plan timeout on cheap orders.
# Keys must be lowercase.
_TINY_TRADE_THRESHOLD: dict[str, int] = {
    # WETH and staked-ETH derivatives (all 18 decimals, ~$3000-3400 each)
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": 15 * 10**15,  # WETH (Eth): 0.015 ETH
    "0x4200000000000000000000000000000000000006": 15 * 10**15,  # WETH (Base)
    "0x7f39c581f595b53c5cb19bd0b3f8da6c935e2ca0": 15 * 10**15,  # wstETH (Eth)
    "0xc1cba3fcea344f92d9239c08c0568f6f2f0ee452": 15 * 10**15,  # wstETH (Base)
    "0xae78736cd615f374d3085123a210448e74fc6393": 15 * 10**15,  # rETH (Eth)
    "0xb6fe221fe9eef5aba221c348ba20a1bf5e73624c": 15 * 10**15,  # rETH (Base)
    "0xbe9895146f7af43049ca1c1ae358b0541ea49704": 15 * 10**15,  # cbETH (Eth)
    "0x2ae3f1ec7f1f5012cfeab0185bfc7aa3cf0dec22": 15 * 10**15,  # cbETH (Base)
    # BTC variants (8 decimals, ~$100k each)
    "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599": 50_000,        # WBTC (Eth)
    "0xcbb7c0000ab88b473b1f5afd9ef808440eed33bf": 50_000,        # cbBTC (Base)
    # Stablecoins (6 decimals)
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": 50 * 10**6,    # USDC (Eth)
    "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913": 50 * 10**6,    # USDC (Base)
    "0xdac17f958d2ee523a2206206994597c13d831ec7": 50 * 10**6,    # USDT
    "0xd9aaec86b65d86f6a7b5b1b0c42ffa531710b6ca": 50 * 10**6,    # USDbC (Base)
    # Stablecoins (18 decimals)
    "0x6b175474e89094c44da98b954eedeac495271d0f": 50 * 10**18,   # DAI (Eth)
    "0x50c5725949a6f0c72e6c4a641f24049a917db0cb": 50 * 10**18,   # DAI (Base)
}


# ── Gas-aware net-gain check ─────────────────────────────────────────────────
# DexAggregator scoring weights (see contracts/scoring/dex_aggregator_scoring.js):
#   final = 0.70 * output_score + 0.15 * gas_score + 0.15 * impact_score
# Multi-hop adds roughly _EXTRA_GAS_PER_HOP gas per extra swap, which by itself
# costs ~0.0225 from the gas-score component. Output gain has to beat that.
_EXTRA_GAS_PER_HOP = 150_000
_GAS_SCORE_WEIGHT = 0.15
_OUTPUT_SCORE_WEIGHT = 0.70
# Net score gain (after gas penalty) that the enriched plan must produce.
# 0.005 = the dethrone margin — anything smaller isn't worth the extra risk.
_MIN_NET_GAIN = 0.005

# Wall-clock budget for the enriched discovery phase. The validator kills a
# solver that takes > 30s per plan; pool discovery over many intermediaries
# can blow that on slow RPC. We stop probing once this budget is spent and
# decide with whatever pools we've gathered (or fall back to baseline).
_DISCOVERY_BUDGET_SECONDS = 8.0

# Cap how many intermediaries we actually probe per swap, in priority order.
# More than this risks the 30s plan timeout on slow RPC. The list in
# _ENRICHED_INTERMEDIARIES is ordered most-useful-first.
_MAX_INTERMEDIARIES_PROBED = 4


def _enriched_for_chain(chain_id: int, token_in: str, token_out: str) -> list[str]:
    """Return enriched intermediaries excluding the swap's own input/output."""
    candidates = _ENRICHED_INTERMEDIARIES.get(chain_id, [])
    ti, to = token_in.lower(), token_out.lower()
    return [c for c in candidates if c.lower() not in (ti, to)]


def _is_tiny_trade(token_in: str, amount_in: int) -> bool:
    """True if the trade is below the per-token tiny-trade threshold (~$50)."""
    threshold = _TINY_TRADE_THRESHOLD.get(token_in.lower())
    return threshold is not None and amount_in < threshold


def _output_score(output_amount: int, min_out: int) -> float:
    """Reproduces the JS scoring module's output_score component.

    output_score = min(1.0, 0.5 + (outputRatio - 1.0) * 0.5), capped at [0, 1].
    Below min_out → invalid plan, score = 0.
    """
    if min_out <= 0 or output_amount <= 0:
        return 0.0
    ratio = output_amount / min_out
    if ratio < 1.0:
        return 0.0
    return min(1.0, 0.5 + (ratio - 1.0) * 0.5)


def _enriched_worth_extra_gas(
    baseline_out: int,
    enriched_out: int,
    min_out: int,
    extra_hops: int,
) -> bool:
    """Return True iff enriched plan's expected net score gain > dethrone margin.

    Net gain = (output_score gain * 0.70) - (extra_gas_penalty * 0.15)
    """
    if enriched_out <= baseline_out:
        return False
    output_gain = (
        _output_score(enriched_out, min_out)
        - _output_score(baseline_out, min_out)
    ) * _OUTPUT_SCORE_WEIGHT
    gas_penalty = (
        (_EXTRA_GAS_PER_HOP * max(extra_hops, 0)) / 1_000_000
    ) * _GAS_SCORE_WEIGHT
    net_gain = output_gain - gas_penalty
    return net_gain > _MIN_NET_GAIN


class MinerSolver(BaselineSwapSolver):
    """Baseline + enriched multi-hop with gas-aware decision."""

    def _get_web3(self, chain_id: int):
        """Same as baseline, but with a short per-request HTTP timeout so a
        single slow/hung RPC call can't push us past the 30s plan kill
        timeout. Caches the instance like the baseline does."""
        cached = getattr(self, "_web3_cache", {}).get(chain_id)
        if cached is not None:
            return cached
        rpc_url = self._rpc_urls.get(chain_id)
        if not rpc_url:
            return None
        try:
            from web3 import Web3
            w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 3}))
            if w3.is_connected():
                self._web3_cache[chain_id] = w3
                return w3
        except Exception as exc:
            logger.warning("Failed to create Web3 for chain %d: %s", chain_id, exc)
        return None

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
        # Only meaningful for Uniswap V3 plans (single- or multi-hop). Skip
        # Aerodrome, cross-chain, yield-rebalance — those go through other
        # code paths in the baseline and shouldn't be touched.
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
        min_out = int(params.get("min_output_amount", 0))
        if not token_in or not token_out or amount_in <= 0 or min_out <= 0:
            return None

        # Skip cheap trades — price impact is negligible, baseline is fine.
        if _is_tiny_trade(token_in, amount_in):
            return None

        chain_id = state.chain_id or (snapshot.chain_id if snapshot else 1)
        pool_states = self._get_pool_states(chain_id, snapshot)
        if not pool_states:
            return None

        # Pre-warm pool discovery for the enriched (input, mid) and (mid, output)
        # pairs. Without this, find_best_route can't see pools the baseline
        # didn't already discover. Capped + time-budgeted so we never approach
        # the validator's 30s per-plan kill timeout on slow RPC.
        intermediaries = _enriched_for_chain(chain_id, token_in, token_out)
        if not intermediaries:
            return None
        intermediaries = intermediaries[:_MAX_INTERMEDIARIES_PROBED]

        probed: list[str] = []
        deadline = time.monotonic() + _DISCOVERY_BUDGET_SECONDS
        for mid in intermediaries:
            if time.monotonic() >= deadline:
                logger.info(
                    "MinerSolver: discovery budget (%.1fs) hit after %d/%d intermediaries",
                    _DISCOVERY_BUDGET_SECONDS, len(probed), len(intermediaries),
                )
                break
            try:
                self._ensure_pools_for_route(chain_id, pool_states, token_in, mid)
                self._ensure_pools_for_route(chain_id, pool_states, mid, token_out)
                probed.append(mid)
            except Exception:
                # Discovery failure for one mid shouldn't kill the others.
                continue

        # Only quote the enriched route over intermediaries we actually
        # discovered pools for — quoting an un-probed mid just wastes time.
        intermediaries = probed
        if not intermediaries:
            return None

        # Multi-hop must execute through a single router. Filter to V3-only
        # pools — same approach the baseline takes for its own executable
        # route check.
        v3_pools = {
            addr: p for addr, p in pool_states.items()
            if (p.get("dex") or "uniswap_v3") == "uniswap_v3"
        }
        if not v3_pools:
            return None

        # Quote baseline-equivalent route (defaults = WETH + USDC) and the
        # enriched route (extra intermediaries).
        baseline_route = find_best_route(v3_pools, token_in, token_out, amount_in)
        enriched_route = find_best_route(
            v3_pools, token_in, token_out, amount_in,
            intermediaries=intermediaries,
        )
        if baseline_route is None or enriched_route is None:
            return None

        baseline_out, _, baseline_hops = baseline_route
        enriched_out, enriched_desc, enriched_hops = enriched_route

        # Only consider switching when the enriched route is genuinely
        # multi-hop. If both are direct, baseline already has the best pool.
        if len(enriched_hops) <= 1:
            return None

        # Gas-aware decision: net score gain must beat the dethrone margin.
        extra_hops = len(enriched_hops) - len(baseline_hops)
        if not _enriched_worth_extra_gas(baseline_out, enriched_out, min_out, extra_hops):
            return None

        logger.info(
            "MinerSolver: enriched multi-hop chosen (%s); "
            "output=%d vs baseline=%d (+%d bps), extra_hops=%d",
            enriched_desc,
            enriched_out,
            baseline_out,
            (enriched_out - baseline_out) * 10_000 // max(baseline_out, 1),
            extra_hops,
        )

        # Build via baseline's helper so the plan format is exactly what the
        # baseline emits — same approve+exactInput shape the simulator and
        # the on-chain DexAggregator already accept.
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
            description=(
                "Baseline + V3 multi-hop through expanded intermediary set "
                "(USDT/DAI/WBTC/cbBTC/wstETH/rETH/cbETH) with gas-aware "
                "score-gain check."
            ),
            supported_chains=base.supported_chains,
            supported_intent_types=base.supported_intent_types,
        )


SOLVER_CLASS = MinerSolver
