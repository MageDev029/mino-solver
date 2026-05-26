"""MinerSolver — beats baseline by trying split-routing for same-pair V3 pools.

Strategy on top of BaselineSwapSolver:
  1. Compute the baseline route + expected output.
  2. Collect all V3 pools matching (input_token, output_token).
  3. Try several split ratios across the top-N pools by liquidity.
  4. If a split beats baseline single-pool by > MIN_IMPROVEMENT_BPS, emit a
     multi-interaction plan (one approve, N exactInputSingle swaps).
  5. Otherwise return baseline plan unchanged.

All custom logic is wrapped in try/except — any failure falls back to baseline
so we never score 0 because of a custom-path bug.
"""
from __future__ import annotations

import logging
import os
import time

from minotaur_subnet.shared.types import ExecutionPlan, Interaction
from minotaur_subnet.sdk.intent_solver import SolverMetadata
from strategies.dex_aggregator.baseline_solver import BaselineSwapSolver
from strategies.dex_aggregator.pool_math import compute_v3_output
from strategies.dex_aggregator.split_router import (
    collect_matching_pools, find_best_split,
)
from strategies.dex_aggregator.swap_solver import UNISWAP_V3_ROUTERS
from strategies.dex_aggregator.v3_codec import encode_exact_input_single
from common.abi_utils import encode_approve

logger = logging.getLogger(__name__)


SOLVER_NAME = os.environ.get("MINOTAUR_SOLVER_NAME", "split-router")
SOLVER_VERSION = os.environ.get("MINOTAUR_SOLVER_VERSION", "1.1.0")
SOLVER_AUTHOR = os.environ.get("MINOTAUR_SOLVER_AUTHOR", "miner")

# Only emit split plan when it beats single-pool by >= this many bps.
MIN_IMPROVEMENT_BPS = 10  # 0.10%


class MinerSolver(BaselineSwapSolver):
    """Baseline + split routing across V3 fee tiers for the same token pair."""

    def generate_plan(self, intent, state, snapshot=None):
        baseline_plan = super().generate_plan(intent, state, snapshot)
        # Kill-switch: set MINOTAUR_DISABLE_SPLIT=1 to fall back to baseline.
        # Useful if a future app contract version stops supporting multi-swap
        # plans and you need to deploy a fix fast.
        if os.environ.get("MINOTAUR_DISABLE_SPLIT") == "1":
            return baseline_plan
        try:
            split_plan = self._maybe_split_plan(intent, state, snapshot, baseline_plan)
            if split_plan is not None:
                return split_plan
        except Exception as exc:
            logger.warning("split routing path failed, using baseline: %s", exc)
        return baseline_plan

    def _maybe_split_plan(self, intent, state, snapshot, baseline_plan):
        chain_id = state.chain_id or (snapshot.chain_id if snapshot else 1)

        # We only handle uniswap_v3 single-hop replacements safely.
        route = baseline_plan.metadata.get("route", "") if isinstance(baseline_plan.metadata, dict) else ""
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
        if not token_in or not token_out or amount_in <= 0:
            return None

        pool_states = self._get_pool_states(chain_id, snapshot)
        if not pool_states:
            return None
        self._ensure_pools_for_route(chain_id, pool_states, token_in, token_out)

        pools = collect_matching_pools(pool_states, token_in, token_out, only_v3=True)
        if len(pools) < 2:
            return None

        best_single_out = 0
        for pool in pools:
            o = compute_v3_output(
                int(pool["pool_state"].get("sqrtPriceX96", 0)),
                int(pool["pool_state"].get("liquidity", 0)),
                amount_in,
                bool(pool["zero_for_one"]),
                int(pool["pool_state"].get("fee", 3000)),
            )
            if o > best_single_out:
                best_single_out = o
        if best_single_out <= 0:
            return None

        result = find_best_split(pools[:4], amount_in)
        if result is None:
            return None
        allocation, total_out = result

        threshold = best_single_out + best_single_out * MIN_IMPROVEMENT_BPS // 10_000
        if total_out < threshold:
            return None
        if total_out < min_out:
            return None

        return self._build_split_plan(
            intent, state, allocation, token_in, token_out,
            amount_in, min_out, chain_id,
        )

    def _build_split_plan(
        self, intent, state, allocation, token_in, token_out,
        total_amount_in, total_min_out, chain_id,
    ):
        router = UNISWAP_V3_ROUTERS.get(chain_id)
        if not router:
            raise ValueError(f"no router for chain {chain_id}")
        recipient = state.contract_address or state.owner
        deadline = int(time.time()) + 300

        interactions = [
            Interaction(
                target=token_in,
                value="0",
                call_data=encode_approve(router, total_amount_in),
                chain_id=chain_id,
            ),
        ]
        for pool, amt in allocation:
            # Use 80% of proportional min_out per leg. Setting leg_min = 0 is
            # safer (contract enforces total min_out at the end), but a tiny
            # floor prevents any single leg from being filled into a thin pool
            # for terrible price. 80% leaves 20% slack for inter-pool variance.
            leg_min_out = (total_min_out * amt // total_amount_in) * 80 // 100
            fee = int(pool["pool_state"].get("fee", 3000))
            interactions.append(Interaction(
                target=router,
                value="0",
                call_data=encode_exact_input_single(
                    token_in=token_in,
                    token_out=token_out,
                    fee=fee,
                    recipient=recipient,
                    deadline=deadline,
                    amount_in=amt,
                    amount_out_minimum=leg_min_out,
                    chain_id=chain_id,
                ),
                chain_id=chain_id,
            ))

        logger.info(
            "MinerSolver: split plan, %d legs, fees=%s",
            len(allocation),
            [int(p["pool_state"].get("fee", 3000)) for p, _ in allocation],
        )
        return ExecutionPlan(
            intent_id=intent.app_id,
            interactions=interactions,
            deadline=deadline,
            nonce=state.nonce,
            metadata={
                "route": "uniswap_v3_split",
                "splits": len(allocation),
                "fees": [int(p["pool_state"].get("fee", 3000)) for p, _ in allocation],
                "input_token": token_in,
                "output_token": token_out,
                "input_amount": str(total_amount_in),
                "min_output_amount": str(total_min_out),
            },
        )

    def metadata(self) -> SolverMetadata:
        base = super().metadata()
        return SolverMetadata(
            name=SOLVER_NAME,
            version=SOLVER_VERSION,
            author=SOLVER_AUTHOR,
            description="Baseline + V3 fee-tier split routing",
            supported_chains=base.supported_chains,
            supported_intent_types=base.supported_intent_types,
        )


SOLVER_CLASS = MinerSolver
