"""Perpetual-Futures Funding-Rate Basis & Carry-Arbitrage Lab (v180 wave).

Zero-GPU deterministic lab modeling a delta-neutral cash-and-carry trade
(Long Spot + Short Perpetual Futures) in pure Python stdlib.

Core physics & exact conservation invariants verified:
    1. Delta neutrality:
       net_delta_units == spot_units - perp_short_units == 0.0  (< 1e-9)
    2. Basis convergence decomposition:
       spot_pnl_usd + perp_price_pnl_usd == basis_convergence_pnl_usd  (< 1e-6)
    3. Exact PnL decomposition:
       total_pnl_usd == spot_pnl_usd + perp_price_pnl_usd + funding_pnl_usd
                        - trading_fees_usd - borrow_financing_cost_usd  (< 1e-6)
    4. Funding yield annualization:
       annualized_funding_apr == funding_rate_8h * 3 * 365  (< 1e-12)
    5. Short-perp liquidation boundary equilibrium:
       equity(P_liq) == maintenance_margin(P_liq)  (< 1e-6)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any


@dataclass(frozen=True)
class PerpFundingCarryConfig:
    """Configuration for a delta-neutral long-spot / short-perp carry trade."""

    notional_usd: float = 1_000_000.0
    entry_spot_price: float = 100.0
    entry_perp_price: float = 100.35
    exit_spot_price: float = 112.0
    exit_perp_price: float = 112.05
    funding_rate_8h: float = 0.00012
    horizon_days: int = 90
    round_trip_fee_bps: float = 8.0
    spot_borrow_apr: float = 0.0
    leverage: float = 2.0
    maintenance_margin_rate: float = 0.05


def _validate_config(cfg: PerpFundingCarryConfig) -> None:
    if cfg.notional_usd <= 0.0:
        raise ValueError("notional_usd must be > 0")
    if (
        cfg.entry_spot_price <= 0.0
        or cfg.entry_perp_price <= 0.0
        or cfg.exit_spot_price <= 0.0
        or cfg.exit_perp_price <= 0.0
    ):
        raise ValueError("all spot and perp prices must be > 0")
    if cfg.horizon_days <= 0:
        raise ValueError("horizon_days must be > 0")
    if cfg.round_trip_fee_bps < 0.0:
        raise ValueError("round_trip_fee_bps must be >= 0")
    if cfg.spot_borrow_apr < 0.0:
        raise ValueError("spot_borrow_apr must be >= 0")
    if cfg.leverage < 1.0:
        raise ValueError("leverage must be >= 1.0")
    if not (0.0 < cfg.maintenance_margin_rate < 1.0):
        raise ValueError("maintenance_margin_rate must be in (0, 1)")
    if (1.0 / cfg.leverage) <= cfg.maintenance_margin_rate:
        raise ValueError("initial margin rate (1 / leverage) must exceed maintenance_margin_rate")


def run_perp_funding_carry_lab(
    config: PerpFundingCarryConfig | None = None,
) -> dict[str, Any]:
    """Run deterministic perpetual-futures funding-rate basis & carry-arbitrage analysis."""
    cfg = config if config is not None else PerpFundingCarryConfig()
    _validate_config(cfg)

    # 1. Position sizing & exact delta neutrality
    spot_units = cfg.notional_usd / cfg.entry_spot_price
    perp_short_units = spot_units
    net_delta_units = spot_units - perp_short_units

    # 2. Spot, perp, and basis-convergence PnL
    spot_pnl_usd = spot_units * (cfg.exit_spot_price - cfg.entry_spot_price)
    perp_price_pnl_usd = perp_short_units * (cfg.entry_perp_price - cfg.exit_perp_price)

    entry_basis_usd = cfg.entry_perp_price - cfg.entry_spot_price
    exit_basis_usd = cfg.exit_perp_price - cfg.exit_spot_price
    entry_basis_bps = (entry_basis_usd / cfg.entry_spot_price) * 10_000.0
    exit_basis_bps = (exit_basis_usd / cfg.exit_spot_price) * 10_000.0
    basis_convergence_pnl_usd = spot_units * (entry_basis_usd - exit_basis_usd)

    # 3. Funding carry & financing/trading frictions
    funding_intervals = cfg.horizon_days * 3
    annualized_funding_apr = cfg.funding_rate_8h * 3.0 * 365.0
    funding_pnl_usd = cfg.notional_usd * cfg.funding_rate_8h * funding_intervals
    trading_fees_usd = cfg.notional_usd * (cfg.round_trip_fee_bps / 10_000.0)
    borrow_financing_cost_usd = cfg.notional_usd * cfg.spot_borrow_apr * (cfg.horizon_days / 365.0)

    total_pnl_usd = (
        spot_pnl_usd
        + perp_price_pnl_usd
        + funding_pnl_usd
        - trading_fees_usd
        - borrow_financing_cost_usd
    )
    total_pnl_via_basis_usd = (
        basis_convergence_pnl_usd
        + funding_pnl_usd
        - trading_fees_usd
        - borrow_financing_cost_usd
    )

    # 4. Capital deployment, annualized net carry, and short-perp liquidation buffer
    perp_entry_notional_usd = perp_short_units * cfg.entry_perp_price
    perp_initial_margin_usd = perp_entry_notional_usd / cfg.leverage
    total_capital_deployed_usd = cfg.notional_usd + perp_initial_margin_usd

    net_carry_return_on_notional = total_pnl_usd / cfg.notional_usd
    net_carry_apr_on_notional = net_carry_return_on_notional * (365.0 / cfg.horizon_days)
    net_carry_apr_on_capital = (total_pnl_usd / total_capital_deployed_usd) * (
        365.0 / cfg.horizon_days
    )

    # Exact short-perp liquidation price: IM + Q*(P0 - P_liq) == m * Q * P_liq
    liquidation_price = (
        cfg.entry_perp_price * (1.0 + 1.0 / cfg.leverage) / (1.0 + cfg.maintenance_margin_rate)
    )
    equity_at_liq = perp_initial_margin_usd + perp_short_units * (
        cfg.entry_perp_price - liquidation_price
    )
    mm_at_liq = cfg.maintenance_margin_rate * perp_short_units * liquidation_price

    entry_liquidation_buffer_pct = (liquidation_price - cfg.entry_perp_price) / cfg.entry_perp_price
    exit_liquidation_buffer_pct = (liquidation_price - cfg.exit_perp_price) / cfg.exit_perp_price
    liquidated_at_exit = cfg.exit_perp_price >= liquidation_price

    # 5. Negative-funding regime detection & stress test
    breakeven_funding_rate_8h = (
        trading_fees_usd + borrow_financing_cost_usd - basis_convergence_pnl_usd
    ) / (cfg.notional_usd * funding_intervals)

    stress_funding_rate_8h = -abs(cfg.funding_rate_8h) if cfg.funding_rate_8h != 0.0 else -0.00012
    stress_annualized_funding_apr = stress_funding_rate_8h * 3.0 * 365.0
    stress_funding_pnl_usd = cfg.notional_usd * stress_funding_rate_8h * funding_intervals
    stress_total_pnl_usd = (
        basis_convergence_pnl_usd
        + stress_funding_pnl_usd
        - trading_fees_usd
        - borrow_financing_cost_usd
    )
    stress_net_carry_apr_on_notional = (stress_total_pnl_usd / cfg.notional_usd) * (
        365.0 / cfg.horizon_days
    )

    # 6. Conservation verification
    delta_neutrality_error = abs(net_delta_units)
    basis_decomposition_error = abs((spot_pnl_usd + perp_price_pnl_usd) - basis_convergence_pnl_usd)
    pnl_decomposition_error = abs(
        total_pnl_usd
        - (
            spot_pnl_usd
            + perp_price_pnl_usd
            + funding_pnl_usd
            - trading_fees_usd
            - borrow_financing_cost_usd
        )
    )
    pnl_via_basis_error = abs(total_pnl_usd - total_pnl_via_basis_usd)
    realized_funding_apr = (funding_pnl_usd / cfg.notional_usd) * (365.0 / cfg.horizon_days)
    funding_apr_error = abs(realized_funding_apr - annualized_funding_apr)
    liquidation_boundary_error = abs(equity_at_liq - mm_at_liq)

    delta_conserved = delta_neutrality_error < 1e-9
    basis_conserved = basis_decomposition_error < 1e-6
    pnl_conserved = pnl_decomposition_error < 1e-6 and pnl_via_basis_error < 1e-6
    funding_apr_conserved = funding_apr_error < 1e-12
    liquidation_boundary_conserved = liquidation_boundary_error < 1e-6
    all_conserved = (
        delta_conserved
        and basis_conserved
        and pnl_conserved
        and funding_apr_conserved
        and liquidation_boundary_conserved
    )

    return {
        "schema_version": "algo_labs.perp_funding_carry.v1",
        "config": asdict(cfg),
        "position": {
            "spot_units": spot_units,
            "perp_short_units": perp_short_units,
            "net_delta_units": net_delta_units,
            "perp_entry_notional_usd": perp_entry_notional_usd,
            "perp_initial_margin_usd": perp_initial_margin_usd,
            "total_capital_deployed_usd": total_capital_deployed_usd,
            "funding_intervals": funding_intervals,
        },
        "basis": {
            "entry_basis_usd": entry_basis_usd,
            "exit_basis_usd": exit_basis_usd,
            "entry_basis_bps": entry_basis_bps,
            "exit_basis_bps": exit_basis_bps,
            "basis_convergence_pnl_usd": basis_convergence_pnl_usd,
        },
        "pnl": {
            "spot_pnl_usd": spot_pnl_usd,
            "perp_price_pnl_usd": perp_price_pnl_usd,
            "basis_convergence_pnl_usd": basis_convergence_pnl_usd,
            "funding_pnl_usd": funding_pnl_usd,
            "trading_fees_usd": trading_fees_usd,
            "borrow_financing_cost_usd": borrow_financing_cost_usd,
            "total_pnl_usd": total_pnl_usd,
        },
        "yield_metrics": {
            "annualized_funding_apr": annualized_funding_apr,
            "net_carry_return_on_notional": net_carry_return_on_notional,
            "net_carry_apr_on_notional": net_carry_apr_on_notional,
            "net_carry_apr_on_capital": net_carry_apr_on_capital,
            "breakeven_funding_rate_8h": breakeven_funding_rate_8h,
            "is_negative_funding_regime": cfg.funding_rate_8h < 0.0,
        },
        "liquidation": {
            "liquidation_price": liquidation_price,
            "entry_liquidation_buffer_pct": entry_liquidation_buffer_pct,
            "exit_liquidation_buffer_pct": exit_liquidation_buffer_pct,
            "liquidated_at_exit": liquidated_at_exit,
        },
        "negative_funding_stress": {
            "stress_funding_rate_8h": stress_funding_rate_8h,
            "stress_annualized_funding_apr": stress_annualized_funding_apr,
            "stress_funding_pnl_usd": stress_funding_pnl_usd,
            "stress_total_pnl_usd": stress_total_pnl_usd,
            "stress_net_carry_apr_on_notional": stress_net_carry_apr_on_notional,
            "is_negative_funding_regime": stress_funding_rate_8h < 0.0,
            "carry_turned_negative": stress_total_pnl_usd < 0.0,
        },
        "conservation": {
            "delta_neutrality_error": delta_neutrality_error,
            "basis_decomposition_error": basis_decomposition_error,
            "pnl_decomposition_error": pnl_decomposition_error,
            "pnl_via_basis_error": pnl_via_basis_error,
            "funding_apr_error": funding_apr_error,
            "liquidation_boundary_error": liquidation_boundary_error,
            "delta_conserved": delta_conserved,
            "basis_conserved": basis_conserved,
            "pnl_conserved": pnl_conserved,
            "funding_apr_conserved": funding_apr_conserved,
            "liquidation_boundary_conserved": liquidation_boundary_conserved,
            "all_conserved": all_conserved,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_perp_funding_carry_lab(), indent=2, sort_keys=True))
