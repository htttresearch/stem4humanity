"""Strict runtime physics, spatial conservation, and accounting invariants.

In accordance with repository rules, verification is enforced continuously at runtime
inside the real simulation pipeline rather than via standalone unit test suites.
"""

from __future__ import annotations

from typing import Any

from brsimlab.chassis.contracts import InvariantViolation, SimulationResult
from brsimlab.chassis.topology import BrazilTopology


def check_non_negative(name: str, values: list[float], tol: float = 1e-6) -> int:
    for idx, v in enumerate(values):
        if v < -tol:
            raise InvariantViolation(
                name,
                f"Negative value {v:.6f} at index {idx} (tol={tol})",
                {"index": idx, "value": v},
            )
    return 1


def check_bounds(name: str, values: list[float], lo: float, hi: float, tol: float = 1e-6) -> int:
    for idx, v in enumerate(values):
        if v < lo - tol or v > hi + tol:
            raise InvariantViolation(
                name,
                f"Value {v:.6f} out of bounds [{lo}, {hi}] at index {idx}",
                {"index": idx, "value": v, "lo": lo, "hi": hi},
            )
    return 1


def check_energy_balance(
    *,
    demand_mw: list[float],
    supply_mw: list[float],
    unserved_mw: list[float],
    rel_tol: float = 1e-5,
    abs_tol: float = 1e-2,
    label: str = "system_energy_balance",
) -> int:
    for t in range(len(demand_mw)):
        lhs = demand_mw[t]
        rhs = supply_mw[t] + unserved_mw[t]
        diff = abs(lhs - rhs)
        scale = max(1.0, abs(lhs), abs(rhs))
        if diff > max(abs_tol, rel_tol * scale):
            raise InvariantViolation(
                label,
                f"Energy imbalance at t={t}: demand={lhs:.4f} vs supply+unserved={rhs:.4f} (diff={diff:.4f})",
                {"t": t, "demand": lhs, "supply": supply_mw[t], "unserved": unserved_mw[t]},
            )
    return 1


def check_zero_sum_shift(
    shifted_mw: list[float],
    *,
    horizon: int = 24,
    tol_mwh: float = 1.0,
    label: str = "daily_load_shift_conservation",
) -> int:
    """Verify load shifting conserves energy within each daily/rolling window (within efficiency losses)."""
    n_days = len(shifted_mw) // horizon
    for d in range(n_days):
        seg = shifted_mw[d * horizon : (d + 1) * horizon]
        net = sum(seg)
        # Shifted energy can be slightly positive (>= 0) due to round-trip shift inefficiency, never negative energy creation
        if net < -tol_mwh:
            raise InvariantViolation(
                label,
                f"Load shifting created free energy on day {d}: net={net:.4f} MWh",
                {"day": d, "net_mwh": net},
            )
    return 1


def audit_simulation_result(res: SimulationResult, topology: BrazilTopology) -> int:
    """Run full cross-scale physical and accounting invariant audit on a completed run."""
    checks = 0
    n = len(next(iter(res.zone_net_load_mw.values())))

    # 1. Zone-level non-negativity and curtailment breakdown consistency
    for z in topology.zones:
        checks += check_non_negative(f"gross_load_{z}", res.zone_gross_load_mw[z])
        checks += check_non_negative(f"mmgd_{z}", res.zone_mmgd_gen_mw[z])
        checks += check_non_negative(f"dist_losses_{z}", res.zone_dist_losses_mw[z])
        checks += check_non_negative(f"curtailment_{z}", res.zone_curtailment_mw[z])
        checks += check_non_negative(f"unserved_{z}", res.zone_unserved_mw[z])
        checks += check_non_negative(f"feeder_loading_{z}", res.zone_feeder_loading[z])
        causes = res.zone_curtailment_by_cause[z]
        for t in range(n):
            c_sum = causes["ENE"][t] + causes["CNF"][t] + causes["REL"][t]
            if abs(c_sum - res.zone_curtailment_mw[z][t]) > 1e-3:
                raise InvariantViolation(
                    f"curtailment_cause_sum_{z}",
                    f"t={t}: ENE+CNF+REL={c_sum:.4f} != total={res.zone_curtailment_mw[z][t]:.4f}",
                )
            # Net load accounting: net = gross + shift - mmgd + dist_losses
            expected_net = (
                res.zone_gross_load_mw[z][t]
                + res.zone_shifted_mw[z][t]
                - res.zone_mmgd_gen_mw[z][t]
                + res.zone_dist_losses_mw[z][t]
            )
            if abs(expected_net - res.zone_net_load_mw[z][t]) > 1e-2:
                raise InvariantViolation(
                    f"zone_net_load_accounting_{z}",
                    f"t={t}: expected {expected_net:.4f}, got {res.zone_net_load_mw[z][t]:.4f}",
                )
        checks += 1

    # 2. Subsystem reservoir bounds, PLD regulatory bounds, and national hourly balance
    total_net_load = [0.0] * n
    total_unserved = [0.0] * n
    total_supply = [0.0] * n
    for z in topology.zones:
        for t in range(n):
            total_net_load[t] += res.zone_net_load_mw[z][t]
            total_unserved[t] += res.zone_unserved_mw[z][t]
    total_net_load = [max(0.0, v) for v in total_net_load]

    for sub in topology.subsystems:
        checks += check_bounds(f"ear_bounds_{sub}", res.subsystem_ear_pct[sub], 0.0, 100.0, tol=1e-4)
        checks += check_bounds(
            f"pld_regulatory_bounds_{sub}", res.subsystem_pld_brl_mwh[sub], 57.31, 1611.04, tol=1e-2
        )
        checks += check_non_negative(f"hydro_gen_{sub}", res.subsystem_hydro_gen_mw[sub])
        checks += check_non_negative(f"thermal_gen_{sub}", res.subsystem_thermal_gen_mw[sub])
        checks += check_non_negative(f"vre_gen_{sub}", res.subsystem_vre_gen_mw[sub])
        for t in range(n):
            total_supply[t] += (
                res.subsystem_hydro_gen_mw[sub][t]
                + res.subsystem_thermal_gen_mw[sub][t]
                + res.subsystem_vre_gen_mw[sub][t]
                + res.subsystem_bess_net_mw[sub][t]
            )

    checks += check_energy_balance(
        demand_mw=total_net_load,
        supply_mw=total_supply,
        unserved_mw=total_unserved,
        label="national_hourly_energy_balance",
    )

    # 3. Sectoral sum consistency
    sec_sum = sum(res.sector_consumption_mwh.values())
    arch_sum = sum(res.archetype_consumption_mwh.values())
    gross_sum = sum(sum(v) for v in res.zone_gross_load_mw.values())
    if abs(sec_sum - arch_sum) > max(1.0, 1e-4 * gross_sum):
        raise InvariantViolation(
            "sectoral_vs_archetype_sum",
            f"sector_sum={sec_sum:.2f} != archetype_sum={arch_sum:.2f}",
        )
    if abs(arch_sum - gross_sum) > max(5.0, 1e-3 * gross_sum):
        raise InvariantViolation(
            "archetype_vs_zone_gross_sum",
            f"archetype_sum={arch_sum:.2f} != zone_gross_sum={gross_sum:.2f}",
        )
    checks += 2
    return checks


def assert_no_temporal_leakage(
    observables_requested: list[str],
    allowed_prefixes: tuple[str, ...],
) -> list[str]:
    """Static anti-leakage gate rejecting any hidden-state or future-peeking feature requests."""
    forbidden_tokens = ("hidden", "oracle", "future", "true_mmgd", "true_inflow", "d+1_real", "private")
    errors: list[str] = []
    for obs in observables_requested:
        low = obs.lower()
        if any(tok in low for tok in forbidden_tokens):
            errors.append(f"Forbidden/leaking observable requested: '{obs}'")
        if not any(obs.startswith(pref) for pref in allowed_prefixes):
            errors.append(f"Unregistered observable namespace: '{obs}'")
    return errors


def audit_dispatch_hour(hour: dict, next_state, previous_state, net_load: dict, caps: dict) -> None:
    """Check the bus boundary before committing the causal transition."""
    from brsimlab.simulators.sin_supply import SUB_HYDRO_MAX_GWH

    need = max(0.0, sum(net_load.values()))
    served = sum(sum(hour[key].values()) for key in (
        "subsystem_hydro_gen_mw", "subsystem_thermal_gen_mw",
        "subsystem_vre_gen_mw", "subsystem_bess_net_mw", "zone_unserved_mw",
    ))
    if abs(need - served) > 1e-5:
        raise InvariantViolation("hour_supply_balance", f"{need=} {served=}")
    for zone, cap in caps.items():
        soc = next_state.bess_soc_mwh[zone]
        power = hour["zone_bess_realized_mw"][zone]
        expected = previous_state.bess_soc_mwh[zone] - (power * 0.94 if power < 0 else power / 0.94)
        if abs(power) > cap + 1e-8 or not 0 <= soc <= 4 * cap or abs(soc - expected) > 1e-8:
            raise InvariantViolation("hour_bess_balance", zone)
        cuts = hour["zone_curtailment_by_cause"][zone].values()
        if min(cuts) < 0 or sum(cuts) > hour["zone_vre_available_mw"][zone] + 1e-8:
            raise InvariantViolation("hour_vre_balance", zone)
    for sub, gwh in next_state.hydro_gwh.items():
        expected = (previous_state.hydro_gwh[sub] + hour["hydro_inflow_gwh"][sub]
                    - hour["subsystem_hydro_gen_mw"][sub] / 1000.0 - hour["hydro_spill_gwh"][sub])
        if not 0 <= gwh <= SUB_HYDRO_MAX_GWH[sub] or abs(gwh - expected) > 1e-8:
            raise InvariantViolation("hour_hydro_balance", sub)
