"""S3: Distribution & Municipal Grid Simulator (6 representative feeder/municipality archetypes).

Computes quadratic technical I^2R losses, non-technical losses, MMGD reverse-flow & hosting-capacity
stress, EV evening feeder congestion, DEC/FEC outage fractions, and class-specific tariff pass-through.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from brsimlab.chassis.contracts import SlotSpec, WorldSample
from brsimlab.chassis.topology import BrazilTopology


@dataclass(frozen=True)
class DistFeederArchetype:
    feeder_id: str
    display_name: str
    base_tech_loss_frac: float       # baseline technical loss at nominal loading (0.05..0.09)
    non_tech_loss_frac: float        # non-technical ("gatos") loss fraction (ANEEL 2025 ranges 2%..28%)
    feeder_capacity_margin: float    # peak headroom multiplier over baseline peak
    mmgd_hosting_ratio: float        # max reverse MMGD / gross before voltage violation
    base_dec_annual_h: float         # annual DEC hours (national avg 9.3h; Amazonas ~40h)
    tusd_base_brl_mwh: float         # regulated distribution wire tariff (TUSD)


FEEDER_ARCHETYPES: dict[str, DistFeederArchetype] = {
    "SE_METRO": DistFeederArchetype(
        "dist_se_metro", "SE Metropolitan High-Density (AC + EV + Commercial)", 0.062, 0.088, 1.16, 0.55, 8.8, 340.0
    ),
    "SE_IND": DistFeederArchetype(
        "dist_se_ind", "SE Heavy Industrial & Mining Corridors", 0.048, 0.042, 1.24, 0.65, 7.2, 210.0
    ),
    "SE_INTERIOR": DistFeederArchetype(
        "dist_se_interior", "SE/CO Agro-Industrial & Interior Municipalities", 0.068, 0.045, 1.22, 0.60, 9.6, 295.0
    ),
    "S_LOAD": DistFeederArchetype(
        "dist_south", "South Urban + Rural + High-MMGD Feeders", 0.060, 0.038, 1.20, 0.55, 8.1, 280.0
    ),
    "NE_WIND_SOLAR": DistFeederArchetype(
        "dist_ne_solar", "NE High-MMGD & Renewable Hub Municipalities", 0.074, 0.095, 1.18, 0.48, 13.5, 330.0
    ),
    "NE_METRO_DC": DistFeederArchetype(
        "dist_ne_metro_dc", "NE Coastal Metro + AI Data-Center Hubs", 0.066, 0.115, 1.15, 0.52, 11.4, 345.0
    ),
    "NE_INTERIOR": DistFeederArchetype(
        "dist_ne_interior", "NE Semi-Arid / MATOPIBA Peripheral Feeders", 0.082, 0.105, 1.20, 0.50, 15.8, 360.0
    ),
    "N_HYDRO": DistFeederArchetype(
        "dist_north", "North Feeders + High-Loss / Isolated Edge", 0.085, 0.185, 1.22, 0.55, 22.5, 390.0
    ),
}


class DistributionMunicipalSimulator:
    """S3 simulator translating end-use demand into net zonal load, feeder stress, losses, and tariffs."""

    module_id = "dist_municipal_grid"
    version = "0.1.0"
    calibration_status = "partially_calibrated"

    def exposed_slots(self) -> list[SlotSpec]:
        return [
            SlotSpec(
                slot_id="dist.feeder_stress_predictor",
                owner_module=self.module_id,
                description="Predicts feeder thermal/voltage violations and hosting capacity headroom.",
                input_schema=("observation",),
                output_schema=("predicted_feeder_loading",),
                max_inference_ms_per_day=20.0,
            )
        ]

    def simulate(
        self,
        *,
        world: WorldSample,
        topology: BrazilTopology,
        zone_gross_mw: dict[str, list[float]],
        zone_mmgd_mw: dict[str, list[float]],
        zone_shifted_mw: dict[str, list[float]],
        zone_ev_mw: dict[str, list[float]],
        zone_dc_mw: dict[str, list[float]],
        subsystem_pld_brl_mwh: dict[str, list[float]] | None,
        active_slots: dict[str, Any],
        zone_tx_delta_mw: dict[str, list[float]] | None = None,
        sin_ess_brl_mwh: float = 0.0,
        reference_peak_mw: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        n = world.n_hours
        nt_drift = float(world.hidden_params.get("non_technical_loss_drift", 1.0))

        zone_net_load_mw: dict[str, list[float]] = {z: [0.0] * n for z in topology.zones}
        zone_dist_losses_mw: dict[str, list[float]] = {z: [0.0] * n for z in topology.zones}
        zone_feeder_loading: dict[str, list[float]] = {z: [0.0] * n for z in topology.zones}
        zone_feeder_headroom_mw: dict[str, list[float]] = {z: [0.0] * n for z in topology.zones}
        zone_outage_frac: dict[str, list[float]] = {z: [0.0] * n for z in topology.zones}
        zone_class_tariff: dict[str, dict[str, float]] = {}

        overload_zone_hours = 0
        reverse_flow_violations = 0
        total_tech_loss_mwh = 0.0
        total_nontech_loss_mwh = 0.0
        dist_loss_cost_brl = 0.0

        # National SIN-wide ANEEL tariff flag & ACR energy cost (load-weighted across SE/S/NE/N + real ESS charge!)
        if subsystem_pld_brl_mwh is not None:
            sub_load_w = {"SE": 0.58, "S": 0.17, "NE": 0.17, "N": 0.08}
            sin_avg_pld = sum(
                sub_load_w.get(s, 0.25) * (sum(v) / max(1, len(v)))
                for s, v in subsystem_pld_brl_mwh.items()
            )
        else:
            sin_avg_pld = 180.0
        if sin_avg_pld >= 420.0:
            national_flag_add = 78.77
        elif sin_avg_pld >= 260.0:
            national_flag_add = 44.63
        elif sin_avg_pld >= 145.0:
            national_flag_add = 18.85
        else:
            national_flag_add = 0.0

        for z in topology.zones:
            fa = FEEDER_ARCHETYPES[z]
            sub = topology.zone_to_subsystem[z]
            gross = zone_gross_mw[z]
            mmgd = zone_mmgd_mw[z]
            shift = zone_shifted_mw[z]
            tx_delta = zone_tx_delta_mw[z] if zone_tx_delta_mw is not None else [0.0] * n

            # Derive realistic nominal feeder capacity from ONS baseline peak (before extreme OOD EV/DC growth)
            ons_sub_peak = (reference_peak_mw[sub] if reference_peak_mw is not None
                            else max(world.ons_reference_load_mw[sub]))
            z_w = topology.subsystem_to_zone_weights[sub][z]
            feeder_cap_mw = max(100.0, ons_sub_peak * z_w * 1.14 * fa.feeder_capacity_margin)

            pld_series = subsystem_pld_brl_mwh[sub] if subsystem_pld_brl_mwh is not None else [180.0] * n
            avg_pld = sum(pld_series) / max(1, n)
            flag_add = national_flag_add

            overload_hours_z = 0
            for t in range(n):
                net_before_loss = gross[t] + shift[t] - mmgd[t]
                # Quadratic I^2R technical loss increases sharply when feeder approaches or exceeds capacity
                loading = abs(net_before_loss) / feeder_cap_mw
                zone_feeder_loading[z][t] = loading
                zone_feeder_headroom_mw[z][t] = max(0.0, 0.96 * feeder_cap_mw - net_before_loss)

                if loading > 1.0:
                    overload_zone_hours += 1
                    overload_hours_z += 1

                # Reverse power flow / hosting capacity violation check (high MMGD noon hours)
                if gross[t] > 1.0 and (mmgd[t] / gross[t]) > fa.mmgd_hosting_ratio:
                    reverse_flow_violations += 1

                tech_loss = abs(net_before_loss) * fa.base_tech_loss_frac * (0.55 + 0.65 * (loading ** 2))
                nt_loss = max(0.0, gross[t] + shift[t]) * (fa.non_tech_loss_frac * nt_drift) * 0.55
                tot_loss = max(0.0, tech_loss + nt_loss)

                zone_dist_losses_mw[z][t] = tot_loss
                # Exact accounting: net_load = gross + dist_shift + tx_delta - mmgd + dist_losses
                zone_net_load_mw[z][t] = net_before_loss + tot_loss + tx_delta[t]

                total_tech_loss_mwh += tech_loss
                total_nontech_loss_mwh += nt_loss
                dist_loss_cost_brl += tot_loss * pld_series[t]

                # Local reliability (DEC outage probability rises nonlinearly on overloaded feeders & heatwaves)
                base_p_out = fa.base_dec_annual_h / 8760.0
                stress_mult = 1.0 + (4.5 * ((loading - 0.95) ** 2) if loading > 0.95 else 0.0)
                heat_mult = 1.0 + 0.08 * max(0.0, world.temp_c[z][t] - 32.0)
                zone_outage_frac[z][t] = min(0.08, base_p_out * stress_mult * heat_mult)

            # Class-specific retail tariff (BRL/MWh): regulated ACR TE + ESS + TUSD + losses + national flag vs ACL market
            loss_surcharge = 1.0 + 0.45 * fa.non_tech_loss_frac * nt_drift
            te_captive = (240.0 + 0.22 * sin_avg_pld + sin_ess_brl_mwh + flag_add) * loss_surcharge
            cong_surcharge = 12.0 * (overload_hours_z / max(1, n)) * 10.0
            zone_class_tariff[z] = {
                # Tarifa Social (Lei 12.212/2010): shielded from flag volatility; tracks ACR systemic energy + ESS + congestion
                "res_low_income": (0.48 * (240.0 + 0.14 * sin_avg_pld + 0.85 * sin_ess_brl_mwh) * loss_surcharge + 0.45 * fa.tusd_base_brl_mwh)
                + 0.35 * cong_surcharge,
                "res_mid_urban": te_captive + fa.tusd_base_brl_mwh + cong_surcharge,
                "res_high_prosumer": (te_captive + fa.tusd_base_brl_mwh) * 0.88 + cong_surcharge,
                "com_coldchain_retail": 0.92 * te_captive + 0.85 * fa.tusd_base_brl_mwh + cong_surcharge,
                "com_hospitals": 0.88 * te_captive + 0.78 * fa.tusd_base_brl_mwh,
                "com_datacenters_ai": 0.65 * avg_pld + 165.0 + 0.42 * fa.tusd_base_brl_mwh,
                "ind_electrointensive": 0.55 * avg_pld + 145.0 + 0.28 * fa.tusd_base_brl_mwh,
                "ind_steel": 0.58 * avg_pld + 150.0 + 0.32 * fa.tusd_base_brl_mwh,
                "ind_pulp_paper": 0.52 * avg_pld + 140.0 + 0.30 * fa.tusd_base_brl_mwh,
                "ind_food_sugar_ethanol": 0.60 * avg_pld + 155.0 + 0.36 * fa.tusd_base_brl_mwh,
                "inf_water_sanitation": 0.80 * te_captive + 0.65 * fa.tusd_base_brl_mwh,
                "mil_strategic_fuel_microgrid": 0.82 * te_captive + 0.62 * fa.tusd_base_brl_mwh,
                "default": te_captive + fa.tusd_base_brl_mwh,
            }

        max_loading = max(max(v) for v in zone_feeder_loading.values())
        return {
            "zone_net_load_mw": zone_net_load_mw,
            "zone_dist_losses_mw": zone_dist_losses_mw,
            "zone_feeder_loading": zone_feeder_loading,
            "zone_feeder_headroom_mw": zone_feeder_headroom_mw,
            "zone_outage_frac": zone_outage_frac,
            "zone_class_tariff_brl_mwh": zone_class_tariff,
            "kpis": {
                "dist_tech_loss_mwh": total_tech_loss_mwh,
                "dist_nontech_loss_mwh": total_nontech_loss_mwh,
                "dist_loss_cost_brl": dist_loss_cost_brl,
                "feeder_overload_zone_hours": float(overload_zone_hours),
                "mmgd_reverse_flow_hours": float(reverse_flow_violations),
                "max_feeder_loading": max_loading,
            },
        }
