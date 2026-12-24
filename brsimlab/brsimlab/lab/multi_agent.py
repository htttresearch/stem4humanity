"""Role-partitioned Multi-Agent coordination layer over BR-SimLab CausalEpisode.

Allows up to 4 independent agents (or separate LLM/ML policies) to act simultaneously on the
shared hourly clock with strict actuator isolation, partial domain observations, individual
role P&L scorecards, and systemic Pareto welfare accounting:
  - `grid_bess_operator`     : controls `battery_mw`
  - `water_agro_operator`    : controls `pump_mw`, `agro_mw`
  - `fuels_ev_dc_aggregator` : controls `fuels_mw`, `flex_mw`
  - `sisol_operator`         : controls `microgrid_battery_mw`
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

from brsimlab.chassis.contracts import EpisodeAction
from brsimlab.chassis.episode import CausalEpisode


@dataclass(frozen=True)
class AgentRoleSpec:
    role_id: str
    allowed_action_keys: tuple[str, ...]
    obs_domains: tuple[str, ...]
    description: str


DEFAULT_ROLES: dict[str, AgentRoleSpec] = {
    "grid_bess_operator": AgentRoleSpec(
        role_id="grid_bess_operator",
        allowed_action_keys=("battery_mw",),
        obs_domains=("battery", "hydro_ear_pct", "grid_events"),
        description="SIN grid-scale BESS storage operator minimizing curtailment and wholesale dispatch cost.",
    ),
    "water_agro_operator": AgentRoleSpec(
        role_id="water_agro_operator",
        allowed_action_keys=("pump_mw", "agro_mw"),
        obs_domains=("pump", "agro"),
        description="Regional adutora water & AgroEcon (irrigation, bagasse, H2V) nexus coordinator.",
    ),
    "fuels_ev_dc_aggregator": AgentRoleSpec(
        role_id="fuels_ev_dc_aggregator",
        allowed_action_keys=("fuels_mw", "flex_mw"),
        obs_domains=("fuels", "flex_horizons"),
        description="Industrial heat electrification, biofuels, EV smart-charging & AI DC workload aggregator.",
    ),
    "sisol_operator": AgentRoleSpec(
        role_id="sisol_operator",
        allowed_action_keys=("microgrid_battery_mw",),
        obs_domains=("microgrids",),
        description="Amazon SISOL & isolated microgrid grid-forming operator minimizing diesel and autonomy risk.",
    ),
}

_SHARED_OBS_KEYS = ("at", "hour", "hour_of_day", "done", "hours_left", "forecast")


class MultiAgentEpisode:
    """Simultaneous-move multi-agent wrapper enforcing strict role observation & action boundaries."""

    @staticmethod
    def _active_default_roles(episode: CausalEpisode) -> dict[str, AgentRoleSpec]:
        """Keep only default roles and actuators/domains that are actually active in `episode`."""
        active_actions = set()
        active_domains = {"hydro_ear_pct"}
        if episode.battery_zones:
            active_actions.add("battery_mw")
            active_domains.add("battery")
        if episode.world.thermal_avail_ts or episode.world.corridor_avail_ts:
            active_domains.add("grid_events")
        if episode.pump is not None:
            active_actions.add("pump_mw")
            active_domains.add("pump")
        if episode.agro is not None:
            active_actions.add("agro_mw")
            active_domains.add("agro")
        if episode.fuels is not None:
            active_actions.add("fuels_mw")
            active_domains.add("fuels")
        if episode.flex is not None:
            active_actions.add("flex_mw")
            active_domains.add("flex_horizons")
        if episode.island is not None:
            active_actions.add("microgrid_battery_mw")
            active_domains.add("microgrids")

        filtered: dict[str, AgentRoleSpec] = {}
        for rid, spec in DEFAULT_ROLES.items():
            acts = tuple(k for k in spec.allowed_action_keys if k in active_actions)
            if not acts:
                continue
            doms = tuple(d for d in spec.obs_domains if d in active_domains)
            filtered[rid] = AgentRoleSpec(
                role_id=spec.role_id,
                allowed_action_keys=acts,
                obs_domains=doms,
                description=spec.description,
            )
        return filtered

    def __init__(self, episode: CausalEpisode, roles: dict[str, AgentRoleSpec] | None = None):
        self.episode = episode
        self.roles = dict(roles) if roles is not None else self._active_default_roles(episode)
        # Per-role cumulative financial/physical scorecard
        self.role_scorecards: dict[str, dict[str, float]] = {
            rid: {"steps": 0.0, "domain_cost_brl": 0.0, "domain_curt_or_diesel_metric": 0.0}
            for rid in self.roles
        }

    def observe_all(self) -> dict[str, dict[str, Any]]:
        """Return strictly scoped observation dictionary per active role."""
        full = self.episode.observe()
        last = full.get("last_measurement")
        # Shared public market/grid settlement signals visible to every market participant at t-1
        public_last = None
        if last is not None:
            public_last = {
                "at": last["at"],
                "subsystem_pld_brl_mwh": last["subsystem_pld_brl_mwh"],
                "zone_curtailment_mw": last["zone_curtailment_mw"],
                "zone_bess_realized_mw": last["zone_bess_realized_mw"],
                "grid_contingencies": last.get("grid_contingencies", {}),
                "market_contracts": last.get("market_contracts", {}),
            }

        scoped: dict[str, dict[str, Any]] = {}
        for rid, spec in self.roles.items():
            obs_r = {k: deepcopy(full[k]) for k in _SHARED_OBS_KEYS if k in full}
            for dom in spec.obs_domains:
                if dom in full:
                    obs_r[dom] = deepcopy(full[dom])
            if public_last is not None:
                m_r = deepcopy(public_last)
                if "pump" in spec.obs_domains and "water" in last:
                    m_r["water"] = deepcopy(last["water"])
                if "agro" in spec.obs_domains and "agro" in last:
                    m_r["agro"] = deepcopy(last["agro"])
                if "microgrids" in spec.obs_domains and "microgrids" in last:
                    m_r["microgrids"] = deepcopy(last["microgrids"])
                if "fuels" in spec.obs_domains and "fuels" in last:
                    m_r["fuels"] = deepcopy(last["fuels"])
                if "flex_horizons" in spec.obs_domains and "flex_horizons" in last:
                    m_r["flex_horizons"] = deepcopy(last["flex_horizons"])
                obs_r["last_measurement"] = m_r
            else:
                obs_r["last_measurement"] = None
            scoped[rid] = obs_r
        return scoped

    def step(self, role_actions: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Validate strict role permissions, merge actions, advance shared clock, update role scorecards."""
        unknown_roles = set(role_actions) - set(self.roles)
        if unknown_roles:
            raise ValueError(f"Unknown agent roles: {sorted(unknown_roles)}")
        merged: dict[str, Any] = {
            "battery_mw": {}, "pump_mw": None, "agro_mw": {},
            "microgrid_battery_mw": {}, "fuels_mw": {}, "flex_mw": {},
        }
        for rid, act in role_actions.items():
            if not isinstance(act, dict):
                raise ValueError(f"Role {rid} action must be a dict")
            allowed = set(self.roles[rid].allowed_action_keys)
            illegal = set(act.keys()) - allowed
            if illegal:
                raise PermissionError(f"Role {rid} attempted unauthorized actuators: {sorted(illegal)}")
            for k, v in act.items():
                if k == "pump_mw":
                    merged["pump_mw"] = v
                else:
                    merged[k].update(v)

        rec = self.episode.step(EpisodeAction(**merged))
        m = rec["measurements"]
        sec = m.get("sector_totals", {})
        pld_ne = float(m["subsystem_pld_brl_mwh"]["NE"])
        ne_curt = float(sum(v for z, v in m["zone_curtailment_mw"].items() if z.startswith("NE")))

        # Attribute transparent per-role domain scorecards without hiding global welfare
        for rid in self.roles:
            sc = self.role_scorecards[rid]
            sc["steps"] += 1.0
            if rid == "grid_bess_operator":
                bess_ne = float(sum(v for z, v in m["zone_bess_realized_mw"].items() if z.startswith("NE")))
                sc["domain_cost_brl"] -= bess_ne * pld_ne
                sc["domain_curt_or_diesel_metric"] += ne_curt
            elif rid == "water_agro_operator":
                sc["domain_cost_brl"] += float(sec.get("s6_resource_cost_brl", 0.0))
                if "water" in m:
                    sc["domain_cost_brl"] += float(m["water"]["realized_mw"]) * pld_ne
                    sc["domain_curt_or_diesel_metric"] += float(m["water"]["unserved_m3"])
            elif rid == "fuels_ev_dc_aggregator":
                sc["domain_cost_brl"] += float(sec.get("s5_fuel_gas_cost_brl", 0.0)) + float(sec.get("s7_flex_penalty_brl", 0.0))
                sc["domain_curt_or_diesel_metric"] += float(sec.get("s5_emissions_tco2", 0.0))
            elif rid == "sisol_operator":
                sc["domain_cost_brl"] += float(sec.get("s4_cost_brl", 0.0))
                sc["domain_curt_or_diesel_metric"] += float(sec.get("s4_diesel_liters", 0.0))
        return self.observe_all()

    def run(self, policies: dict[str, Callable[[dict[str, Any]], dict[str, Any]]]) -> dict[str, Any]:
        """Run all role policies simultaneously until episode completion and return joint + per-role report."""
        obs_by_role = self.observe_all()
        while not self.episode.done:
            acts = {rid: fn(obs_by_role[rid]) for rid, fn in policies.items() if rid in self.roles}
            obs_by_role = self.step(acts)
        return {
            "global_metrics": self.episode.metrics(),
            "role_scorecards": deepcopy(self.role_scorecards),
        }
