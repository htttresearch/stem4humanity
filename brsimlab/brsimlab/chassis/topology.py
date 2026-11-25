"""Canonical Brazil multi-map topology (N0..N5) and conservative crosswalk matrices."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from brsimlab.chassis.contracts import InvariantViolation


SUBSYSTEMS: tuple[str, ...] = ("SE", "S", "NE", "N")

# 8 electrical zones capturing the main SIN transmission bottlenecks (especially NE->SE, N->SE, SE<->S)
ZONES: tuple[str, ...] = (
    "SE_METRO",       # SP/RJ metropolitan load + EV + AC + commercial/DC
    "SE_IND",         # MG/ES/RJ electrointensive, steel, mining, industrial
    "SE_INTERIOR",    # Interior SP/GO/MT/MS agro-industrial, sugar-ethanol, irrigation
    "S_LOAD",         # PR/SC/RS load + wind + thermal + agro-industry
    "NE_WIND_SOLAR",  # BA/RN/CE/PI/PB wind+solar generation hub (acute curtailment zone)
    "NE_METRO_DC",    # Fortaleza/Recife/Salvador coastal load + submarine-cable AI data centers
    "NE_INTERIOR",    # MATOPIBA / semi-arid interior + irrigation + MMGD
    "N_HYDRO",        # PA/TO/AM/RO/MA hydro export + northern aluminum/mining + SISOL edge
)

ZONE_TO_SUBSYSTEM: dict[str, str] = {
    "SE_METRO": "SE",
    "SE_IND": "SE",
    "SE_INTERIOR": "SE",
    "S_LOAD": "S",
    "NE_WIND_SOLAR": "NE",
    "NE_METRO_DC": "NE",
    "NE_INTERIOR": "NE",
    "N_HYDRO": "N",
}

# Static subsystem-to-zone baseline load split weights (columns per subsystem sum to 1.0)
SUBSYSTEM_TO_ZONE_WEIGHTS: dict[str, dict[str, float]] = {
    "SE": {"SE_METRO": 0.48, "SE_IND": 0.30, "SE_INTERIOR": 0.22},
    "S": {"S_LOAD": 1.00},
    "NE": {"NE_WIND_SOLAR": 0.28, "NE_METRO_DC": 0.47, "NE_INTERIOR": 0.25},
    "N": {"N_HYDRO": 1.00},
}

# UF -> Zone mapping (conservative 1-to-1 primary electrical zone assignment for crosswalk checks)
UF_TO_ZONE: dict[str, str] = {
    "SP": "SE_METRO",
    "RJ": "SE_METRO",
    "MG": "SE_IND",
    "ES": "SE_IND",
    "DF": "SE_INTERIOR",
    "GO": "SE_INTERIOR",
    "MT": "SE_INTERIOR",
    "MS": "SE_INTERIOR",
    "PR": "S_LOAD",
    "SC": "S_LOAD",
    "RS": "S_LOAD",
    "BA": "NE_WIND_SOLAR",
    "RN": "NE_WIND_SOLAR",
    "PI": "NE_WIND_SOLAR",
    "PB": "NE_WIND_SOLAR",
    "CE": "NE_METRO_DC",
    "PE": "NE_METRO_DC",
    "AL": "NE_METRO_DC",
    "SE": "NE_METRO_DC",
    "MA": "NE_INTERIOR",
    "PA": "N_HYDRO",
    "TO": "N_HYDRO",
    "AM": "N_HYDRO",
    "RO": "N_HYDRO",
    "AC": "N_HYDRO",
    "AP": "N_HYDRO",
    "RR": "N_HYDRO",
}

# Representative transmission corridors between electrical zones (MW nominal limits, 2026-like)
ZONE_CORRIDORS: tuple[dict[str, Any], ...] = (
    # NE export bottleneck (~10,800 MW combined NE->SE + NE->N effective export envelope)
    {"id": "NE_WS__NE_MDC", "from": "NE_WIND_SOLAR", "to": "NE_METRO_DC", "limit_mw": 8500.0},
    {"id": "NE_WS__NE_INT", "from": "NE_WIND_SOLAR", "to": "NE_INTERIOR", "limit_mw": 4200.0},
    {"id": "NE_WS__SE_IND", "from": "NE_WIND_SOLAR", "to": "SE_IND", "limit_mw": 7400.0},
    {"id": "NE_INT__N_HYD", "from": "NE_INTERIOR", "to": "N_HYDRO", "limit_mw": 3400.0},
    {"id": "N_HYD__SE_INT", "from": "N_HYDRO", "to": "SE_INTERIOR", "limit_mw": 10500.0},
    {"id": "SE_IND__SE_MET", "from": "SE_IND", "to": "SE_METRO", "limit_mw": 16000.0},
    {"id": "SE_INT__SE_MET", "from": "SE_INTERIOR", "to": "SE_METRO", "limit_mw": 14000.0},
    {"id": "SE_INT__SE_IND", "from": "SE_INTERIOR", "to": "SE_IND", "limit_mw": 11000.0},
    {"id": "S_LOAD__SE_MET", "from": "S_LOAD", "to": "SE_METRO", "limit_mw": 9800.0},
)

# Representative ERA5 climate pole anchors from AgroEconSim-BR warehouse mapped to each SIN zone
ZONE_TO_CLIMATE_POLES: dict[str, tuple[str, ...]] = {
    "SE_METRO": ("SP_INTERIOR", "PORT_SANTOS"),
    "SE_IND": ("MG_TRIANGULO", "SP_INTERIOR"),
    "SE_INTERIOR": ("MT_NORTE", "GO_SUDOESTE", "MS_SUL"),
    "S_LOAD": ("PR_OESTE", "RS_NORTE", "PORT_PARANAGUA"),
    "NE_WIND_SOLAR": ("BA_OESTE", "PI_SUDOESTE"),
    "NE_METRO_DC": ("BA_OESTE", "PORT_ITAQUI"),
    "NE_INTERIOR": ("MA_SUL", "BA_OESTE"),
    "N_HYDRO": ("PORT_BARCARENA", "PORT_SANTAREM", "TO_CENTRO"),
}


@dataclass
class BrazilTopology:
    """Canonical multi-map registry linking electrical, political, and AgroEconSim nodes."""

    subsystems: tuple[str, ...] = SUBSYSTEMS
    zones: tuple[str, ...] = ZONES
    zone_to_subsystem: dict[str, str] = field(default_factory=lambda: dict(ZONE_TO_SUBSYSTEM))
    subsystem_to_zone_weights: dict[str, dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in SUBSYSTEM_TO_ZONE_WEIGHTS.items()}
    )
    uf_to_zone: dict[str, str] = field(default_factory=lambda: dict(UF_TO_ZONE))
    corridors: tuple[dict[str, Any], ...] = ZONE_CORRIDORS
    zone_to_climate_poles: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(ZONE_TO_CLIMATE_POLES)
    )
    agro_poles: list[dict[str, Any]] = field(default_factory=list)
    agro_ports: list[dict[str, Any]] = field(default_factory=list)
    pole_to_zone: dict[str, str] = field(default_factory=dict)
    port_to_zone: dict[str, str] = field(default_factory=dict)

    def verify_conservation(self, tol: float = 1e-9) -> dict[str, Any]:
        """Verify exact row/column conservation of all spatial crosswalk mappings."""
        checks = 0
        for sub, zmap in self.subsystem_to_zone_weights.items():
            total = sum(zmap.values())
            if abs(total - 1.0) > tol:
                raise InvariantViolation(
                    "topology_subsystem_weight_sum",
                    f"Subsystem {sub} zone weights sum to {total:.12f}, expected 1.0",
                )
            for z in zmap:
                if self.zone_to_subsystem.get(z) != sub:
                    raise InvariantViolation(
                        "topology_zone_parent_mismatch",
                        f"Zone {z} listed under {sub} but maps to {self.zone_to_subsystem.get(z)}",
                    )
                checks += 1
        for z in self.zones:
            if z not in self.zone_to_subsystem:
                raise InvariantViolation("topology_orphan_zone", f"Zone {z} has no subsystem")
            checks += 1
        for uf, z in self.uf_to_zone.items():
            if z not in self.zone_to_subsystem:
                raise InvariantViolation("topology_invalid_uf_zone", f"UF {uf} maps to unknown {z}")
            checks += 1
        for pole_id, z in self.pole_to_zone.items():
            if z not in self.zone_to_subsystem:
                raise InvariantViolation("topology_invalid_pole_zone", f"Pole {pole_id} -> {z}")
            checks += 1
        return {
            "subsystems": len(self.subsystems),
            "zones": len(self.zones),
            "ufs": len(self.uf_to_zone),
            "agro_poles_linked": len(self.pole_to_zone),
            "agro_ports_linked": len(self.port_to_zone),
            "corridors": len(self.corridors),
            "checks_passed": checks,
        }

    def aggregate_zones_to_subsystems(self, zone_series: dict[str, list[float]]) -> dict[str, list[float]]:
        """Conservatively sum zone-level series up to SIN subsystem level (N2 -> N1)."""
        first = next(iter(zone_series.values()))
        n = len(first)
        out = {s: [0.0] * n for s in self.subsystems}
        for z, vals in zone_series.items():
            sub = self.zone_to_subsystem[z]
            acc = out[sub]
            for t in range(n):
                acc[t] += vals[t]
        return out

    def disaggregate_subsystems_to_zones(
        self, sub_series: dict[str, list[float]]
    ) -> dict[str, list[float]]:
        """Conservatively disaggregate subsystem series to electrical zones (N1 -> N2)."""
        first = next(iter(sub_series.values()))
        n = len(first)
        out: dict[str, list[float]] = {}
        for sub, zmap in self.subsystem_to_zone_weights.items():
            vals = sub_series[sub]
            for z, w in zmap.items():
                out[z] = [v * w for v in vals]
        return out


def build_canonical_topology(agro_geo_path: Path | None = None) -> BrazilTopology:
    """Instantiate canonical Brazil topology and link AgroEconSim poles/ports when present."""
    topo = BrazilTopology()
    if agro_geo_path is not None and agro_geo_path.exists():
        raw = json.loads(agro_geo_path.read_text(encoding="utf-8"))
        topo.agro_poles = list(raw.get("poles", []))
        topo.agro_ports = list(raw.get("ports", []))
        for p in topo.agro_poles:
            uf = p["uf"]
            # Override SP_INTERIOR explicitly to SE_INTERIOR for agro-energy realism
            z = "SE_INTERIOR" if p["id"] == "SP_INTERIOR" else topo.uf_to_zone[uf]
            topo.pole_to_zone[p["id"]] = z
        for p in topo.agro_ports:
            uf = p["uf"]
            topo.port_to_zone[p["id"]] = topo.uf_to_zone[uf]
    topo.verify_conservation()
    return topo
