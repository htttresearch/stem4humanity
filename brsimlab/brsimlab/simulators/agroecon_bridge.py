"""S6 Plug-In Bridge: Read-only coupling contract connecting AgroEconSim-BR to BR-SimLab."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from brsimlab.chassis.topology import BrazilTopology


class AgroEconPlugInBridge:
    """Validates and summarizes live S6 (AgroEconSim-BR) plug-in coupling against Layer 0 & Layer 1."""

    module_id = "agroeconsim_br"
    version = "0.1.0-bridge"
    calibration_status = "calibrated"

    def __init__(self, db_path: Path, topology: BrazilTopology):
        self.db_path = db_path
        self.topology = topology

    def compute_nexus_snapshot(self) -> dict[str, Any]:
        """Extract real agricultural-energy nexus metrics mapped onto canonical SIN electrical zones."""
        if not self.db_path.exists():
            return {"connected": False, "reason": f"SQLite warehouse not found: {self.db_path}"}

        con = sqlite3.connect(str(self.db_path))
        try:
            # Map sugarcane & grain area/production (IBGE PAM latest year) to SIN zones for bioenergy & irrigation coupling
            latest_yr_row = con.execute("SELECT MAX(period) FROM ibge_pam_uf").fetchone()
            latest_yr = str(latest_yr_row[0]) if latest_yr_row and latest_yr_row[0] else "2024"

            # Pull sugarcane & grain harvested quantity by UF (IBGE PAM var_id='214': Quantidade produzida, tons)
            rows = con.execute(
                """
                SELECT loc_name, cat_name, SUM(value)
                FROM ibge_pam_uf
                WHERE period = ? AND var_id = '214'
                  AND (cat_name LIKE '%Cana%' OR cat_name LIKE '%Soja%' OR cat_name LIKE '%Milho%')
                GROUP BY loc_name, cat_name
                """,
                (latest_yr,),
            ).fetchall()

            # Simple UF name -> code map for PAM aggregation
            uf_name_map = {
                "São Paulo": "SP", "Minas Gerais": "MG", "Goiás": "GO", "Mato Grosso": "MT",
                "Mato Grosso do Sul": "MS", "Paraná": "PR", "Rio Grande do Sul": "RS",
                "Santa Catarina": "SC", "Bahia": "BA", "Maranhão": "MA", "Piauí": "PI",
                "Tocantins": "TO", "Pará": "PA", "Pernambuco": "PE", "Alagoas": "AL",
                "Paraíba": "PB", "Rio Grande do Norte": "RN", "Ceará": "CE", "Sergipe": "SE",
                "Rio de Janeiro": "RJ", "Espírito Santo": "ES", "Distrito Federal": "DF",
                "Rondônia": "RO", "Amazonas": "AM", "Acre": "AC", "Amapá": "AP", "Roraima": "RR",
            }
            cane_tons_by_zone: dict[str, float] = {z: 0.0 for z in self.topology.zones}
            grain_tons_by_zone: dict[str, float] = {z: 0.0 for z in self.topology.zones}
            for loc_name, cat_name, val in rows:
                uf = uf_name_map.get(str(loc_name))
                if not uf or val is None:
                    continue
                z = "SE_INTERIOR" if uf == "SP" else self.topology.uf_to_zone.get(uf, "SE_INTERIOR")
                if "Cana" in str(cat_name):
                    cane_tons_by_zone[z] += float(val)
                else:
                    grain_tons_by_zone[z] += float(val)

            # Estimated bagasse cogeneration export potential (~65 kWh/t cane processed) & grain diesel freight demand
            bagasse_gwh_by_zone = {z: round(t * 0.000065, 1) for z, t in cane_tons_by_zone.items() if t > 0}
            grain_mt_by_zone = {z: round(t / 1e6, 2) for z, t in grain_tons_by_zone.items() if t > 0}

            # Pull total NPK import volume in Mt (fertilizer -> natural gas / green ammonia nexus)
            npk_row = con.execute("SELECT COUNT(*), SUM(tons) FROM comex_imports_npk").fetchone()
            npk_mt = round((float(npk_row[1]) / 1e6), 2) if npk_row and npk_row[1] else 0.0

            return {
                "connected": True,
                "warehouse_path": str(self.db_path),
                "pam_reference_year": latest_yr,
                "agro_poles_linked_to_sin_zones": len(self.topology.pole_to_zone),
                "agro_ports_linked_to_sin_zones": len(self.topology.port_to_zone),
                "bagasse_cogen_potential_gwh_by_zone": bagasse_gwh_by_zone,
                "grain_production_mt_by_zone": grain_mt_by_zone,
                "npk_imports_total_mt_2015_2025": npk_mt,
            }
        finally:
            con.close()
