#!/usr/bin/env python3
"""Official P0/P1 empirical open-data acquisition for BR-SimLab (ONS + ANEEL).

Pure Python 3.10+ standard library (urllib, csv, json, sqlite3, hashlib).
Queries official CKAN metadata portals to discover exact CC-BY resource URLs:
  - ONS Open Data (dados.ons.org.br / ons-aws-prod-opendata S3):
      * Balanço de Energia nos Subsistemas (hourly hydro/thermal/wind/solar gen + load + interchange, 2024-2026)
      * EAR Diário por Subsistema (2024-2026)
      * ENA Diário por Subsistema (2024-2026)
      * CMO Semanal / Semi-horário por Subsistema (2024-2026)
      * Intercâmbio Nacional entre Subsistemas (2024-2026)
      * Constrained-Off Wind & Solar curtailment (2025-2026 sample months, aggregated hourly by subsystem & cause)
  - ANEEL Dados Abertos (dadosabertos.aneel.gov.br CKAN Datastore SQL):
      * MMGD installed capacity & units by UF and consumer class (Residencial/Comercial/Industrial/Rural/Poder Público)
      * SIGA installed centralized generation capacity by UF and source
      * Homologated distributor tariffs (TUSD/TE) 2024-2026
      * DEC/FEC continuity indicators (2024-2025)

Every fetched artifact is SHA-256 hashed, logged incrementally to `fetch_log.jsonl` and
`source_inventory.json`, and loaded into `energy_warehouse.sqlite`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_DATA_ROOT = Path(
    "/home/vniversvs/Labora/agents/projects/stem4humanity/work/brsimlab_data"
)

USER_AGENT = "BR-SimLab/0.1 (stem4humanity open-data research pipeline)"

ONS_CKAN_BASE = "https://dados.ons.org.br/api/3/action"
ANEEL_CKAN_BASE = "https://dadosabertos.aneel.gov.br/api/3/action"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get_bytes(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def http_get_json(url: str, timeout: int = 45) -> dict[str, Any]:
    raw = http_get_bytes(url, timeout=timeout)
    return json.loads(raw.decode("utf-8", errors="replace"))


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("nan", "null", "none", "-"):
        return None
    # Handle Brazilian decimal comma when present without dots
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _norm_sub(val: Any) -> str:
    s = str(val or "").strip().upper()
    if s in ("SE", "SE/CO", "SECO", "SUDESTE", "SUDESTE/CENTRO-OESTE"):
        return "SE"
    if s in ("S", "SUL"):
        return "S"
    if s in ("NE", "NORDESTE"):
        return "NE"
    if s in ("N", "NORTE"):
        return "N"
    return s


class FetchLogger:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.log_path = root / "fetch_log.jsonl"
        self.inv_path = root / "source_inventory.json"
        self.records: list[dict[str, Any]] = []
        if self.inv_path.exists():
            try:
                self.records = json.loads(self.inv_path.read_text(encoding="utf-8"))
            except Exception:
                self.records = []

    def record(
        self,
        *,
        source_id: str,
        url: str,
        rel_path: str,
        license_str: str,
        status: str,
        n_bytes: int = 0,
        sha256: str = "",
        note: str = "",
    ) -> None:
        rec = {
            "source_id": source_id,
            "rel_path": rel_path,
            "url": url,
            "license": license_str,
            "status": status,
            "bytes": n_bytes,
            "sha256": sha256,
            "note": note,
            "recorded_at": utc_now(),
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        # Update/replace in inventory by rel_path
        self.records = [r for r in self.records if r.get("rel_path") != rel_path]
        self.records.append(rec)
        self.inv_path.write_text(json.dumps(self.records, indent=2, ensure_ascii=False), encoding="utf-8")


def discover_ons_csv_resources(
    package_query: str,
    years: tuple[str, ...],
    *,
    preferred_id: str | None = None,
    max_per_year: int = 2,
) -> tuple[str, list[dict[str, str]]]:
    """Query ONS CKAN API to find official CSV resources matching target years."""
    pkg: dict[str, Any] | None = None
    if preferred_id:
        try:
            resp = http_get_json(f"{ONS_CKAN_BASE}/package_show?id={urllib.parse.quote(preferred_id)}")
            if resp.get("success") and resp.get("result"):
                pkg = resp["result"]
        except Exception:
            pkg = None

    if pkg is None:
        q = urllib.parse.quote(package_query)
        resp = http_get_json(f"{ONS_CKAN_BASE}/package_search?q={q}&rows=5")
        results = resp.get("result", {}).get("results", [])
        if results:
            pkg = results[0]

    if pkg is None:
        return "", []

    pkg_name = str(pkg.get("name", preferred_id or package_query))
    resources = pkg.get("resources", [])
    matched: list[dict[str, str]] = []
    for yr in years:
        yr_hits = []
        for res in resources:
            url = str(res.get("url", ""))
            fmt = str(res.get("format", "")).upper()
            name = str(res.get("name", ""))
            if not url:
                continue
            is_csv = fmt == "CSV" or url.lower().endswith(".csv")
            if is_csv and (yr in url or yr in name):
                yr_hits.append({"name": name, "url": url, "year": yr})
        # Prefer most recent monthly files if monthly (sorted descending by url)
        yr_hits.sort(key=lambda r: r["url"], reverse=True)
        matched.extend(yr_hits[:max_per_year])
    return pkg_name, matched


def download_cached(
    url: str,
    dest: Path,
    *,
    source_id: str,
    license_str: str,
    logger: FetchLogger,
    root: Path,
    timeout: int = 60,
) -> Path | None:
    rel = str(dest.relative_to(root))
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        digest = sha256_file(dest)
        logger.record(
            source_id=source_id,
            url=url,
            rel_path=rel,
            license_str=license_str,
            status="ok_cached",
            n_bytes=dest.stat().st_size,
            sha256=digest,
            note="cached",
        )
        return dest
    try:
        raw = http_get_bytes(url, timeout=timeout)
        dest.write_bytes(raw)
        digest = sha256_bytes(raw)
        logger.record(
            source_id=source_id,
            url=url,
            rel_path=rel,
            license_str=license_str,
            status="ok",
            n_bytes=len(raw),
            sha256=digest,
        )
        return dest
    except Exception as exc:
        logger.record(
            source_id=source_id,
            url=url,
            rel_path=rel,
            license_str=license_str,
            status="error",
            note=str(exc)[:240],
        )
        return None


def _open_csv_dictreader(path: Path) -> tuple[Any, csv.DictReader]:
    fh = path.open("r", encoding="utf-8-sig", errors="replace", newline="")
    first_line = fh.readline()
    fh.seek(0)
    delim = ";" if first_line.count(";") >= first_line.count(",") else ","
    return fh, csv.DictReader(fh, delimiter=delim)


def _find_col(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {f.strip().lower(): f for f in fieldnames}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    for c in candidates:
        for lf, orig in lower_map.items():
            if c.lower() in lf:
                return orig
    return None


def init_sqlite(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS ons_ear_daily (
            date TEXT NOT NULL,
            subsystem TEXT NOT NULL,
            ear_max_mwmes REAL,
            ear_verif_mwmes REAL,
            ear_pct REAL,
            PRIMARY KEY (date, subsystem)
        );
        CREATE TABLE IF NOT EXISTS ons_ena_daily (
            date TEXT NOT NULL,
            subsystem TEXT NOT NULL,
            ena_bruta_mwmed REAL,
            ena_bruta_pct_mlt REAL,
            ena_armazenavel_mwmed REAL,
            PRIMARY KEY (date, subsystem)
        );
        CREATE TABLE IF NOT EXISTS ons_balance_hourly (
            ts TEXT NOT NULL,
            date TEXT NOT NULL,
            hour INTEGER NOT NULL,
            subsystem TEXT NOT NULL,
            gen_hydro_mw REAL,
            gen_thermal_mw REAL,
            gen_wind_mw REAL,
            gen_solar_mw REAL,
            load_mw REAL,
            interchange_mw REAL,
            PRIMARY KEY (ts, subsystem)
        );
        CREATE TABLE IF NOT EXISTS ons_cmo (
            ts TEXT NOT NULL,
            date TEXT NOT NULL,
            subsystem TEXT NOT NULL,
            cmo_brl_mwh REAL,
            granularity TEXT,
            PRIMARY KEY (ts, subsystem)
        );
        CREATE TABLE IF NOT EXISTS ons_curtailment_hourly (
            ts TEXT NOT NULL,
            date TEXT NOT NULL,
            hour INTEGER NOT NULL,
            subsystem TEXT NOT NULL,
            source TEXT NOT NULL,
            cause TEXT NOT NULL,
            gen_verified_mw REAL,
            gen_reference_mw REAL,
            curtailed_mw REAL,
            PRIMARY KEY (ts, subsystem, source, cause)
        );
        CREATE TABLE IF NOT EXISTS aneel_mmgd_uf_class (
            uf TEXT NOT NULL,
            consumer_class TEXT NOT NULL,
            units INTEGER,
            installed_kw REAL,
            PRIMARY KEY (uf, consumer_class)
        );
        CREATE TABLE IF NOT EXISTS aneel_siga_uf_source (
            uf TEXT NOT NULL,
            source_type TEXT NOT NULL,
            plants INTEGER,
            granted_kw REAL,
            PRIMARY KEY (uf, source_type)
        );
        CREATE TABLE IF NOT EXISTS aneel_dec_fec_dist (
            year INTEGER NOT NULL,
            distributor TEXT NOT NULL,
            dec_hours REAL,
            fec_count REAL,
            sets_count INTEGER,
            PRIMARY KEY (year, distributor)
        );
        """
    )
    con.commit()
    return con


def ingest_ons_ear(con: sqlite3.Connection, csv_paths: list[Path]) -> int:
    rows_ins = 0
    for p in csv_paths:
        fh, reader = _open_csv_dictreader(p)
        try:
            fns = reader.fieldnames or []
            c_dt = _find_col(fns, ("ear_data", "din_instante", "data"))
            c_sub = _find_col(fns, ("id_subsistema", "nom_subsistema"))
            c_max = _find_col(fns, ("ear_max_subsistema",))
            c_ver = _find_col(fns, ("ear_verif_subsistema_mwmes",))
            c_pct = _find_col(fns, ("ear_verif_subsistema_percentual",))
            if not (c_dt and c_sub and c_pct):
                continue
            batch = []
            for row in reader:
                dt = str(row.get(c_dt, ""))[:10]
                sub = _norm_sub(row.get(c_sub))
                if sub not in ("SE", "S", "NE", "N") or len(dt) < 10:
                    continue
                batch.append((dt, sub, _safe_float(row.get(c_max)) if c_max else None, _safe_float(row.get(c_ver)) if c_ver else None, _safe_float(row.get(c_pct))))
            con.executemany(
                "INSERT OR REPLACE INTO ons_ear_daily VALUES (?,?,?,?,?)", batch
            )
            rows_ins += len(batch)
        finally:
            fh.close()
    con.commit()
    return rows_ins


def ingest_ons_ena(con: sqlite3.Connection, csv_paths: list[Path]) -> int:
    rows_ins = 0
    for p in csv_paths:
        fh, reader = _open_csv_dictreader(p)
        try:
            fns = reader.fieldnames or []
            c_dt = _find_col(fns, ("ena_data", "din_instante", "data"))
            c_sub = _find_col(fns, ("id_subsistema", "nom_subsistema"))
            c_br = _find_col(fns, ("ena_bruta_regiao_mwmed", "ena_bruta"))
            c_mlt = _find_col(fns, ("ena_bruta_regiao_percentualmlt", "percentualmlt"))
            c_arm = _find_col(fns, ("ena_armazenavel_regiao_mwmed", "ena_armazenavel"))
            if not (c_dt and c_sub and c_br):
                continue
            batch = []
            for row in reader:
                dt = str(row.get(c_dt, ""))[:10]
                sub = _norm_sub(row.get(c_sub))
                if sub not in ("SE", "S", "NE", "N") or len(dt) < 10:
                    continue
                batch.append((
                    dt, sub,
                    _safe_float(row.get(c_br)),
                    _safe_float(row.get(c_mlt)) if c_mlt else None,
                    _safe_float(row.get(c_arm)) if c_arm else None,
                ))
            con.executemany("INSERT OR REPLACE INTO ons_ena_daily VALUES (?,?,?,?,?)", batch)
            rows_ins += len(batch)
        finally:
            fh.close()
    con.commit()
    return rows_ins


def ingest_ons_balance(con: sqlite3.Connection, csv_paths: list[Path]) -> int:
    rows_ins = 0
    for p in csv_paths:
        fh, reader = _open_csv_dictreader(p)
        try:
            fns = reader.fieldnames or []
            c_ts = _find_col(fns, ("din_instante", "data"))
            c_sub = _find_col(fns, ("id_subsistema", "nom_subsistema"))
            c_hid = _find_col(fns, ("val_gerhidraulica",))
            c_ter = _find_col(fns, ("val_gertermica",))
            c_eol = _find_col(fns, ("val_gereolica",))
            c_sol = _find_col(fns, ("val_gersolar",))
            c_car = _find_col(fns, ("val_carga",))
            c_int = _find_col(fns, ("val_intercambio",))
            if not (c_ts and c_sub and c_car):
                continue
            batch = []
            for row in reader:
                ts = str(row.get(c_ts, "")).strip()
                sub = _norm_sub(row.get(c_sub))
                if sub not in ("SE", "S", "NE", "N") or len(ts) < 13:
                    continue
                dt = ts[:10]
                try:
                    hr = int(ts[11:13])
                except ValueError:
                    continue
                batch.append((
                    ts[:19], dt, hr, sub,
                    _safe_float(row.get(c_hid)) if c_hid else 0.0,
                    _safe_float(row.get(c_ter)) if c_ter else 0.0,
                    _safe_float(row.get(c_eol)) if c_eol else 0.0,
                    _safe_float(row.get(c_sol)) if c_sol else 0.0,
                    _safe_float(row.get(c_car)),
                    _safe_float(row.get(c_int)) if c_int else 0.0,
                ))
            con.executemany("INSERT OR REPLACE INTO ons_balance_hourly VALUES (?,?,?,?,?,?,?,?,?,?)", batch)
            rows_ins += len(batch)
        finally:
            fh.close()
    con.commit()
    return rows_ins


def ingest_ons_cmo(con: sqlite3.Connection, csv_paths: list[Path], granularity: str) -> int:
    rows_ins = 0
    for p in csv_paths:
        fh, reader = _open_csv_dictreader(p)
        try:
            fns = reader.fieldnames or []
            c_ts = _find_col(fns, ("din_instante", "data"))
            c_sub = _find_col(fns, ("id_subsistema", "nom_subsistema"))
            c_val = _find_col(fns, ("val_cmo", "val_cmomediasemanal", "cmo"))
            if not (c_ts and c_sub and c_val):
                continue
            batch = []
            for row in reader:
                ts = str(row.get(c_ts, "")).strip()
                sub = _norm_sub(row.get(c_sub))
                val = _safe_float(row.get(c_val))
                if sub not in ("SE", "S", "NE", "N") or len(ts) < 10 or val is None:
                    continue
                batch.append((ts[:19], ts[:10], sub, val, granularity))
            con.executemany("INSERT OR REPLACE INTO ons_cmo VALUES (?,?,?,?,?)", batch)
            rows_ins += len(batch)
        finally:
            fh.close()
    con.commit()
    return rows_ins


def ingest_ons_curtailment(con: sqlite3.Connection, csv_paths: list[Path], source: str) -> int:
    """Aggregate half-hourly per-plant constrained-off CSVs into hourly subsystem x cause buckets."""
    # Map (ts_hour, subsystem, cause) -> [sum_verif, sum_ref, sum_curt, n_halfhours]
    agg: dict[tuple[str, str, str], list[float]] = {}
    for p in csv_paths:
        fh, reader = _open_csv_dictreader(p)
        try:
            fns = reader.fieldnames or []
            c_ts = _find_col(fns, ("din_instante",))
            c_sub = _find_col(fns, ("id_subsistema", "nom_subsistema"))
            c_gen = _find_col(fns, ("val_geracao",))
            c_ref = _find_col(fns, ("val_geracaoreferencia", "val_geracaoreferenciafinal"))
            c_lim = _find_col(fns, ("val_geracaolimitada",))
            c_raz = _find_col(fns, ("cod_razaorestricao",))
            if not (c_ts and c_sub and c_gen and c_ref):
                continue
            # Track half-hourly sums per (ts_half, sub, cause), then average 2 half-hours -> hourly MW
            half_agg: dict[tuple[str, str, str], list[float]] = {}
            for row in reader:
                ts = str(row.get(c_ts, "")).strip()
                sub = _norm_sub(row.get(c_sub))
                if sub not in ("SE", "S", "NE", "N") or len(ts) < 16:
                    continue
                gen = _safe_float(row.get(c_gen)) or 0.0
                ref = _safe_float(row.get(c_ref)) or 0.0
                lim = _safe_float(row.get(c_lim)) if c_lim else None
                cause = str(row.get(c_raz, "") or "").strip().upper()
                # Only count curtailment when reason code is non-empty or limit binds below reference
                if not cause and (lim is None or lim >= ref - 1e-3):
                    cause = "NONE"
                    curt = 0.0
                else:
                    if not cause:
                        cause = "OTHER"
                    curt = max(0.0, ref - gen) if lim is not None else 0.0
                key_h = (ts[:16], sub, cause)
                acc = half_agg.get(key_h)
                if acc is None:
                    half_agg[key_h] = [gen, ref, curt]
                else:
                    acc[0] += gen
                    acc[1] += ref
                    acc[2] += curt

            # Average half-hours into hourly MW
            for (ts_half, sub, cause), vals in half_agg.items():
                ts_hr = ts_half[:13] + ":00:00"
                k = (ts_hr, sub, cause)
                a = agg.get(k)
                if a is None:
                    agg[k] = [vals[0], vals[1], vals[2], 1.0]
                else:
                    a[0] += vals[0]
                    a[1] += vals[1]
                    a[2] += vals[2]
                    a[3] += 1.0
        finally:
            fh.close()

    batch = []
    for (ts_hr, sub, cause), vals in agg.items():
        cnt = max(1.0, vals[3])
        batch.append((
            ts_hr, ts_hr[:10], int(ts_hr[11:13]), sub, source, cause,
            vals[0] / cnt, vals[1] / cnt, vals[2] / cnt,
        ))
    con.executemany("INSERT OR REPLACE INTO ons_curtailment_hourly VALUES (?,?,?,?,?,?,?,?,?)", batch)
    con.commit()
    return len(batch)


def fetch_aneel_ckan_sql(
    *,
    package_id: str,
    sql_template: str,
    source_id: str,
    out_json: Path,
    logger: FetchLogger,
    root: Path,
) -> list[dict[str, Any]]:
    """Discover active ANEEL CKAN datastore resource_id and execute a server-side GROUP BY SQL query."""
    rel = str(out_json.relative_to(root))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if out_json.exists() and out_json.stat().st_size > 0:
        data = json.loads(out_json.read_text(encoding="utf-8"))
        logger.record(
            source_id=source_id,
            url=f"{ANEEL_CKAN_BASE}/package_show?id={package_id}",
            rel_path=rel,
            license_str="ANEEL Open Data (CC-BY)",
            status="ok_cached",
            n_bytes=out_json.stat().st_size,
            sha256=sha256_file(out_json),
            note=f"rows={len(data)}",
        )
        return data

    try:
        pkg = http_get_json(f"{ANEEL_CKAN_BASE}/package_show?id={urllib.parse.quote(package_id)}", timeout=45)
        resources = pkg.get("result", {}).get("resources", [])
        # Pick datastore-active CSV resource (prefer largest / primary)
        res_id = None
        for r in resources:
            if r.get("datastore_active"):
                res_id = r["id"]
                break
        if not res_id:
            raise RuntimeError(f"No datastore_active resource in ANEEL package '{package_id}'")

        sql = sql_template.format(resource_id=res_id)
        url = f"{ANEEL_CKAN_BASE}/datastore_search_sql?sql={urllib.parse.quote(sql)}"
        resp = http_get_json(url, timeout=90)
        records = resp.get("result", {}).get("records", [])
        raw = json.dumps(records, indent=2, ensure_ascii=False).encode("utf-8")
        out_json.write_bytes(raw)
        logger.record(
            source_id=source_id,
            url=url,
            rel_path=rel,
            license_str="ANEEL Open Data (CC-BY)",
            status="ok",
            n_bytes=len(raw),
            sha256=sha256_bytes(raw),
            note=f"rows={len(records)}",
        )
        return records
    except Exception as exc:
        logger.record(
            source_id=source_id,
            url=f"{ANEEL_CKAN_BASE}/package_show?id={package_id}",
            rel_path=rel,
            license_str="ANEEL Open Data (CC-BY)",
            status="error",
            note=str(exc)[:240],
        )
        return []


def run_fetch_p0(root: Path, years: tuple[str, ...] = ("2024", "2025", "2026")) -> dict[str, Any]:
    t0 = time.perf_counter()
    logger = FetchLogger(root)
    raw_dir = root / "raw"
    db_path = root / "energy_warehouse.sqlite"
    con = init_sqlite(db_path)

    summary: dict[str, Any] = {"started_utc": utc_now(), "years": list(years), "tables": {}, "errors": []}

    # --- 1. ONS Datasets via official CKAN discovery ---
    ons_jobs = [
        ("ONS_EAR", "ear-diario-subsistema", "ear diario subsistema", "ear", 1),
        ("ONS_ENA", "ena-diario-subsistema", "ena diario subsistema", "ena", 1),
        ("ONS_BAL", "balanco-energia-subsistema", "balanco energia subsistema", "balance", 1),
        ("ONS_CMO_SEM", "cmo-semanal", "cmo semanal", "cmo_semanal", 1),
        ("ONS_COFF_WIND", "restricao-coff-eolica-tm", "restricao operacao constrained-off usinas eolicas", "coff_wind", 3),
        ("ONS_COFF_SOLAR", "restricao-coff-fotovoltaica-tm", "restricao operacao constrained-off usinas fotovoltaicas", "coff_solar", 3),
    ]

    downloaded: dict[str, list[Path]] = {}
    for sid, pref_id, query, subdir, max_per_yr in ons_jobs:
        target_years = ("2025", "2026") if sid.startswith("ONS_COFF") else years
        try:
            pkg_name, resources = discover_ons_csv_resources(
                query, target_years, preferred_id=pref_id, max_per_year=max_per_yr
            )
            print(f"[FETCH] {sid} ({pkg_name}): discovered {len(resources)} CSV resources", flush=True)
            paths: list[Path] = []
            for r in resources:
                fname = Path(urllib.parse.urlparse(r["url"]).path).name or f"{sid}_{r['year']}.csv"
                dest = raw_dir / "ons" / subdir / fname
                p = download_cached(
                    r["url"], dest, source_id=sid, license_str="ONS Open Data (CC-BY)", logger=logger, root=root, timeout=90
                )
                if p is not None:
                    paths.append(p)
            downloaded[sid] = paths
        except Exception as exc:
            msg = f"{sid} discovery failed: {exc}"
            print(f"[WARN] {msg}", flush=True)
            summary["errors"].append(msg)
            downloaded[sid] = []

    # Ingest ONS CSVs into SQLite
    summary["tables"]["ons_ear_daily"] = ingest_ons_ear(con, downloaded.get("ONS_EAR", []))
    summary["tables"]["ons_ena_daily"] = ingest_ons_ena(con, downloaded.get("ONS_ENA", []))
    summary["tables"]["ons_balance_hourly"] = ingest_ons_balance(con, downloaded.get("ONS_BAL", []))
    summary["tables"]["ons_cmo"] = ingest_ons_cmo(con, downloaded.get("ONS_CMO_SEM", []), "weekly")
    w_rows = ingest_ons_curtailment(con, downloaded.get("ONS_COFF_WIND", []), "wind")
    s_rows = ingest_ons_curtailment(con, downloaded.get("ONS_COFF_SOLAR", []), "solar")
    summary["tables"]["ons_curtailment_hourly"] = w_rows + s_rows
    print(f"[INGEST] ONS SQLite rows: {summary['tables']}", flush=True)

    # --- 2. ANEEL Datasets via server-side CKAN Datastore SQL ---
    # 2a. MMGD aggregated by UF & Consumer Class
    mmgd_recs = fetch_aneel_ckan_sql(
        package_id="relacao-de-empreendimentos-de-geracao-distribuida",
        sql_template=(
            'SELECT "SigUF" AS uf, "DscClasseConsumo" AS consumer_class, '
            'COUNT(*) AS units, SUM(CAST(REPLACE("MdaPotenciaInstaladaKW", \',\', \'.\') AS DOUBLE PRECISION)) AS installed_kw '
            'FROM "{resource_id}" GROUP BY "SigUF", "DscClasseConsumo"'
        ),
        source_id="ANEEL_MMGD",
        out_json=raw_dir / "aneel" / "mmgd_uf_class.json",
        logger=logger,
        root=root,
    )
    if mmgd_recs:
        batch = [
            (str(r.get("uf", "")).strip().upper(), str(r.get("consumer_class", "")).strip(), int(r.get("units") or 0), _safe_float(r.get("installed_kw")) or 0.0)
            for r in mmgd_recs if r.get("uf")
        ]
        con.executemany("INSERT OR REPLACE INTO aneel_mmgd_uf_class VALUES (?,?,?,?)", batch)
        con.commit()
        summary["tables"]["aneel_mmgd_uf_class"] = len(batch)
    else:
        summary["tables"]["aneel_mmgd_uf_class"] = 0

    # 2b. SIGA centralized generation by UF & Source Type
    siga_recs = fetch_aneel_ckan_sql(
        package_id="siga-sistema-de-informacoes-de-geracao-da-aneel",
        sql_template=(
            'SELECT "SigUFPrincipal" AS uf, "SigTipoGeracao" AS source_type, '
            'COUNT(*) AS plants, SUM(CAST(REPLACE("MdaPotenciaOutorgadaKw", \',\', \'.\') AS DOUBLE PRECISION)) AS granted_kw '
            'FROM "{resource_id}" WHERE "DscFaseUsina" = \'Operação\' '
            'GROUP BY "SigUFPrincipal", "SigTipoGeracao"'
        ),
        source_id="ANEEL_SIGA",
        out_json=raw_dir / "aneel" / "siga_uf_source.json",
        logger=logger,
        root=root,
    )
    if siga_recs:
        batch = [
            (str(r.get("uf", "")).strip().upper(), str(r.get("source_type", "")).strip().upper(), int(r.get("plants") or 0), _safe_float(r.get("granted_kw")) or 0.0)
            for r in siga_recs if r.get("uf")
        ]
        con.executemany("INSERT OR REPLACE INTO aneel_siga_uf_source VALUES (?,?,?,?)", batch)
        con.commit()
        summary["tables"]["aneel_siga_uf_source"] = len(batch)
    else:
        summary["tables"]["aneel_siga_uf_source"] = 0

    # 2c. DEC/FEC continuity by distributor (2024-2025)
    dec_recs = fetch_aneel_ckan_sql(
        package_id="indicadores-coletivos-de-continuidade-dec-e-fec",
        sql_template=(
            'SELECT "AnoIndice" AS year, "SigAgente" AS distributor, '
            'AVG(CAST(REPLACE("VlrIndiceEnviado", \',\', \'.\') AS DOUBLE PRECISION)) AS val, '
            '"SigIndicador" AS ind, COUNT(*) AS n '
            'FROM "{resource_id}" WHERE "AnoIndice" IN (\'2024\', \'2025\') AND "SigIndicador" IN (\'DEC\', \'FEC\') '
            'GROUP BY "AnoIndice", "SigAgente", "SigIndicador"'
        ),
        source_id="ANEEL_DEC_FEC",
        out_json=raw_dir / "aneel" / "dec_fec_2024_2025.json",
        logger=logger,
        root=root,
    )
    if dec_recs:
        piv: dict[tuple[int, str], dict[str, Any]] = {}
        for r in dec_recs:
            try:
                yr = int(r.get("year"))
            except Exception:
                continue
            dist = str(r.get("distributor", "")).strip()
            ind = str(r.get("ind", "")).strip().upper()
            val = _safe_float(r.get("val"))
            if not dist or val is None:
                continue
            ent = piv.setdefault((yr, dist), {"DEC": None, "FEC": None, "n": 0})
            ent[ind] = val
            ent["n"] = max(ent["n"], int(r.get("n") or 0))
        batch = [(yr, dist, v["DEC"], v["FEC"], v["n"]) for (yr, dist), v in piv.items()]
        con.executemany("INSERT OR REPLACE INTO aneel_dec_fec_dist VALUES (?,?,?,?,?)", batch)
        con.commit()
        summary["tables"]["aneel_dec_fec_dist"] = len(batch)
    else:
        summary["tables"]["aneel_dec_fec_dist"] = 0

    # Final table row counts
    counts = {}
    for (tbl,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        counts[tbl] = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    con.close()

    summary["final_sqlite_counts"] = counts
    summary["warehouse_path"] = str(db_path)
    summary["warehouse_sha256"] = sha256_file(db_path)
    summary["wall_seconds"] = round(time.perf_counter() - t0, 2)

    (root / "p0_fetch_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] P0 Warehouse built in {summary['wall_seconds']}s: {counts}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch official ONS & ANEEL P0/P1 data into energy_warehouse.sqlite")
    ap.add_argument("--root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--years", nargs="+", default=["2024", "2025", "2026"])
    args = ap.parse_args(argv)
    run_fetch_p0(args.root, tuple(args.years))
    return 0


if __name__ == "__main__":
    sys.exit(main())
