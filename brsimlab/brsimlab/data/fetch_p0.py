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
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
_WORK_ROOT = (_REPO_ROOT / "work") if (_REPO_ROOT / "work").exists() else (_REPO_ROOT.parent / "work")
DEFAULT_DATA_ROOT = Path(os.environ.get("BRSIMLAB_DATA_ROOT") or (_WORK_ROOT / "brsimlab_data"))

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
    """Use the same duration-based energy ledger as the replay and audit."""
    from brsimlab.data.curtailment import CurtailmentLedger

    ledger = CurtailmentLedger()
    for path in csv_paths:
        ledger.collect(path, source)
    with con:
        return ledger.store(con, source)


def ingest_aneel_mmgd_zip(con: sqlite3.Connection, zip_path: Path) -> int:
    """Stream official ANEEL MMGD ZIP archive and aggregate installed kW by UF & consumer class."""
    agg: dict[tuple[str, str], list[float]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        csv_name = next(i.filename for i in zf.infolist() if i.filename.lower().endswith(".csv"))
        with zf.open(csv_name) as fh:
            reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8-sig", errors="replace"), delimiter=";")
            hdr = next(reader)
            i_uf = hdr.index("SigUF")
            i_cls = hdr.index("DscClasseConsumo")
            i_kw = hdr.index("MdaPotenciaInstaladaKW")
            for row in reader:
                if len(row) <= i_kw:
                    continue
                uf = row[i_uf].strip().upper()
                if not uf:
                    continue
                cls = row[i_cls].strip() or "Outros"
                raw_kw = row[i_kw].strip().replace(",", ".")
                try:
                    kw = float(raw_kw) if raw_kw else 0.0
                except ValueError:
                    kw = 0.0
                acc = agg.get((uf, cls))
                if acc is None:
                    agg[(uf, cls)] = [1.0, kw]
                else:
                    acc[0] += 1.0
                    acc[1] += kw
    batch = [(uf, cls, int(v[0]), round(v[1], 3)) for (uf, cls), v in sorted(agg.items())]
    with con:
        con.execute("DELETE FROM aneel_mmgd_uf_class")
        con.executemany("INSERT OR REPLACE INTO aneel_mmgd_uf_class VALUES (?,?,?,?)", batch)
    return len(batch)


def ingest_aneel_siga_csv(con: sqlite3.Connection, csv_path: Path) -> int:
    """Stream official ANEEL SIGA CSV (operating plants) and aggregate granted kW by UF & source."""
    agg: dict[tuple[str, str], list[float]] = {}
    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter=";")
        hdr = next(reader)
        i_uf = hdr.index("SigUFPrincipal")
        i_src = hdr.index("SigTipoGeracao")
        i_phase = hdr.index("DscFaseUsina")
        i_kw = hdr.index("MdaPotenciaOutorgadaKw")
        for row in reader:
            if len(row) <= i_kw:
                continue
            phase = row[i_phase].strip().lower()
            if not phase.startswith("opera"):
                continue
            uf = row[i_uf].strip().upper()
            src = row[i_src].strip().upper()
            if not uf or not src:
                continue
            raw_kw = row[i_kw].strip().replace(",", ".")
            try:
                kw = float(raw_kw) if raw_kw else 0.0
            except ValueError:
                kw = 0.0
            acc = agg.get((uf, src))
            if acc is None:
                agg[(uf, src)] = [1.0, kw]
            else:
                acc[0] += 1.0
                acc[1] += kw
    batch = [(uf, src, int(v[0]), round(v[1], 3)) for (uf, src), v in sorted(agg.items())]
    with con:
        con.execute("DELETE FROM aneel_siga_uf_source")
        con.executemany("INSERT OR REPLACE INTO aneel_siga_uf_source VALUES (?,?,?,?)", batch)
    return len(batch)


def ingest_aneel_dec_fec_zip(con: sqlite3.Connection, zip_path: Path, years: tuple[str, ...] = ("2024", "2025")) -> int:
    """Stream ANEEL DEC/FEC 2020-2029 ZIP, sum 12 monthly periods per conjunto, average by distributor."""
    target_years = set(years)
    conj_sums: dict[tuple[int, str, str, str], list[float]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        csv_name = next(i.filename for i in zf.infolist() if i.filename.lower().endswith(".csv"))
        with zf.open(csv_name) as fh:
            reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8-sig", errors="replace"), delimiter=";")
            hdr = next(reader)
            i_conj = hdr.index("IdeConjUndConsumidoras")
            i_ag = hdr.index("SigAgente")
            i_ind = hdr.index("SigIndicador")
            i_yr = hdr.index("AnoIndice")
            i_val = hdr.index("VlrIndiceEnviado")
            for row in reader:
                if len(row) <= i_val:
                    continue
                ind = row[i_ind].strip().upper()
                if ind not in ("DEC", "FEC"):
                    continue
                yr_s = row[i_yr].strip()
                if yr_s not in target_years:
                    continue
                dist = row[i_ag].strip()
                conj = row[i_conj].strip()
                if not dist or not conj:
                    continue
                raw_v = row[i_val].strip().replace(",", ".")
                try:
                    val = float(raw_v) if raw_v else 0.0
                except ValueError:
                    continue
                key = (int(yr_s), dist, conj, ind)
                acc = conj_sums.get(key)
                if acc is None:
                    conj_sums[key] = [val, 1.0]
                else:
                    acc[0] += val
                    acc[1] += 1.0

    dist_agg: dict[tuple[int, str], dict[str, list[float]]] = {}
    for (yr, dist, _conj, ind), (tot, cnt) in conj_sums.items():
        if cnt < 6:
            continue
        annual_val = tot * (12.0 / cnt)
        ent = dist_agg.setdefault((yr, dist), {"DEC": [], "FEC": []})
        ent[ind].append(annual_val)

    batch = []
    for (yr, dist), vals in sorted(dist_agg.items()):
        dec_list, fec_list = vals["DEC"], vals["FEC"]
        dec_avg = round(sum(dec_list) / len(dec_list), 3) if dec_list else None
        fec_avg = round(sum(fec_list) / len(fec_list), 3) if fec_list else None
        n_conj = max(len(dec_list), len(fec_list))
        if n_conj > 0:
            batch.append((yr, dist, dec_avg, fec_avg, n_conj))
    with con:
        con.execute("DELETE FROM aneel_dec_fec_dist")
        con.executemany("INSERT OR REPLACE INTO aneel_dec_fec_dist VALUES (?,?,?,?,?)", batch)
    return len(batch)


ANEEL_DIRECT_FILES: dict[str, tuple[str, str]] = {
    "ANEEL_MMGD": (
        "https://dadosabertos.aneel.gov.br/dataset/5e0fafd2-21b9-4d5b-b622-40438d40aba2/resource/b1bd71e7-d0ad-4214-9053-cbd58e9564a7/download/empreendimento-geracao-distribuida.zip",
        "raw/aneel/empreendimento-geracao-distribuida.zip",
    ),
    "ANEEL_SIGA": (
        "https://dadosabertos.aneel.gov.br/dataset/6d90b77c-c5f5-4d81-bdec-7bc619494bb9/resource/11ec447d-698d-4ab8-977f-b424d5deee6a/download/siga-empreendimentos-geracao.csv",
        "raw/aneel/siga-empreendimentos-geracao.csv",
    ),
    "ANEEL_DEC_FEC": (
        "https://dadosabertos.aneel.gov.br/dataset/d5f0712e-62f6-4736-8dff-9991f10758a7/resource/4493985c-baea-429c-9df5-3030422c71d7/download/indicadores-continuidade-coletivos-2020-2029.zip",
        "raw/aneel/indicadores-continuidade-coletivos-2020-2029.zip",
    ),
}


def run_ingest_aneel(root: Path, *, download_missing: bool = True) -> dict[str, Any]:
    """Ingest official ANEEL MMGD, SIGA, and DEC/FEC raw archives into energy_warehouse.sqlite."""
    t0 = time.perf_counter()
    logger = FetchLogger(root)
    db_path = root / "energy_warehouse.sqlite"
    con = init_sqlite(db_path)
    out: dict[str, Any] = {"tables": {}}
    try:
        paths: dict[str, Path | None] = {}
        for sid, (url, rel) in ANEEL_DIRECT_FILES.items():
            dest = root / rel
            if dest.exists() and dest.stat().st_size > 1024:
                logger.record(
                    source_id=sid, url=url, rel_path=rel, license_str="ANEEL Open Data (CC-BY)",
                    status="cached", n_bytes=dest.stat().st_size, sha256=sha256_file(dest),
                )
                paths[sid] = dest
            elif download_missing:
                paths[sid] = download_cached(
                    url, dest, source_id=sid, license_str="ANEEL Open Data (CC-BY)",
                    logger=logger, root=root, timeout=180,
                )
            else:
                paths[sid] = None

        if paths["ANEEL_MMGD"] is not None:
            out["tables"]["aneel_mmgd_uf_class"] = ingest_aneel_mmgd_zip(con, paths["ANEEL_MMGD"])
        if paths["ANEEL_SIGA"] is not None:
            out["tables"]["aneel_siga_uf_source"] = ingest_aneel_siga_csv(con, paths["ANEEL_SIGA"])
        if paths["ANEEL_DEC_FEC"] is not None:
            out["tables"]["aneel_dec_fec_dist"] = ingest_aneel_dec_fec_zip(con, paths["ANEEL_DEC_FEC"])
        out["wall_seconds"] = round(time.perf_counter() - t0, 2)
    finally:
        con.close()
    return out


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
    summary["tables"]["ons_curtailment_hourly_v2"] = w_rows + s_rows
    print(f"[INGEST] ONS SQLite rows: {summary['tables']}", flush=True)

    # --- 2. ANEEL Datasets via direct official ZIP/CSV streaming archives ---
    aneel_res = run_ingest_aneel(root, download_missing=True)
    summary["tables"].update(aneel_res["tables"])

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


def rebuild_curtailment_db(db_path: Path, raw_dir: Path, output: Path) -> dict:
    from brsimlab.data.curtailment import local_ledger

    ledger = local_ledger(raw_dir)
    if not ledger.hours:
        raise ValueError(f"No ONS curtailment CSVs under {raw_dir}")
    with output.open("xb"):
        pass
    source = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    target = sqlite3.connect(output)
    try:
        source.backup(target)
        with target:
            for technology in ("wind", "solar"):
                ledger.store(target, technology)
    finally:
        target.close()
        source.close()
    return ledger.summary()


def fetch_ons_forecast_week(root: Path, start: str) -> list[Path]:
    from datetime import date, timedelta
    from brsimlab.data.historical import FORECAST_URL

    first = date.fromisoformat(start)
    logger = FetchLogger(root)
    files = []
    for offset in range(7):
        day = first + timedelta(days=offset)
        name = f"PROGRAMACAO_X_PREVISAO_{day:%Y_%m_%d}.csv"
        path = download_cached(
            f"{FORECAST_URL}/{name}", root / "raw" / "ons" / "programacao_x_previsao" / name,
            source_id="ons_programacao_x_previsao", license_str="CC BY", logger=logger, root=root,
        )
        if path is not None:
            files.append(path)
    return files


_UF_NAME_TO_SIGLA: dict[str, str] = {
    "ACRE": "AC", "ALAGOAS": "AL", "AMAPA": "AP", "AMAZONAS": "AM", "BAHIA": "BA",
    "CEARA": "CE", "DISTRITO FEDERAL": "DF", "ESPIRITO SANTO": "ES", "GOIAS": "GO",
    "MARANHAO": "MA", "MATO GROSSO": "MT", "MATO GROSSO DO SUL": "MS", "MINAS GERAIS": "MG",
    "PARA": "PA", "PARAIBA": "PB", "PARANA": "PR", "PERNAMBUCO": "PE", "PIAUI": "PI",
    "RIO DE JANEIRO": "RJ", "RIO GRANDE DO NORTE": "RN", "RIO GRANDE DO SUL": "RS",
    "RONDONIA": "RO", "RORAIMA": "RR", "SANTA CATARINA": "SC", "SAO PAULO": "SP",
    "SERGIPE": "SE", "TOCANTINS": "TO",
}
_MES_PT_TO_INT: dict[str, int] = {
    "JAN": 1, "FEV": 2, "MAR": 3, "ABR": 4, "MAI": 5, "JUN": 6,
    "JUL": 7, "AGO": 8, "SET": 9, "OUT": 10, "NOV": 11, "DEZ": 12,
}


def _strip_accents_upper(text: str) -> str:
    import unicodedata

    nfkd = unicodedata.normalize("NFKD", text.strip())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).upper()


def run_ingest_anp(root: Path, years: tuple[int, ...] = (2024, 2025, 2026)) -> dict[str, Any]:
    """Ingest official ANP fuel sales (m3 by UF/product/month) and B100 biodiesel into energy_warehouse.sqlite."""
    db_path = root / "energy_warehouse.sqlite"
    anp_dir = root / "raw" / "anp"
    sales_csv = anp_dir / "vendas-combustiveis-m3-1990-2025.csv"
    bio_csv = anp_dir / "vendas-biodiesel-b100-m3.csv"
    target_years = set(years)

    con = sqlite3.connect(str(db_path))
    try:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS anp_fuel_sales_uf (
                year INTEGER NOT NULL,
                month INTEGER NOT NULL,
                uf TEXT NOT NULL,
                product TEXT NOT NULL,
                volume_m3 REAL NOT NULL,
                PRIMARY KEY (year, month, uf, product)
            );
            CREATE TABLE IF NOT EXISTS anp_biodiesel_region (
                ym TEXT NOT NULL,
                origin_region TEXT NOT NULL,
                dest_region TEXT NOT NULL,
                volume_m3 REAL NOT NULL,
                PRIMARY KEY (ym, origin_region, dest_region)
            );
            """
        )
        sales_rows: list[tuple[int, int, str, str, float]] = []
        if sales_csv.exists():
            with sales_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=";")
                for row in reader:
                    try:
                        yr = int(str(row.get("ANO", "")).strip())
                    except ValueError:
                        continue
                    if yr not in target_years:
                        continue
                    mon = _MES_PT_TO_INT.get(_strip_accents_upper(str(row.get("MÊS", row.get("MES", "")))))
                    uf = _UF_NAME_TO_SIGLA.get(_strip_accents_upper(str(row.get("UNIDADE DA FEDERAÇÃO", ""))))
                    prod = _strip_accents_upper(str(row.get("PRODUTO", "")))
                    raw_v = str(row.get("VENDAS", "")).strip().replace(".", "").replace(",", ".")
                    try:
                        vol = float(raw_v) if raw_v else 0.0
                    except ValueError:
                        continue
                    if mon and uf and prod and vol >= 0.0:
                        sales_rows.append((yr, mon, uf, prod, round(vol, 3)))
            with con:
                con.execute("DELETE FROM anp_fuel_sales_uf")
                con.executemany("INSERT OR REPLACE INTO anp_fuel_sales_uf VALUES (?,?,?,?,?)", sales_rows)

        bio_rows: list[tuple[str, str, str, float]] = []
        if bio_csv.exists():
            with bio_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=",")
                for row in reader:
                    raw_my = str(row.get("Mês/Ano", "")).strip()
                    if "/" not in raw_my:
                        continue
                    mm_s, yy_s = raw_my.split("/", 1)
                    try:
                        yr, mon = int(yy_s), int(mm_s)
                    except ValueError:
                        continue
                    if yr not in target_years:
                        continue
                    orig = _strip_accents_upper(str(row.get("Região Origem", "")))
                    dest = _strip_accents_upper(str(row.get("Região Destino", "")))
                    raw_v = str(row.get("Vendas de Biodiesel (m³)", "")).strip().replace('"', "").replace(".", "").replace(",", ".")
                    try:
                        vol = float(raw_v) if raw_v else 0.0
                    except ValueError:
                        continue
                    if orig and dest and vol >= 0.0:
                        bio_rows.append((f"{yr:04d}-{mon:02d}", orig, dest, round(vol, 3)))
            with con:
                con.execute("DELETE FROM anp_biodiesel_region")
                con.executemany("INSERT OR REPLACE INTO anp_biodiesel_region VALUES (?,?,?,?)", bio_rows)
        return {
            "anp_fuel_sales_uf_rows": len(sales_rows),
            "anp_biodiesel_region_rows": len(bio_rows),
        }
    finally:
        con.close()


def write_data_manifest(root: Path, agro_db: Path | None = None) -> dict[str, Any]:
    """Write a complete SHA-256 + byte-size + SQLite table-count manifest for work/brsimlab_data/."""
    entries = []
    total_bytes = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "data_manifest_sha256.json":
            continue
        size = path.stat().st_size
        total_bytes += size
        entries.append({
            "rel_path": path.relative_to(root).as_posix(),
            "bytes": size,
            "sha256": sha256_file(path),
        })
    db_path = root / "energy_warehouse.sqlite"
    table_counts = {}
    if db_path.exists():
        con = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            for (tbl,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall():
                table_counts[tbl] = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        finally:
            con.close()
    agro_entry = None
    if agro_db is not None and agro_db.exists():
        agro_entry = {
            "path": str(agro_db),
            "bytes": agro_db.stat().st_size,
            "sha256": sha256_file(agro_db),
        }
    manifest = {
        "schema": 1,
        "generated_utc": utc_now(),
        "root": str(root),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "sqlite_table_counts": table_counts,
        "agro_warehouse": agro_entry,
        "files": entries,
    }
    out_path = root / "data_manifest_sha256.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch official ONS & ANEEL P0/P1 data into energy_warehouse.sqlite")
    ap.add_argument("--root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--years", nargs="+", default=["2024", "2025", "2026"])
    ap.add_argument("--forecast-start", help="Fetch only seven daily ONS forecast/schedule files starting YYYY-MM-DD")
    ap.add_argument("--ingest-aneel", action="store_true", help="Ingest cached/downloaded ANEEL MMGD, SIGA, and DEC/FEC tables")
    ap.add_argument("--ingest-anp", action="store_true", help="Ingest downloaded ANP fuel sales and biodiesel B100 tables")
    ap.add_argument("--write-manifest", action="store_true", help="Write SHA-256 integrity manifest for all local data files")
    args = ap.parse_args(argv)
    if args.ingest_aneel:
        print(json.dumps(run_ingest_aneel(args.root, download_missing=False), indent=2))
        return 0
    if args.ingest_anp:
        print(json.dumps(run_ingest_anp(args.root), indent=2))
        return 0
    if args.write_manifest:
        agro = args.root.parent / "agroeconsim" / "data" / "warehouse.sqlite"
        m = write_data_manifest(args.root, agro_db=agro)
        print(json.dumps({k: v for k, v in m.items() if k != "files"}, indent=2))
        return 0
    if args.forecast_start:
        files = fetch_ons_forecast_week(args.root, args.forecast_start)
        print(json.dumps({"downloaded": len(files), "files": [str(p) for p in files]}, indent=2))
        return 0 if len(files) == 7 else 1
    run_fetch_p0(args.root, tuple(args.years))
    return 0


if __name__ == "__main__":
    sys.exit(main())
