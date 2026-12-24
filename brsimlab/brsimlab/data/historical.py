"""ONS revision-aware alignment and half-hour renewable cut accounting."""

from __future__ import annotations

import math
import re
import sqlite3
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from brsimlab.data.curtailment import BRT, CAUSES, METHOD, CurtailmentLedger
from brsimlab.data.fetch_p0 import _norm_sub, _open_csv_dictreader, _safe_float, sha256_file

FORECAST_URL = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/programacao_x_previsao"
GENERATION_URL = "https://dados.ons.org.br/dataset/balanco-energia-subsistema"
REGISTRY_URL = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/usina_conjunto/RELACIONAMENTO_USINA_CONJUNTO.csv"
CUT_URL = {"wind": "https://dados.ons.org.br/dataset/restricao_coff_eolica_usi",
           "solar": "https://dados.ons.org.br/dataset/restricao_coff_fotovoltaica"}


@dataclass(frozen=True)
class HistoricalValue:
    valid_at: datetime
    metric: str
    amount: float
    source: str
    revision: str
    subsystem: str
    technology: str
    plant: str
    unit: str = "MWh"
    issued_at: datetime | None = None
    first_known_available_at: datetime | None = None


def available_at(values: list[HistoricalValue], decision_at: datetime) -> list[HistoricalValue]:
    """The reference hour and time of file download cannot prove original availability."""
    latest = {}
    for v in values:
        if v.first_known_available_at is not None and v.first_known_available_at <= decision_at:
            key = v.subsystem, v.technology, v.plant, v.metric, v.valid_at
            if key not in latest or v.first_known_available_at > latest[key].first_known_available_at:
                latest[key] = v
    return list(latest.values())


def _rows(path):
    stream, reader = _open_csv_dictreader(path)
    try:
        yield from reader
    finally:
        stream.close()


def _name(raw):
    name = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode().upper().strip()
    name = re.sub(r"^(CONJUNTO|CONJ\.?|CJ\.?|CJE|CJFV|CJU|UFV|EOL)\s*", "", name)
    name = re.sub(r"\b(EOL\.?|UFV|FV|230\s*KV|500\s*KV|138\s*KV|69\s*KV)\b", "", name)
    for rom, dig in (("VIII", "8"), ("VII", "7"), ("VI", "6"), ("IV", "4"), ("III", "3"),
                     ("II", "2"), ("IX", "9"), ("V", "5"), ("I", "1")):
        name = re.sub(rf"\b{rom}\b", dig, name)
    return "".join(filter(str.isalnum, name))


def _ons_mnemonic(id_ons: str) -> str:
    """Extract ONS plant/conjunto mnemonic suffix (`CJU_<UF><MNEM>` or `<UF:2><MNEM:4>`)."""
    if id_ons.startswith("CJU_") and len(id_ons) >= 7:
        return id_ons[6:]
    if len(id_ons) >= 6 and "_" not in id_ons and id_ons[:2].isalpha():
        return id_ons[2:]
    return ""


def _series_agreement(sched_map: dict, ver_map: dict) -> tuple[float | None, float | None]:
    keys = sorted(set(sched_map) & set(ver_map))
    if len(keys) < 48:
        return None, None
    xs = [sched_map[k] for k in keys]
    ys = [ver_map[k] for k in keys]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx < 1e-6 or vy < 1e-6:
        return 0.0, 0.0
    corr = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)
    sx = sorted(xs)[int(0.95 * len(xs))]
    sy = sorted(ys)[int(0.95 * len(ys))]
    ratio = min(sx, sy) / max(1e-6, max(sx, sy))
    return corr, ratio


def persist_pdp_crosswalk(db_path: Path, rows: list[dict]) -> int:
    """Persist verified PDP <-> id_ons crosswalk rows into energy_warehouse.sqlite."""
    con = sqlite3.connect(str(db_path))
    try:
        with con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS ons_pdp_crosswalk (
                    cod_usinapdp TEXT PRIMARY KEY,
                    nom_usinapdp TEXT,
                    id_ons TEXT NOT NULL,
                    nom_usina TEXT,
                    subsystem TEXT NOT NULL,
                    source TEXT NOT NULL,
                    ceg_sample TEXT,
                    match_tier TEXT NOT NULL,
                    ts_corr REAL,
                    scale_ratio REAL
                )
                """
            )
            con.execute("DELETE FROM ons_pdp_crosswalk")
            con.executemany(
                "INSERT OR REPLACE INTO ons_pdp_crosswalk VALUES (?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        r["pdp"], r.get("nom_usinapdp", ""), r["id_ons"], r.get("nom_usina", ""),
                        r["subsystem"], r["source"], r.get("ceg_sample", ""), r["match_tier"],
                        r.get("ts_corr"), r.get("scale_ratio"),
                    )
                    for r in rows
                ],
            )
        return len(rows)
    finally:
        con.close()


def _stamp(raw):
    parsed = datetime.fromisoformat(raw)
    return parsed.astimezone(BRT) if parsed.tzinfo else parsed.replace(tzinfo=BRT)


def _positive(raw):
    return max(0.0, _safe_float(raw) or 0.0)


def audit_history(raw_dir: Path, forecast_dir: Path, *, on_aligned=None, registry_csv: Path | None = None) -> dict:
    forecast, verified = {}, {}
    pdp_display, actual_display = {}, {}
    pdp_sched_series = defaultdict(dict)
    ver_gen_series = defaultdict(dict)
    forecast_names, actual_names = defaultdict(set), defaultdict(set)
    ledger = CurtailmentLedger()
    revisions = {}
    for path in sorted(forecast_dir.glob("PROGRAMACAO_X_PREVISAO_*.csv")):
        revision = sha256_file(path)
        revisions[path.name] = {"sha256": revision, "source": f"{FORECAST_URL}/{path.name}"}
        for row in _rows(path):
            i = int(row["num_patamar"])
            if not 1 <= i <= 48:
                raise ValueError(f"Unexpected half-hour patamar in {path.name}")
            raw_day = row["dat_programacao"].strip()
            day = datetime.strptime(raw_day, "%Y%m%d") if raw_day.isdigit() else datetime.fromisoformat(raw_day)
            dt = day.replace(tzinfo=BRT) + timedelta(minutes=30 * (i - 1))
            plant = row["cod_usinapdp"].strip()
            raw_name = row["nom_usinapdp"].strip()
            pdp_display[plant] = raw_name
            forecast_names[_name(raw_name)].add(plant)
            values = tuple(_safe_float(row[c]) for c in ("val_previsao", "val_programado"))
            if all(v is not None for v in values):
                key = (dt, plant)
                if key in forecast:
                    raise ValueError(f"Duplicate forecast key {key}")
                forecast[key] = (*values, revision, revisions[path.name]["source"])
                pdp_sched_series[plant][dt] = values[1]
    if not forecast:
        raise ValueError("No ONS forecast CSVs found")
    forecast_days = {dt.date() for dt, _ in forecast}
    for source in ("wind", "solar"):
        paths = sorted((raw_dir / f"coff_{source}").glob("*.csv"))
        if not paths:
            raise ValueError(f"No constrained-off files for {source}")
        for path in paths:
            revision = sha256_file(path)
            revisions[path.name] = {"sha256": revision, "source": CUT_URL[source]}
            def capture(dt, sub, row, measured):
                if dt.date() in forecast_days:
                    oid = row["id_ons"].strip()
                    plant = (source, sub, oid)
                    actual_display[plant] = row["nom_usina"].strip()
                    actual_names[_name(row["nom_usina"])].add(plant)
                    verified[(dt, plant)] = (measured, revision)
                    ver_gen_series[plant][dt] = measured

            ledger.collect(path, source, visit=capture)

    # Load official ONS RELACIONAMENTO_USINA_CONJUNTO registry if available
    reg_path = registry_csv if registry_csv is not None else (raw_dir / "crosswalk" / "RELACIONAMENTO_USINA_CONJUNTO.csv")
    plant_by_oid = {plant[2]: plant for plant in actual_display}
    rel_aliases: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    rel_cegs: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    registry_used = False
    if reg_path.exists():
        registry_used = True
        revisions[reg_path.name] = {"sha256": sha256_file(reg_path), "source": REGISTRY_URL}
        for row in _rows(reg_path):
            oid = (row.get("id_ons_conjunto") or row.get("id_ons_usina") or "").strip()
            plant = plant_by_oid.get(oid)
            if plant is None:
                continue
            ceg = (row.get("ceg") or "").strip()
            if ceg and ceg != "-":
                rel_cegs[plant].add(ceg)
            for col in ("nom_conjunto", "nom_usina"):
                val = (row.get(col) or "").strip()
                if val:
                    nm = _name(val)
                    if nm:
                        rel_aliases[plant].add(nm)
                        actual_names[nm].add(plant)

    crosswalk: dict[str, tuple[str, str, str]] = {}
    crosswalk_meta: dict[str, dict] = {}
    used_plants: set[tuple[str, str, str]] = set()

    # Tier 1: unique normalized display/registry name + time-series sanity guard
    for name, plants in forecast_names.items():
        peers = actual_names[name]
        if name and len(plants) == 1 and len(peers) == 1:
            code, plant = next(iter(plants)), next(iter(peers))
            if plant not in used_plants:
                corr, ratio = _series_agreement(pdp_sched_series[code], ver_gen_series[plant])
                if corr is None or corr >= 0.45:
                    crosswalk[code] = plant
                    crosswalk_meta[code] = {"match_tier": "tier1_registry_name", "ts_corr": corr, "scale_ratio": ratio}
                    used_plants.add(plant)

    # Tier 2: ONS code mnemonic match (`CJU_<UF><MNEM>` or `<UF:2><MNEM:4>` == `cod_usinapdp[2:]`) + time-series verification
    pdp_by_mnem: dict[str, set[str]] = defaultdict(set)
    for code in pdp_display:
        if code not in crosswalk and len(code) >= 5:
            pdp_by_mnem[code[2:]].add(code)
    for plant in sorted(actual_display):
        if plant in used_plants:
            continue
        mn = _ons_mnemonic(plant[2])
        if not mn:
            continue
        best = None
        for code in sorted(pdp_by_mnem.get(mn, ())):
            if code in crosswalk:
                continue
            corr, ratio = _series_agreement(pdp_sched_series[code], ver_gen_series[plant])
            if corr is not None and corr >= 0.65 and ratio is not None and ratio >= 0.45:
                if best is None or corr > best[1]:
                    best = (code, corr, ratio)
        if best is not None:
            code, corr, ratio = best
            crosswalk[code] = plant
            crosswalk_meta[code] = {"match_tier": "tier2_ons_mnemonic_verified", "ts_corr": corr, "scale_ratio": ratio}
            used_plants.add(plant)

    # Tier 3: official registry alias prefix/substring match + strict time-series verification
    for plant in sorted(actual_display):
        if plant in used_plants:
            continue
        oid_norms = {_name(actual_display[plant])} | rel_aliases[plant]
        oid_norms = {n for n in oid_norms if len(n) >= 4}
        best = None
        for code, raw_nm in sorted(pdp_display.items()):
            if code in crosswalk:
                continue
            pn = _name(raw_nm)
            if len(pn) < 4:
                continue
            if any((pn in on or on in pn or pn[:6] == on[:6]) for on in oid_norms):
                corr, ratio = _series_agreement(pdp_sched_series[code], ver_gen_series[plant])
                if corr is not None and corr >= 0.80 and ratio is not None and ratio >= 0.65:
                    if best is None or corr > best[1]:
                        best = (code, corr, ratio)
        if best is not None:
            code, corr, ratio = best
            crosswalk[code] = plant
            crosswalk_meta[code] = {"match_tier": "tier3_alias_ts_verified", "ts_corr": corr, "scale_ratio": ratio}
            used_plants.add(plant)

    paired = defaultdict(lambda: [0.0, 0.0, 0.0, 0, set(), set()])
    coverage = defaultdict(set)
    for (dt, code), (predicted, scheduled, revision, source_url) in forecast.items():
        plant = crosswalk.get(code)
        if plant is None or (dt, plant) not in verified:
            continue
        actual, verified_revision = verified[(dt, plant)]
        source, sub, _ = plant
        hour = dt.replace(minute=0, second=0)
        coverage[(sub, source)].add(code)
        row = paired[(hour, sub, source, code)]
        for i, value in enumerate((predicted, scheduled, actual)):
            row[i] += 0.5 * value
        row[3] += 1
        row[4].add((revision, source_url))
        row[5].add(verified_revision)
    aligned_by_group = defaultdict(dict)
    timestamps = set()
    decision_at = datetime.combine(min(forecast_days), datetime.min.time(), BRT).replace(hour=13)
    decision_rows = []
    for (hour, sub, source, code), (pred, sched, actual, n, fr, real) in paired.items():
        if n != 2:
            continue
        k = (sub, source)
        timestamps.add(hour)
        summed = aligned_by_group[k].setdefault(hour, [0.0, 0.0, 0.0, 0])
        for i, value in enumerate((pred, sched, actual, 1)):
            summed[i] += value
        if on_aligned or hour == decision_at:
            ver, url = next(iter(fr))
            for metric, value, source_url, sha in zip(("forecast", "scheduled", "verified"),
                                                      (pred, sched, actual),
                                                      (url, url, CUT_URL[source]),
                                                      (ver, ver, next(iter(real)))):
                value = HistoricalValue(hour, metric, value, source_url, sha, sub, source, code)
                if hour == decision_at:
                    decision_rows.append(value)
                if on_aligned:
                    on_aligned(value)

    def error_stats(rows):
        return {"hours": len(rows), "matched_plant_hours": sum(r[3] for r in rows),
                "forecast_mae_mw": sum(abs(r[0] - r[2]) for r in rows) / len(rows),
                "schedule_mae_mw": sum(abs(r[1] - r[2]) for r in rows) / len(rows),
                "verified_mwh": sum(r[2] for r in rows)}

    denominators = defaultdict(float)
    for path in sorted((raw_dir / "balance").glob("*.csv")):
        revisions[path.name] = {"sha256": sha256_file(path), "source": GENERATION_URL}
        for row in _rows(path):
            dt = _stamp(row["din_instante"])
            sub = _norm_sub(row["id_subsistema"])
            for col, source in (("val_gereolica", "wind"), ("val_gersolar", "solar")):
                denominators[(dt.strftime("%Y-%m"), sub, source)] += _positive(row.get(col))
    month_stats = defaultdict(lambda: defaultdict(float))
    for (day, _, sub, source), values in ledger.hours.items():
        total = month_stats[(day[:7], sub, source)]
        total["verified_mwh_coff_population"] += values.get("generation_mwh", 0.0)
        for cause in CAUSES:
            total[f"{cause}_mwh"] += values.get(cause, 0.0)
    monthly = []
    for (month, sub, source), values in sorted(month_stats.items()):
        cut = sum(values[f"{cause}_mwh"] for cause in CAUSES)
        denom = values["verified_mwh_coff_population"] + cut
        monthly.append({"month": month, "subsystem": sub, "source": source, "cut_mwh": cut,
                        "rate_coff_population": cut / max(1.0, denom),
                        "subsystem_verified_mwh_different_population": denominators[(month, sub, source)],
                        **dict(values), **dict(ledger.monthly_counts[(month, sub, source)])})

    tier_counts = defaultdict(int)
    crosswalk_rows = []
    for code, plant in sorted(crosswalk.items()):
        source, sub, id_ons = plant
        meta = crosswalk_meta[code]
        tier_counts[meta["match_tier"]] += 1
        cegs = sorted(rel_cegs.get(plant, ()))
        crosswalk_rows.append({
            "pdp": code,
            "nom_usinapdp": pdp_display.get(code, ""),
            "id_ons": id_ons,
            "nom_usina": actual_display.get(plant, ""),
            "subsystem": sub,
            "source": source,
            "ceg_sample": cegs[0] if cegs else "",
            "match_tier": meta["match_tier"],
            "ts_corr": round(meta["ts_corr"], 4) if meta["ts_corr"] is not None else None,
            "scale_ratio": round(meta["scale_ratio"], 3) if meta["scale_ratio"] is not None else None,
        })
    corrs = [r["ts_corr"] for r in crosswalk_rows if r["ts_corr"] is not None]
    return {
        "manifest": revisions, "timezone": "America/Sao_Paulo (UTC−03 for this period)",
        "forecast_days": sorted(d.isoformat() for d in forecast_days),
        "forecast_plants": len(pdp_display),
        "coff_plants_in_window": len(actual_display),
        "verified_plant_ids_matched_by_forecast_id": len(
            set(pdp_display) & {p[2] for p in actual_display}
        ),
        "matched_crosswalk_plants": len(crosswalk_rows),
        "matched_unique_normalized_names": tier_counts["tier1_registry_name"],
        "crosswalk_tiers": dict(tier_counts),
        "crosswalk_registry_used": registry_used,
        "crosswalk_ts_corr_summary": (
            {"min": min(corrs), "median": sorted(corrs)[len(corrs) // 2], "max": max(corrs)}
            if corrs else None
        ),
        "crosswalk": crosswalk_rows,
        "complete_aligned_hours_any_group": len(timestamps),
        "forecast_release_limit": "Original issue and release are undocumented in these CSVs",
        "reconstructed_decision": {"at": decision_at.isoformat(),
                                   "archival_values_examined": len(decision_rows),
                                   "eligible_forecast_count": len(available_at(decision_rows, decision_at)),
                                   "input": "simulated persistence or prior-hour climatology"},
        "alignment": [dict(subsystem=sub, source=source, plants=len(coverage[(sub, source)]),
                           **error_stats(list(hours.values())))
                      for (sub, source), hours in sorted(aligned_by_group.items())],
        "monthly_cut": monthly,
        "coverage_limit": (
            "ONS Open Data does not publish a static cod_usinapdp <-> id_ons lookup CSV (internal to SINtegre/PDP); "
            "this crosswalk combines official RELACIONAMENTO_USINA_CONJUNTO.csv, ONS mnemonic suffixes, and "
            "half-hour schedule-vs-generation correlation verification."
        ),
        "curtailment_method": METHOD,
        "duration_rule": "half-hour slots; MW × classified minutes / 60 when supplied; fallback MW × 0.5",
    }
