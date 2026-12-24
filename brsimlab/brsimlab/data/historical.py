"""ONS revision-aware alignment and half-hour renewable cut accounting."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from brsimlab.data.curtailment import BRT, CAUSES, METHOD, CurtailmentLedger
from brsimlab.data.fetch_p0 import _norm_sub, _open_csv_dictreader, _safe_float, sha256_file

FORECAST_URL = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/programacao_x_previsao"
GENERATION_URL = "https://dados.ons.org.br/dataset/balanco-energia-subsistema"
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
    name = re.sub(r"^(CONJUNTO|CONJ\.?|CJ\.?|CJE|UFV|EOL)\s+", "", name)
    return "".join(filter(str.isalnum, name))


def _stamp(raw):
    parsed = datetime.fromisoformat(raw)
    return parsed.astimezone(BRT) if parsed.tzinfo else parsed.replace(tzinfo=BRT)


def _positive(raw):
    return max(0.0, _safe_float(raw) or 0.0)


def audit_history(raw_dir: Path, forecast_dir: Path, *, on_aligned=None) -> dict:
    forecast, verified = {}, {}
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
            forecast_names[_name(row["nom_usinapdp"])].add(plant)
            values = tuple(_safe_float(row[c]) for c in ("val_previsao", "val_programado"))
            if all(v is not None for v in values):
                key = (dt, plant)
                if key in forecast:
                    raise ValueError(f"Duplicate forecast key {key}")
                forecast[key] = (*values, revision, revisions[path.name]["source"])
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
                    plant = (source, sub, row["id_ons"].strip())
                    actual_names[_name(row["nom_usina"])].add(plant)
                    verified[(dt, plant)] = (measured, revision)

            ledger.collect(path, source, visit=capture)
    crosswalk = {}
    for name, plants in forecast_names.items():
        peers = actual_names[name]
        if name and len(plants) == len(peers) == 1:
            crosswalk[next(iter(plants))] = next(iter(peers))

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
    return {
        "manifest": revisions, "timezone": "America/Sao_Paulo (UTC−03 for this period)",
        "forecast_days": sorted(d.isoformat() for d in forecast_days),
        "forecast_plants": len(set().union(*forecast_names.values())),
        "verified_plant_ids_matched_by_forecast_id": len(
            {p for values in forecast_names.values() for p in values} &
            {p[2] for values in actual_names.values() for p in values}
        ),
        "matched_unique_normalized_names": len(crosswalk),
        "crosswalk": [{"pdp": code, "id_ons": id_ons, "subsystem": sub, "source": source}
                      for code, (source, sub, id_ons) in sorted(crosswalk.items())],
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
        "coverage_limit": "One-to-one normalized display names are provisional, not an official PDP ↔ ONS crosswalk",
        "curtailment_method": METHOD,
        "duration_rule": "half-hour slots; MW × classified minutes / 60 when supplied; fallback MW × 0.5",
    }
