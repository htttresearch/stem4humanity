"""Canonical ONS constrained-off ledger for reconstruction, auditing and calibration."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

from brsimlab.data.fetch_p0 import _norm_sub, _open_csv_dictreader, _safe_float

BRT = timezone(timedelta(hours=-3))
CAUSES = ("ENE", "CNF", "REL", "PAR")
TABLE = "ons_curtailment_hourly_v2"
METHOD = "ons_coff_duration_v2"


def _amount(raw):
    return max(0.0, _safe_float(raw) or 0.0)


def _reason_energy(row):
    """GNRa in MW × active minutes, or the half-hour on older records."""
    primary = row.get("cod_razaorestricao", "").strip().upper()
    if primary not in CAUSES:
        return {}, False
    raw = _safe_float(row.get("val_geracaonaorealizadaapurada"))
    if raw is None:
        generation = _safe_float(row.get("val_geracao"))
        reference = _safe_float(row.get("val_geracaoreferencia"))
        if generation is None or reference is None:
            return {}, False
        raw = reference - generation
    raw = max(0.0, raw)
    minutes = {cause: min(30.0, _amount(row.get("num_minutos_" + cause.lower()))) for cause in CAUSES[:3]}
    classified = sum(minutes.values())
    total = _amount(row.get("num_minutos_restricao"))
    if classified <= 0 and total <= 0:
        return {primary: raw * 0.5}, False
    total = min(30.0, max(classified, total))
    if classified > total:
        minutes = {cause: m * total / classified for cause, m in minutes.items()}
    minutes[primary] = minutes.get(primary, 0.0) + max(0.0, total - sum(minutes.values()))
    return {cause: raw * m / 60 for cause, m in minutes.items() if m > 0}, True


class CurtailmentLedger:
    def __init__(self):
        self.hours = defaultdict(lambda: defaultdict(float))
        self.monthly_counts = defaultdict(lambda: defaultdict(int))

    def collect(self, path: Path, technology: str, visit=None):
        stream, reader = _open_csv_dictreader(path)
        try:
            for row in reader:
                raw = row["din_instante"]
                instant = datetime.fromisoformat(raw)
                instant = instant.astimezone(BRT) if instant.tzinfo else instant.replace(tzinfo=BRT)
                sub = _norm_sub(row.get("id_subsistema") or row.get("nom_subsistema"))
                if sub not in ("NE", "N", "SE", "S"):
                    continue
                measured = _safe_float(row.get("val_geracao"))
                cuts, explicit = _reason_energy(row)
                day = instant.date().isoformat()
                bucket = self.hours[(day, instant.hour, sub, technology)]
                bucket["generation_mwh"] += 0.5 * max(0.0, measured) if measured is not None else 0.0
                for cause, mwh in cuts.items():
                    bucket[cause] += mwh
                counts = self.monthly_counts[(day[:7], sub, technology)]
                counts["rows"] += 1
                counts["rows_with_duration_detail"] += int(explicit)
                if visit and measured is not None:
                    visit(instant, sub, row, max(0.0, measured))
        finally:
            stream.close()

    def hourly_ne(self, day, hour):
        buckets = [self.hours[key] for tech in ("wind", "solar")
                   if (key := (day, hour, "NE", tech)) in self.hours]
        if not buckets:
            raise KeyError(f"No canonical NE cuts for {day} {hour}:00")
        return {key: sum(b.get(key, 0.0) for b in buckets) for key in ("generation_mwh", *CAUSES)}

    def cut(self, day, hour, sub, technology):
        row = self.hours.get((day, hour, sub, technology))
        if row is None:
            return None
        return sum(row.get(reason, 0.0) for reason in CAUSES)

    @classmethod
    def from_db(cls, con):
        ledger = cls()
        for day, h, sub, technology, gen, ene, cnf, rel, par in con.execute(f"SELECT * FROM {TABLE}"):
            ledger.hours[(day, h, sub, technology)].update(zip(("generation_mwh", *CAUSES), (gen, ene, cnf, rel, par)))
        return ledger

    def store(self, con, technology: str):
        con.execute(f"""CREATE TABLE IF NOT EXISTS {TABLE} (
            date TEXT NOT NULL, hour INTEGER NOT NULL, subsystem TEXT NOT NULL, source TEXT NOT NULL,
            verified_mwh REAL NOT NULL, ene_mwh REAL NOT NULL, cnf_mwh REAL NOT NULL,
            rel_mwh REAL NOT NULL, par_mwh REAL NOT NULL, PRIMARY KEY (date, hour, subsystem, source)
        )""")
        rows = [(*key, *(bucket.get(field, 0.0) for field in ("generation_mwh", *CAUSES)))
                for key, bucket in self.hours.items() if key[3] == technology]
        con.execute(f"DELETE FROM {TABLE} WHERE source = ?", (technology,))
        con.executemany(f"INSERT INTO {TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        return len(rows)

    def summary(self):
        subsystem = defaultdict(lambda: [0.0, 0.0])
        cause = dict.fromkeys(CAUSES, 0.0)
        for (_, _, sub, _), row in self.hours.items():
            cut = sum(row.get(c, 0.0) for c in CAUSES)
            subsystem[sub][0] += cut
            subsystem[sub][1] += row.get("generation_mwh", 0.0) + cut
            for c in CAUSES:
                cause[c] += row.get(c, 0.0)
        ne = subsystem.get("NE", (0.0, 1.0))
        return {
            "method": METHOD, "rows": len(self.hours),
            "by_subsystem": {sub: {"curtailed_gwh": round(cut / 1000, 1),
                                   "curtailment_pct": round(100 * cut / max(1, ref), 2)}
                             for sub, (cut, ref) in subsystem.items()},
            "by_cause_gwh": {c: round(e / 1000, 1) for c, e in cause.items()},
            "ne_observed_curtailment_pct": round(100 * ne[0] / max(1, ne[1]), 2),
        }


def local_ledger(raw_dir: Path) -> CurtailmentLedger:
    files = tuple(
        (tech, p, p.stat().st_mtime_ns, p.stat().st_size)
        for tech in ("wind", "solar") for p in sorted((raw_dir / f"coff_{tech}").glob("*.csv"))
    )
    return _read_local(files)


@lru_cache(maxsize=3)
def _read_local(files):
    ledger = CurtailmentLedger()
    for tech, path, _, _ in files:
        ledger.collect(path, tech)
    return ledger
