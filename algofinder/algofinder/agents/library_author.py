"""Loop 1, the proposing step: a code model writes a new library operator.

Given a deployment, the current diversification menu (documented in words),
and the evidence from the last campaign -- what the champions did and where
they stopped -- the model proposes **one** new diversification operator as
Python source behind the fixed interface in ``solvers/vrp/library``.  The
proposal is written to ``ops/<id>.py`` and pushed through the quality-control
ladder (``library_qc``).  Static failures are fed back for repair; anything
that fails a later gate is recorded as *rejected* with the report.  A pass
records the operator as *queued* -- eligible for an admission test, not yet
active.  Provenance (which model, which prompt, literature or invention as
the model itself declares it) is recorded, never gated.

No language model output is trusted anywhere in this module: the ladder is
the only judge.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import textwrap
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from algofinder.agents import library_qc
from algofinder.agents.vrp_hir import vrp_rules
from algofinder.solvers.vrp import library as vrp_library

PROPOSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "minLength": 40, "maxLength": 3000},
        "operator_id": {"type": "string", "minLength": 3, "maxLength": 40},
        "summary": {"type": "string", "minLength": 20, "maxLength": 400},
        "provenance": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["literature", "invented", "archive"]},
                "source": {"type": "string", "maxLength": 300},
            },
            "required": ["kind", "source"],
            "additionalProperties": False,
        },
        "claims": {"type": "array", "items": {"type": "string", "enum": sorted(library_qc.CLAIMS)}, "minItems": 1, "maxItems": 4},
        "source": {"type": "string", "minLength": 200, "maxLength": 12000},
    },
    "required": ["reasoning", "operator_id", "summary", "provenance", "claims", "source"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = textwrap.dedent("""\
    You are an operations-research programmer extending a vehicle-routing search.
    You write one new Python module implementing one perturbation operator behind a
    fixed interface. Return only JSON matching the schema. The source must be a
    complete module: a literal CONTRACT dict and a perturb function. Use only the
    imports listed as allowed. No I/O, no exec/eval, no randomness except the rng
    argument, no top-level statements other than imports, constants, and defs.
    Do not copy an existing menu option; the point is a move the menu cannot express.
    """)


def _interface_text() -> str:
    doc = vrp_library.__doc__ or ""
    start = doc.index("Interface every operator module must satisfy")
    end = doc.index("Activation.")
    return doc[start:end].strip()


API_TEXT = textwrap.dedent("""\
    Allowed imports: math, itertools,
    typing, dataclasses, collections, heapq, functools, operator, numpy,
    algofinder.problems.vrp (FEASIBILITY_TOLERANCE),
    algofinder.solvers.vrp.model (RouteModel),
    algofinder.solvers.vrp.ruin_recreate (ruin, recreate),
    algofinder.solvers.vrp.local_search (intra_two_opt, or_opt, swap, two_opt_star).

    RouteModel fields and methods (plain Python lists, depot is node 0, customers 1..node_count-1):
      model.distances[i][j] -> float          model.demands[i] -> float
      model.capacity -> float                 model.vehicles -> int | None (fleet limit)
      model.vehicle_fixed_cost -> float       model.node_count -> int
      model.route_load(route) -> float        model.route_cost(route) -> float (depot arcs included)
      model.capacity_feasible(route) -> bool  model.feasible(route) -> bool
      model.solution_cost(routes) -> float (distance plus vehicle_fixed_cost per non-empty route)
      model.fleet_feasible(routes) -> bool

    Helpers:
      ruin(model, routes, rng, *, removal_count, radial_probability=0.75) -> (remainder_routes, removed_customers)
      recreate(model, routes, removed) -> routes | None   (regret-2 reinsertion; opens a new route only when a customer fits nowhere and the fleet allows)

    Interface: perturb(model, routes, rng, *, params) -> list[list[int]] | None.
    ``params`` carries the genome's tuning fields: removal_fraction (0.02..0.6) and
    radial_probability (0..1); interpret them as you see fit and say how in the summary.
    Return a complete routing (every customer exactly once, every route within capacity,
    no more routes than model.vehicles if set) or None when no move was possible.
    Never mutate the ``routes`` argument. One call must finish well under 0.2 s on
    60-80 customers; the search calls it inside a 0.5-second solve loop.

    Checkable claims you may declare (each is measured; a false claim rejects the operator):
      changes_solution        -- the returned routing differs from the input on most calls
      can_reduce_route_count  -- on a routing with a removable route, the result has fewer routes on >= 30% of calls
      keeps_route_count       -- the result has the same number of routes on >= 90% of calls
      improves_cost_sometimes -- the result is cheaper than the input on >= 5% of calls (before any local search)
    """)

EXAMPLE_MODULE = textwrap.dedent('''\
    """Example of the module format only (a weak operator): relocate one random customer."""

    from __future__ import annotations

    from algofinder.solvers.vrp.model import RouteModel

    CONTRACT = {
        "id": "example_relocate",
        "summary": "Move one random customer to its cheapest feasible position in another route.",
        "claims": ["changes_solution", "keeps_route_count"],
        "reference": None,
    }


    def perturb(model: RouteModel, routes, rng, *, params):
        live = [list(route) for route in routes if route]
        if len(live) < 2:
            return None
        source = int(rng.integers(len(live)))
        node = live[source][int(rng.integers(len(live[source])))]
        best = None
        for index, route in enumerate(live):
            if index == source or model.route_load(route) + model.demands[node] > model.capacity:
                continue
            for position in range(len(route) + 1):
                left = route[position - 1] if position else 0
                right = route[position] if position < len(route) else 0
                delta = model.distances[left][node] + model.distances[node][right] - model.distances[left][right]
                if best is None or delta < best[0]:
                    best = (delta, index, position)
        if best is None:
            return None
        _delta, index, position = best
        live[source] = [c for c in live[source] if c != node]
        live[index] = live[index][:position] + [node] + live[index][position:]
        return [route for route in live if route]
    ''')


def build_prompt(*, deployment: str, evidence: str, feedback: str | None = None) -> str:
    parts = [
        "## Deployment\n" + deployment.strip(),
        "## Current genome menu and rules\n" + vrp_rules(),
        "## Evidence from the last campaign\n" + evidence.strip(),
        "## Operator interface\n" + _interface_text(),
        "## API and checkable claims\n" + API_TEXT,
        "## Module format example (do not reproduce its mechanism)\n```python\n" + EXAMPLE_MODULE + "```",
        "## Task\nPropose exactly one new diversification operator that the current menu cannot express "
        "and that you expect to raise the search's gain on this deployment. State in `provenance` "
        "whether the mechanism comes from the literature (name it), your own invention, or the "
        "campaign archive. Declare only claims you are confident hold. `operator_id` must be a "
        "lowercase Python identifier and must equal CONTRACT['id'] in the source.",
    ]
    if feedback:
        parts.append("## Your previous attempt failed these checks; fix them and return the full module again\n" + feedback)
    return "\n\n".join(parts)


DEFAULT_DEPLOYMENT = textwrap.dedent("""\
    Capacitated vehicle routing, 60-80 customers uniformly placed, central depot, large
    demands so routes are tightly packed against capacity. The objective is total distance
    PLUS a fixed cost of 10,000 per vehicle used (model.vehicle_fixed_cost), so using one
    vehicle fewer is worth far more than any local distance saving. The paired baseline is
    a savings-plus-VND iterated local search that does not target vehicle count. A control
    deployment with fixed cost 0 exists; an operator that only helps when the fixed cost is
    present is the expected outcome.
    """)

DEFAULT_EVIDENCE = textwrap.dedent("""\
    Three searches on this deployment each found a champion beating the baseline by about
    +0.8 to +0.9 percent on a fresh holdout (n=40 each). Every champion did the same thing:
    it dropped the full VND local search for a single cheap neighbourhood so that the 0.5 s
    budget buys more ruin-recreate iterations; each regret-2 recreate is a chance to close a
    route. 10 of 40 holdout instances lost one vehicle; the median instance was slightly
    worse on distance. A menu option route_ruin (empty one whole route, regret-reinsert)
    was added and did not improve on plain ruin_recreate: its reinsertion usually needs the
    customers to go back into new routes because every other route is nearly full. The
    champions therefore stop at roughly half of the gain a hand-written specialist for this
    deployment obtains. What the menu lacks is a move that can make room in full routes
    while emptying one.
    """)


class AuthorError(RuntimeError):
    pass


def ollama_propose(*, endpoint: str, model: str, system: str, user: str, seed: int, temperature: float, num_ctx: int, num_predict: int, timeout: float) -> tuple[dict[str, Any], dict[str, Any]]:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False, "think": False, "format": PROPOSAL_SCHEMA,
        "options": {"temperature": temperature, "seed": seed, "num_ctx": num_ctx, "num_predict": num_predict},
        "keep_alive": "10m",
    }
    request = Request(endpoint.rstrip("/") + "/api/chat", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise AuthorError(f"Ollama HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[-500:]}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise AuthorError(f"Ollama request failed: {exc}") from exc
    usage = {"prompt_tokens": payload.get("prompt_eval_count"), "completion_tokens": payload.get("eval_count"), "wall_seconds": round(time.perf_counter() - started, 1), "done_reason": payload.get("done_reason")}
    content = payload.get("message", {}).get("content", "")
    try:
        proposal = json.loads(content)
    except json.JSONDecodeError as exc:
        raise AuthorError(f"model returned non-JSON content: {content[:300]!r}") from exc
    return proposal, usage


def _strip_fences(source: str) -> str:
    """Run 1 (2026-09-05) found the model wraps the module in ```python fences
    inside the JSON string; 9 of 11 rounds then failed the static gate at
    line 1.  That is a transport defect, not an authoring failure, so the
    fences are removed before the ladder sees the source."""
    text = source.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        text = text[first_newline + 1:] if first_newline >= 0 else ""
    if text.rstrip().endswith("```"):
        text = text.rstrip()[:-3]
    return text.strip() + "\n"


def _sanitize_id(raw: str) -> str:
    candidate = re.sub(r"[^a-z0-9_]", "_", raw.strip().lower())
    candidate = re.sub(r"_+", "_", candidate).strip("_")
    if not candidate or not candidate.isidentifier() or candidate[0].isdigit():
        candidate = "op_" + candidate
    return candidate[:40]


def _feedback_from_report(report: dict[str, Any]) -> str:
    failed = report.get("failed_stage")
    stage = next((s for s in report["stages"] if s["stage"] == failed), None)
    if stage is None:
        return "unknown failure"
    meaning = {
        "static": "the module did not pass the static rules (imports, forbidden names, CONTRACT shape)",
        "runs": "perturb crashed, was too slow (> 0.2 s per call), was not deterministic given rng, or mutated its input",
        "feasible": "a returned routing violated the problem: every customer must appear exactly once, every route within capacity",
        "metamorphic": "the returned routing changed when all distances and the vehicle cost were scaled by a constant; decisions must not depend on absolute distance values",
        "claims": "a declared claim did not hold at the required rate; drop the claim or change the mechanism",
        "differential": "the operator did not reach the required fraction of the reference's route-reduction rate",
    }.get(failed, "")
    return f"Failed stage `{failed}`: {meaning}\n" + json.dumps(stage["detail"], indent=1)[:2500]


def author(*, endpoint: str, model: str, attempts: int, repairs: int, seed: int, temperature: float, deployment: str, evidence: str, log_dir: Path, num_ctx: int, num_predict: int, timeout: float) -> dict[str, Any]:
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    fixture = library_qc.build_fixture()
    registry = vrp_library.load_registry()
    session: dict[str, Any] = {"schema_id": "algofinder.vrp-library-author", "started": stamp, "model": model, "endpoint": endpoint, "attempts": [], "outcome": None}
    system = SYSTEM_PROMPT
    for attempt in range(1, attempts + 1):
        feedback: str | None = None
        record: dict[str, Any] = {"attempt": attempt, "rounds": []}
        session["attempts"].append(record)
        for round_index in range(repairs + 1):
            user = build_prompt(deployment=deployment, evidence=evidence, feedback=feedback)
            try:
                proposal, usage = ollama_propose(endpoint=endpoint, model=model, system=system, user=user, seed=seed + 100 * attempt + round_index, temperature=temperature, num_ctx=num_ctx, num_predict=num_predict, timeout=timeout)
            except AuthorError as exc:
                record["rounds"].append({"round": round_index, "error": str(exc)})
                break
            op_id = _sanitize_id(proposal.get("operator_id", ""))
            if op_id in registry["items"] or op_id == "ejection_chain_ref":
                op_id = f"{op_id}_{attempt}"
            source = _strip_fences(proposal.get("source", ""))
            # The model's CONTRACT id must equal the file name; align it rather than
            # rejecting for a naming slip, and record that we did.
            source_aligned = re.sub(r'"id":\s*"[^"]*"', f'"id": "{op_id}"', source, count=1)
            path = vrp_library.operator_path(op_id)
            path.write_text(source_aligned, encoding="utf-8")
            report = library_qc.run_ladder(op_id, fixture=fixture).to_mapping()
            round_record = {"round": round_index, "operator_id": op_id, "proposal": {k: v for k, v in proposal.items() if k != "source"}, "usage": usage, "qc": report, "id_aligned": source_aligned != source}
            record["rounds"].append(round_record)
            archived = log_dir / f"author-{stamp}-a{attempt}-r{round_index}-{op_id}.py"
            archived.write_text(source_aligned, encoding="utf-8")
            if not report["ok"]:
                # Keep everything, but in the archive: a rejected module must not
                # dirty the package the campaigns pin by commit.
                path.unlink(missing_ok=True)
            item = {
                "source": str(path if report["ok"] else archived),
                "state": "queued" if report["ok"] else "rejected",
                "doc": str(proposal.get("summary", "")).strip(),
                "provenance": {"kind": "model", "model": model, "declared": proposal.get("provenance"), "date": stamp, "author_session": f"author-{stamp}", "attempt": attempt, "round": round_index},
                "claims": proposal.get("claims"),
                "qc": report,
                "history": [{"date": stamp, "event": "authored", "state": "queued" if report["ok"] else "rejected", "failed_stage": report.get("failed_stage")}],
            }
            registry["items"][op_id] = item
            vrp_library.save_registry(registry)
            if report["ok"]:
                session["outcome"] = {"operator_id": op_id, "attempt": attempt, "round": round_index, "state": "queued"}
                (log_dir / f"author-{stamp}.json").write_text(json.dumps(session, indent=1) + "\n", encoding="utf-8")
                return session
            if round_index == repairs:
                break
            # Amendment A1 (2026-09-05): every ladder failure earns a repair
            # round, with the failing stage's detail fed back verbatim; the
            # ladder, not the model, still decides.
            feedback = _feedback_from_report(report)
    session["outcome"] = {"operator_id": None, "state": "void", "reason": "no attempt passed the ladder"}
    (log_dir / f"author-{stamp}.json").write_text(json.dumps(session, indent=1) + "\n", encoding="utf-8")
    return session


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen2.5-coder:7b")
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--repairs", type=int, default=2, help="repair rounds after a static failure")
    parser.add_argument("--seed", type=int, default=20260905)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--num-predict", type=int, default=6000)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--deployment-file", type=Path, default=None)
    parser.add_argument("--evidence-file", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=Path("public/results/loop1"))
    parser.add_argument("--print-prompt", action="store_true")
    args = parser.parse_args(argv)
    deployment = args.deployment_file.read_text() if args.deployment_file else DEFAULT_DEPLOYMENT
    evidence = args.evidence_file.read_text() if args.evidence_file else DEFAULT_EVIDENCE
    if args.print_prompt:
        print(SYSTEM_PROMPT); print(build_prompt(deployment=deployment, evidence=evidence)); return
    session = author(endpoint=args.endpoint, model=args.model, attempts=args.attempts, repairs=args.repairs, seed=args.seed, temperature=args.temperature, deployment=deployment, evidence=evidence, log_dir=args.log_dir, num_ctx=args.num_ctx, num_predict=args.num_predict, timeout=args.timeout)
    print(json.dumps(session["outcome"], indent=1))
    for attempt in session["attempts"]:
        for r in attempt["rounds"]:
            if "error" in r:
                print(f"attempt {attempt['attempt']} round {r['round']}: ERROR {r['error'][:200]}")
            else:
                print(f"attempt {attempt['attempt']} round {r['round']}: {r['operator_id']} -> {'PASS' if r['qc']['ok'] else 'fail at ' + str(r['qc']['failed_stage'])} ({r['usage']['wall_seconds']} s, {r['usage']['completion_tokens']} tok)")


if __name__ == "__main__":
    main()
