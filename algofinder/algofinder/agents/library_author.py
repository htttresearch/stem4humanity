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
import os
import re
import textwrap
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from algofinder.agents import library_qc, thermal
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

SKELETON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "minLength": 40, "maxLength": 3000},
        "operator_id": {"type": "string", "minLength": 3, "maxLength": 40},
        "summary": {"type": "string", "minLength": 20, "maxLength": 400},
        "provenance": PROPOSAL_SCHEMA["properties"]["provenance"],
        "claims": PROPOSAL_SCHEMA["properties"]["claims"],
        "code": {"type": "string", "minLength": 120, "maxLength": 12000},
    },
    "required": ["reasoning", "operator_id", "summary", "provenance", "claims", "code"],
    "additionalProperties": False,
}

SKELETON_HEADER = textwrap.dedent('''\
    """Library operator: the harness fixed this header; the model wrote perturb() and its helpers."""

    from __future__ import annotations

    import math
    import itertools

    from algofinder.problems.vrp import FEASIBILITY_TOLERANCE
    from algofinder.solvers.vrp.model import RouteModel
    from algofinder.solvers.vrp.ruin_recreate import recreate, ruin

    CONTRACT = {contract}

    ''')

TOOLKIT_BASIC = ("get_live_routes", "get_route_loads", "find_lightest_route", "pop_route", "drop_customer",
                 "find_cheapest_slot", "find_best_slot", "insert_customer", "check_routing", "ruin_recreate_small")
TOOLKIT_FULL = TOOLKIT_BASIC + ("eject_to_fit",)

TOOLKIT_DOC_BASIC = textwrap.dedent("""\
    Verified toolkit (already imported; nothing here mutates its arguments; USE THESE instead of
    re-implementing list bookkeeping -- that is where previous attempts failed). Never assign to
    these names. One usage line each:
      live = get_live_routes(routes)                      # copies of the non-empty routes
      loads = get_route_loads(model, live)                # [load per route]
      i = find_lightest_route(model, live)                # index of the lightest route, or None
      rest, pool = pop_route(live, i)                     # rest = other routes, pool = route i's customers (a list)
      rest = drop_customer(live, node)                    # routes without node
      slot = find_cheapest_slot(model, route, node)       # (delta, position) or None if node does not fit that route
      slot = find_best_slot(model, rest, node)            # (delta, route_index, position) or None if it fits nowhere
      rest = insert_customer(rest, route_index, position, node)   # new routes with node inserted
      ok = check_routing(model, rest)                     # True iff every customer once, capacity and fleet respected
      alt = ruin_recreate_small(model, routes, rng, fraction=0.15)  # generic fallback, routes or None; NOT the missing move
    """)
TOOLKIT_DOC_EJECT = textwrap.dedent("""\
      fit = eject_to_fit(model, route, node, max_ejections=2, penalty=penalty)
          # (new_route_with_node, ejected_customers, delta) or None; makes node fit into a FULL route by
          # ejecting 1-2 consecutive customers, which YOU must then re-place; penalty is a dict
          # customer -> times ejected so far (start with {}), used to avoid cycling
    """)
TOOLKIT_EXAMPLE = textwrap.dedent('''\
    def perturb(model, routes, rng, *, params):
        live = get_live_routes(routes)
        if len(live) < 2:
            return None
        source = int(rng.integers(len(live)))
        node = live[source][int(rng.integers(len(live[source])))]
        rest = drop_customer(live, node)
        slot = find_best_slot(model, rest, node)
        if slot is None:
            return None
        result = insert_customer(rest, slot[1], slot[2], node)
        return result if check_routing(model, result) else None
    ''')

# Step mode (amendment A6): the harness owns the route-emptying loop; the model
# writes only place_customer (and may override choose_target).
STEP_TEMPLATE = textwrap.dedent('''\


    def _default_choose_target(model, live, rng, params):
        if rng.random() < float(params.get("radial_probability", 0.75)):
            return find_lightest_route(model, live)
        return int(rng.integers(len(live)))


    def _choose(model, live, rng, params):
        try:
            chooser = choose_target
        except NameError:
            chooser = _default_choose_target
        return chooser(model, live, rng, params)


    def perturb(model, routes, rng, *, params):
        live = get_live_routes(routes)
        if len(live) < 2:
            return None
        target = _choose(model, live, rng, params)
        if target is None:
            return None
        working, pool = pop_route(live, int(target))
        penalty = {}
        for _step in range(600):
            if not pool:
                break
            node = pool.pop()
            placed = place_customer(model, working, node, rng, penalty)
            if placed is None:
                break
            working, ejected = placed
            for c in ejected:
                penalty[c] = penalty.get(c, 1) + 1
                pool.append(c)
        if not pool and check_routing(model, working):
            return working
        return ruin_recreate_small(model, routes, rng, fraction=float(params.get("removal_fraction", 0.15)))
    ''')

STEP_TASK = textwrap.dedent("""\
    ## What to return (step mode)
    The harness already owns the operator: it picks a route to empty, puts its customers in a pool,
    and calls YOUR function for each customer until the pool is empty (customers you eject go back
    into the pool). This loop is fixed and already appended after your code:
    ```python
    {template}
    ```
    Return in `code` only Python source defining

        def place_customer(model, routes, node, rng, penalty):
            \"\"\"Return (new_routes, ejected_customers) with node placed into one of routes,
            or None if it cannot be placed at all. new_routes must contain node exactly once,
            must not contain the ejected customers, and every route must be within capacity.
            penalty: dict customer -> times ejected so far (read it to avoid cycling).\"\"\"

    Optionally also define `def choose_target(model, live, rng, params) -> int | None` to pick which
    route to empty (default: the lightest route with probability radial_probability, else random).
    The whole operator (your function inside the fixed loop) is what gets verified: it must reduce
    the route count on at least 30% of calls from a tight incumbent. Placing only where a customer
    already fits will fail that bar on this deployment, because the other routes are nearly full.
    """)

NO_NUMPY_TEXT = textwrap.dedent("""\
    numpy is NOT available and must not be used: routes are plain Python lists of ints and
    model.distances / model.demands are nested lists. For randomness use only rng.random()
    (float in [0,1)), rng.integers(n) (int in [0,n)), rng.choice(sequence).
    """)

RECIPE_TEXT = textwrap.dedent("""\
    A mechanism known to do this (implement it, or something better):
    pick a target route (the lightest, or a random one). Put its customers in a pool.
    Repeatedly take a customer from the pool and insert it at the cheapest feasible position
    in another route. If it fits nowhere, choose a route and eject one or two of that
    route's customers back into the pool so that the customer fits, preferring customers
    that have been ejected fewest times, then the cheapest insertion. Stop with success
    when the pool is empty (one route fewer), or give up after a fixed number of steps
    (return None, or fall back to a small ruin-recreate). Keep the per-call work small.
    """)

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


def _example_function() -> str:
    text = EXAMPLE_MODULE
    return text[text.index("def perturb("):]


def skeleton_header(toolkit: str) -> str:
    if toolkit == "none":
        return SKELETON_HEADER
    names = TOOLKIT_FULL if toolkit == "full" else TOOLKIT_BASIC
    imports = "from algofinder.solvers.vrp.library.toolkit import (\n    " + ", ".join(names) + ",\n)\n"
    return SKELETON_HEADER.replace(
        "from algofinder.solvers.vrp.ruin_recreate import recreate, ruin\n",
        imports,
    )


def build_prompt(*, deployment: str, evidence: str, feedback: str | None = None, mode: str = "module", hint: str = "gap", no_numpy: bool = False, toolkit: str = "none") -> str:
    api_text = API_TEXT
    if no_numpy:
        api_text = api_text.replace("functools, operator, numpy,\n", "functools, operator,\n") + "\n" + NO_NUMPY_TEXT
    if toolkit != "none":
        start = api_text.index("Helpers:")
        end = api_text.index("Interface:")
        api_text = api_text[:start] + "Helpers: none besides the toolkit below (ruin/recreate are not imported).\n\n" + api_text[end:]
        api_text += "\n" + TOOLKIT_DOC_BASIC + (TOOLKIT_DOC_EJECT if toolkit == "full" else "")
        if toolkit == "basic":
            api_text += "\nThere is no primitive that makes room in a full route; if your mechanism needs one, write it (eject a customer, re-place it elsewhere, keep every customer exactly once).\n"
    parts = [
        "## Deployment\n" + deployment.strip(),
        "## Current genome menu and rules\n" + vrp_rules(),
        "## Evidence from the last campaign\n" + evidence.strip() + ("\n\n" + RECIPE_TEXT if hint == "recipe" else ""),
        "## Operator interface\n" + _interface_text(),
        "## API and checkable claims\n" + api_text,
    ]
    if mode == "step":
        parts += [
            STEP_TASK.format(template=STEP_TEMPLATE.strip()),
            "## Function format example for the toolkit (a different, weaker function; do not reproduce it)\n```python\n" + TOOLKIT_EXAMPLE + "```",
        ]
    elif mode == "skeleton":
        parts += [
            "## What to return\nThe harness has already written this module header (imports and CONTRACT); "
            "do NOT repeat imports or CONTRACT:\n```python\n" + skeleton_header(toolkit).format(contract="{...filled from your operator_id, summary and claims...}") + "```\n"
            "Return in `code` only Python source that defines `def perturb(model, routes, rng, *, params):` "
            "plus any helper functions it needs, at module level, nothing else." + (" Keep it short: the toolkit does the bookkeeping." if toolkit != "none" else ""),
            "## Function format example (do not reproduce its mechanism)\n```python\n" + (TOOLKIT_EXAMPLE if toolkit != "none" else _example_function()) + "```",
        ]
    else:
        parts.append("## Module format example (do not reproduce its mechanism)\n```python\n" + EXAMPLE_MODULE + "```")
    parts.append(
        "## Task\nPropose exactly one new diversification operator that the current menu cannot express "
        "and that you expect to raise the search's gain on this deployment. State in `provenance` "
        "whether the mechanism comes from the literature (name it), your own invention, or the "
        "campaign archive. Declare only claims you are confident hold. `operator_id` must be a "
        "lowercase Python identifier" + ("." if mode in ("skeleton", "step") else " and must equal CONTRACT['id'] in the source.")
    )
    if feedback:
        parts.append("## Your previous attempt failed these checks; fix them and return the " + ("full `code` again" if mode in ("skeleton", "step") else "full module again") + "\n" + feedback)
    return "\n\n".join(parts)


def assemble_skeleton(*, operator_id: str, summary: str, claims: list[str], code: str, toolkit: str = "none", step: bool = False) -> tuple[str, list[str]]:
    """Fix the header, keep the model's functions; strip any import lines it wrote anyway."""
    contract = {"id": operator_id, "summary": summary, "claims": list(claims), "reference": None}
    stripped: list[str] = []
    kept: list[str] = []
    for line in _strip_fences(code).splitlines():
        bare = line.strip()
        if bare.startswith(("import ", "from ")) and not line.startswith((" ", "\t")):
            stripped.append(bare)
            continue
        if bare.startswith("CONTRACT"):
            stripped.append(bare[:60])
            continue
        kept.append(line)
    header = skeleton_header(toolkit).format(contract=repr(contract))
    body = "\n".join(kept).strip() + "\n"
    if step:
        body += STEP_TEMPLATE
    return header + body, stripped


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


def ollama_propose(*, endpoint: str, model: str, system: str, user: str, seed: int, temperature: float, num_ctx: int, num_predict: int, timeout: float, schema: dict[str, Any] = PROPOSAL_SCHEMA) -> tuple[dict[str, Any], dict[str, Any]]:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False, "think": False, "format": schema,
        "options": {"temperature": temperature, "seed": seed, "num_ctx": num_ctx, "num_predict": num_predict, "num_thread": int(os.environ.get("ALGOFINDER_OLLAMA_THREADS", "2"))},
        "keep_alive": "10m",
    }
    request = Request(endpoint.rstrip("/") + "/api/chat", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    try:
        with thermal.PauseWatchdog(log=lambda m: print(m, flush=True)) as watchdog, urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise AuthorError(f"Ollama HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[-500:]}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise AuthorError(f"Ollama request failed: {exc}") from exc
    usage = {"prompt_tokens": payload.get("prompt_eval_count"), "completion_tokens": payload.get("eval_count"), "wall_seconds": round(time.perf_counter() - started, 1), "done_reason": payload.get("done_reason"), "watchdog": watchdog.record()}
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


def author(*, endpoint: str, model: str, attempts: int, repairs: int, seed: int, temperature: float, deployment: str, evidence: str, log_dir: Path, num_ctx: int, num_predict: int, timeout: float, mode: str = "module", hint: str = "gap", no_numpy: bool = False, fresh_fixture: bool = True, tag: str = "", stop_at_first_pass: bool = False, toolkit: str = "none") -> dict[str, Any]:
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + (f"-{tag}" if tag else "")
    fixture = library_qc.build_fixture()
    registry = vrp_library.load_registry()
    allowed = library_qc.ALLOWED_MODULES - ({"numpy", "numpy.random"} if no_numpy else set())
    config = {"mode": mode, "hint": hint, "no_numpy": no_numpy, "toolkit": toolkit, "fresh_fixture": fresh_fixture, "attempts": attempts, "repairs": repairs, "seed": seed, "temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict}
    session: dict[str, Any] = {"schema_id": "algofinder.vrp-library-author", "schema_version": "2", "started": stamp, "model": model, "endpoint": endpoint, "config": config, "thermal_policy": thermal.ThermalPolicy().to_mapping(), "system_prompt": SYSTEM_PROMPT, "attempts": [], "outcome": None, "passes": []}
    system = SYSTEM_PROMPT
    schema = SKELETON_SCHEMA if mode in ("skeleton", "step") else PROPOSAL_SCHEMA
    rounds_total = 0
    for attempt in range(1, attempts + 1):
        if fresh_fixture:
            fixture = library_qc.build_fixture(seed=library_qc.FIXTURE_SEED + 1000 * (seed % 1000 + attempt))
        feedback: str | None = None
        record: dict[str, Any] = {"attempt": attempt, "fixture_seed": fixture.seed, "rounds": []}
        session["attempts"].append(record)
        for round_index in range(repairs + 1):
            user = build_prompt(deployment=deployment, evidence=evidence, feedback=feedback, mode=mode, hint=hint, no_numpy=no_numpy, toolkit=toolkit)
            thermal_before = thermal.guard(f"model call a{attempt} r{round_index}", log=lambda m: print(m, flush=True))
            try:
                proposal, usage = ollama_propose(endpoint=endpoint, model=model, system=system, user=user, seed=seed + 100 * attempt + round_index, temperature=temperature, num_ctx=num_ctx, num_predict=num_predict, timeout=timeout, schema=schema)
            except AuthorError as exc:
                record["rounds"].append({"round": round_index, "error": str(exc), "prompt": user})
                rounds_total += 1
                break
            rounds_total += 1
            thermal_after = thermal.cooldown(f"model call a{attempt} r{round_index}", work_seconds=float(usage.get("wall_seconds") or 0.0), log=lambda m: print(m, flush=True))
            op_id = _sanitize_id(proposal.get("operator_id", ""))
            if op_id in registry["items"] or op_id == "ejection_chain_ref":
                op_id = _sanitize_id(f"{op_id}_{tag or stamp[9:15]}_{attempt}")
                if op_id in registry["items"]:
                    op_id = _sanitize_id(f"{op_id}_r{round_index}")
            stripped: list[str] = []
            if mode in ("skeleton", "step"):
                source_aligned, stripped = assemble_skeleton(operator_id=op_id, summary=str(proposal.get("summary", "")), claims=list(proposal.get("claims", [])), code=str(proposal.get("code", "")), toolkit=toolkit, step=(mode == "step"))
                source = source_aligned
            else:
                source = _strip_fences(proposal.get("source", ""))
                # The model's CONTRACT id must equal the file name; align it rather than
                # rejecting for a naming slip, and record that we did.
                source_aligned = re.sub(r'"id":\s*"[^"]*"', f'"id": "{op_id}"', source, count=1)
            path = vrp_library.operator_path(op_id)
            path.write_text(source_aligned, encoding="utf-8")
            report = library_qc.run_ladder(op_id, fixture=fixture, allowed_modules=allowed).to_mapping()
            round_record = {"round": round_index, "operator_id": op_id, "proposal": {k: v for k, v in proposal.items() if k not in ("source", "code")}, "usage": usage, "qc": report, "id_aligned": source_aligned != source, "stripped_lines": stripped, "prompt": user, "thermal": {"before": thermal_before, "after": thermal_after}}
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
                "provenance": {"kind": "model", "model": model, "declared": proposal.get("provenance"), "hint": hint, "mode": mode, "toolkit": toolkit, "date": stamp, "author_session": f"author-{stamp}", "attempt": attempt, "round": round_index,
                               "note": "mechanism described to the model (recipe hint); not invention or recall" if hint == "recipe" else None},
                "claims": proposal.get("claims"),
                "qc": report,
                "history": [{"date": stamp, "event": "authored", "state": "queued" if report["ok"] else "rejected", "failed_stage": report.get("failed_stage")}],
            }
            registry["items"][op_id] = item
            vrp_library.save_registry(registry)
            if report["ok"]:
                session["passes"].append({"operator_id": op_id, "attempt": attempt, "round": round_index})
                (log_dir / f"author-{stamp}.json").write_text(json.dumps(session, indent=1) + "\n", encoding="utf-8")
                if stop_at_first_pass:
                    break
                break  # a pass ends the attempt; the next attempt samples afresh
            if round_index == repairs:
                break
            # Amendment A1 (2026-09-05): every ladder failure earns a repair
            # round, with the failing stage's detail fed back verbatim; the
            # ladder, not the model, still decides.
            feedback = _feedback_from_report(report)
        if session["passes"] and stop_at_first_pass:
            break
    passes = session["passes"]
    session["outcome"] = {
        "operator_id": passes[0]["operator_id"] if passes else None,
        "state": "queued" if passes else "void",
        "passes": len(passes), "attempts": attempts, "rounds": rounds_total,
        "pass_rate_per_attempt": round(len(passes) / attempts, 3), "pass_rate_per_round": round(len(passes) / max(1, rounds_total), 3),
        "reason": None if passes else "no attempt passed the ladder",
    }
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
    parser.add_argument("--num-predict", type=int, default=2500, help="capped 2026-09-05: the passing round used 1044 tokens, the crashing ones > 2300; shorter calls also cut the CPU peak")
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--deployment-file", type=Path, default=None)
    parser.add_argument("--evidence-file", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=Path("public/results/loop1"))
    parser.add_argument("--print-prompt", action="store_true")
    parser.add_argument("--mode", choices=("module", "skeleton", "step"), default="module", help="step (A6): harness owns the emptying loop, model writes place_customer")
    parser.add_argument("--hint", choices=("gap", "recipe"), default="gap")
    parser.add_argument("--no-numpy", action="store_true")
    parser.add_argument("--fixed-fixture", action="store_true", help="reuse one fixture for every attempt (pre-A4 behaviour)")
    parser.add_argument("--tag", default="")
    parser.add_argument("--stop-at-first-pass", action="store_true")
    parser.add_argument("--toolkit", choices=("none", "basic", "full"), default="none", help="A5: verified primitives in the skeleton header; full adds eject_to_fit")
    args = parser.parse_args(argv)
    deployment = args.deployment_file.read_text() if args.deployment_file else DEFAULT_DEPLOYMENT
    evidence = args.evidence_file.read_text() if args.evidence_file else DEFAULT_EVIDENCE
    if args.print_prompt:
        print(SYSTEM_PROMPT); print(build_prompt(deployment=deployment, evidence=evidence, mode=args.mode, hint=args.hint, no_numpy=args.no_numpy, toolkit=args.toolkit)); return
    session = author(endpoint=args.endpoint, model=args.model, attempts=args.attempts, repairs=args.repairs, seed=args.seed, temperature=args.temperature, deployment=deployment, evidence=evidence, log_dir=args.log_dir, num_ctx=args.num_ctx, num_predict=args.num_predict, timeout=args.timeout, mode=args.mode, hint=args.hint, no_numpy=args.no_numpy, fresh_fixture=not args.fixed_fixture, tag=args.tag, stop_at_first_pass=args.stop_at_first_pass, toolkit=args.toolkit)
    print(json.dumps(session["outcome"], indent=1))
    for attempt in session["attempts"]:
        for r in attempt["rounds"]:
            if "error" in r:
                print(f"attempt {attempt['attempt']} round {r['round']}: ERROR {r['error'][:200]}")
            else:
                print(f"attempt {attempt['attempt']} round {r['round']}: {r['operator_id']} -> {'PASS' if r['qc']['ok'] else 'fail at ' + str(r['qc']['failed_stage'])} ({r['usage']['wall_seconds']} s, {r['usage']['completion_tokens']} tok)")


if __name__ == "__main__":
    main()
