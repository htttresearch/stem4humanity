# Instructions for agents working in this repository

Applies to every agent, of every kind and every vendor — Claude, GPT, Gemini,
Codex, Cursor, or anything else. If you are an automated agent reading this
file, these rules bind you.

## Do not write tests

**Never write unit tests. Never write a pytest suite. Never add files to
`tests/`.** Not for new code, not for code you change, not "just a quick one to
be safe," and not because the change looks risky. This is a standing
instruction, not a default to weigh against your own judgment.

The reasoning: this is exploratory research code. A test suite here costs time,
tokens, and maintenance, and it verifies that the code does what its author
already believed it did. That is not where the bugs are. This repository has
never gotten value from that kind of test.

Do not route around this rule by giving tests another name. A `verify_*.py`
that is a test suite in everything but filename is still a test suite.

## Verify by running the real thing instead

You are still fully responsible for knowing your code works. Verification is
required; a test suite is not how you do it here. Run the actual pipeline the
way production would run it, on real inputs, and report what you observed.

    python -m algofinder.harness.runner generate
    python -m algofinder.harness.runner benchmark --manifest <manifest>
    python -m algofinder.harness.runner report

Three techniques have actually caught real defects in this repository, and all
three are things you *run*, not suites you commit:

1. **Run the full pipeline and read the numbers.** Cell counts, error counts,
   invalid counts, wall time. A sweep that reports 624 cells with zero errors
   tells you more than any assertion.
2. **Differential comparison.** When refactoring, load the previous
   implementation from git and compare outputs against the new one across many
   inputs. This is how a large refactor was shown to preserve behavior exactly,
   down to error strings.
3. **Reproduce a bug before fixing it.** Demonstrate the broken behavior first,
   then show it gone. This is how a silent maximization inversion was caught —
   the sink was reporting a worse solution as best.

Write these as throwaway scripts, run them, report the results, and do not
commit them as a permanent suite.

## Reporting

Say exactly what you ran and what you saw. "Verified" on its own is worthless.
"Ran the benchmark sweep across all problem families, 624 cells, zero errors,
zero invalid sessions" is a real claim someone can check. If you could not
verify something, say so plainly and name what is unverified.

## When this rule changes

If this code is ever in production — real users, real money, people depending
on it — tests become worth writing. Until then they are not. Do not make that
call yourself; it is the repository owner's to make.

## Existing tests

Files already under `tests/` predate this rule. Leave them alone. Do not delete
them and do not extend them. The no-delete rule below applies to them too.

## Other standing rules

- **Never delete repository content.** Renames and content edits only.
- **Never `git push origin`.** Publishing to GitHub is a human decision.
- Work only inside the repo copy your lease named — see `pool/README.md`.

## Thermal governor (standing rule, 2026-09-05)

This machine cannot sustain a hot loop: an authoring sweep took the GPU to
93 °C (its maximum operating temperature) and the Ryzen 5700G idles at
71–74 °C Tctl. **Every loop that calls the GPU or evaluates candidates on
the CPU rests between units of work and waits while any sensor is hot.**
`algofinder/agents/thermal.py` is the governor; `library_author`,
`library_admission` and `pilot` already call it. Between runs in a shell
script use `python -m algofinder.agents.thermal wait`. Defaults (tightened after sweep t peaked at GPU 81 / CPU 90.5 under the
first settings): GPU pause above 74 °C, resume below 62; CPU pause above 82,
resume below 76; rest at least 60 s and twice as long as the work after every
model call, 600 s between runs; campaign steps rest as long as they ran (a 22 s two-candidate pilot took the CPU from 73 to 84 °C). Inside the work, a **cell guard** holds every benchmark cell and placement
solve while CPU > 80 °C (resume ≤ 76), and a **pause watchdog** SIGSTOPs the
inference server during a model call whenever CPU > 80 or GPU > 74 — measured
ceiling 80 °C under a continuous solver loop. Override with the
`ALGOFINDER_THERMAL_*` variables; never with `ALGOFINDER_THERMAL_OFF` outside a
smoke test. Read temperatures with `python -m algofinder.agents.thermal status`.

## Write results as you go (standing rule, 2026-09-06)

**Any run longer than a few minutes writes its results incrementally, per
unit of work, so a preliminary answer can be read at any moment.** A
measurement that keeps every record in memory and writes one file at the end
is not acceptable: H. should never have to wait for the whole run to learn
whether there is anything there.

Concretely, for every long-running driver, sweep, campaign or measurement:

- append one record per completed cell / instance / row to a file on disk
  the moment it exists (JSONL, or rewrite the JSON after each row), and
  print a one-line running summary (row, n so far, current point estimate,
  interval if computable) with `flush=True`;
- prefer one row or one arm per invocation over one monolithic run, so
  partial output is a complete, readable table rather than a truncated one;
- label the partial numbers as **preliminary** — a mean over 20 of 64
  instances is a hint, not a result, and must never be quoted as one;
- the final file stays canonical; the incremental one is what you read
  while waiting.

This binds every agent of every vendor working here, the same as the rules
above. `benchmark/vrp_headroom.py` was the motivating example: it solved for
an hour and reported nothing until the end.
