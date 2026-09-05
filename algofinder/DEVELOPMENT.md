
## 9. Loop 1 — the vocabulary loop, first experiment (2026-09-05)

Built on this branch: library operators as a genome kind (`solvers/vrp/library/`), the
quality-control ladder with its mutation audit (`agents/library_qc.py`, 12/12), the
authoring step (`agents/library_author.py`) and the with/without admission driver
(`agents/library_admission.py`). Pre-registered in `docs/prereg-loop1-vocabulary-c04.md`
with three amendments (fence stripping and repairs on any failure; exploration prior 0.25
for a new kind; a prompt leak of the reference's name, fixed).

Measured: the plumbing recovers the specialist's gain when the hand reference operator is
in the genome (4/4 fresh c04 instances drop a vehicle). The authoring step is **void for
both local models** — qwen2.5-coder:7b and qwen3.5:9b, 35 genuine rounds, none passed the
ladder; the closest reached the claims gate and reduced the route count on ≤ 6 % of calls.
Record: `public/results/loop1/README.md`. Admission never ran; its driver is smoke-tested.
Next step needs a stronger authoring model, which is a user decision.
