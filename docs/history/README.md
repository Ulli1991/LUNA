# History: dated plans, surveys and audits

These documents record what was measured, planned or found at a date. They
are kept for the reasoning and the numbers, not as a description of the code
today: where one disagrees with the code or with the live docs in `docs/`,
the code and the live docs win.

Their `file.py:line` citations point into the tree at the commit or date each
document names. They are not updated when the code moves, and some cite files
that have since been removed or renamed.

| file | written | what it is |
|---|---|---|
| `AUDIT_2026-09-16.md` | 2026-09-16 | the first full code audit and the fix log that followed it |
| `AUDIT_2026-09-26.md` | 2026-09-26 | the second audit (sink-stencil branch) |
| `GRAVITY_PLAN.md` | 2026-08-06 | the gravity speed/precision plan, phases 0-5, with that day's baselines |
| `PRECISION_SURVEY.md` | 2026-08-06 | precision in PM/N-body codes; the R1-R7 recommendations the gravity code cites |
| `INTEGRATOR_SURVEY.md` | 2026-08-06 | time integration for a pure-PM code (companion to the precision survey) |
| `SCALING_DESIGN.md` | 2026-07-30 | the 1 -> thousands of GPUs design and build schedule (blocks, HACC-style ownership) |
| `JUPITER.md` | 2026-08-06 | the JUPITER GH200 campaign plan and its CUDA quirk list |
| `RELEASE_ROADMAP.md` | 2026-07-31 | the community-release checklist from the three-way audit |
| `CODE_NOTES.md` | 2026-10-01 | measurements and fix stories moved out of docstrings and comments, by package |
