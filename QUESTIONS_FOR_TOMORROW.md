# Questions for tomorrow (2026-12-02)

From the overnight session on 2026-12-01. The previous round (2026-11-23, 15 questions) was
answered in D-137; it is in git history.

**State:** M1–M12 are all merged into `main` and CI is green on every OS. The last open item,
the Mac NF-02/NF-03 rerun, is done: every NF target passes on the reference Mac (NF-02 39.0x,
NF-03 11.9x, NF-05 1.06 s, NF-07 839 MB over a full 10-minute run). Tonight's changes are on branch
`m12-followups` (pushed, not merged): the benchmark results, a test that failed without the `rl`
extra, a git hygiene fix in run manifests (D-147), the PRD 1.6 draft and backlog B-12–B-16.
678 tests pass, lint clean, no known vulnerable dependencies.

Short answers are fine. Each has a default that will be used if you say "defaults".

## Product scope

1. **What gets built after M12?** Nothing is approved to build next. *Default: M13 = SR-01 + SR-02
   (domain randomization, fault injection). They make the M12 suites much stronger (GPS outage,
   rotor loss in the hero suite) with no new dependencies.* Other candidates: ST-04/ST-05
   (coverage map, falsification), PE-01–PE-03 (policy evaluation), RP-03/RP-04 (bundles, review
   notes), or the 1.6 draft items below.
2. **PRD 1.6 draft, §5.18 Operations, missions and CI (MO-01–MO-06): approve as written?** All
   `[v1]`, no new dependencies: Markdown CI summaries + example workflow (MO-01), a performance
   regression gate for `nf_bench.py` (MO-02), `simview runs prune` (MO-03), a quadrotor battery
   model (MO-04), dragging route waypoints in the viewport (MO-05), UC-2 mission metrics (MO-06).
   *Default: approve, keep out of MVP; build MO-02 alongside the next milestone since NF-03 has only
   ~19% headroom.*
3. **Backlog B-12–B-16** (MCAP/Rerun export, keyboard teleop, shareable web replay, notebook
   viewer, imitation learning): promote any? B-12 and B-15 need an optional extra (a new
   dependency). *Default: none yet; B-14 (web replay) is the best portfolio candidate.*

## Technical

4. **Untracked `uv.lock`** in the repo root, not in `.gitignore`. *Default: add it to `.gitignore`;
   CI and the README install with pip, so a lock file only one tool reads would drift.*
5. **NF targets are judged on the reference Mac only;** the Windows box (NF-02 9.5x, NF-03 3.8x)
   is informational. *Default: yes.*
6. **If a later milestone drops NF-03 below 10x** (more drones, more logged channels), block the
   milestone or document the gap? *Default: block, fix in the same milestone.*

## Process

7. **Merging `m12-followups`:** *Default: I open a PR to `main` and you merge it, as with #1–#6.*
