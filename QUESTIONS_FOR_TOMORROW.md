# Questions for tomorrow (2026-12-02, round 2)

From the session on 2026-12-01. The first round's answers (all defaults) are D-148.

**State:** PR #7 (M12 follow-ups) merged. **M13 (randomization + faults) is built** on
`m13-randomization-faults` (PR #8), awaiting your approval: domain randomization and fault
injection from scene files, suites, the command line, and a new *Faults & Variations* panel;
the UC-2 "GPS outage 10 s" example and a `faults.toml` suite (20/20 pass); the performance gate.
713 tests + 19 GL tests pass, lint clean. Details: `docs/PROGRESS.md` (M13 section).

Short answers are fine. Each has a default that will be used if you say "defaults".

## M13 review

1. **Approve M13?** Worth 5 minutes in the app: open the Drone Delivery template, open the
   *Faults & Variations* tab (right column, next to Workspace), add a GPS outage and a mass
   variation, press Apply, run, and plot `fault.gps_outage_d0_gps` with `d0_err`.
   *Default: approve and merge PR #8.*
2. **MO-02's live check needs a quiet Mac.** Two browser tabs were pinning both performance
   cores all session (NF-03 read 8.7–9.8x on an unchanged tree, 11.9–12.8x when quiet). Can you
   close busy apps and run the three commands in PROGRESS (about 5 minutes)? I also need the
   baseline file committed from a quiet run. *Default: you run it, or I run it next session if
   the machine is idle.*

## Direction: toward industry software (PRD 1.7 draft, §5.19)

3. **Approve the 1.7 draft (IR-01–IR-10)?** Installers, autosave and recovery, a requirements /
   verification matrix, a no-code scene builder, plot measurement tools, named configurations,
   a background job manager, unit-aware plots, in-app help + guided first run, an API
   stability policy. *Default: approve, all `[v1]`.*
4. **What should M14 be?** My pick, for the "ease of use" goal:
   **M14 = IR-02 (autosave) + IR-05 (plot measurements) + IR-07 (job manager) + IR-09 (help
   and guided first run)**: what a new user feels in the first hour, all with no new
   dependencies. Then **M15 = IR-04 scene builder + IR-06 configurations**, then IR-03, IR-01.
   *Default: that order.*
5. **Existing `[v1]` items that also make it easier to use** and could join M14: SC-06 editor
   autocomplete (Jedi), SC-07 debugger, DA-08 compare runs on one plot, BD-10 export a diagram to
   Python. *Default: add DA-08 to M14 (small, fits IR-05); the rest later.*
6. **Installers (IR-01)** need a packaging tool as a dev dependency (Briefcase or PyInstaller)
   and, for unsigned-warning-free installs, an Apple Developer account ($99/yr) and a Windows
   code-signing certificate. *Default: PyInstaller, unsigned builds first; signing when you
   decide on the accounts.*
7. **Who is the target user now?** The PRD's personas are individual engineers and
   researchers. "Industry software" suggests teams and companies (procurement, IT, training).
   *Default: keep the personas, add a "small engineering team" persona in 1.7, and leave
   NG5 (no cloud/accounts) as is; the self-hosted team server stays parked (B-21).*

## Backlog

8. **FMI/FMU (B-17)** is the most common way industry tools exchange models. It needs `fmpy`
   as an optional extra. Promote it to v1? *Default: yes as a `[v1]` optional extra after M15.*
