# Questions for tomorrow (round 3)

From the session on 2026-12-01. Round 2's answers ("approve it all, take the recommended paths,
pay as little as possible; target users are educational organizations, individuals and
engineering teams") are D-154.

**State:** M13 merged (PR #8). PRD 1.7 approved, with three new personas (independent engineer,
instructor, small team lead), IR-11 FMU import and IR-12 course assignments added.
**M14 (ease of use) is built** on `m14-ease-of-use`, awaiting your approval: autosave and crash
recovery, plot cursors / data tips / notes, other runs on the same plot, a Jobs panel for
background sweeps and suites (cancel, resume after a crash), F1 help everywhere, and a guided
first run. 739 tests + 19 GL tests pass, lint clean. Details: `docs/PROGRESS.md` (M14).

Short answers are fine. Each has a default that will be used if you say "defaults".

1. **Approve M14?** Worth 5 minutes in the app: open Drone Delivery (the guided tour card
   appears the first time), follow it, then try **M** on a plot and drag the two cursors, and
   start a *Sweep…* from the Jobs tab and cancel it. *Default: approve and merge.*
2. **M15 = IR-04 scene builder + IR-06 named configurations**, as planned? *Default: yes.*
3. **Education first?** Since schools are a target, IR-12 (course assignments + `simview grade`)
   could come right after M15, ahead of IR-03 (requirements matrix) and IR-01 (installers).
   But schools also need installers that campus IT can deploy, so my pick is **M16 = IR-01
   installers (PyInstaller, unsigned, free) + IR-12**, then IR-03, then IR-11 FMU.
   *Default: that order.*
4. **MO-02 live check** still needs a quiet Mac: two Safari/WebKit tabs were at ~90 % CPU each
   all session. Close busy browser tabs and run the three commands under M13 in PROGRESS (about
   5 minutes), or let me run them next time the machine is idle. *Default: I run it when idle.*
