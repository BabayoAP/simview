# Jobs

Long work runs in the background while you keep using SimView.

- **Sweep…** runs the open scene many times (Monte Carlo): set the duration, trials, and a
  value or distribution per parameter (blank keeps the scene's value). Your
  [Faults & Variations](robustness) entries can be included.
- **Suite…** runs a scenario test suite (`.toml`) and writes a JUnit file and an HTML report.
- *Jobs → Run Scene in Background…* runs one long headless simulation.

Each row shows progress and time left. **Cancel** stops a job within two seconds. **Re-run**
starts it again. If SimView closes unexpectedly, unfinished jobs are marked *Interrupted*;
**Resume** continues a sweep from the trials it already finished. When a job finishes,
**Open Results** appears in the status bar. [All help](index)
