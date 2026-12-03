# Configurations

A configuration is a named set of parameter values, for example *heavy payload* or *winter*.
Pick one in the toolbar (the box next to the speed): the scene reloads with its values, and
the next run uses them. Parameters a configuration doesn't list keep the scene's own value.

- **Project → Configurations…** creates, edits, duplicates, renames and deletes them. Start a
  new one and add the parameters it changes.
- **Project → Compare Configurations…** shows them side by side; rows where they disagree are
  bold.
- They're saved in the project (Ctrl+S), and each run records the configuration it used in its
  manifest, so *Reproduce* uses the same one.
- From the command line: `simview run scene.py --headless --config winter`,
  `simview sweep scene.py ... --config winter` (a `--param` or `--grid` for the same name wins),
  and in a suite, `config = "winter"` on a scenario, or `configs = ["winter", "summer"]` to run
  it once per configuration and report each separately. A suite can also hold its own
  `[configs.winter]` tables. [All help](index)
