# Faults & Variations

Test how the system copes with the real world, without writing code.

- **Add Fault…**: GPS outage, sensor dropout, frozen reading, bias, noise burst, stuck
  actuator, rotor loss, command delay. Pick the target and the time window; times can be
  random (e.g. `uniform(5, 20)`).
- **Add Variation…**: randomize a parameter each run, e.g. mass `scale uniform(0.9, 1.1)`.
- **Apply** reloads the scene with your entries; **New Seed** draws new random values.
- *This run* lists what was drawn and when each fault was active; every fault logs
  `fault.<name>` so you can plot it.

Entries from the scene file are shown greyed. Your entries are saved with the project and
can be included in a background [sweep](jobs). [All help](index)
