# Scene Builder

Build a scene from a list instead of writing code: **File → Scene Builder…** (or *Build a Scene*
on the start screen). The preview at the bottom is exactly the code that gets written.

1. **Add** an entity from the catalog (drones, wind, vehicles, boxes, spheres, cylinders). Toolbox
   entities show up here too, with their own options.
2. **Add sensor** attaches a GPS, IMU, lidar or seeker to the selected entity.
3. Set options in *Properties*. A blank box keeps the default, and only the options you change are
   written. A *Wind* entity can be linked to a drone in its `wind` list.
4. *Parameters* are the scene's tunable values (`scene.params.x`); they appear in the Inspector
   and in sweeps.
5. *Faults and variations* pulls in what you set in the [Faults & Variations](robustness) panel.
6. *Controller* connects a block diagram (`.svd`), see [Block Diagram](diagram).
7. **Save…** writes the file and opens it.

**Your own code is safe.** The builder owns one block between two marker comments. Anything above
or below it (controllers, helper functions, plots) is never touched, and reopening the scene
gets back exactly what you built. Edit inside the block by hand and the next save replaces it.
A scene written entirely by hand isn't opened for editing; start a new one instead.

If something would stop the file from running (a sensor rate that doesn't divide 1/dt, two
entities with the same name) the builder says so and doesn't save. [All help](index)
