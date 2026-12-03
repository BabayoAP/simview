"""The scene builder (IR-04): build a scene from the GUI and write it as a readable
`scene.py`. Nothing here imports Qt.

A `SceneSpec` is the content of a scene (entities, sensors, parameters, faults and
variations, a diagram). `write_scene` renders it between two marker comments in a file and
leaves everything outside them alone; `read_scene` gets the same spec back from the file."""

from simview.builder.catalog import Field, TypeInfo, entity_catalog, sensor_catalog
from simview.builder.codegen import BEGIN, END, BuilderError, read_scene, render, write_scene
from simview.builder.spec import EntitySpec, SceneSpec, SensorSpec

__all__ = [
    "BEGIN",
    "END",
    "BuilderError",
    "EntitySpec",
    "Field",
    "SceneSpec",
    "SensorSpec",
    "TypeInfo",
    "entity_catalog",
    "read_scene",
    "render",
    "sensor_catalog",
    "write_scene",
]
