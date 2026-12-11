"""JSON-schema tool definitions for the LLM. Twelve edit operations, plus the read-only describe.

`locate` is not here: it is a vision step built in the agent runner (Step 5), and it does not
count toward the twelve.
"""
from __future__ import annotations

AXIS = {"type": "string", "enum": ["x", "y", "z"]}
AXIS_OR_LONGEST = {"type": "string", "enum": ["x", "y", "z", "longest"]}
REGION = {
    "description": (
        "Where to apply the change. For a named part, call locate first and pass the region it "
        "returns: {\"kind\": \"located\", \"id\": N}. For the area the user picked, use "
        "{\"kind\": \"pick\", \"centre\": [...], \"radius\": r} as given. A box "
        "{\"kind\": \"box\", \"min\": [x, y, z], \"max\": [x, y, z]} in normalised "
        "coordinates (0 to 1 on each axis, y is up) is only for a height band across the whole "
        "model, such as the bottom 10% (min [0, 0, 0], max [1, 0.1, 1])."
    ),
    "oneOf": [
        {
            "type": "object",
            "properties": {"kind": {"const": "located"}, "id": {"type": "integer", "minimum": 1}},
            "required": ["kind", "id"],
        },
        {
            "type": "object",
            "properties": {
                "kind": {"const": "pick"},
                "centre": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "radius": {"type": "number", "minimum": 0.001, "maximum": 1},
            },
            "required": ["kind", "centre", "radius"],
        },
        {
            "type": "object",
            "properties": {
                "kind": {"const": "box"},
                "min": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "max": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            },
            "required": ["kind", "min", "max"],
        },
    ],
}

TOOLS = [
    {
        "name": "describe",
        "description": "Read-only. Report size in mm (y is up), face count, whether the mesh is "
                       "a closed solid (watertight), volume in cm3, its lowest y in mm, and a "
                       "symmetry score per axis. The current numbers are already in the system "
                       "message; call this only after a change, to check it.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "set_size_mm",
        "description": "Scale the model so one axis has the given size in mm. Height is axis y. "
                       "uniform true (the default) keeps the proportions, which is what \"make it "
                       "N mm tall\" means; uniform false stretches only that axis.",
        "input_schema": {
            "type": "object",
            "properties": {
                "axis": AXIS_OR_LONGEST,
                "size_mm": {"type": "number", "minimum": 1, "maximum": 5000},
                "uniform": {"type": "boolean", "default": True},
            },
            "required": ["axis", "size_mm"],
        },
    },
    {
        "name": "rotate",
        "description": "Rotate the model about one axis through its centre.",
        "input_schema": {
            "type": "object",
            "properties": {"axis": AXIS, "degrees": {"type": "number", "minimum": -360, "maximum": 360}},
            "required": ["axis", "degrees"],
        },
    },
    {
        "name": "drop_to_floor",
        "description": "Move the lowest point to y = 0 and centre the model on x and z.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "flatten_base",
        "description": "Cut everything below cut_mm above the lowest point and cap the cut flat, "
                       "so the model stands. Use only when asked to flatten the bottom or make it "
                       "stand; it makes the model shorter by cut_mm.",
        "input_schema": {
            "type": "object",
            "properties": {"cut_mm": {"type": "number", "minimum": 0.1, "maximum": 500}},
            "required": ["cut_mm"],
        },
    },
    {
        "name": "add_base",
        "description": "Add a plinth under the model's footprint. The base adds height_mm under "
                       "the model: a 50 mm model on a 3 mm base is 53 mm tall overall. The new "
                       "surface gets the colour if one is given, otherwise the model's bottom "
                       "colour.",
        "input_schema": {
            "type": "object",
            "properties": {
                "shape": {"enum": ["round", "square"]},
                "height_mm": {"type": "number", "minimum": 0.5, "maximum": 500},
                "margin_mm": {"type": "number", "minimum": 0, "maximum": 200, "default": 2},
                "colour": {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"},
            },
            "required": ["shape", "height_mm"],
        },
    },
    {
        "name": "smooth_region",
        "description": "Smooth the surface inside a region, with a soft edge. Typical: strength "
                       "0.5, iterations 10.",
        "input_schema": {
            "type": "object",
            "properties": {
                "region": REGION,
                "strength": {"type": "number", "minimum": 0, "maximum": 1},
                "iterations": {"type": "integer", "minimum": 1, "maximum": 50},
            },
            "required": ["region"],
        },
    },
    {
        "name": "scale_region",
        "description": "Make a region bigger or smaller than the rest, with a soft edge. Each "
                       "part of a located region (such as each wing) scales about its own centre. "
                       "\"A little smaller\" is about 0.85.",
        "input_schema": {
            "type": "object",
            "properties": {
                "region": REGION,
                "factor": {"type": "number", "minimum": 0.5, "maximum": 2},
            },
            "required": ["region", "factor"],
        },
    },
    {
        "name": "mirror",
        "description": "Make the model symmetric: keep one side and mirror it across the centre "
                       "plane of the given axis.",
        "input_schema": {
            "type": "object",
            "properties": {"axis": AXIS, "keep": {"enum": ["positive", "negative"]}},
            "required": ["axis", "keep"],
        },
    },
    {
        "name": "boolean_primitive",
        "description": "Add or subtract a sphere, box or cylinder. Cylinders use x as the diameter "
                       "and y as the height.",
        "input_schema": {
            "type": "object",
            "properties": {
                "op": {"enum": ["add", "subtract"]},
                "shape": {"enum": ["sphere", "box", "cylinder"]},
                "centre": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
                           "minItems": 3, "maxItems": 3,
                           "description": "Normalised bounding-box position, 0 to 1 on each axis."},
                "size_mm": {"type": "array", "items": {"type": "number", "minimum": 1, "maximum": 5000},
                            "minItems": 3, "maxItems": 3},
            },
            "required": ["op", "shape", "centre", "size_mm"],
        },
    },
    {
        "name": "simplify",
        "description": "Reduce the face count to at most target_faces (for example 100000 for "
                       "\"100k faces\"). The result stays a closed solid.",
        "input_schema": {
            "type": "object",
            "properties": {"target_faces": {"type": "integer", "minimum": 100, "maximum": 2000000}},
            "required": ["target_faces"],
        },
    },
    {
        "name": "repair",
        "description": "Make the model a closed solid (fill holes, fix winding). Use when asked "
                       "to repair it or to get it ready for printing.",
        "input_schema": {"type": "object", "properties": {}},
    },
]

EDIT_TOOL_COUNT = sum(1 for t in TOOLS if t["name"] != "describe")
