"""GhostRigger-focused MDL introspection tools.

These helpers are intentionally usable in two modes:

* direct Python calls from scripts/tests, returning plain dictionaries; and
* MCP tool handlers registered through ``kotormcp.tools``.

They compare two model-loading paths against the same local game resources:

* raw PyKotor ``read_mdl`` output; and
* GhostRigger's ``src.core.kotor_loader.load_model_from_bytes`` pipeline.

No files in PyKotor or GhostRigger are modified here.  GhostRigger's
in-memory PyKotor MDL fixes are imported and applied before either path loads
MDL/MDX bytes so K2 parsing matches the app.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

from mcp import types
from pykotor.extract.installation import SearchLocation
from pykotor.resource.formats.mdl.mdl_auto import read_mdl
from pykotor.resource.formats.mdl.mdl_data import MDLNodeType
from pykotor.resource.formats.tpc.tpc_auto import read_tpc
from pykotor.resource.type import ResourceType

from kotormcp.state import load_installation, resolve_game
from kotormcp.utils.formatting import json_content


GHOSTRIGGER_ROOT = Path(r"C:\Users\NewAdmin\Documents\GDeveloper\Workspaces\Kotor-3D-Model-Converter")
PYKOTOR_SRC = Path(r"C:\Users\NewAdmin\Documents\GDeveloper\Workspaces\PyKotor\Libraries\PyKotor\src")
UTILITY_SRC = Path(r"C:\Users\NewAdmin\Documents\GDeveloper\Workspaces\PyKotor\Libraries\Utility\src")

for _path in (str(GHOSTRIGGER_ROOT), str(PYKOTOR_SRC), str(UTILITY_SRC)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

try:
    from src.core.pykotor_mdl_io_fix import ensure_pykotor_mdl_binary_fixes
except Exception:  # pragma: no cover - direct import should work in GhostRigger workspace
    def ensure_pykotor_mdl_binary_fixes() -> None:
        return None

try:
    from src.core.render_constants import is_inner_geometry_name
except Exception:  # pragma: no cover - fallback for standalone KotorMCP use
    _INNER = (
        "eye", "lid", "teeth", "tooth", "gum", "jaw", "tongue",
        "teethu", "teethl", "eyeball", "cornea", "iris", "pupil",
        "gumskin", "tonguemesh", "jawskin", "eyelid", "teetha", "teethb",
    )

    def is_inner_geometry_name(name: str) -> bool:
        return any(part in (name or "").lower() for part in _INNER)


_NODE_TYPE_NAMES = {
    int(MDLNodeType.DUMMY): "dummy",
    int(MDLNodeType.TRIMESH): "trimesh",
    int(MDLNodeType.DANGLYMESH): "dangly",
    int(MDLNodeType.LIGHT): "light",
    int(MDLNodeType.EMITTER): "emitter",
    int(MDLNodeType.REFERENCE): "reference",
    int(MDLNodeType.PATCH): "patch",
    int(MDLNodeType.AABB): "aabb",
    int(MDLNodeType.SKIN): "skin",
    int(MDLNodeType.CAMERA): "camera",
    int(MDLNodeType.BINARY): "binary",
    int(MDLNodeType.SABER): "saber",
}

_CLASSIFICATION_NAMES = {
    0: "effect",
    1: "effects",
    2: "tile",
    4: "character",
    8: "door",
    16: "lightsaber",
    32: "placeable",
    64: "flyer",
}


def _game_obj(game: str):
    resolved = resolve_game(game)
    if resolved is None:
        msg = "game must be 'k1' or 'k2'"
        raise ValueError(msg)
    return resolved


def _installation(game: str):
    return load_installation(_game_obj(game))


def _resource_pair(game: str, resref: str):
    installation = _installation(game)
    mdl = installation.resource(resref, ResourceType.MDL)
    if mdl is None:
        msg = f"{resref}.mdl not found for {game}"
        raise ValueError(msg)
    mdx = installation.resource(resref, ResourceType.MDX)
    return installation, mdl, mdx


def _source_label(path: Any) -> str:
    text = str(path).lower()
    if "\\override\\" in text or "/override/" in text:
        return "override"
    if "\\modules\\" in text or "/modules/" in text:
        return "modules"
    if "\\data\\" in text or "/data/" in text or text.endswith(".bif"):
        return "chitin"
    if text.endswith(".erf") or text.endswith(".rim") or text.endswith(".mod"):
        return "capsule"
    return "file"


def _vector(value: Any, size: int = 3, default: float = 0.0) -> list[float]:
    if value is None:
        return [default] * size
    names = ("x", "y", "z", "w")
    out: list[float] = []
    for i in range(size):
        try:
            item = getattr(value, names[i])
        except Exception:
            try:
                item = value[i]
            except Exception:
                item = default
        try:
            out.append(float(item))
        except Exception:
            out.append(default)
    return out


def _tuple3(value: Any) -> tuple[float, float, float]:
    vec = _vector(value, 3)
    return (vec[0], vec[1], vec[2])


def _quat_rotate(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z, w = q
    vx, vy, vz = v
    # q * v * q^-1, expanded for speed and to avoid importing GhostRigger internals.
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def _bbox(points: list[tuple[float, float, float]]) -> dict[str, list[float]]:
    if not points:
        return {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]}
    return {
        "min": [min(p[i] for p in points) for i in range(3)],
        "max": [max(p[i] for p in points) for i in range(3)],
    }


def _model_type(raw_model: Any) -> int:
    try:
        return int(getattr(raw_model, "classification", 0))
    except Exception:
        return 0


def _classification(raw_model: Any) -> str:
    mt = _model_type(raw_model)
    return _CLASSIFICATION_NAMES.get(mt, str(getattr(raw_model, "classification", "unknown")).lower())


def _raw_bone_map(node: Any, id_to_node: dict[int, Any]) -> list[str]:
    skin = getattr(node, "skin", None)
    if skin is None:
        return []
    out: list[str] = []
    for raw in list(getattr(skin, "bone_indices", None) or []):
        try:
            idx = int(raw)
        except Exception:
            out.append("")
            continue
        if idx < 0 or idx == 0xFFFF:
            out.append("")
            continue
        out.append(getattr(id_to_node.get(idx), "name", "") or "")
    if any(out):
        _extend_bone_map_from_bonemap(out, skin, id_to_node)
        return out
    for raw in list(getattr(skin, "bonemap", None) or []):
        try:
            idx = int(raw)
        except Exception:
            out.append("")
            continue
        if idx < 0 or idx == 0xFFFF:
            out.append("")
            continue
        out.append(getattr(id_to_node.get(idx), "name", "") or "")
    _extend_bone_map_from_bonemap(out, skin, id_to_node)
    return out


def _extend_bone_map_from_bonemap(out: list[str], skin: Any, id_to_node: dict[int, Any]) -> None:
    """Extend raw bone_map for vertex palette slots beyond bone_indices[0..15]."""
    try:
        max_vertex_idx = -1
        for bv in (getattr(skin, "vertex_bones", None) or []):
            for j in range(4):
                try:
                    raw_idx = float(bv.vertex_indices[j])
                except (TypeError, ValueError, IndexError):
                    continue
                if math.isfinite(raw_idx):
                    max_vertex_idx = max(max_vertex_idx, int(raw_idx))
        bonemap = list(getattr(skin, "bonemap", None) or [])
        if max_vertex_idx < len(out) or not bonemap:
            return
        for slot in range(len(out), max_vertex_idx + 1):
            name = ""
            if slot < len(bonemap):
                try:
                    nid = int(bonemap[slot])
                except (TypeError, ValueError):
                    nid = -1
                if nid >= 0 and nid != 0xFFFF:
                    name = getattr(id_to_node.get(nid), "name", "") or ""
            out.append(name)
    except Exception:
        return


def _raw_node_summary(node: Any, parent: str | None, id_to_node: dict[int, Any]) -> dict[str, Any]:
    mesh = getattr(node, "mesh", None)
    skin = getattr(node, "skin", None)
    # PyKotor stores skin geometry on node.mesh and skinning payload on node.skin.
    # Do not use ``skin or mesh`` here, or skin nodes report zero verts/faces.
    geom = mesh or skin
    bone_map = _raw_bone_map(node, id_to_node)
    node_type = _NODE_TYPE_NAMES.get(int(getattr(node, "node_type", 0) or 0), "unknown")
    return {
        "name": getattr(node, "name", ""),
        "type": node_type,
        "parent": parent,
        "position": _vector(getattr(node, "position", None), 3),
        "orientation": _vector(getattr(node, "orientation", None), 4),
        "vertex_count": len(getattr(geom, "vertex_positions", None) or []),
        "face_count": len(getattr(geom, "faces", None) or []),
        "texture": str(getattr(geom, "texture_1", "") or ""),
        "lightmap": str(getattr(geom, "texture_2", "") or ""),
        "render": bool(getattr(geom, "render", True)),
        "bone_map": bone_map,
        "bone_map_count": len(bone_map),
        "has_skin_data": bool(getattr(skin, "vertex_bones", None)),
        "children": [getattr(child, "name", "") for child in (getattr(node, "children", None) or [])],
    }


def _raw_model_summary(game: str, resref: str, raw_model: Any, source_path: Any) -> dict[str, Any]:
    nodes_raw = list(raw_model.all_nodes())
    id_to_node = {int(getattr(node, "node_id", -1)): node for node in nodes_raw}
    parent_by_child: dict[int, str | None] = {}
    for node in nodes_raw:
        for child in getattr(node, "children", None) or []:
            parent_by_child[id(child)] = getattr(node, "name", None)
    nodes = [_raw_node_summary(node, parent_by_child.get(id(node)), id_to_node) for node in nodes_raw]
    textures = sorted(
        {
            tex
            for item in nodes
            for tex in (item["texture"], item["lightmap"])
            if tex and tex.lower() not in {"null", "none"}
        },
        key=str.lower,
    )
    return {
        "resref": resref,
        "game": _game_obj(game).name,
        "source": _source_label(source_path),
        "source_path": str(source_path),
        "classification": _classification(raw_model),
        "supermodel": str(getattr(raw_model, "supermodel", "") or "NULL"),
        "model_type": _model_type(raw_model),
        "node_count": len(nodes),
        "nodes": nodes,
        "textures_referenced": textures,
        "skin_nodes": [n["name"] for n in nodes if n["type"] == "skin"],
        "inner_geo_nodes": [n["name"] for n in nodes if is_inner_geometry_name(n["name"])],
    }


def inspect_mdl(game: str, resref: str) -> dict[str, Any]:
    """Load MDL+MDX via raw PyKotor and return a structured node-tree summary."""
    ensure_pykotor_mdl_binary_fixes()
    _, mdl, mdx = _resource_pair(game, resref)
    raw_model = read_mdl(mdl.data, source_ext=mdx.data if mdx is not None else None)
    return _raw_model_summary(game, resref, raw_model, mdl.filepath)


def _gr_node_type(node: Any) -> str:
    if bool(getattr(node, "is_skin", False)):
        return "skin"
    if bool(getattr(node, "is_aabb", False)):
        return "aabb"
    if bool(getattr(node, "is_dangly", False)):
        return "dangly"
    if bool(getattr(node, "is_saber", False)):
        return "saber"
    if bool(getattr(node, "is_light", False)):
        return "light"
    if bool(getattr(node, "is_emitter", False)):
        return "emitter"
    if bool(getattr(node, "is_mesh", False)) or getattr(node, "vertices", None):
        return "trimesh"
    return "dummy"


def _gr_node_summary(node: Any) -> dict[str, Any]:
    try:
        world_pos, _world_rot = node.world_transform()
    except Exception:
        world_pos = (0.0, 0.0, 0.0)
    bone_map = list(getattr(node, "bone_map", None) or [])
    return {
        "name": getattr(node, "name", ""),
        "type": _gr_node_type(node),
        "parent": getattr(getattr(node, "parent", None), "name", None),
        "position": list(_tuple3(getattr(node, "position", (0.0, 0.0, 0.0)))),
        "orientation": list(_vector(getattr(node, "rotation", None), 4, 0.0)),
        "world_position": list(_tuple3(world_pos)),
        "vertex_space": int(getattr(node, "vertex_space", 0) or 0),
        "vertex_count": len(getattr(node, "vertices", None) or []),
        "face_count": len(getattr(node, "faces", None) or []),
        "texture": str(getattr(node, "texture", "") or ""),
        "lightmap": str(getattr(node, "lightmap", "") or ""),
        "render": bool(getattr(node, "render", True)),
        "bone_map": bone_map,
        "bone_map_count": len(bone_map),
        "has_skin_data": bool(getattr(node, "skin_data", None)),
        "children": [getattr(child, "name", "") for child in (getattr(node, "children", None) or [])],
    }


def inspect_mdl_ghostrigger(game: str, resref: str) -> dict[str, Any]:
    """Load MDL+MDX through GhostRigger's loader and return the same summary shape."""
    ensure_pykotor_mdl_binary_fixes()
    _, mdl, mdx = _resource_pair(game, resref)
    from src.core.kotor_loader import load_model_from_bytes

    model = load_model_from_bytes(mdl.data, mdx.data if mdx is not None else b"")
    if model is None:
        msg = f"GhostRigger failed to load {resref}.mdl"
        raise ValueError(msg)

    nodes = [_gr_node_summary(node) for node in model.all_nodes()]
    textures = sorted(
        {
            tex
            for item in nodes
            for tex in (item["texture"], item["lightmap"])
            if tex and tex.lower() not in {"null", "none"}
        },
        key=str.lower,
    )
    return {
        "resref": resref,
        "game": _game_obj(game).name,
        "source": _source_label(mdl.filepath),
        "source_path": str(mdl.filepath),
        "classification": str(getattr(model, "classification", "unknown") or "unknown"),
        "supermodel": str(getattr(model, "supermodel", "") or "NULL"),
        "model_type": int(getattr(model, "model_type", 0) or 0),
        "node_count": len(nodes),
        "nodes": nodes,
        "textures_referenced": textures,
        "skin_nodes": [n["name"] for n in nodes if n["type"] == "skin"],
        "inner_geo_nodes": [n["name"] for n in nodes if is_inner_geometry_name(n["name"])],
    }


def _close_vec(a: list[float], b: list[float], eps: float = 0.001) -> bool:
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= eps for x, y in zip(a, b, strict=False))


def _close_quat(a: list[float], b: list[float], eps: float = 0.001) -> bool:
    """Quaternion equality with q/-q sign equivalence."""
    if len(a) != len(b):
        return False
    direct = all(abs(float(x) - float(y)) <= eps for x, y in zip(a, b, strict=False))
    negated = all(abs(float(x) + float(y)) <= eps for x, y in zip(a, b, strict=False))
    return direct or negated


def _add_discrepancy(out: list[dict[str, Any]], node: str, field: str, pykotor: Any, ghostrigger: Any, severity: str) -> None:
    out.append(
        {
            "node": node,
            "field": field,
            "pykotor": pykotor,
            "ghostrigger": ghostrigger,
            "severity": severity,
        }
    )


def _norm_tex(value: Any) -> str:
    text = str(value or "").strip().lower()
    return "" if text in {"null", "none"} else text


def compare_model_pipelines(game: str, resref: str) -> dict[str, Any]:
    """Compare raw PyKotor and GhostRigger summaries for one model."""
    raw = inspect_mdl(game, resref)
    gr = inspect_mdl_ghostrigger(game, resref)
    raw_nodes = {n["name"].lower(): n for n in raw["nodes"]}
    gr_nodes = {n["name"].lower(): n for n in gr["nodes"]}
    missing = sorted(set(raw_nodes) - set(gr_nodes))
    extra = sorted(set(gr_nodes) - set(raw_nodes))
    discrepancies: list[dict[str, Any]] = []

    for key in sorted(set(raw_nodes) & set(gr_nodes)):
        rn = raw_nodes[key]
        gn = gr_nodes[key]
        label = rn["name"]
        for field in ("vertex_count", "face_count", "bone_map_count"):
            if rn.get(field) != gn.get(field):
                _add_discrepancy(discrepancies, label, field, rn.get(field), gn.get(field), "HIGH")
        for field in ("texture", "lightmap"):
            if _norm_tex(rn.get(field)) != _norm_tex(gn.get(field)):
                _add_discrepancy(discrepancies, label, field, rn.get(field), gn.get(field), "MEDIUM")
        if rn.get("bone_map") != gn.get("bone_map"):
            _add_discrepancy(discrepancies, label, "bone_map", rn.get("bone_map"), gn.get("bone_map"), "HIGH")
        if not _close_vec(rn.get("position", []), gn.get("position", [])):
            _add_discrepancy(discrepancies, label, "position", rn.get("position"), gn.get("position"), "HIGH")
        if not _close_quat(rn.get("orientation", []), gn.get("orientation", [])):
            _add_discrepancy(discrepancies, label, "orientation", rn.get("orientation"), gn.get("orientation"), "MEDIUM")

    texture_resolution = validate_textures(game, resref)["textures"]
    match = not (missing or extra or discrepancies)
    return {
        "resref": resref,
        "game": _game_obj(game).name,
        "match": match,
        "node_count_pykotor": raw["node_count"],
        "node_count_ghostrigger": gr["node_count"],
        "discrepancies": discrepancies,
        "missing_in_ghostrigger": [raw_nodes[k]["name"] for k in missing],
        "extra_in_ghostrigger": [gr_nodes[k]["name"] for k in extra],
        "texture_resolution": texture_resolution,
    }


def _texture_info(installation: Any, tex_name: str) -> dict[str, Any]:
    texture_order = [
        SearchLocation.OVERRIDE,
        SearchLocation.TEXTURES_TPA,
        SearchLocation.TEXTURES_TPB,
        SearchLocation.TEXTURES_TPC,
        SearchLocation.TEXTURES_GUI,
        SearchLocation.CHITIN,
    ]
    result = installation.resource(tex_name, ResourceType.TPC, order=texture_order)
    fmt = "TPC"
    if result is None:
        result = installation.resource(tex_name, ResourceType.TGA, order=texture_order)
        fmt = "TGA"
    if result is None:
        return {
            "found": False,
            "source": None,
            "format": None,
            "encoding": None,
            "width": None,
            "height": None,
            "data_size": 0,
            "has_txi": False,
            "loadable": False,
        }

    payload = {
        "found": True,
        "source": _source_label(result.filepath),
        "format": fmt,
        "encoding": fmt,
        "width": None,
        "height": None,
        "data_size": len(result.data),
        "has_txi": False,
        "loadable": True,
    }
    if fmt == "TPC":
        try:
            tpc = read_tpc(result.data)
            width, height = tpc.dimensions()
            tpc_format = tpc.format()
            payload.update(
                {
                    "encoding": getattr(tpc_format, "name", str(tpc_format)),
                    "width": int(width),
                    "height": int(height),
                    "has_txi": bool(getattr(tpc, "txi", "")),
                }
            )
            try:
                tpc.decode()
            except Exception:
                payload["loadable"] = False
        except Exception:
            payload["loadable"] = False
    return payload


def validate_textures(game: str, resref: str) -> dict[str, Any]:
    """Resolve and parse every texture referenced by a model."""
    installation = _installation(game)
    model = inspect_mdl(game, resref)
    textures = {name: _texture_info(installation, name) for name in model["textures_referenced"]}
    return {
        "resref": resref,
        "game": _game_obj(game).name,
        "textures": textures,
        "all_found": all(info["found"] for info in textures.values()),
        "all_loadable": all(info["loadable"] for info in textures.values()),
    }


def inspect_skinning(game: str, resref: str) -> dict[str, Any]:
    """Deep skin-node validation through GhostRigger's loader."""
    model = inspect_mdl_ghostrigger(game, resref)
    _, mdl, mdx = _resource_pair(game, resref)
    from src.core.kotor_loader import load_model_from_bytes

    gr_model = load_model_from_bytes(mdl.data, mdx.data if mdx is not None else b"")
    if gr_model is None:
        msg = f"GhostRigger failed to load {resref}.mdl"
        raise ValueError(msg)

    skin_nodes: list[dict[str, Any]] = []
    for node in gr_model.all_nodes():
        if not getattr(node, "is_skin", False):
            continue
        verts = [tuple(map(float, v)) for v in (getattr(node, "vertices", None) or [])]
        try:
            wp, wr = node.world_transform()
            world_pos = _tuple3(wp)
            world_rot = tuple(_vector(wr, 4))
        except Exception:
            world_pos = (0.0, 0.0, 0.0)
            world_rot = (0.0, 0.0, 0.0, 1.0)
        world_verts = []
        for v in verts:
            if int(getattr(node, "vertex_space", 0) or 0) == 1:
                world_verts.append(v)
            else:
                rv = _quat_rotate(world_rot, v)
                world_verts.append((rv[0] + world_pos[0], rv[1] + world_pos[1], rv[2] + world_pos[2]))

        sums: list[float] = []
        max_influences = 0
        zero_weight = 0
        oob = 0
        bone_map = list(getattr(node, "bone_map", None) or [])
        for skin_data in getattr(node, "skin_data", None) or []:
            influences = list(getattr(skin_data, "influences", None) or [])
            max_influences = max(max_influences, len(influences))
            total = sum(float(getattr(infl, "weight", 0.0) or 0.0) for infl in influences)
            sums.append(total)
            if total <= 1e-6:
                zero_weight += 1
            for infl in influences:
                idx = int(getattr(infl, "bone_index", -1))
                if idx < 0 or idx >= len(bone_map):
                    oob += 1

        if not sums:
            sums = [0.0]

        skin_nodes.append(
            {
                "name": getattr(node, "name", ""),
                "vertex_count": len(verts),
                "bone_map": bone_map,
                "bone_map_count": len(bone_map),
                "max_influences_per_vertex": max_influences,
                "weight_sum_range": [min(sums), max(sums)],
                "out_of_range_indices": oob,
                "vertices_with_zero_weight": zero_weight,
                "position": list(_tuple3(getattr(node, "position", (0.0, 0.0, 0.0)))),
                "world_position": list(world_pos),
                "vertex_bbox": _bbox(verts),
                "world_vertex_bbox": _bbox(world_verts),
            }
        )

    return {"resref": resref, "game": model["game"], "skin_nodes": skin_nodes}


def get_tools() -> list[types.Tool]:
    """Return MCP tool definitions for GhostRigger development workflows."""
    schema = {
        "type": "object",
        "properties": {
            "game": {"type": "string", "description": "Game alias: k1 or k2"},
            "resref": {"type": "string", "description": "Model resource reference"},
        },
        "required": ["game", "resref"],
    }
    return [
        types.Tool(
            name="inspect_mdl",
            description="Load an MDL/MDX pair through raw PyKotor and return a parsed node-tree summary.",
            inputSchema=schema,
        ),
        types.Tool(
            name="inspect_mdl_ghostrigger",
            description="Load an MDL/MDX pair through GhostRigger's pipeline and return a parsed node-tree summary.",
            inputSchema=schema,
        ),
        types.Tool(
            name="compare_model_pipelines",
            description="Compare raw PyKotor and GhostRigger model summaries and return a structured diff.",
            inputSchema=schema,
        ),
        types.Tool(
            name="validate_textures",
            description="Validate that all textures referenced by an MDL exist and can be parsed.",
            inputSchema=schema,
        ),
        types.Tool(
            name="inspect_skinning",
            description="Inspect skin nodes, bone maps, weights, and local/world bounding boxes.",
            inputSchema=schema,
        ),
    ]


async def handle_inspect_mdl(arguments: dict[str, Any]) -> types.CallToolResult:
    return json_content(inspect_mdl(str(arguments["game"]), str(arguments["resref"])))


async def handle_inspect_mdl_ghostrigger(arguments: dict[str, Any]) -> types.CallToolResult:
    return json_content(inspect_mdl_ghostrigger(str(arguments["game"]), str(arguments["resref"])))


async def handle_compare_model_pipelines(arguments: dict[str, Any]) -> types.CallToolResult:
    return json_content(compare_model_pipelines(str(arguments["game"]), str(arguments["resref"])))


async def handle_validate_textures(arguments: dict[str, Any]) -> types.CallToolResult:
    return json_content(validate_textures(str(arguments["game"]), str(arguments["resref"])))


async def handle_inspect_skinning(arguments: dict[str, Any]) -> types.CallToolResult:
    return json_content(inspect_skinning(str(arguments["game"]), str(arguments["resref"])))

