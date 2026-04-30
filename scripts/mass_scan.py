"""Mass scan GhostRigger model pipeline parity against local game data.

This script runs the KotorMCP-Ghost tools directly, no MCP server required.
It compares raw PyKotor MDL parsing with GhostRigger's loader and records
pipeline mismatches, texture load failures, and skinning anomalies.

Default mode scans the prioritized rendering-risk set:
  * all c_* creatures in K1/K2
  * all p* player heads/bodies in K1
  * all n_* NPC/body models in K1
  * all ad_* head accessories in K1
  * explicit known regressions: m02aa_01a, 101perzc

Use --all to scan every discoverable MDL resref in both installs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(r"C:\Users\NewAdmin\Documents\GDeveloper\Workspaces")
KOTORMCP = ROOT / "KotorMCP"
GHOSTRIGGER = ROOT / "Kotor-3D-Model-Converter"
PYKOTOR_SRC = ROOT / "PyKotor" / "Libraries" / "PyKotor" / "src"
UTILITY_SRC = ROOT / "PyKotor" / "Libraries" / "Utility" / "src"

for path in (KOTORMCP / "src", PYKOTOR_SRC, UTILITY_SRC, GHOSTRIGGER):
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)

os.environ.setdefault("K1_PATH", r"C:\Program Files (x86)\Steam\steamapps\common\swkotor")
os.environ.setdefault("K2_PATH", r"C:\Program Files (x86)\Steam\steamapps\common\Knights of the Old Republic II")

from pykotor.extract.installation import Installation  # noqa: E402
from pykotor.resource.type import ResourceType  # noqa: E402

from kotormcp.tools.ghostrigger_tools import (  # noqa: E402
    compare_model_pipelines,
    inspect_skinning,
)

K1_PATH = Path(os.environ["K1_PATH"])
K2_PATH = Path(os.environ["K2_PATH"])

EXPLICIT_K1 = {"m02aa_01a", "101perzc", "n_admrlsaulkar", "pfhb05", "pfhc01", "ad_saul", "c_bantha"}
EXPLICIT_K2 = {"c_cannok", "c_hssiss", "c_zakkeg"}


def _resname(resource: Any) -> str:
    value = resource.resname() if callable(getattr(resource, "resname", None)) else getattr(resource, "resname", "")
    return str(value).lower()


def _restype(resource: Any) -> Any:
    value = resource.restype() if callable(getattr(resource, "restype", None)) else getattr(resource, "restype", None)
    return value


def _iter_installation_mdls(installation: Installation) -> set[str]:
    """Collect MDL resrefs from override, core/chitin, modules, and texture-era resources."""
    resrefs: set[str] = set()
    loaders = [
        ("override", lambda: installation.override_resources()),
        ("core", lambda: installation.core_resources()),
        ("chitin", lambda: installation.chitin_resources()),
    ]

    try:
        modules = list(installation.modules_list())
    except Exception:
        modules = []
    for module_name in modules:
        loaders.append((f"module:{module_name}", lambda module_name=module_name: installation.module_resources(module_name)))

    for _label, loader in loaders:
        try:
            resources = loader()
            for resource in resources:
                if _restype(resource) == ResourceType.MDL:
                    name = _resname(resource)
                    if name:
                        resrefs.add(name)
        except Exception:
            continue
    return resrefs


def _prioritized(game: str, resrefs: set[str]) -> list[str]:
    if game == "k2":
        prefixes = ("c_",)
        explicit = EXPLICIT_K2
    else:
        prefixes = ("c_", "p", "n_", "ad_")
        explicit = EXPLICIT_K1
    selected = {r for r in resrefs if r.startswith(prefixes)}
    selected.update(r for r in explicit if r in resrefs)
    return sorted(selected)


def discover_models(scan_all: bool) -> dict[str, list[str]]:
    installs = {
        "k1": Installation(K1_PATH),
        "k2": Installation(K2_PATH),
    }
    discovered: dict[str, list[str]] = {}
    for game, installation in installs.items():
        resrefs = _iter_installation_mdls(installation)
        discovered[game] = sorted(resrefs) if scan_all else _prioritized(game, resrefs)
        print(f"[discover] {game.upper()}: {len(discovered[game])} selected / {len(resrefs)} total MDL resrefs")
    return discovered


def _summary_for_discrepancies(items: list[dict[str, Any]], limit: int = 6) -> str:
    parts = []
    for item in items[:limit]:
        parts.append(
            f"{item.get('node')}.{item.get('field')}: "
            f"{item.get('pykotor')} vs {item.get('ghostrigger')} [{item.get('severity')}]"
        )
    if len(items) > limit:
        parts.append(f"... +{len(items) - limit} more")
    return "; ".join(parts)


def _skin_anomalies(game: str, resref: str, skinning: dict[str, Any]) -> list[dict[str, Any]]:
    anomalies: list[dict[str, Any]] = []
    for skin in skinning.get("skin_nodes", []):
        name = skin.get("name", "")
        wmin, wmax = skin.get("weight_sum_range", [0.0, 0.0])
        bbox = skin.get("world_vertex_bbox", {})
        zmin = ((bbox.get("min") or [0.0, 0.0, 0.0])[2])
        zmax = ((bbox.get("max") or [0.0, 0.0, 0.0])[2])
        oob = int(skin.get("out_of_range_indices", 0) or 0)
        zero = int(skin.get("vertices_with_zero_weight", 0) or 0)

        reasons = []
        if oob > 0:
            reasons.append(f"out_of_range_indices={oob}")
        if float(wmin) < 0.99 or float(wmax) > 1.01:
            reasons.append(f"weight_sum_range=[{wmin:.4f}, {wmax:.4f}]")
        if zero > 0:
            reasons.append(f"vertices_with_zero_weight={zero}")
        # Heuristic risk flag only for names that are likely head/accessory shells.
        lowered = name.lower()
        if ("head" in lowered or "eye" in lowered or "teeth" in lowered or "tongue" in lowered) and (zmin < -0.25 or zmax > 3.0):
            reasons.append(f"headlike_world_z=[{zmin:.4f}, {zmax:.4f}]")

        if reasons:
            anomalies.append(
                {
                    "game": game.upper(),
                    "resref": resref,
                    "skin_node": name,
                    "reasons": reasons,
                    "world_z": [zmin, zmax],
                    "weight_sum_range": [wmin, wmax],
                    "out_of_range_indices": oob,
                    "vertices_with_zero_weight": zero,
                }
            )
    return anomalies


def scan_model(game: str, resref: str) -> dict[str, Any]:
    started = time.perf_counter()
    row: dict[str, Any] = {
        "game": game.upper(),
        "resref": resref,
        "match": None,
        "node_count_raw": None,
        "node_count_ghostrigger": None,
        "skin_node_count": 0,
        "discrepancy_count": 0,
        "discrepancies_summary": "",
        "error": "",
        "elapsed_sec": 0.0,
        "skinning_anomalies": [],
    }
    try:
        diff = compare_model_pipelines(game, resref)
        row["match"] = bool(diff.get("match"))
        row["node_count_raw"] = diff.get("node_count_pykotor")
        row["node_count_ghostrigger"] = diff.get("node_count_ghostrigger")
        discrepancies = list(diff.get("discrepancies", []))
        row["discrepancy_count"] = len(discrepancies) + len(diff.get("missing_in_ghostrigger", [])) + len(diff.get("extra_in_ghostrigger", []))
        row["discrepancies"] = discrepancies
        row["missing_in_ghostrigger"] = diff.get("missing_in_ghostrigger", [])
        row["extra_in_ghostrigger"] = diff.get("extra_in_ghostrigger", [])
        row["discrepancies_summary"] = _summary_for_discrepancies(discrepancies)

        skinning = inspect_skinning(game, resref)
        row["skin_node_count"] = len(skinning.get("skin_nodes", []))
        row["skinning_anomalies"] = _skin_anomalies(game, resref, skinning)
    except Exception as exc:
        row["match"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc(limit=8)
    finally:
        row["elapsed_sec"] = round(time.perf_counter() - started, 3)
    return row


def analyze(rows: list[dict[str, Any]]) -> dict[str, Any]:
    discrepancy_by_field: Counter[str] = Counter()
    mismatch_models = []
    error_models = []
    skinning_anomalies = []

    for row in rows:
        if row.get("match") == "error":
            error_models.append({"game": row["game"], "resref": row["resref"], "error": row.get("error")})
        elif row.get("match") is False:
            mismatch_models.append(row)
            for item in row.get("discrepancies", []):
                discrepancy_by_field[str(item.get("field", "unknown"))] += 1
        skinning_anomalies.extend(row.get("skinning_anomalies", []))

    priorities = []
    if mismatch_models:
        high = [
            row
            for row in mismatch_models
            if any(d.get("severity") == "HIGH" for d in row.get("discrepancies", []))
            or row.get("missing_in_ghostrigger")
            or row.get("extra_in_ghostrigger")
        ]
        priorities.append(
            {
                "priority": 1,
                "description": "Raw PyKotor vs GhostRigger loading mismatch",
                "affected_count": len(high) or len(mismatch_models),
                "affected_models": [f"{row['game']}:{row['resref']}" for row in (high or mismatch_models)[:25]],
                "likely_file": "GhostRigger src/core/kotor_loader.py or src/core/model_data.py",
            }
        )
    if skinning_anomalies:
        priorities.append(
            {
                "priority": 2,
                "description": "Skinning validation anomaly",
                "affected_count": len({(a["game"], a["resref"]) for a in skinning_anomalies}),
                "affected_models": sorted({f"{a['game']}:{a['resref']}" for a in skinning_anomalies})[:25],
                "likely_file": "GhostRigger src/core/kotor_loader.py or renderer skinning path",
            }
        )
    if not priorities:
        priorities.append(
            {
                "priority": 3,
                "description": "No load-pipeline mismatches found in scanned set; remaining visual bugs are downstream renderer issues",
                "affected_count": 0,
                "affected_models": [],
                "likely_file": "GhostRigger src/gui/gpu_renderer.py or src/gui/viewport.py",
            }
        )

    return {
        "total_scanned": len(rows),
        "match_count": sum(1 for row in rows if row.get("match") is True),
        "mismatch_count": len(mismatch_models),
        "error_count": len(error_models),
        "with_skin_nodes": sum(1 for row in rows if row.get("skin_node_count", 0) > 0),
        "skinning_anomaly_count": len(skinning_anomalies),
        "discrepancy_by_field": dict(discrepancy_by_field),
        "mismatch_models": [
            {
                "game": row["game"],
                "resref": row["resref"],
                "discrepancy_count": row.get("discrepancy_count", 0),
                "summary": row.get("discrepancies_summary", ""),
                "missing_in_ghostrigger": row.get("missing_in_ghostrigger", []),
                "extra_in_ghostrigger": row.get("extra_in_ghostrigger", []),
            }
            for row in mismatch_models
        ],
        "error_models": error_models,
        "skinning_anomalies": skinning_anomalies,
        "prioritized_bug_list": priorities,
    }


def main() -> int:
    logging.getLogger().setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Scan every MDL instead of prioritized rendering-risk resrefs")
    parser.add_argument("--limit", type=int, default=0, help="Optional total limit for quick smoke runs")
    parser.add_argument("--game", choices=["k1", "k2", "both"], default="both")
    parser.add_argument("--output", default=str(KOTORMCP / "exports" / "mass_scan_results.json"))
    args = parser.parse_args()

    selected = discover_models(scan_all=args.all)
    games = ["k1", "k2"] if args.game == "both" else [args.game]
    targets = [(game, resref) for game in games for resref in selected.get(game, [])]
    if args.limit and args.limit > 0:
        targets = targets[: args.limit]

    rows: list[dict[str, Any]] = []
    print(f"[scan] scanning {len(targets)} models ({'all' if args.all else 'prioritized'})")
    for index, (game, resref) in enumerate(targets, start=1):
        print(f"[{index:04d}/{len(targets):04d}] {game.upper()}:{resref}", flush=True)
        row = scan_model(game, resref)
        rows.append(row)
        status = "MATCH" if row.get("match") is True else ("ERROR" if row.get("match") == "error" else "MISMATCH")
        print(f"  -> {status} discrepancies={row.get('discrepancy_count')} skin_anom={len(row.get('skinning_anomalies', []))} t={row.get('elapsed_sec')}s")

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": "all" if args.all else "prioritized",
        "games": games,
        "summary": analyze(rows),
        "results": rows,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[done] wrote {out}")
    print(json.dumps(report["summary"], indent=2)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
