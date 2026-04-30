"""
Standalone test: run all five GhostRigger tools against real game data.
No MCP server needed — calls Python functions directly.
"""
import sys
import json

# Wire up paths
sys.path.insert(0, r"C:\Users\NewAdmin\Documents\GDeveloper\Workspaces\KotorMCP\src")
sys.path.insert(0, r"C:\Users\NewAdmin\Documents\GDeveloper\Workspaces\PyKotor\Libraries\PyKotor\src")
sys.path.insert(0, r"C:\Users\NewAdmin\Documents\GDeveloper\Workspaces\PyKotor\Libraries\Utility\src")
sys.path.insert(0, r"C:\Users\NewAdmin\Documents\GDeveloper\Workspaces\Kotor-3D-Model-Converter")

import os
os.environ["K1_PATH"] = r"C:\Program Files (x86)\Steam\steamapps\common\swkotor"
os.environ["K2_PATH"] = r"C:\Program Files (x86)\Steam\steamapps\common\Knights of the Old Republic II"

from kotormcp.tools.ghostrigger_tools import (
    inspect_mdl,
    inspect_mdl_ghostrigger,
    compare_model_pipelines,
    validate_textures,
    inspect_skinning,
)

TEST_MODELS = [
    ("k1", "pfhc01"),
    ("k1", "ad_saul"),
    ("k1", "c_bantha"),
    ("k2", "c_cannok"),
]

for game, resref in TEST_MODELS:
    print(f"\n{'='*60}")
    print(f"MODEL: {resref} ({game.upper()})")
    print(f"{'='*60}")

    # Tool 1: Raw PyKotor inspection
    print("\n--- inspect_mdl (raw PyKotor) ---")
    try:
        raw = inspect_mdl(game, resref)
        print(f"  nodes: {raw['node_count']}, textures: {raw['textures_referenced']}")
        print(f"  skin nodes: {raw['skin_nodes']}")
        for n in raw['nodes'][:5]:
            print(f"    {n['name']:30s} type={n['type']:10s} verts={n['vertex_count']}")
    except Exception as e:
        print(f"  FAILED: {e}")

    # Tool 2: GhostRigger inspection
    print("\n--- inspect_mdl_ghostrigger ---")
    try:
        gr = inspect_mdl_ghostrigger(game, resref)
        print(f"  nodes: {gr['node_count']}, textures: {gr['textures_referenced']}")
        for n in gr['nodes'][:5]:
            wp = n.get('world_position', 'N/A')
            print(f"    {n['name']:30s} verts={n['vertex_count']} wp={wp}")
    except Exception as e:
        print(f"  FAILED: {e}")

    # Tool 3: Pipeline comparison
    print("\n--- compare_model_pipelines ---")
    try:
        diff = compare_model_pipelines(game, resref)
        if diff['match']:
            print(f"  MATCH — no discrepancies")
        else:
            print(f"  MISMATCH — {len(diff['discrepancies'])} discrepancies:")
            for d in diff['discrepancies'][:10]:
                print(f"    {d['node']}.{d['field']}: pykotor={d['pykotor']} vs ghostrigger={d['ghostrigger']} [{d['severity']}]")
    except Exception as e:
        print(f"  FAILED: {e}")

    # Tool 4: Texture validation
    print("\n--- validate_textures ---")
    try:
        tex = validate_textures(game, resref)
        print(f"  all_found={tex['all_found']}, all_loadable={tex['all_loadable']}")
        for tname, tinfo in list(tex['textures'].items())[:5]:
            print(f"    {tname}: found={tinfo['found']} fmt={tinfo.get('encoding','')} {tinfo.get('width','')}x{tinfo.get('height','')}")
    except Exception as e:
        print(f"  FAILED: {e}")

    # Tool 5: Skinning inspection
    print("\n--- inspect_skinning ---")
    try:
        skin = inspect_skinning(game, resref)
        for s in skin['skin_nodes']:
            print(f"    {s['name']:20s} verts={s['vertex_count']} bones={s['bone_map_count']} "
                  f"weights=[{s['weight_sum_range'][0]:.3f}, {s['weight_sum_range'][1]:.3f}] "
                  f"oob={s['out_of_range_indices']}")
            print(f"      world_bbox Z: [{s['world_vertex_bbox']['min'][2]:.3f}, {s['world_vertex_bbox']['max'][2]:.3f}]")
    except Exception as e:
        print(f"  FAILED: {e}")

print("\n\nDone.")
