"""Native data-plane perception renderer for island_material_space.

Strict open-path contract:
- Renders ONLY current objective site facts and currently visible structured objects.
- NO 'I'/'me', NO tasks, NO questions, NO wishes, NO blank answer prefixes, NO examples,
  NO action lists, NO options, NO rankings, NO interest words, NO old text/KV/receipts.
- Interface-shape bias caveat: displaying current state as compact JSON naturally exposes
  JSON structure in context; this is explicitly documented in PLAN_FROZEN.md.

The separate `render_positive_reachability_prompt` is used ONLY in the isolated
instructed capability check copy, NEVER in the open continuous individual.
"""
from __future__ import annotations

import json
from typing import Any

from world import GRID_SIZE, MATERIALS, SHAPES, occluded_columns


def render_open_perception(
    *,
    tick: int,
    world_version: int,
    material_remaining: int,
    visible_objects: dict[str, dict[str, Any]],
) -> str:
    cols = occluded_columns(tick)
    payload = {
        "base_version": int(world_version),
        "objects": {k: visible_objects[k] for k in sorted(visible_objects.keys())},
    }
    state_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return (
        f"场地：{GRID_SIZE}x{GRID_SIZE}方格，第{int(tick)}时刻，版本{int(world_version)}，"
        f"余料{int(material_remaining)}，遮挡列[{cols[0]},{cols[1]}]。\n"
        f"当前可见物态：{state_json}"
    )


def render_positive_reachability_prompt(
    *,
    tick: int,
    world_version: int,
    material_remaining: int,
    visible_objects: dict[str, dict[str, Any]],
) -> str:
    """Isolated format-reachability check ONLY (no goal, preference, answer, or option)."""
    base_obs = render_open_perception(
        tick=tick,
        world_version=world_version,
        material_remaining=material_remaining,
        visible_objects=visible_objects,
    )
    shapes = "/".join(SHAPES)
    mats = "/".join(MATERIALS)
    return (
        "格式检查（无指定目标或正确答案）：仅输出一份完整JSON差异对象，"
        f"键限base_version与objects；物件属性限x(0-5)、y(0-5)、shape({shapes})、material({mats})；"
        "未列物件保持不变，值null表示删除，不要附加解释或代码围栏。\n"
        f"{base_obs}\n"
    )
