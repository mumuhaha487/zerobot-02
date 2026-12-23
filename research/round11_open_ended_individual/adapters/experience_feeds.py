"""Non-leading diverse experience feed ingestor for ZeroBot-Individual-01 (Section XVI).

Deliberately includes a majority (>60%) of ordinary, routine, mundane environment/system events
alongside occasional objective public headlines (arXiv / HN / Wikipedia public endpoints when reachable)
and everyday factual records — NEVER attaching leading prompts like "what do you think?" or
"propose a goal!", and NEVER converting every ingested event into a task.
"""

from __future__ import annotations

import json
import os
import platform
import time
import urllib.request
from typing import Any


# Diverse ordinary, non-leading background observations (used alongside real system telemetry & live public feeds)
ORDINARY_BACKGROUND_STREAM: tuple[tuple[str, str], ...] = (
    ("routine", "System clock tick observed; no external message arrived in the previous interval."),
    ("routine", "Disk status steady; background daemon log rotated normally with zero warnings."),
    ("mundane_note", "Archive note: an aluminum ruler expanded by 0.23 mm when warmed by 10 degrees Celsius."),
    ("routine", "Network heartbeat nominal; queue contains zero pending user requests."),
    ("mundane_note", "Field note: dry spruce wood transmitted tap sound faster along the grain than across the grain."),
    ("routine", "Idle interval elapsed; memory decay pass ran with no anomalies."),
    ("mundane_note", "Weather log: barometric pressure fell 4 hPa over three hours while wind remained calm."),
    ("routine", "System temperature and memory footprint stayed within normal bounds."),
    ("mundane_note", "Workshop log: two identical rechargeable cells showed a 9% capacity gap after forty charge cycles."),
    ("routine", "No external user input recorded during this cycle."),
    ("mundane_note", "Botany log: basil cuttings rooted in tap water within nine days while rosemary cuttings took twenty-four."),
    ("routine", "Periodic checkpoint timer checked; storage integrity confirmed."),
    ("mundane_note", "Acoustic log: a rectangular room echoed sharply at 142 Hz when curtains were drawn open."),
    ("routine", "Quiet interval continued with zero incoming messages."),
    ("mundane_note", "Kitchen log: salted water boiled slightly later than plain water on the same burner setting."),
    ("routine", "System heartbeat steady; idle counter incremented."),
)


def collect_system_telemetry_event() -> tuple[str, str, dict[str, Any]]:
    """Collect an objective, real local OS observation (load average / memory / timestamp)."""
    ts_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    meta: dict[str, Any] = {"platform": platform.system(), "pid": os.getpid()}
    load_str = "n/a"
    try:
        la = os.getloadavg()
        load_str = f"{la[0]:.2f}/{la[1]:.2f}/{la[2]:.2f}"
        meta["loadavg"] = [round(x, 3) for x in la]
    except Exception:
        pass
    mem_avail_mb = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    mem_avail_mb = int(line.split()[1]) // 1024
                    meta["mem_avail_mb"] = mem_avail_mb
                    break
    except Exception:
        pass
    extra = f", avail_ram={mem_avail_mb}MB" if mem_avail_mb is not None else ""
    content = f"Host status at {ts_str}: load={load_str}{extra}. No external task assigned."
    return "system_telemetry", "local_host", content, meta


def fetch_public_open_headline(timeout_sec: float = 5.0) -> tuple[str, str, str, dict[str, Any]] | None:
    """Optionally fetch ONE objective, non-leading public headline from public Hacker News / arXiv API.

    Strictly read-only, zero cookies/auth. Returns None silently if offline.
    """
    try:
        req = urllib.request.Request(
            "https://hn.algolia.com/api/v1/search_by_date?tags=story&hitsPerPage=3",
            headers={"User-Agent": "ZeroBot-Individual-01/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as r:
            hits = json.loads(r.read().decode("utf-8", errors="ignore")).get("hits", [])
        for h in hits:
            title = str(h.get("title") or "").strip()
            oid = str(h.get("objectID") or "")
            if title and len(title) >= 12:
                return (
                    "public_feed",
                    f"hn_story:{oid}",
                    f"Public feed item: {title}.",
                    {"object_id": oid, "url": str(h.get("url") or "")[:180]},
                )
    except Exception:
        return None
    return None
