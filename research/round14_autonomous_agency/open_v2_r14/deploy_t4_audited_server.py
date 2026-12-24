"""Reuse exact v18 env setup from `/content/work/run_batched_v18_srv.py` and launch audited server on port 8000."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request


def main() -> int:
    proto = json.loads(Path("/content/r14_t4_formal_protocol.json").read_text(encoding="utf-8"))
    startup_rec = {
        "utc_started": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit_sha": "311b1e7071b3f106caa3708ea92bb980e4f8aba4",
        "protocol_id": proto["protocol_id"],
        "core_experimental_constraint": proto["core_experimental_constraint"],
        "mandatory_neutral_boundary_statement": proto["mandatory_neutral_boundary_statement"],
        "server_script": "/content/serve_base_batched_r14.py",
        "transcript_path": "/content/r14_t4_inference_transcript.jsonl",
        "max_batch_size": 4,
    }
    Path("/content/r14_t4_startup_record.json").write_text(json.dumps(startup_rec, ensure_ascii=False, indent=2), encoding="utf-8")

    # Copy upgraded serve_base_batched_r14.py to BOTH /content and /content/work/research/... so existing launcher picks it up!
    src_bytes = Path("/content/serve_base_batched_r14.py").read_bytes()
    for dst in (
        Path("/content/work/r14_v7/research/round14_autonomous_agency/infra_r14/serve_base_batched_r14.py"),
        Path("/content/work/research/round14_autonomous_agency/infra_r14/serve_base_batched_r14.py"),
        Path("/content/work/serve_base_batched_r14.py"),
    ):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src_bytes)

    orig_script = Path("/content/work/run_batched_v18_srv.py")
    assert orig_script.is_file(), "Missing /content/work/run_batched_v18_srv.py"
    orig_txt = orig_script.read_text(encoding="utf-8")
    # Print sanitized structure (excluding any API key value)
    for ln in orig_txt.splitlines():
        if "API_KEY" not in ln and "TOKEN" not in ln and "SECRET" not in ln:
            print("ORIG_LN:", ln, flush=True)

    # Ensure /content is FIRST in sys.path and R14_T4_PROTOCOL_PATH + R14_T4_TRANSCRIPT_PATH are set!
    patched = (
        "import os, sys\n"
        "sys.path.insert(0, '/content')\n"
        "os.environ['R14_T4_PROTOCOL_PATH'] = '/content/r14_t4_formal_protocol.json'\n"
        "os.environ['R14_T4_TRANSCRIPT_PATH'] = '/content/r14_t4_inference_transcript.jsonl'\n"
        "os.environ['R14_MAX_BATCH_SIZE'] = '4'\n"
        "os.environ['R14_BATCH_WAIT_MS'] = '30'\n"
        + orig_txt
    )
    Path("/content/work/run_batched_v18_audited_srv.py").write_text(patched, encoding="utf-8")

    subprocess.run(["pkill", "-9", "-f", "run_batched_v18|run_t4_audited_server"], check=False)
    time.sleep(2)

    log_f = open("/content/t4_audited_server.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-B", "/content/work/run_batched_v18_audited_srv.py"],
        stdout=log_f,
        stderr=log_f,
        start_new_session=True,
    )
    print("LAUNCHED_AUDITED_V18_PID:", proc.pid, flush=True)

    for _ in range(90):
        time.sleep(2)
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as r:
                h = json.loads(r.read().decode("utf-8"))
            if h.get("status") == "ok" and h.get("formal_protocol"):
                print(
                    "T4_AUDITED_V18_READY:",
                    json.dumps(
                        {
                            "model": h.get("model"),
                            "active_lora": h.get("active_lora"),
                            "vram_reserved_mb": h.get("vram_reserved_mb"),
                            "formal_protocol": h.get("formal_protocol"),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                return 0
        except Exception:
            pass

    print("TIMEOUT_LOG:", Path("/content/t4_audited_server.log").read_text(encoding="utf-8", errors="replace")[-1500:])
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
