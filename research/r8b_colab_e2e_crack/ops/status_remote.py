from pathlib import Path
import subprocess

r8root = Path("/content/r8b")
for r8file in sorted(r8root.rglob("*.log")):
    with r8file.open("rb") as r8stream:
        r8stream.seek(max(0, r8file.stat().st_size - 1100))
        print(str(r8file), r8stream.read().decode(errors="replace"))
for r8file in sorted(r8root.glob("*.state.json")):
    print(r8file.name, r8file.read_text())
print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                               "--format=csv,noheader"], text=True))
