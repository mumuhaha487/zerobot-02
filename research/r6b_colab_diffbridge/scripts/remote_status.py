from pathlib import Path

for root in (Path("/content/r6b"), Path("/content/r6b-4b")):
    if (root/"run.log").exists():
        print(root.name, (root/"run.log").read_text(errors="replace")[-1500:])
        if (root/"job_status.json").exists():
            print((root/"job_status.json").read_text())
        else:
            print("process_exists", Path("/proc", (root/"job.pid").read_text()).exists())
