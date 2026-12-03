"""Local monitor; call verified download and stop as soon as both jobs finish."""
import subprocess
import time
from collect import SESSION, collect

if __name__ == "__main__":
    errors = 0
    while True:
        cp = subprocess.run(["colab", "ls", "-s", SESSION, "/content"], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
        msg = cp.stdout.decode("utf-8", errors="replace")
        if cp.returncode:
            errors += 1
            if errors >= 3:
                raise SystemExit("Monitoring connection failed three times")
            time.sleep(3)
            continue
        errors = 0
        names = set(msg.splitlines())
        if {"r6b-results.zip", "r6b-4b-results.zip"} <= names:
            collect()
            break
        time.sleep(20)
