"""Place a run folder's STOP marker once its estimated spend reaches a limit, so every pass stops starting chunks.

Usage: python3 stop_at_spend.py <out dir> <dollars>
"""

import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    """Check the estimate every 30 s and write STOP when it reaches the limit."""
    out, limit = Path(sys.argv[1]), float(sys.argv[2])
    estimator = Path(__file__).with_name("estimate_spend.py")
    while True:
        result = subprocess.run([sys.executable, str(estimator), str(out)], capture_output=True, text=True, check=True)
        spent = float(result.stdout)
        if spent >= limit:
            (out / "STOP").touch()
            print(f"{time.strftime('%H:%M')} STOP placed at estimated ${spent:.2f}", flush=True)
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
