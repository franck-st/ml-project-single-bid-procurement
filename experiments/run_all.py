import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
EXPERIMENTS = sorted(HERE.glob("e0*.py"))


def run(*args):
    print("\n>>>", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True)


if __name__ == "__main__":
    run("-m", "single_bid.data.download")
    run("-m", "single_bid.data.prepare")
    for script in EXPERIMENTS:
        run(str(script))
