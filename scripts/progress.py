"""Read-only progress display for the default three-user DPO experiment."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("own", "random", "mean", "maxsim", "emb_user")


def active():
    try:
        p = subprocess.run(["pgrep", "-f", r"scripts/dpo_panel[.]py([ ]*$| --users| --methods)"],
                           capture_output=True)
        if not p.stderr and p.returncode in (0, 1):
            return p.returncode == 0
    except OSError:
        pass
    return None


def display():
    folder = ROOT / "runs/dpo_full"
    log = ROOT / "runs/dpo-full.log"
    if not log.exists():
        print("No full run log found.")
        return True
    lines = log.read_text(errors="replace").splitlines()
    starts = [i for i, line in enumerate(lines) if " dpo_full " in line]
    lines = lines[starts[-1]:] if starts else lines
    done = 0
    print("Full DPO panel | 1.5B |", time.strftime("%Y-%m-%d %H:%M:%S"))
    for user in (100, 101, 102):
        complete = []
        for method in METHODS:
            f = folder / f"{user}_{method}.json"
            if f.exists():
                r = json.loads(f.read_text())
                if r["target_user"] == user and r["method"] == method and 0 <= r["acc_all"] <= 1:
                    complete.append(method)
        done += len(complete)
        print(f"User {user}: {len(complete)}/5  {', '.join(complete)}")
    print(f"Completed evaluations: {done}/15")
    if done == 15 and all((ROOT / "analysis/dpo_full" / f).exists()
                          for f in ("scores.csv", "within_user.csv")):
        print("COMPLETE | See analysis/dpo_full/scores.csv and within_user.csv")
        return True
    age = max(0, int(time.time() - log.stat().st_mtime))
    recent = [line for line in lines if re.match(r"^\d\d:\d\d:\d\d ", line)]
    current = next((x for x in reversed(recent) if x.endswith(" starting")), None)
    if current:
        print("Job:", current)
    if recent:
        print("Latest:", recent[-1], f"({age}s since log update)")
    if any("Traceback (most recent call last)" in x for x in lines):
        print("ERROR | Check runs/dpo-full.log", *lines[-3:], sep="\n")
        return True
    running = active()
    if done == 15:
        print("All evaluations saved. Waiting for summary files.")
    elif running is False:
        print("STOPPED | No matching training process found. Check runs/dpo-full.log")
        return True
    else:
        print("RUNNING" if running else "Process status unavailable. Watch the latest log time.")
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Refresh every 15 seconds")
    args = parser.parse_args()
    try:
        while True:
            if args.watch:
                print("\033[2J\033[H", end="")
            if display() or not args.watch:
                break
            time.sleep(15)
    except KeyboardInterrupt:
        print("Monitor closed. Training is unaffected.")
