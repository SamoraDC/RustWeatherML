"""Protect the local machine during a CPU run. Limit only this command and descendants."""
import glob
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

def find_cpu():
    for name in glob.glob('/sys/class/hwmon/hwmon*/name'):
        if Path(name).read_text().strip() == 'k10temp':
            for label in Path(name).parent.glob('temp*_label'):
                if label.read_text().strip() == 'Tctl':
                    return label.with_name(label.name.replace('_label', '_input'))
    raise SystemExit("No Tctl. Check the machine before a long run.")

def run(cmd):
    sensor = find_cpu()
    group = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split(':')[-1].strip('/')
    if "pesquisa.slice" not in str(group):
        raise SystemExit("Outside the research memory ceiling")
    # Short periods spread the CPU budget over time, instead of allowing one hot burst.
    # Change only this transient command scope, never the session, machine or parent slice.
    if not (group.name.startswith("run-") and group.name.endswith(".scope")):
        raise SystemExit("Unexpected command scope")
    percent = int(os.environ.get("RESEARCH_CPU", "90"))
    if not 1 <= percent <= 100:
        raise SystemExit("Invalid per-command CPU budget")
    subprocess.run(["systemctl", "--user", "set-property", "--runtime", group.name,
                    "CPUQuotaPeriodSec=10ms", f"CPUQuota={percent}%"], check=True)
    def reading():
        return int(sensor.read_text()) / 1000
    if not 0 < reading() < 110:
        raise SystemExit("Invalid Tctl")
    # Restrict scheduling hints only on this process tree, leaving other applications alone.
    if Path('/usr/bin/uclampset').exists():
        cmd = ['/usr/bin/uclampset', '-M', '290', '--'] + cmd
    proc = subprocess.Popen(cmd, start_new_session=True)
    def send(sig):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
    def stop(*_):
        send(signal.SIGCONT)
        send(signal.SIGTERM)
        raise SystemExit(143)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    paused, spent, t0, peak, log = False, 0., time.monotonic(), 0., time.monotonic()
    try:
        while proc.poll() is None:
            now = time.monotonic()
            temp = reading()
            peak = max(peak, temp)
            if temp >= 89 and not paused:
                send(signal.SIGSTOP)
                paused = True
            elif temp <= 87.75 and paused:
                send(signal.SIGCONT)
                paused = False
            if paused:
                spent += 0.08
            if now - log >= 90:
                mem = int((group / "memory.current").read_text()) / 1048576
                print(f"[CPU +{now-t0:.0f}s] {temp:.1f}°C, peak {peak:.1f}°C, {mem:.0f} MiB, pauses {spent:.0f}s", file=sys.stderr, flush=True)
                log = now
            try:
                proc.wait(timeout=0.08)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if proc.poll() is None:
            send(signal.SIGCONT)
            send(signal.SIGTERM)
    if time.monotonic()-t0 >= 15:
        print(f"[CPU] {time.monotonic()-t0:.1f}s, peak sampled {peak:.1f}°C, pauses {spent:.0f}s", file=sys.stderr)
    return proc.returncode

if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1:]))
