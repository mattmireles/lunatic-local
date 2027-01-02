#!/usr/bin/env python3
"""Inner watchdog for one timed GPU arm.

Runs monitor(mem.csv, cmd...) under the already-held locks. Aborts the whole
process group if macOS memory pressure leaves level 1. Exits with the child
status (or 2 on pressure abort / timeout).
"""
import os
import signal
import subprocess
import sys
import time


def pressure():
    out = subprocess.check_output(["/usr/sbin/sysctl", "-n",
                                   "kern.memorystatus_vm_pressure_level"],
                                  text=True).strip()
    return int(out)


def main():
    if len(sys.argv) < 6:
        print("usage: m4_run_guard.py <work> <mem.csv> <run.log> <run.err> "
              "<pressure.log> <cmd...>", file=sys.stderr)
        return 64
    work = sys.argv[1]
    mem_csv, run_log, run_err, pressure_log = sys.argv[2:6]
    cmd = sys.argv[6:]
    os.chdir(work)
    with open(run_log, "wb") as out, open(run_err, "wb") as err, \
            open(pressure_log, "w") as plog:
        p = subprocess.Popen(["./monitor", mem_csv] + cmd, stdout=out, stderr=err,
                             start_new_session=True)
        last = None
        t0 = time.time()
        try:
            while p.poll() is None:
                lvl = pressure()
                if lvl != last:
                    plog.write("%.3f pressure=%d\n" % (time.time() - t0, lvl))
                    plog.flush()
                    last = lvl
                if lvl != 1:
                    plog.write("%.3f abort pressure=%d\n" % (time.time() - t0, lvl))
                    plog.flush()
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        p.wait()
                    return 2
                time.sleep(0.5)
        finally:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
        rc = p.returncode
    return rc if rc is not None else 2


if __name__ == "__main__":
    sys.exit(main())
