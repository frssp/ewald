"""Finishes an EWALD update after EWALD has exited (see :mod:`ewald.updates`).

Run from a copy outside the package (``python -I <copy> job.json``), with the standard library
only, because the package it imports from is what gets replaced. It waits for the EWALD
processes in the job to exit (Windows keeps their files locked), runs the job's commands with
their output in the log, writes the result that the next EWALD start reports, and starts EWALD
again.
"""
import json
import os
import subprocess
import sys
import time

WAIT_SECONDS = 60
RETRIES = 3   # a file Windows still holds (an antivirus scan, a closing launcher) frees up soon


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x00100000, False, pid)   # SYNCHRONIZE
        if not handle:
            return False
        try:
            return kernel32.WaitForSingleObject(handle, 0) == 0x102   # WAIT_TIMEOUT: still running
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_for(pids, seconds: float = WAIT_SECONDS) -> bool:
    end = time.monotonic() + seconds
    while any(alive(p) for p in pids):
        if time.monotonic() > end:
            return False
        time.sleep(0.2)
    return True


def write_json(path: str, data) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1)
    for _ in range(RETRIES * 5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.2)


def detached_flags() -> int:
    """No console for the restarted EWALD on Windows (it would keep this window open)."""
    return (getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            if sys.platform == "win32" else 0)


def run(job: dict) -> dict:
    say = print if job.get("echo") or sys.platform == "win32" else (lambda *a, **k: None)
    env = {**os.environ, **job.get("env", {})}
    result = {"ok": True, "from": job.get("from", ""), "to": job.get("to", ""), "log": job["log"],
              "time": time.time(), "failed": ""}
    with open(job["log"], "w", encoding="utf-8", newline="\n") as log:
        say("Finishing the EWALD update; this window closes by itself.")
        if not wait_for(job.get("pids", [])):
            log.write("EWALD did not exit in time; trying anyway\n")
        for cmd in job.get("commands", []):
            say("  " + " ".join(cmd[:4]) + (" ..." if len(cmd) > 4 else ""))
            for attempt in range(RETRIES):
                log.write(f"$ {' '.join(cmd)}\n")
                log.flush()
                try:
                    code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                          stdin=subprocess.DEVNULL).returncode
                except OSError as e:
                    log.write(f"{e}\n")
                    code = -1
                log.flush()
                if code == 0:
                    break
                time.sleep(job.get("retry_delay", 2.0) * (attempt + 1))
            else:
                result.update(ok=False, failed=" ".join(cmd))
                break
        log.write("done\n" if result["ok"] else f"failed: {result['failed']}\n")
    if result["ok"] and job.get("state") and job.get("state_path"):
        write_json(job["state_path"], job["state"])
    write_json(job["result"], result)
    say("Update " + ("done." if result["ok"] else f"failed; see {job['log']}"))
    if job.get("relaunch"):
        say("Starting EWALD again.")
        try:
            subprocess.Popen(job["relaunch"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=detached_flags(), close_fds=True)
        except OSError as e:
            say(f"Could not start EWALD: {e}")
    return result


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    with open(argv[0], encoding="utf-8") as f:
        job = json.load(f)
    return 0 if run(job)["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
