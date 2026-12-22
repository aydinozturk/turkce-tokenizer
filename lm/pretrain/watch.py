"""Off-pod controller for a NEW 30-minute H100 smoke pod. Cannot create/delete pods."""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path


def stamp(iso):
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        raise ValueError("timezone required")
    return dt.timestamp()


def identity(pod, ticket):
    return all(pod.get(key) == ticket[key] for key in ("id", "name", "createdAt"))


def ticket_ok(t):
    return (
        re.fullmatch("[a-zA-Z0-9]{6,32}", t["id"])
        and re.fullmatch("orgu-dense-check-[a-f0-9]{16}", t["name"])
        and math.isfinite(stamp(t["createdAt"]))
    )


def ready(p, t, now):
    created = stamp(t["createdAt"])
    gpu = p.get("gpu") or {}
    stop = stamp(p["stopAt"]) if p.get("stopAt") else 0
    return (
        0 <= now - created < 300
        and now + 300 < stop <= created + 1800
        and p.get("status") == "RUNNING"
        and p.get("locked") is False
        and "stop" in p.get("actions", [])
        and gpu.get("count") == 1
        and "H100" in gpu.get("id", "")
        and "NVL" in gpu.get("id", "")
        and p.get("dataCenterId") == "US-KS-2"
        and 0 < float(p["cost"]) <= 3.19
    )


class Client:
    def __init__(self, ident):
        import requests

        self.url = "https://api.runpod.io/v2/pods/" + ident
        self.s = requests.Session()
        self.s.trust_env = False
        self.s.headers["Authorization"] = "Bearer " + os.environ["RUNPOD_API_KEY"]

    def get(self):
        r = self.s.get(self.url, timeout=(3, 6), allow_redirects=False)
        if r.status_code != 200:
            raise RuntimeError("pod state unavailable")
        return r.json()

    def stop(self):
        r = self.s.post(
            self.url + "/action",
            json={"action": "stop"},
            timeout=(3, 6),
            allow_redirects=False,
        )
        if not 200 <= r.status_code < 300:
            raise RuntimeError("stop failed")


def shutdown(api, t, sleep):
    for _ in range(12):
        try:
            p = api.get()
            if not identity(p, t):
                raise PermissionError("Identity changed")
            if p.get("status") == "EXITED":
                return
            if "stop" in p.get("actions", []):
                api.stop()
        except PermissionError:
            raise
        except (OSError, RuntimeError, ValueError):
            print("Retrying stop verification", flush=True)
        sleep(5)
    raise RuntimeError("ALERT: stop not confirmed. Check console immediately.")


def control(api, t, launch, now=time.time, sleep=time.sleep):
    if not ticket_ok(t):
        raise ValueError("invalid smoke ticket")
    created = stamp(t["createdAt"])
    # Only a short-lived creation receipt for a dedicated smoke pod can arm a lease.
    if not 0 <= now() - created < 300:
        raise ValueError("stale receipt")
    job = None
    try:
        p = api.get()
        if not identity(p, t):
            raise PermissionError("Wrong pod")
        if not ready(p, t, now()):
            raise ValueError("Smoke conditions failed")
        deadline = min(created + 1500, stamp(p["stopAt"]) - 120)
        job = launch()
        last = now()
        while now() < deadline:
            code = job.poll()
            progressed = job.progress()
            if code is not None:
                return code
            if progressed:
                last = now()
            if now() - last >= 120:
                return 124
            sleep(5)
        return 124
    finally:
        try:
            shutdown(api, t, sleep)
        finally:
            if job is not None and job.poll() is None:
                job.terminate()


class RemoteJob:
    def __init__(self, command):
        env = {
            k: v
            for k, v in os.environ.items()
            if k in ("PATH", "SSH_AUTH_SOCK", "HOME", "LANG")
        }
        self.p = subprocess.Popen(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        os.set_blocking(self.p.stdout.fileno(), False)

    def poll(self):
        return self.p.poll()

    def progress(self):
        progressed = False
        for _ in range(16):
            data = self.p.stdout.read(65536)
            if not data:
                break
            print(data.decode(errors="replace"), end="", flush=True)
            progressed = True
        return progressed

    def terminate(self):
        self.p.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    ticket = json.loads(args.receipt.read_text())
    if (
        not ticket_ok(ticket)
        or not args.command
        or args.command[0] != "ssh"
        or os.getenv("RUNPOD_POD_ID")
    ):
        parser.error("Run off-pod with a dedicated smoke receipt and foreground ssh")

    def interrupted(*_):
        raise SystemExit(130)

    signal.signal(signal.SIGTERM, interrupted)
    raise SystemExit(
        control(Client(ticket["id"]), ticket, lambda: RemoteJob(args.command))
    )
