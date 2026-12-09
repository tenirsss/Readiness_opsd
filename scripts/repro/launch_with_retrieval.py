#!/usr/bin/env python3
"""Run the local CPU FAISS retriever and EviSD trainer in one foreground job."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request


REPO_ROOT = Path(__file__).resolve().parents[2]


def stop(process, first_signal, timeout):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, first_signal)
        process.wait(timeout=timeout)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def wait_for_retriever(retriever, root_url, timeout_sec=900):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if retriever.poll() is not None:
            raise SystemExit(f"CPU retriever exited before readiness ({retriever.returncode})")
        try:
            with opener.open(root_url + "/openapi.json", timeout=4) as response:
                spec = json.load(response)
            if "post" not in spec.get("paths", {}).get("/retrieve", {}):
                raise SystemExit(f"The service at {root_url} does not expose POST /retrieve")
            if retriever.poll() is None:
                return
        except (OSError, ValueError):
            time.sleep(3)
    raise SystemExit(f"Timed out waiting for the retriever at {root_url}")


def terminate(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-script", type=Path, default=REPO_ROOT / "retrieval_h8.sh")
    parser.add_argument("--training-script", type=Path, required=True)
    parser.add_argument("training_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    extra = list(args.training_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    port = int(os.environ.get("EVISD_RETRIEVAL_PORT", "8014"))
    if not 1 <= port <= 65535:
        raise SystemExit("EVISD_RETRIEVAL_PORT must be between 1 and 65535")
    with socket.socket() as probe:
        probe.settimeout(2)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(f"Port {port} is already in use. Select another EVISD_RETRIEVAL_PORT.")

    root_url = f"http://127.0.0.1:{port}"
    env = {**os.environ, "EVISD_RETRIEVAL_PORT": str(port), "EVISD_SEARCH_URL": root_url + "/retrieve"}
    signal.signal(signal.SIGTERM, terminate)
    retriever = trainer = None
    try:
        print(f"Starting CPU FAISS retriever at {root_url}", flush=True)
        retriever = subprocess.Popen(["bash", str(args.retrieval_script)], env=env, start_new_session=True)
        wait_for_retriever(retriever, root_url)
        print(f"Retriever ready. Starting {args.training_script.name} {' '.join(extra)}", flush=True)
        trainer = subprocess.Popen(["bash", str(args.training_script), *extra], env=env, start_new_session=True)
        code = trainer.wait()
        return code if code >= 0 else 128 - code
    except KeyboardInterrupt:
        return 130
    finally:
        stop(trainer, signal.SIGINT, 30)
        stop(retriever, signal.SIGTERM, 10)


if __name__ == "__main__":
    raise SystemExit(main())
