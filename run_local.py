"""Run the virtual worker and the loopback-only Streamlit service together."""

import argparse
import os
from pathlib import Path
import runpy
import sys
from threading import Event, Thread

from paper_bot import initialize, serve
from audit_worker import serve_audits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="Do not open a browser")
    options = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    initialize()
    os.environ["ASTRA_LOCAL_PAPER"] = "1"
    stop = Event()
    worker = Thread(target=serve, args=(stop,), daemon=True, name="paper-account")
    worker.start()
    auditor = Thread(target=serve_audits, args=(stop,), daemon=True, name="outcome-audit")
    auditor.start()
    try:
        sys.argv = ["streamlit", "run", "app.py", "--server.address=127.0.0.1",
                    "--server.port=8517", f"--server.headless={str(options.headless).lower()}"]
        runpy.run_module("streamlit", run_name="__main__")
    finally:
        stop.set()
        worker.join(timeout=4)
        auditor.join(timeout=2)


if __name__ == "__main__":
    main()
