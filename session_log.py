"""Mirror a BMO run's terminal output to a local session log."""

import atexit
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path


LOG_DIR = Path(__file__).resolve().parent / "logs"


def _restore_fd(saved_fd, fd):
    try:
        os.dup2(saved_fd, fd)
    finally:
        os.close(saved_fd)


def _drain_tee(process):
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        # A child process may still hold the pipe open when BMO exits.
        process.kill()
        process.wait()


def start_session_log(log_dir=LOG_DIR):
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%SZ")
        fd, log_path = tempfile.mkstemp(prefix=f"bmo-{stamp}-", suffix=".log", dir=log_dir)
        os.close(fd)

        sys.stdout.flush()
        sys.stderr.flush()
        with ExitStack() as cleanup:
            # Keep tee out of BMO's terminal signal group so Ctrl+C can
            # interrupt BMO without cutting off its traceback or shutdown log.
            tee = subprocess.Popen(
                ["tee", "-ap", "--", log_path], stdin=subprocess.PIPE, start_new_session=True,
            )
            cleanup.callback(_drain_tee, tee)
            with tee.stdin as pipe:
                # Redirect descriptors too, for native libraries and child processes.
                for stream_fd in (1, 2):
                    saved_fd = os.dup(stream_fd)
                    cleanup.callback(_restore_fd, saved_fd, stream_fd)
                    os.dup2(pipe.fileno(), stream_fd)
            restore_output = cleanup.pop_all().close
    except OSError as exc:
        print(f"[LOG] Could not start session log: {exc}", file=sys.stderr, flush=True)
        return

    def finish_logging():
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            restore_output()

    # Registered before the GUI's shutdown hook, so this drains after it.
    atexit.register(finish_logging)
    sys.stdout.reconfigure(line_buffering=True)
    print(f"[LOG] Session log: {log_path}")
