import os
import select
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
START_LOG = """\
import atexit, os, signal, subprocess, sys
from pathlib import Path
from session_log import start_session_log

start_session_log(Path(sys.argv[1]))
"""


class SessionLogTests(unittest.TestCase):
    def test_terminal_and_log_output_match_for_each_launch(self):
        program = START_LOG + """\
print(input(), flush=True)
os.write(2, b"native stderr\\n")
subprocess.run([sys.executable, "-c", "print('child stdout')"], check=True)
sys.exit(3)
"""
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp, "logs")
            terminal_outputs = set()
            for message in ("first run", "second run"):
                result = subprocess.run(
                    [sys.executable, "-c", program, str(log_dir)], cwd=ROOT,
                    input=f"{message}\n", capture_output=True, text=True, timeout=5,
                )
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertIn(f"{message}\nnative stderr\nchild stdout\n", result.stdout)
                terminal_outputs.add(result.stdout)
            logs = list(log_dir.glob("*.log"))
            self.assertEqual(len(logs), 2)
            for log in logs:
                self.assertRegex(log.name, r"^bmo-\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}Z-.+\.log$")
            self.assertEqual({log.read_text() for log in logs}, terminal_outputs)

    def test_ctrl_c_keeps_the_traceback_and_shutdown_output(self):
        program = START_LOG + """\
atexit.register(print, "shutdown message")
print("ready")
signal.pause()
"""
        with tempfile.TemporaryDirectory() as tmp:
            with subprocess.Popen(
                [sys.executable, "-c", program, tmp], cwd=ROOT,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, bufsize=0,
            ) as child:
                try:
                    self.assertTrue(select.select([child.stdout], [], [], 5)[0])
                    banner = child.stdout.readline()
                    self.assertIn(b"Session log:", banner)
                    self.assertTrue(select.select([child.stdout], [], [], 5)[0])
                    ready = child.stdout.readline()
                    self.assertEqual(ready, b"ready\n")
                    os.killpg(child.pid, signal.SIGINT)
                    rest, errors = child.communicate(timeout=5)
                finally:
                    if child.poll() is None:
                        child.kill()
                        child.communicate(timeout=5)
            self.assertNotEqual(child.returncode, 0)
            self.assertIn(b"KeyboardInterrupt", rest)
            self.assertIn(b"shutdown message", rest)
            self.assertEqual(errors, b"")
            log, = Path(tmp).glob("*.log")
            self.assertEqual(log.read_bytes(), banner + ready + rest)

    def test_logging_failure_does_not_prevent_bmo_starting(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocked = Path(tmp, "logs")
            blocked.touch()
            result = subprocess.run(
                [sys.executable, "-c", START_LOG + "print('still running')", str(blocked)],
                cwd=ROOT, capture_output=True, text=True, timeout=5,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Could not start session log", result.stderr)
        self.assertEqual(result.stdout, "still running\n")
