"""The daemon must never freeze for two days again (20-22 Dec 2026: an A1 data connection with no timeout)."""
import ftplib
import re
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import printer_daemon as d  # noqa: E402


class SilentFtp(threading.Thread):
    """An FTP server whose data connection opens and then never sends a byte."""
    def __init__(self):
        super().__init__(daemon=True)
        self.ctl, self.data = socket.create_server(("127.0.0.1", 0)), socket.create_server(("127.0.0.1", 0))

    def run(self):
        c, _ = self.ctl.accept()
        c.sendall(b"220 hi\r\n")
        for line in c.makefile("r"):
            if line.startswith("PASV"):
                p = self.data.getsockname()[1]
                c.sendall(f"227 ok (127,0,0,1,{p >> 8},{p & 255})\r\n".encode())
            elif line.startswith("RETR"):
                self.held, _ = self.data.accept()
                c.sendall(b"150 go\r\n")
            else:
                c.sendall(b"200 ok\r\n")


class Stuck(unittest.TestCase):
    def test_the_a1_client_is_built_with_a_timeout(self):
        src = (ROOT / "printer_status_fetch.py").read_text()
        self.assertEqual(re.findall(r"ftplib\.FTP\(([^)]*)\)", src), ["timeout=10"])

    def test_a_timeout_on_the_client_reaches_the_data_connection(self):
        s = SilentFtp()
        s.start()
        f = ftplib.FTP(timeout=1)              # the way printer_status_fetch builds it: the socket is attached by hand
        f.af = socket.AF_INET
        f.sock = socket.create_connection(s.ctl.getsockname(), timeout=5)
        f.file = f.sock.makefile("r")
        f.welcome = f.getresp()
        t = time.monotonic()
        with self.assertRaises(TimeoutError):
            f.retrbinary("RETR x", lambda b: None)
        self.assertLess(time.monotonic() - t, 4)

    def test_the_watchdog_exits_a_stuck_daemon(self):
        out = []
        d._last_beat = time.monotonic() - d.STUCK_AFTER_S - 1
        d._watchdog(check_every=0.01, exit_fn=out.append)
        self.assertEqual(out, [1])

    def test_main_starts_the_watchdog(self):
        started = []
        with mock.patch.object(d, "_watchdog", lambda: started.append(1)), mock.patch.object(d, "_running", False):
            d.main()
            time.sleep(0.1)
        self.assertEqual(started, [1])

    def test_the_watchdog_leaves_a_working_daemon_alone(self):
        out = []
        d._beat()
        t = threading.Thread(target=d._watchdog, kwargs={"check_every": 0.01, "exit_fn": out.append}, daemon=True)
        t.start()
        time.sleep(0.2)
        d._running = False
        t.join(2)
        d._running = True
        self.assertEqual(out, [])


if __name__ == "__main__":
    unittest.main()
