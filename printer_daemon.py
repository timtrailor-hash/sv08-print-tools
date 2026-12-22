#!/usr/bin/env python3
"""Long-running printer monitoring daemon with adaptive polling.

Polls every 30s when either printer is printing, every 5min when idle.
Writes to /tmp/printer_status/status.json on each cycle.
Designed to run as a launchd KeepAlive service.
"""

import configparser
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime

OUTPUT_DIR = "/tmp/printer_status"
STATUS_FILE = os.path.join(OUTPUT_DIR, "status.json")
CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, "print_checkpoint.json")
ALERT_FILE = os.path.join(OUTPUT_DIR, "printer_alerts.jsonl")
POLL_PRINTING = 15    # seconds between polls when printing
POLL_IDLE = 90        # seconds between polls when idle (keeps status.json fresh enough for conv-server /health to stay green; ClaudeControl's red threshold is 300s)
ERROR_BACKOFF = 60    # seconds to wait after consecutive errors
MAX_BACKOFF = 300     # max backoff

# Auto-recovery constants
# DISABLED: Set to 0 — FIRMWARE_RESTART requires explicit approval from Tim.
# When Klipper crashes mid-print, print_stats.state transitions away from "printing" before
# we can query it, so the safety guard is unreliable. Multiple prints were killed by auto-restart.
MAX_RECOVERY_ATTEMPTS = 0       # SET TO 0 — no automatic FIRMWARE_RESTART, ever
RECOVERY_SETTLE_S = 10          # wait for Klipper to settle after crash
RECOVERY_RECONNECT_S = 30       # wait for Klipper to reconnect after FIRMWARE_RESTART

# Reconnect grace period — skip error checks briefly after ethernet reconnect
# Klipper briefly shows "klippy_disconnect"/"error" during MCU reconnect sequence.
RECONNECT_GRACE_S = 60          # seconds to ignore error states after coming back online

# Stuck-cycle watchdog: a cycle that has not finished in this long is hung (a socket with no timeout). The process exits
# and launchd (KeepAlive) starts a fresh one. Far longer than a slow honest cycle: every call in it has its own timeout of
# seconds, and auto-profiling runs in its own thread.
STUCK_AFTER_S = 900
_last_beat = time.monotonic()

# CPU/thermal alert thresholds
CPU_LOAD_WARN = 1.2
CPU_TEMP_WARN = 78.0  # °C (H616 normally runs 70-75°C during printing)

# Auto-profiling state
_last_profiled_file = None
_profiling_in_progress = False

# saved_variables.cfg validation
_SAVED_VAR_CHECK_INTERVAL = 300  # 5 minutes
_last_saved_var_check = 0
_last_corruption_alerted = False  # Only alert once per corruption episode

# Error alerting state
_last_alerted_state = {"sv08": None, "a1": None}

# Auto-recovery state
_recovery_attempts = 0
_last_print_file = None           # reset recovery counter on new print
_recovery_in_progress = False

# Reconnect grace period tracking
_last_offline_time = 0.0         # last time sv08 was unreachable (epoch seconds)

# Layer timing tracking (for extrapolation on resume)
_layer_times = []          # list of (layer_num, timestamp) for recent layer changes
_last_tracked_layer = 0    # last layer number we recorded
_was_sv08_printing = False  # track print→idle transition to clear checkpoint

# CPU/thermal monitoring state
_last_cpu_alert_time = 0
_CPU_ALERT_COOLDOWN = 1800  # don't re-alert within 30 min

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Graceful shutdown
_running = True

def _shutdown(sig, frame):
    global _running
    _running = False

signal.signal(signal.SIGTERM, _shutdown)
signal.signal(signal.SIGINT, _shutdown)


def _beat():
    global _last_beat
    _last_beat = time.monotonic()


def _watchdog(check_every=30, exit_fn=os._exit):
    """Exit when the main loop has not come round for STUCK_AFTER_S. Exiting cannot harm a print: what this
    daemon sends a printer (M220 auto-speed, SAVE_VARIABLE, the profile upload) goes as single requests with timeouts of
    seconds, all long over by the time this fires."""
    while _running:
        time.sleep(check_every)
        stuck = time.monotonic() - _last_beat
        if stuck > STUCK_AFTER_S:
            print(f"[{datetime.now().isoformat()}] WATCHDOG: no cycle finished for {stuck:.0f}s; exiting so launchd restarts me")
            sys.stdout.flush()
            exit_fn(1)
            return


def is_printing(data):
    """Check if either printer is actively printing."""
    printers = data.get("printers", {})
    for name, info in printers.items():
        if not info.get("online"):
            continue
        state = (info.get("state") or "").lower()
        if state in ("printing", "running"):
            return True
    return False


def _auto_profile(filename):
    """Run gcode_profile.py in background for a new print file."""
    global _profiling_in_progress
    _profiling_in_progress = True
    try:
        print(f"[{datetime.now().isoformat()}] AUTO-PROFILE: analyzing {filename}")
        sys.stdout.flush()
        result = subprocess.run(
            [sys.executable, "gcode_profile.py", "--file", filename],
            capture_output=True, text=True, timeout=300,
            cwd=os.path.dirname(os.path.abspath(__file__))
        )
        if result.returncode == 0:
            print(f"[{datetime.now().isoformat()}] AUTO-PROFILE: done for {filename}")
            # Note: do NOT auto-enable autospeed here — respect the user's toggle.
            # Profile data is available whenever autospeed is turned on.
        else:
            print(f"[{datetime.now().isoformat()}] AUTO-PROFILE: failed: {result.stderr[:200]}")
        sys.stdout.flush()
    except subprocess.TimeoutExpired:
        print(f"[{datetime.now().isoformat()}] AUTO-PROFILE: timed out (>300s)")
        sys.stdout.flush()
    except Exception as e:
        print(f"[{datetime.now().isoformat()}] AUTO-PROFILE: error: {e}")
        sys.stdout.flush()
    finally:
        _profiling_in_progress = False


def _check_auto_profile(data, force_check=False):
    """Trigger auto-profiling when a Sovol print is running without a profile.

    Called on every poll. On layer changes, force_check=True bypasses the
    _last_profiled_file cache so we verify the profile still exists.
    """
    global _last_profiled_file
    if _profiling_in_progress:
        return
    sovol = data.get("printers", {}).get("sovol", {})
    if not sovol.get("online"):
        return
    state = (sovol.get("state") or "").lower()
    filename = sovol.get("filename")
    if state != "printing" or not filename:
        return
    # Skip quick check if we already profiled this file (unless layer changed)
    if filename == _last_profiled_file and not force_check:
        return
    # Verify profile actually exists and is valid for this file
    try:
        from gcode_profile import load_profile
        existing = load_profile(filename)
        if existing:
            _last_profiled_file = filename
            return
    except Exception:
        pass
    # No valid profile — auto-generate
    _last_profiled_file = filename  # prevent duplicate triggers
    thread = threading.Thread(target=_auto_profile, args=(filename,), daemon=True)
    thread.start()


def _save_checkpoint(data):
    """Save print position checkpoint for crash recovery.

    Writes layer, progress, Z height, filename, speed, and timestamp
    every poll cycle while printing. Used to determine where a print
    was when a crash/shutdown occurred.

    Also tracks layer change timestamps to compute avg_layer_duration_s,
    which gcode_resume.py uses for time-based layer extrapolation when
    the checkpoint is stale (daemon was down during crash).
    """
    global _layer_times, _last_tracked_layer

    sovol = data.get("printers", {}).get("sovol", {})
    state = (sovol.get("state") or "").lower()
    if state != "printing":
        return

    cur_layer = sovol.get("current_layer", 0)
    now = time.time()

    # Track layer transitions
    if cur_layer > 0 and cur_layer != _last_tracked_layer:
        _layer_times.append((cur_layer, now))
        _last_tracked_layer = cur_layer
        # Keep last 10 transitions
        if len(_layer_times) > 10:
            _layer_times = _layer_times[-10:]

    # Compute average layer duration from recent transitions
    avg_layer_duration = 0.0
    last_layer_change_iso = ""
    if len(_layer_times) >= 2:
        deltas = []
        for i in range(1, len(_layer_times)):
            layer_delta = _layer_times[i][0] - _layer_times[i - 1][0]
            time_delta = _layer_times[i][1] - _layer_times[i - 1][1]
            if layer_delta > 0:
                deltas.append(time_delta / layer_delta)
        if deltas:
            avg_layer_duration = sum(deltas) / len(deltas)
    if _layer_times:
        last_layer_change_iso = datetime.fromtimestamp(_layer_times[-1][1]).isoformat()

    checkpoint = {
        "timestamp": datetime.now().isoformat(),
        "filename": sovol.get("filename", ""),
        "state": state,
        "progress_pct": sovol.get("progress", 0),
        "current_layer": cur_layer,
        "total_layers": sovol.get("total_layers", 0),
        "z_position": sovol.get("z_position", 0),
        "print_duration_s": sovol.get("print_duration", 0),
        "speed_factor": sovol.get("speed_factor", 1.0),
        "bed_temp": sovol.get("bed_temp", 0),
        "nozzle_temp": sovol.get("nozzle_temp", 0),
        "filament_used_mm": sovol.get("filament_used_mm", 0),
        "avg_layer_duration_s": round(avg_layer_duration, 2),
        "last_layer_change_time": last_layer_change_iso,
    }

    try:
        with open(CHECKPOINT_FILE, "w") as f:
            json.dump(checkpoint, f, indent=2)
    except Exception as e:
        print(f"[{datetime.now().isoformat()}] CHECKPOINT: write error: {e}")
        sys.stdout.flush()


def _write_alert(alert_dict):
    """Append an alert to the JSONL file for conversation_server to broadcast."""
    try:
        with open(ALERT_FILE, "a") as f:
            f.write(json.dumps(alert_dict) + "\n")
    except Exception as e:
        print(f"[{datetime.now().isoformat()}] ALERT: write error: {e}")
        sys.stdout.flush()


def _get_moonraker_base():
    """Return the Moonraker base URL for the SV08."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from printer_config import SOVOL_IP, MOONRAKER_PORT
        return f"http://{SOVOL_IP}:{MOONRAKER_PORT}"
    except ImportError:
        return None


def _moonraker_post(path, data=None, timeout=10):
    """Send a POST request to Moonraker. Returns response dict or None."""
    base = _get_moonraker_base()
    if not base:
        return None
    url = f"{base}{path}"
    body = json.dumps(data).encode() if data else b""
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"} if data else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except Exception as e:
        print(f"[{datetime.now().isoformat()}] MOONRAKER POST {path} failed: {e}")
        sys.stdout.flush()
        return None


def _moonraker_get(path, timeout=5):
    """Send a GET request to Moonraker. Returns response dict or None."""
    base = _get_moonraker_base()
    if not base:
        return None
    url = f"{base}{path}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read())
    except Exception:
        return None


def _check_cpu_thermal():
    """Query Moonraker for host CPU load and temperature, alert if high.

    Uses /machine/proc_stats which returns cpu_temp and moonraker_stats
    with per-sample cpu_usage percentages. We derive sysload from the
    latest sample's cpu_usage (0-100%) and the cpu count.
    """
    global _last_cpu_alert_time
    now = time.time()

    proc = _moonraker_get("/machine/proc_stats")
    if not proc:
        return
    result = proc.get("result", {})
    cpu_temp = result.get("cpu_temp", 0)

    # Derive sysload from moonraker_stats cpu_usage percentage
    sysload = 0
    cpu_count = result.get("system_info", {}).get("cpu_info", {}).get("cpu_count", 4)
    ms = result.get("moonraker_stats", [])
    if ms:
        # cpu_usage is 0-100% across all cores; convert to load-average-like number
        sysload = ms[-1].get("cpu_usage", 0) / 100.0 * cpu_count

    alerts = []
    if sysload > CPU_LOAD_WARN:
        alerts.append(f"sysload={sysload:.2f} (>{CPU_LOAD_WARN})")
    if cpu_temp > CPU_TEMP_WARN:
        alerts.append(f"cpu_temp={cpu_temp:.1f}°C (>{CPU_TEMP_WARN}°C)")

    if alerts and (now - _last_cpu_alert_time > _CPU_ALERT_COOLDOWN):
        _last_cpu_alert_time = now
        msg = f"SV08 HOST WARNING: {', '.join(alerts)}"
        print(f"[{datetime.now().isoformat()}] {msg}")
        sys.stdout.flush()
        _write_alert({
            "type": "printer_alert",
            "printer": "sv08",
            "event": "cpu_thermal_warning",
            "message": msg,
            "sysload": sysload,
            "cpu_temp": cpu_temp,
        })


_CORRUPTION_ALERT_STATE = os.path.expanduser("~/.claude/sv08_corruption_alerted")


def _alert_corruption(message, fingerprint):
    """Alert at most once per DISTINCT corruption, across daemon restarts.

    The in-memory flag alone re-alerted on every reload of this daemon, which
    is how a single known problem produced a stream of identical emails. The
    fingerprint is the broken file's content, so the same breakage never
    alerts twice and a genuinely new one still does.
    """
    global _last_corruption_alerted
    if _last_corruption_alerted:
        return
    try:
        with open(_CORRUPTION_ALERT_STATE) as f:
            if f.read().strip() == fingerprint:
                _last_corruption_alerted = True
                return  # already told him about exactly this
    except OSError:
        pass
    _last_corruption_alerted = True
    try:
        os.makedirs(os.path.dirname(_CORRUPTION_ALERT_STATE), exist_ok=True)
        with open(_CORRUPTION_ALERT_STATE, "w") as f:
            f.write(fingerprint)
    except OSError:
        pass
    _write_alert({
        "type": "printer_alert",
        "printer": "sv08",
        "event": "config_corruption",
        "message": message,
    })


def _clear_corruption_alert():
    """Forget the alerted-about corruption once the file is healthy again."""
    global _last_corruption_alerted
    _last_corruption_alerted = False
    try:
        os.remove(_CORRUPTION_ALERT_STATE)
    except OSError:
        pass


def _validate_saved_variables():
    """Check saved_variables.cfg for corruption before Klipper does.

    Fetches the file from Moonraker, parses with ConfigParser, and
    auto-fixes duplicate keys by keeping the last value. Only alerts
    ONCE per corruption episode (resets when file becomes valid).
    """
    global _last_saved_var_check, _last_corruption_alerted
    now = time.time()
    if now - _last_saved_var_check < _SAVED_VAR_CHECK_INTERVAL:
        return
    _last_saved_var_check = now

    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from printer_config import SOVOL_IP, MOONRAKER_PORT
    except ImportError:
        return

    url = f"http://{SOVOL_IP}:{MOONRAKER_PORT}/server/files/config/saved_variables.cfg"
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            content = r.read().decode("utf-8", errors="replace")
    except Exception:
        return  # Printer offline — skip

    # Try parsing — ConfigParser raises on duplicates by default
    cp = configparser.ConfigParser(strict=True)
    try:
        cp.read_string(content)
        if _last_corruption_alerted or os.path.exists(_CORRUPTION_ALERT_STATE):
            print(f"[{datetime.now().isoformat()}] saved_variables.cfg is now valid again")
            sys.stdout.flush()
            _clear_corruption_alert()
        return  # File is valid
    except (configparser.DuplicateOptionError, configparser.Error) as e:
        print(f"[{datetime.now().isoformat()}] CORRUPTION DETECTED in saved_variables.cfg: {e}")
        sys.stdout.flush()

    # Only repair when the printer is idle. Writing this file mid-print races
    # Klipper's own SAVE_VARIABLE writes, which is how the orphan lines appear
    # in the first place. Fail closed: if the state cannot be read, do nothing.
    info = _moonraker_get("/printer/objects/query?print_stats")
    state = None
    if info:
        state = info.get("result", {}).get("status", {}).get(
            "print_stats", {}).get("state")
    if state is None or state in ("printing", "paused"):
        # Log only. A scheduled repair that is simply waiting its turn is not
        # news, and emailing it every cycle is the flood this check exists to
        # avoid. He hears from us only if the repair actually fails.
        print(f"[{datetime.now().isoformat()}] AUTO-FIX DEFERRED: printer state={state}")
        sys.stdout.flush()
        return  # retried on the next interval once the job ends

    # Repair by asking Klipper to rewrite the file from its own in-memory
    # variables. ConfigParser(strict=False) is NOT enough here: a line with no
    # "=" (e.g. a bare "'0.0'" left by a half-written key) raises regardless of
    # strict, which is why every previous auto-fix attempt failed silently.
    # Letting Klipper write also keeps file and memory in step; uploading the
    # file behind Klipper's back does not, and is overwritten on its next save.
    try:
        varname = "last_saved_var_repair"
        resp = _moonraker_post(
            "/printer/gcode/script",
            {"script": f"SAVE_VARIABLE VARIABLE={varname} VALUE={int(now)}"},
        )
        if resp is None:
            raise RuntimeError("SAVE_VARIABLE call failed")

        with urllib.request.urlopen(url, timeout=5) as r:
            after = r.read().decode("utf-8", errors="replace")
        configparser.ConfigParser(strict=True).read_string(after)
        print(f"[{datetime.now().isoformat()}] AUTO-FIX: Klipper rewrote saved_variables.cfg, now parses clean")
        sys.stdout.flush()
        _clear_corruption_alert()
        return  # repaired; success is silent
    except Exception as fix_err:
        print(f"[{datetime.now().isoformat()}] AUTO-FIX FAILED: {fix_err}")
        sys.stdout.flush()

    # A failed repair is worth exactly one email, keyed on the broken content,
    # so a daemon reload or a second attempt on the same breakage stays quiet.
    _alert_corruption(
        f"SV08 saved_variables.cfg is corrupted and the repair FAILED: {fix_err}",
        hashlib.sha256(content.encode("utf-8", "replace")).hexdigest(),
    )


def _attempt_recovery():
    """Attempt auto-recovery after a Klipper crash/shutdown.

    Sequence: wait → FIRMWARE_RESTART → verify ready → reheat bed → alert.
    Returns True if recovery succeeded, False otherwise.
    SAFETY: Never sends FIRMWARE_RESTART if a print is active or paused.
    """
    global _recovery_attempts, _recovery_in_progress
    _recovery_in_progress = True

    try:
        # SAFETY GUARD: never restart Klipper if a print is running or paused
        try:
            info = _moonraker_get("/printer/objects/query?print_stats")
            print_state = (info or {}).get("result", {}).get("status", {}).get(
                "print_stats", {}).get("state", "unknown")
            if print_state in ("printing", "paused"):
                print(f"[{datetime.now().isoformat()}] RECOVERY: BLOCKED — print is {print_state}. "
                      f"Will NOT send FIRMWARE_RESTART. Manual intervention required.")
                sys.stdout.flush()
                return False
        except Exception as e:
            print(f"[{datetime.now().isoformat()}] RECOVERY: could not check print state ({e}), aborting for safety")
            sys.stdout.flush()
            return False

        _recovery_attempts += 1
        attempt = _recovery_attempts
        print(f"[{datetime.now().isoformat()}] RECOVERY: attempt {attempt}/{MAX_RECOVERY_ATTEMPTS}")
        sys.stdout.flush()

        # Step 1: Wait for Klipper to settle
        print(f"[{datetime.now().isoformat()}] RECOVERY: waiting {RECOVERY_SETTLE_S}s for Klipper to settle")
        sys.stdout.flush()
        time.sleep(RECOVERY_SETTLE_S)

        # Step 2: Send FIRMWARE_RESTART
        print(f"[{datetime.now().isoformat()}] RECOVERY: sending FIRMWARE_RESTART")
        sys.stdout.flush()
        result = _moonraker_post("/printer/firmware_restart")
        if result is None:
            print(f"[{datetime.now().isoformat()}] RECOVERY: FIRMWARE_RESTART failed — Moonraker unreachable")
            sys.stdout.flush()
            return False

        # Step 3: Wait for Klipper to reconnect
        print(f"[{datetime.now().isoformat()}] RECOVERY: waiting {RECOVERY_RECONNECT_S}s for reconnect")
        sys.stdout.flush()
        time.sleep(RECOVERY_RECONNECT_S)

        # Step 4: Verify Klipper state is 'ready'
        info = _moonraker_get("/printer/info")
        if not info:
            print(f"[{datetime.now().isoformat()}] RECOVERY: cannot reach Moonraker after restart")
            sys.stdout.flush()
            return False

        state = info.get("result", {}).get("state", "unknown")
        if state != "ready":
            print(f"[{datetime.now().isoformat()}] RECOVERY: Klipper state is '{state}', not 'ready'")
            sys.stdout.flush()
            return False

        print(f"[{datetime.now().isoformat()}] RECOVERY: Klipper is ready!")
        sys.stdout.flush()

        # Step 5: Reheat bed from checkpoint
        bed_temp = 60  # default
        checkpoint_info = ""
        try:
            with open(CHECKPOINT_FILE) as f:
                cp = json.load(f)
            bed_temp = int(cp.get("bed_temp", 60)) or 60
            checkpoint_info = (f"Last checkpoint: {cp.get('progress_pct', 0):.1f}% "
                             f"(layer {cp.get('current_layer', '?')}/{cp.get('total_layers', '?')}, "
                             f"Z={cp.get('z_position', '?')}mm, "
                             f"file={cp.get('filename', '?')})")
        except Exception:
            checkpoint_info = "No checkpoint available"

        print(f"[{datetime.now().isoformat()}] RECOVERY: reheating bed to {bed_temp}°C")
        sys.stdout.flush()
        _moonraker_post("/printer/gcode/script",
                        {"script": f"M140 S{bed_temp}"})

        # Step 6: Send alert with recovery details
        msg = (f"SV08 Max RECOVERED (attempt {attempt}). "
               f"Bed reheating to {bed_temp}°C. {checkpoint_info}")
        print(f"[{datetime.now().isoformat()}] RECOVERY: {msg}")
        sys.stdout.flush()
        _write_alert({
            "type": "printer_alert",
            "printer": "sv08",
            "event": "auto_recovery_success",
            "message": msg,
        })
        return True

    except Exception as e:
        print(f"[{datetime.now().isoformat()}] RECOVERY: unexpected error: {e}")
        sys.stdout.flush()
        return False
    finally:
        _recovery_in_progress = False


def _check_error_states(data):
    """Detect printer error/shutdown states and attempt auto-recovery.

    Checks for: error, shutdown, klippy_shutdown, disconnect.
    Only alerts once per error state transition (not every poll).
    On SV08 crash: attempts FIRMWARE_RESTART + reheat up to MAX_RECOVERY_ATTEMPTS times.
    """
    global _recovery_attempts
    error_states = {"error", "shutdown", "klippy_shutdown", "klippy_disconnect"}

    # Check SV08
    sovol = data.get("printers", {}).get("sovol", {})
    sv08_state = (sovol.get("state") or "unknown").lower()

    # Reconnect grace period — skip error checks for 60s after ethernet reconnect.
    # Klipper reliably shows "klippy_disconnect"/"error" during the MCU reconnect sequence,
    # which would otherwise trigger spurious alerts/restarts.
    secs_since_offline = time.time() - _last_offline_time
    if sv08_state in error_states and secs_since_offline < RECONNECT_GRACE_S:
        print(f"[{datetime.now().isoformat()}] GRACE: ignoring sv08 state '{sv08_state}' "
              f"— {secs_since_offline:.0f}s since last offline (grace={RECONNECT_GRACE_S}s)")
        sys.stdout.flush()
        return

    if sv08_state in error_states and _last_alerted_state["sv08"] != sv08_state:
        _last_alerted_state["sv08"] = sv08_state

        # Try to get more detail from Moonraker
        error_msg = ""
        try:
            import urllib.request
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from printer_config import SOVOL_IP, MOONRAKER_PORT
            url = f"http://{SOVOL_IP}:{MOONRAKER_PORT}/printer/info"
            with urllib.request.urlopen(url, timeout=5) as r:
                info = json.loads(r.read())
            error_msg = info.get("result", {}).get("state_message", "")
        except Exception:
            pass

        # Read last checkpoint for context
        checkpoint_info = ""
        try:
            with open(CHECKPOINT_FILE) as f:
                cp = json.load(f)
            checkpoint_info = (f" Last checkpoint: {cp.get('progress_pct', 0):.1f}% "
                             f"(layer {cp.get('current_layer', '?')}/{cp.get('total_layers', '?')}, "
                             f"Z={cp.get('z_position', '?')}mm)")
        except Exception:
            pass

        short_error = error_msg.split("\n")[0][:100] if error_msg else sv08_state
        alert = {
            "type": "printer_alert",
            "printer": "sv08",
            "event": "firmware_error",
            "message": f"SV08 Max FIRMWARE ERROR: {short_error}.{checkpoint_info}",
        }
        _write_alert(alert)
        print(f"[{datetime.now().isoformat()}] ALERT: SV08 error state '{sv08_state}': {short_error}")
        sys.stdout.flush()

        # FIRMWARE_RESTART requires explicit approval — suggest only, never auto-send.
        suggest_msg = (f"SV08 Max in '{sv08_state}' state. "
                       f"FIRMWARE_RESTART may be needed — awaiting your explicit approval.")
        print(f"[{datetime.now().isoformat()}] SUGGEST: {suggest_msg}")
        sys.stdout.flush()
        _write_alert({
            "type": "printer_alert",
            "printer": "sv08",
            "event": "recovery_suggested",
            "message": suggest_msg,
        })
    elif sv08_state not in error_states:
        _last_alerted_state["sv08"] = None

    # Check A1
    bambu = data.get("printers", {}).get("bambu", {})
    a1_state = (bambu.get("state") or "unknown").lower()

    if a1_state in error_states and _last_alerted_state["a1"] != a1_state:
        _last_alerted_state["a1"] = a1_state
        alert = {
            "type": "printer_alert",
            "printer": "a1",
            "event": "firmware_error",
            "message": f"Bambu A1 ERROR: printer in {a1_state} state",
        }
        _write_alert(alert)
        print(f"[{datetime.now().isoformat()}] ALERT: A1 error state '{a1_state}'")
        sys.stdout.flush()
    elif a1_state not in error_states:
        _last_alerted_state["a1"] = None


def run_fetch():
    """Run one fetch cycle. Returns the data dict."""
    import printer_status_fetch as fetch
    data = {"timestamp": datetime.now().isoformat(), "printers": {}}
    data["printers"]["sovol"] = fetch.fetch_sovol()
    data["printers"]["bambu"] = fetch.fetch_bambu()
    data["printers"]["snapmaker"] = fetch.fetch_u1()

    with open(STATUS_FILE, "w") as f:
        json.dump(data, f, indent=2)

    return data


def main():
    global _recovery_attempts, _last_print_file, _was_sv08_printing, _last_offline_time
    consecutive_errors = 0
    last_sovol_layer = None

    print(f"[{datetime.now().isoformat()}] Printer daemon starting (PID {os.getpid()})")
    print(f"  Polling: {POLL_PRINTING}s printing / {POLL_IDLE}s idle")
    print(f"  Auto-profiling: enabled (triggers on new print or missing profile)")
    recovery_status = "DISABLED — FIRMWARE_RESTART requires explicit approval" if MAX_RECOVERY_ATTEMPTS == 0 else f"enabled (max {MAX_RECOVERY_ATTEMPTS} attempts)"
    print(f"  Auto-recovery: {recovery_status}")
    print(f"  CPU monitoring: sysload>{CPU_LOAD_WARN}, temp>{CPU_TEMP_WARN}°C")
    sys.stdout.flush()

    _beat()
    threading.Thread(target=_watchdog, name="watchdog", daemon=True).start()

    while _running:
        _beat()
        try:
            data = run_fetch()
            consecutive_errors = 0

            # Save position checkpoint while printing
            _save_checkpoint(data)

            # Clear checkpoint when print completes successfully (not on error/crash)
            sovol_state_raw = (data.get("printers", {}).get("sovol", {}).get("state") or "").lower()
            sv08_printing_now = sovol_state_raw == "printing"
            if _was_sv08_printing and not sv08_printing_now:
                # Only clear on clean finish (standby/complete/ready), NOT on error
                if sovol_state_raw in ("standby", "complete", "ready", "idle"):
                    if os.path.exists(CHECKPOINT_FILE):
                        try:
                            os.remove(CHECKPOINT_FILE)
                            print(f"[{datetime.now().isoformat()}] CHECKPOINT: cleared (print finished, state={sovol_state_raw})")
                            sys.stdout.flush()
                        except OSError:
                            pass
            _was_sv08_printing = sv08_printing_now

            # Track offline → online transitions for reconnect grace period
            if not data.get("printers", {}).get("sovol", {}).get("online", False):
                _last_offline_time = time.time()

            # Check for firmware errors/shutdowns — alerts only, no auto-restart
            _check_error_states(data)

            # Reset recovery counter and layer timing when a new print starts
            sovol = data.get("printers", {}).get("sovol", {})
            cur_file = sovol.get("filename", "")
            if cur_file and cur_file != _last_print_file:
                _last_print_file = cur_file
                if _recovery_attempts > 0:
                    print(f"[{datetime.now().isoformat()}] RECOVERY: counter reset (new print: {cur_file})")
                    sys.stdout.flush()
                _recovery_attempts = 0
                _layer_times.clear()
                _last_tracked_layer = 0

            # Validate saved_variables.cfg periodically (prevent race condition corruption)
            _validate_saved_variables()

            # CPU/thermal monitoring while printing
            if is_printing(data):
                _check_cpu_thermal()

            # Auto-profile check — on new print AND on each layer change
            cur_layer = sovol.get("current_layer")
            layer_changed = (cur_layer != last_sovol_layer)
            if layer_changed:
                last_sovol_layer = cur_layer
            _check_auto_profile(data, force_check=layer_changed)

            printing = is_printing(data)
            interval = POLL_PRINTING if printing else POLL_IDLE

            sovol_state = sovol.get("state", "offline")
            bambu_state = data["printers"].get("bambu", {}).get("state", "offline")
            print(f"[{datetime.now().isoformat()}] "
                  f"SV08={sovol_state} A1={bambu_state} "
                  f"next={interval}s")
            sys.stdout.flush()

        except Exception as e:
            consecutive_errors += 1
            interval = min(ERROR_BACKOFF * consecutive_errors, MAX_BACKOFF)
            print(f"[{datetime.now().isoformat()}] ERROR ({consecutive_errors}): {e} "
                  f"retry in {interval}s")
            sys.stdout.flush()

        # Sleep in small increments so SIGTERM is responsive
        deadline = time.time() + interval
        while _running and time.time() < deadline:
            _beat()
            time.sleep(1)

    print(f"[{datetime.now().isoformat()}] Daemon shutting down gracefully")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
