#!/usr/bin/env python3
"""Minimal QEMU-HVF controller for the OSWorld Ubuntu-ARM VM on Apple Silicon Macs.

This lets a Mac (no VMware Fusion, no sudo, no Homebrew) boot the *official*
OSWorld Ubuntu-arm VM image (xlangai/ubuntu_osworld -> Ubuntu-arm.zip) with the
QEMU 10.0.12 binaries bundled inside the free UTM.app (loaded as dylibs through a
tiny launcher compiled from UTM's Apache-2.0 QEMULauncher/Bootstrap.c).

Layout (override with env OSWORLD_EVAL_ROOT):
  $ROOT/vm_arm/ubuntu-arm.qcow2          base image (converted from VMware vmdk, never written)
  $ROOT/vm_arm/run/overlay.qcow2         qcow2 overlay (backing = base); deleted to "revert"
  $ROOT/vm_arm/run/qmp.sock              QMP socket
  $ROOT/vm_arm/run/qemu.log              qemu stderr/stdout
  $ROOT/vm_arm/run/serial.log            guest serial (mostly empty)
  $ROOT/tools/utm5/{Frameworks,qemu}     copied from <volume>/UTM.app/Contents (UTM 5.0.9-2)
  <scratch>/osworld_eval/tools/qemulauncher   our build of UTM QEMULauncher (dlopen wrapper)

CLI:
  python3 vmctl.py start            boot VM (creates overlay if missing) and wait for guest server :5000
  python3 vmctl.py status
  python3 vmctl.py stop
  python3 vmctl.py revert           stop, drop overlay, recreate from base
  python3 vmctl.py screendump OUT.ppm
  python3 vmctl.py qmp '<json>'     raw QMP command
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.dirname(HERE)  # .../scratch/osworld_eval

ROOT = os.environ.get("OSWORLD_EVAL_ROOT", "<T7>/osworld_eval")
BASE_IMG = os.environ.get("OSWORLD_ARM_BASE", os.path.join(ROOT, "vm_arm", "ubuntu-arm.qcow2"))
RUN_DIR = os.environ.get("OSWORLD_ARM_RUN", os.path.join(ROOT, "vm_arm", "run"))
OVERLAY = os.path.join(RUN_DIR, "overlay.qcow2")
QMP_SOCK = os.path.join(RUN_DIR, "qmp.sock")
PID_FILE = os.path.join(RUN_DIR, "qemu.pid")
LOG_FILE = os.path.join(RUN_DIR, "qemu.log")
SERIAL_FILE = os.path.join(RUN_DIR, "serial.log")

UTM5 = os.environ.get("OSWORLD_UTM5", os.path.join(ROOT, "tools", "utm5"))
FW_DIR = os.path.join(UTM5, "Frameworks")
FW_QEMU = os.path.join(FW_DIR, "qemu-aarch64-softmmu.framework", "Versions", "A", "qemu-aarch64-softmmu")
FW_QIMG = os.path.join(FW_DIR, "qemu-img.framework", "Versions", "A", "qemu-img")
LAUNCHER = os.environ.get("OSWORLD_QEMU_LAUNCHER", os.path.join(SCRATCH, "tools", "qemulauncher"))
EFI_CODE = os.path.join(UTM5, "qemu", "edk2-aarch64-code.fd")

# hostfwd ports (host 127.0.0.1) -> guest
# NOTE: host 5000 is taken by macOS AirPlay Receiver and host 8080 by the local planner server,
# so host ports are offset (15000/19222/18080 -> guest 5000/9222/8080).
PORTS = {
    15000: 5000,  # OSWorld guest server (screenshot/execute/setup API)
    19222: 9222,  # Chrome DevTools
    18080: 8080,  # VLC / misc
}


HOST_SERVER_PORT = [h for h, g in PORTS.items() if g == 5000][0]
HOST_CHROMIUM_PORT = [h for h, g in PORTS.items() if g == 9222][0]
HOST_VLC_PORT = [h for h, g in PORTS.items() if g == 8080][0]


def _env() -> dict:
    e = dict(os.environ)
    e["DYLD_FRAMEWORK_PATH"] = FW_DIR
    return e


def qemu_img(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [LAUNCHER, FW_QIMG, *args]
    return subprocess.run(cmd, env=_env(), check=check, capture_output=True, text=True)


def is_running() -> bool:
    if not os.path.exists(PID_FILE):
        return False
    try:
        pid = int(open(PID_FILE).read().strip())
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _pid() -> int | None:
    try:
        return int(open(PID_FILE).read().strip())
    except Exception:
        return None


def create_overlay(force: bool = False) -> None:
    os.makedirs(RUN_DIR, exist_ok=True)
    if os.path.exists(OVERLAY) and not force:
        return
    if os.path.exists(OVERLAY):
        os.remove(OVERLAY)
    for p in (QMP_SOCK, PID_FILE):
        if os.path.exists(p):
            os.remove(p)
    r = qemu_img("create", "-f", "qcow2", "-F", "qcow2", "-b", BASE_IMG, OVERLAY, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"qemu-img create failed: {r.stderr}")


def qmp(cmd: dict, timeout: float = 10.0) -> dict:
    if not os.path.exists(QMP_SOCK):
        raise RuntimeError("QMP socket not found (VM not running?)")
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(QMP_SOCK)
    f = s.makefile("rwb")

    def rd():
        line = f.readline()
        if not line:
            raise RuntimeError("QMP closed")
        return json.loads(line)

    try:
        rd()  # greeting
        f.write(json.dumps({"execute": "qmp_capabilities"}).encode() + b"\n")
        f.flush()
        while True:
            m = rd()
            if "return" in m or "error" in m:
                break
        f.write(json.dumps(cmd).encode() + b"\n")
        f.flush()
        while True:
            m = rd()
            if "return" in m or "error" in m:
                return m
            # ignore async events
    finally:
        try:
            f.close()
        except Exception:
            pass
        s.close()


def hmp(cmd_line: str, timeout: float = 60.0) -> dict:
    return qmp({"execute": "human-monitor-command", "arguments": {"command-line": cmd_line}}, timeout=timeout)


def guest_screenshot(timeout: float = 5.0) -> bytes | None:
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/screenshot" % HOST_SERVER_PORT, timeout=timeout) as r:
            if r.status == 200:
                return r.read()
    except Exception:
        return None
    return None


def set_resolution(width: int = 1920, height: int = 1080, timeout: float = 20.0) -> bool:
    """The ARM image boots at 1280x800 (virtio-gpu default); switch the Xorg mode to 1920x1080."""
    import json as _json
    body = _json.dumps({"command": f"xrandr --output Virtual-1 --mode {width}x{height} 2>&1; echo RC=$?",
                        "shell": True}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/execute" % HOST_SERVER_PORT, data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = r.read().decode("utf-8", "replace")
        return "RC=0" in out
    except Exception as e:
        print("set_resolution failed:", e)
        return False


def wait_guest_ready(timeout: float = 240.0, poll: float = 2.0, proc=None) -> float:
    """Wait until the OSWorld guest HTTP server answers /screenshot. Returns seconds waited."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if guest_screenshot(timeout=3.0) is not None:
            return time.time() - t0
        if proc is not None:
            if proc.poll() is not None:
                raise RuntimeError(f"QEMU exited during boot (rc={proc.returncode}); see " + LOG_FILE)
        elif not is_running() and time.time() - t0 > 10:
            raise RuntimeError("QEMU exited during boot; see " + LOG_FILE)
        time.sleep(poll)
    raise TimeoutError(f"guest server not ready after {timeout}s")


def start(mem_mb: int = 6144, cpus: int = 4, wait: bool = True, timeout: float = 240.0,
          extra_args: list[str] | None = None) -> None:
    if is_running():
        print(f"VM already running pid={_pid()}")
        return
    os.makedirs(RUN_DIR, exist_ok=True)
    create_overlay()
    hostfwd = ",".join(f"hostfwd=tcp:127.0.0.1:{h}-:{g}" for h, g in PORTS.items())
    cmd = [
        LAUNCHER, FW_QEMU,
        "-M", "virt,highmem=on",
        "-cpu", "host",
        "-accel", "hvf",
        "-smp", str(cpus),
        "-m", str(mem_mb),
        "-L", os.path.join(UTM5, "qemu"),
        "-bios", EFI_CODE,
        "-drive", f"if=virtio,format=qcow2,file={OVERLAY},cache=writeback,discard=unmap",
        "-device", "virtio-gpu-pci",
        "-device", "qemu-xhci",
        "-device", "usb-tablet",
        "-device", "usb-kbd",
        "-nic", f"user,model=virtio-net-pci,{hostfwd}",
        "-display", "none",
        "-pidfile", PID_FILE,
        "-qmp", f"unix:{QMP_SOCK},server=on,wait=off",
        "-serial", f"file:{SERIAL_FILE}",
        *(extra_args or []),
    ]
    log = open(LOG_FILE, "ab")
    log.write(f"\n=== start {time.strftime('%F %T')} ===\n".encode())
    log.flush()
    proc = subprocess.Popen(cmd, env=_env(), stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                            start_new_session=True, close_fds=True)
    if wait:
        t = wait_guest_ready(timeout, proc=proc)
        time.sleep(1.0)
        ok = set_resolution(1920, 1080)
        print(f"guest server ready after {t:.1f}s (pid={_pid()}); resolution 1920x1080 set={ok}")


def stop(timeout: float = 20.0) -> None:
    if not is_running():
        print("VM not running")
        return
    pid = _pid()
    try:
        qmp({"execute": "quit"}, timeout=5)
    except Exception:
        pass
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.5)
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
    for p in (PID_FILE, QMP_SOCK):
        try:
            os.remove(p)
        except OSError:
            pass
    print("VM stopped")


def revert(snapshot_name: str | None = None) -> None:
    """Reset the VM to clean state: drop overlay (and recreate from base) then boot.

    If snapshot_name is given and an internal qcow2 snapshot with that name exists,
    loadvm is used instead of a cold reboot (faster; optional).
    """
    if snapshot_name:
        try:
            if is_running():
                r = hmp(f"loadvm {snapshot_name}")
                if "error" not in r and r.get("return", "").strip() == "":
                    print(f"loadvm {snapshot_name} ok")
                    return
        except Exception as e:
            print("loadvm failed:", e)
    stop()
    create_overlay(force=True)
    start()


def save_snapshot(snapshot_name: str = "init_state") -> bool:
    """Save full VM state (RAM+disk) as an internal snapshot of the overlay (qcow2)."""
    try:
        r = hmp(f"savevm {snapshot_name}")
        ok = "error" not in r
        print("savevm:", r)
        return ok
    except Exception as e:
        print("savevm failed:", e)
        return False


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    c = argv[1]
    if c == "start":
        start()
    elif c == "stop":
        stop()
    elif c == "status":
        print("running" if is_running() else "stopped", _pid())
        ok = guest_screenshot() is not None
        print("guest server :5000 reachable:", ok)
    elif c == "revert":
        revert()
    elif c == "savevm":
        save_snapshot(argv[2] if len(argv) > 2 else "init_state")
    elif c == "loadvm":
        print(hmp(f"loadvm {argv[2] if len(argv) > 2 else 'init_state'}"))
    elif c == "screendump":
        out = argv[2]
        r = qmp({"execute": "screendump", "arguments": {"filename": out}})
        print(r)
    elif c == "qmp":
        print(json.dumps(qmp(json.loads(argv[2])), ensure_ascii=False))
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))