"""OSWorld provider for the UTM-bundled QEMU (HVF) running the official Ubuntu-ARM image on macOS.

Drop-in provider for OSWorld v1 main (xlang-ai/OSWorld). It does NOT need VMware Fusion,
Homebrew or sudo: it boots the official `Ubuntu-arm.zip` image (converted to qcow2) with the
QEMU 10.0.12 inside the free UTM.app via the helper in scratch/osworld_eval/adapter/vmctl.py.

Semantics:
  * one qcow2 overlay (backing = base image) is used as the mutable disk; "snapshot revert"
    = drop the overlay + recreate from base + cold boot (guaranteed clean, ~40-90 s on M1 Max)
  * get_ip_address() returns "127.0.0.1:5000:9222:8006:8080" (QEMU user-net hostfwd):
        host 127.0.0.1:5000 -> guest 5000 (OSWorld guest server)
        host 127.0.0.1:9222 -> guest 9222 (Chrome DevTools)
        host 127.0.0.1:8080 -> guest 8080 (VLC)
"""
from __future__ import annotations

import logging
import os
import sys
import threading

from desktop_env.providers.base import VMManager, Provider

logger = logging.getLogger("desktopenv.providers.utmqemu.UTMQemuProvider")
logger.setLevel(logging.INFO)

_ADAPTER_DIR = os.environ.get(
    "OSWORLD_EVAL_ADAPTER",
    os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5, "adapter")),
)
if _ADAPTER_DIR not in sys.path:
    sys.path.insert(0, _ADAPTER_DIR)
import vmctl  # noqa: E402


class UTMQemuVMManager(VMManager):
    """Single-VM registry (the VM is a fixed base image; overlay lives in vmctl.RUN_DIR)."""

    def __init__(self, registry_path: str | None = None):
        self.registry_path = registry_path or os.path.join(vmctl.RUN_DIR, "registry.txt")
        self.lock = threading.Lock()
        os.makedirs(os.path.dirname(self.registry_path), exist_ok=True)
        if not os.path.exists(self.registry_path):
            open(self.registry_path, "w").close()

    def initialize_registry(self, **kwargs):
        pass

    def add_vm(self, vm_path, **kwargs):
        with self.lock:
            lines = [l for l in open(self.registry_path).read().splitlines() if l.strip()]
            entry = f"{vm_path}|free"
            if not any(l.split("|")[0] == vm_path for l in lines):
                lines.append(entry)
            open(self.registry_path, "w").write("\n".join(lines) + "\n")

    def delete_vm(self, vm_path, **kwargs):
        with self.lock:
            lines = [l for l in open(self.registry_path).read().splitlines() if l.strip() and l.split("|")[0] != vm_path]
            open(self.registry_path, "w").write("\n".join(lines) + ("\n" if lines else ""))

    def occupy_vm(self, vm_path, pid, **kwargs):
        self.add_vm(vm_path)
        with self.lock:
            lines = [l for l in open(self.registry_path).read().splitlines() if l.strip()]
            out = [f"{vm_path}|{pid}" if l.split("|")[0] == vm_path else l for l in lines]
            open(self.registry_path, "w").write("\n".join(out) + "\n")

    def list_free_vms(self, **kwargs):
        return [l.split("|")[0] for l in open(self.registry_path).read().splitlines()
                if l.strip() and l.endswith("|free")]

    def check_and_clean(self, **kwargs):
        pass

    def get_vm_path(self, **kwargs):
        vm_path = os.environ.get("OSWORLD_ARM_VM_PATH", vmctl.BASE_IMG)
        self.add_vm(vm_path)
        return vm_path


class UTMQemuProvider(Provider):
    def __init__(self, region: str | None = None):
        super().__init__(region)

    def start_emulator(self, path_to_vm: str, headless: bool = True, os_type: str = "Ubuntu"):
        if vmctl.is_running():
            logger.info("UTMQemu VM already running; waiting for guest server ...")
            vmctl.wait_guest_ready(timeout=120)
            vmctl.set_resolution(1920, 1080)
            return
        logger.info("Starting UTM-QEMU ARM VM (HVF) from a pristine overlay ...")
        # guarantee a clean guest for every fresh DesktopEnv() (base image is never modified)
        vmctl.create_overlay(force=True)
        mem_mb = int(os.environ.get("OSWORLD_VM_MEM_MB", "4096"))
        cpus = int(os.environ.get("OSWORLD_VM_CPUS", "4"))
        logger.info("VM resources: mem_mb=%d cpus=%d", mem_mb, cpus)
        vmctl.start(mem_mb=mem_mb, cpus=cpus, wait=True, timeout=300)

    def get_ip_address(self, path_to_vm: str) -> str:
        # ip:server:chromium:vnc:vlc  (DesktopEnv.rsplit(':', 4) -> 5 parts)
        return f"127.0.0.1:{vmctl.HOST_SERVER_PORT}:{vmctl.HOST_CHROMIUM_PORT}:8006:{vmctl.HOST_VLC_PORT}"

    def save_state(self, path_to_vm: str, snapshot_name: str):
        # Optional: internal qcow2 snapshot (RAM+disk) for fast loadvm; best effort.
        try:
            vmctl.save_snapshot(snapshot_name)
        except Exception as e:  # pragma: no cover
            logger.warning("savevm failed (ignored): %s", e)

    def revert_to_snapshot(self, path_to_vm: str, snapshot_name: str):
        # Cold reset: stop + drop overlay + recreate overlay from base. start_emulator() boots it.
        logger.info("UTMQemu revert: cold reset (overlay from base image)")
        vmctl.stop()
        vmctl.create_overlay(force=True)
        return path_to_vm

    def stop_emulator(self, path_to_vm: str, region=None, *args, **kwargs):
        vmctl.stop()