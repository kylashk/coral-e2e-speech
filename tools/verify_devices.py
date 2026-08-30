"""Checks that both accelerators enumerate and that the delegate claims them.

Runs on the Pi. This is the gate M0b sits behind: if the delegate will not load
for usb:0 and usb:1 independently, no latency number measured afterwards means
anything.
"""

import ctypes.util
import platform
import re
import subprocess
import sys

# The accelerator enumerates as Global Unichip when cold and re-enumerates as
# Google after its first inference. Both states are healthy.
USB_IDS = {"1a6e:089a": "cold", "18d1:9302": "initialised"}


def check_host() -> list[str]:
    if platform.system() != "Linux":
        sys.exit(f"run this on the Pi, not {platform.system()}")
    return []


def check_enumeration() -> list[str]:
    try:
        lsusb = subprocess.run(["lsusb"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as err:
        return [f"lsusb failed: {err}"]

    found = [
        (match, USB_IDS[match])
        for line in lsusb.splitlines()
        for match in re.findall(r"[0-9a-f]{4}:[0-9a-f]{4}", line)
        if match in USB_IDS
    ]
    for usb_id, state in found:
        print(f"  found {usb_id} ({state})")
    if len(found) < 2:
        return [f"expected 2 accelerators, saw {len(found)}"]
    return []


def check_library() -> list[str]:
    if ctypes.util.find_library("edgetpu"):
        print("  libedgetpu found")
        return []
    return ["libedgetpu not found, install libedgetpu1-std"]


def check_delegates() -> list[str]:
    try:
        from tflite_runtime.interpreter import load_delegate
    except ImportError:
        return ["tflite_runtime not installed"]

    problems = []
    for index in (0, 1):
        device = f"usb:{index}"
        try:
            load_delegate("libedgetpu.so.1", {"device": device})
        except Exception as err:
            problems.append(f"{device} did not load: {str(err).splitlines()[0]}")
        else:
            print(f"  delegate loaded on {device}")
    return problems


def main() -> None:
    problems = []
    for check in (check_host, check_enumeration, check_library, check_delegates):
        print(f"{check.__name__}:")
        problems += check()

    if problems:
        print("\nproblems:")
        for problem in problems:
            print(f"  {problem}")
        sys.exit(1)
    print("\nboth accelerators are usable")


if __name__ == "__main__":
    main()
