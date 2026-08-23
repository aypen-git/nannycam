#!/usr/bin/env python3
"""Find out why a camera will not open, and trigger the macOS permission prompt.

macOS attributes camera access to the *application* hosting the process, not to
the Python binary. A shell-launched script therefore inherits the grant of its
terminal - and an app appears in System Settings > Privacy & Security > Camera
only once it has actually asked. An app that has never requested access is not
"denied", it is simply absent from the list, which looks identical from the
settings panel and is fixed differently.

So run this from the terminal you intend to run the workbench from. The first
open attempt is what raises the prompt.

    python scripts/check_camera.py

If no prompt appears and every device still fails, the grant was denied at some
point and macOS will not ask twice. Reset it yourself with::

    tccutil reset Camera

then run this again. That command clears camera grants for every app, so expect
to re-approve the others the next time each one asks.
"""

from __future__ import annotations

import platform
import subprocess
import sys

import cv2


def named_devices() -> list[str]:
    if platform.system() != "Darwin":
        return []
    try:
        out = subprocess.run(
            ["system_profiler", "SPCameraDataType"],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [
        line.strip().rstrip(":")
        for line in out.splitlines()
        if line.strip().endswith(":")
        and line.startswith("    ")
        and not line.startswith("      ")
    ]


def main() -> int:
    names = named_devices()
    print(f"macOS reports {len(names)} camera(s):")
    for i, name in enumerate(names):
        print(f"  index {i}: {name}")
    if not names:
        print("  (none — on macOS check the device is connected and awake)")
    print()

    backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
    opened = []
    for i, name in enumerate(names or range(4)):
        label = name if names else f"index {i}"
        cap = cv2.VideoCapture(i, backend)
        try:
            if not cap.isOpened():
                print(f"  ✗ {label}: will not open")
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                print(f"  ✗ {label}: opened but returned no frame")
                continue
            h, w = frame.shape[:2]
            print(f"  ✓ {label}: {w}x{h}")
            opened.append(i)
        finally:
            cap.release()

    print()
    if opened:
        print(f"Working device indices: {opened}")
        print("Pick the matching name in the workbench under Live camera / RTSP.")
        return 0

    print("No camera opened.")
    print()
    print("This is a permissions grant, not a broken device — the built-in camera")
    print("failing alongside the others is the tell.")
    print()
    print("1. Run this script from the terminal app you will launch the workbench")
    print("   from. The open attempt above is what raises the macOS prompt.")
    print("2. If a prompt appeared, click Allow, then fully quit and reopen that")
    print("   app — the grant is only read at launch.")
    print("3. If no prompt appeared, access was refused previously and macOS will")
    print("   not ask again. Reset it yourself with:  tccutil reset Camera")
    print("   then run this script once more.")
    print()
    print("For an iPhone over Continuity Camera: same Apple ID, Wi-Fi and")
    print("Bluetooth on, phone locked, rear camera facing the scene.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
