
"""Read actual ESP32 serial output without calibration or training."""
import argparse
from contextlib import ExitStack
import math
import sys
import time

import serial
from serial.tools import list_ports

from csi_serial import CsiConnectionError, resolve_port
from iota_csi_4class_har import parse_csi_line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="auto", help="RX USB port, or auto (default)")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--list", action="store_true", help="List ports without opening them")
    parser.add_argument("--capture", help="New file for actual raw serial bytes; refuses overwrite")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 300:
        parser.error("--seconds must be between 0 and 300")
    if args.list:
        for port in list_ports.comports():
            print(f"{port.device}: {port.description}\n  {port.hwid}")
        return 0
    try:
        port = resolve_port(args.port)
        print(f"Reading {port.device}: {port.description}; baud={args.baud}", flush=True)
        print("Press RESET on RX during this check to include boot output.", flush=True)
        counts = {"bytes": 0, "lines": 0, "valid_csi": 0, "rejected_csi": 0}
        shown_csi = 0
        last_status = None
        with ExitStack() as stack:
            capture = stack.enter_context(open(args.capture, "xb")) if args.capture else None
            ser = stack.enter_context(serial.Serial(port.device, args.baud, timeout=0.25))
            start = time.monotonic()
            while time.monotonic() - start < args.seconds:
                raw = ser.readline()
                counts["bytes"] += len(raw)
                if not raw:
                    continue
                counts["lines"] += 1
                if capture:
                    capture.write(raw)
                line = raw.decode("utf-8", errors="replace").strip()
                if line.startswith("CSI_DATA"):
                    key = "valid_csi" if parse_csi_line(line) is not None else "rejected_csi"
                    counts[key] += 1
                    if shown_csi < 5:
                        print(repr(line[:800]), flush=True)
                        shown_csi += 1
                elif line.startswith("# RX STATUS"):
                    last_status = line
                    print(line, flush=True)
                elif counts["lines"] <= 30:
                    print(repr(line[:800]), flush=True)
        print("\nMeasured:", counts)
        if last_status:
            print(last_status)
        if counts["valid_csi"]:
            print("Actual CSI-formatted records arrived and the existing parser accepted them.")
            print("Next run verify_csi.py for 30s to check RX counters, carrier count and rate.")
            return 0
        if counts["bytes"] == 0:
            print("FAIL: ZERO BYTES. Check RX USB/port, CDC setting, uploaded firmware and RESET.")
        elif counts["rejected_csi"]:
            print("FAIL: CSI records arrived but their format was rejected. Inspect the raw lines above.")
        else:
            print("FAIL: Serial output exists but no valid CSI. Check RX packet/CSI counters and TX power.")
        return 1
    except (CsiConnectionError, serial.SerialException, OSError) as exc:
        print(f"FAIL: {exc}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("\nDiagnostic stopped.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
