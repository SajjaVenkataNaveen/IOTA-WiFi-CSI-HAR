"""Check real serial CSI against both existing parsers before calibration.

This script never trains a model or generates CSI samples. An optional capture
contains only lines actually read from the selected serial port.
"""
import argparse
import ast
import bisect
from collections import Counter
from contextlib import ExitStack
import sys
import time

import numpy as np
import serial
from serial.tools import list_ports

import iota_csi_4class_har as har
from old import parse_csi_line as parse_old


def positive_seconds(value):
    result = float(value)
    if not np.isfinite(result) or result < 5:
        raise argparse.ArgumentTypeError("Use at least 5 seconds (30 recommended).")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Actual RX USB port; check list_ports first")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--seconds", type=positive_seconds, default=30.0)
    parser.add_argument("--capture", help="New text file for actual serial lines; never overwrites a file")
    args = parser.parse_args()

    ports = {p.device.upper(): p for p in list_ports.comports()}
    selected = ports.get(args.port.upper())
    if selected:
        print(f"{selected.device}: {selected.description} [{selected.hwid}]")
        if "BTHENUM" in selected.hwid.upper() or "BLUETOOTH" in selected.description.upper():
            print("FAIL: This is a Bluetooth port. Select the ESP32 receiver's USB port.")
            return 1

    print("Keep the sensing region EMPTY and the boards fixed during this check.")
    records = []
    arrivals = []
    lengths = Counter()
    invalid = 0
    diagnostics = 0
    all_lines = 0
    last_status = None
    status_samples = []
    started = None
    try:
        with ExitStack() as stack:
            capture = stack.enter_context(open(args.capture, "x", encoding="utf-8")) if args.capture else None
            ser = stack.enter_context(serial.Serial(args.port, args.baud, timeout=0.25))
            print("Connected. Waiting 3 seconds for USB/board startup...")
            time.sleep(3)
            ser.reset_input_buffer()
            started = time.monotonic()
            next_report = started + 2
            while time.monotonic() - started < args.seconds:
                raw_line = ser.readline()
                now = time.monotonic()
                if raw_line:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    all_lines += 1
                    if capture:
                        capture.write(line + "\n")
                    if line.startswith("CSI_DATA"):
                        parsed = har.parse_csi_line(line)
                        previous = parse_old(line)
                        try:
                            fields = line.split(",", 14)
                            values = ast.literal_eval(fields[14])
                            if isinstance(values, str):
                                values = ast.literal_eval(values)
                            values = np.asarray(values)
                            # Stricter wire checks than the permissive training parsers.
                            valid = (
                                parsed is not None and previous is not None
                                and len(fields) == 15 and fields[0] == "CSI_DATA"
                                and fields[2].lower() == "02:49:4f:54:41:01"
                                and int(fields[8]) == 6 and int(fields[11]) == 1
                                and int(fields[12]) == 124 and int(fields[13]) == 0
                                and values.shape == (124,)
                                and np.issubdtype(values.dtype, np.integer)
                                and np.all((values >= -128) & (values <= 127))
                                and np.isfinite(parsed["rssi"])
                                and parsed["fft_gain"] == 0 and parsed["agc_gain"] == 0
                                and np.array_equal(parsed["amp"], previous["amp"])
                            )
                        except (ValueError, SyntaxError, TypeError, IndexError):
                            valid = False
                        if valid:
                            records.append(parsed)
                            arrivals.append(now - started)
                            lengths[len(parsed["amp"])] += 1
                        else:
                            invalid += 1
                            if invalid <= 3:
                                print("Rejected CSI line:", repr(line[:240]))
                    else:
                        diagnostics += 1
                        if line.startswith("# RX STATUS"):
                            last_status = line
                            try:
                                status = dict(item.split("=", 1) for item in line.split()[3:])
                                status_samples.append({key: int(value) for key, value in status.items()})
                            except ValueError:
                                print("Unrecognized RX status:", repr(line[:400]))
                        elif diagnostics <= 5:
                            print(line[:400])
                if now >= next_report:
                    print(f"{now - started:5.1f}s: valid={len(records)} invalid={invalid}")
                    if last_status:
                        print(last_status)
                    next_report = now + 2
    except (serial.SerialException, OSError) as exc:
        print(f"FAIL: {exc}")
        print("Close Serial Monitor/Plotter and other Python processes; verify the USB port.")
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted; verification is incomplete. Do not start training yet.")
        return 1

    elapsed = time.monotonic() - started
    print(f"\nRead {all_lines} lines in {elapsed:.1f}s; valid={len(records)}, invalid={invalid}, "
          f"diagnostic/other={diagnostics}")
    print(f"Valid rate: {len(records) / elapsed:.1f} packets/s; amplitude lengths: {dict(lengths)}")
    if last_status:
        print(last_status)
    if not records:
        print("FAIL: No valid real CSI. Check USB, TX packets and RX callback counters before training.")
        return 1

    matrix = np.stack([record["amp"] for record in records])
    active = (np.median(matrix, axis=0) > 1.0) & (np.mean(matrix > 0.5, axis=0) > 0.90)
    active_count = int(active.sum())
    print(f"Active carriers using your EMPTY criterion: {active_count}/{matrix.shape[1]}")
    counts = []
    start = 0.0
    # Count arrivals in the same 2-second / 0.5-second windows as the ML script.
    while start + har.WINDOW_SECONDS <= args.seconds:
        counts.append(bisect.bisect_left(arrivals, start + har.WINDOW_SECONDS)
                      - bisect.bisect_left(arrivals, start))
        start += har.STRIDE_SECONDS
    minimum = min(counts, default=0)
    print(f"Minimum valid packets per full {har.WINDOW_SECONDS:g}s window: {minimum} "
          f"(required: {har.MIN_PACKETS})")

    counters_ok = False
    try:
        first, last = status_samples[0], status_samples[-1]
        required = ("packets", "peer_csi", "serial_records")
        errors = ("invalid_csi", "wrong_format", "queue_drops", "usb_drops", "serial_errors", "bad_probes")
        deltas = {key: last[key] - first[key] for key in required + errors}
        print("RX counter changes during capture:", deltas)
        monotonic = all(
            following["uptime_ms"] > previous["uptime_ms"]
            and all(following[key] >= previous[key] for key in required + errors)
            for previous, following in zip(status_samples, status_samples[1:])
        )
        counters_ok = (len(status_samples) >= 2 and monotonic
                       and all(deltas[key] > 0 for key in required)
                       and all(deltas[key] == 0 for key in errors))
    except (IndexError, KeyError):
        print("Missing RX status counters. Use the provided receiver firmware.")

    passed = (args.seconds >= 30 and len(records) >= har.MIN_PACKETS_PER_CLASS
              and invalid == 0 and lengths == Counter({62: len(records)})
              and active_count >= 40 and minimum >= har.MIN_PACKETS and counters_ok)
    if passed:
        print("PASS: Real serial records passed both parsers, carrier and packet-window checks.")
        print("This confirms acquisition for this capture, not activity-recognition accuracy.")
        return 0
    print("FAIL: Do not train yet. Use a full 30-second EMPTY check, >=700 valid records, "
          ">=40 active carriers, >=80 packets in every 2s window, no invalid records, "
          "and advancing RX packet/CSI counters without new errors or drops.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
