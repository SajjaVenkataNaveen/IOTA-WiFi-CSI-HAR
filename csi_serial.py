"""Verify the actual receiver port and CSI parser before calibration."""
import time

import serial
from serial.tools import list_ports


class CsiConnectionError(RuntimeError):
    pass


def resolve_port(requested="auto"):
    ports = list(list_ports.comports())
    usb = [p for p in ports if p.vid is not None]
    summary = "; ".join(f"{p.device}: {p.description}" for p in usb) or "none"
    if requested.lower() == "auto":
        native = [p for p in usb if p.vid == 0x303A and p.pid == 0x1001]
        candidates = native or usb
        if len(candidates) != 1:
            raise CsiConnectionError(
                f"Cannot select one receiver automatically. USB ports: {summary}\n"
                "Unplug/reconnect RX to identify its port, then use --port COM<number>."
            )
        selected = candidates[0]
    else:
        selected = next((p for p in ports if p.device.upper() == requested.upper()), None)
        if selected is None:
            raise CsiConnectionError(f"{requested} is unavailable. USB ports: {summary}")
    if "BTHENUM" in selected.hwid.upper() or "BLUETOOTH" in selected.description.upper():
        raise CsiConnectionError(
            f"{selected.device} is Bluetooth, not the ESP32 receiver USB port.\nUSB ports: {summary}\n"
            "Choose the port that disappears when RX is unplugged."
        )
    return selected


def open_csi_serial(requested, baud, parse_csi_line, check_seconds=10):
    selected = resolve_port(requested)
    print(f"Receiver: {selected.device} - {selected.description}", flush=True)
    print(f"Checking actual CSI input for up to {check_seconds:g}s before calibration...", flush=True)
    try:
        ser = serial.Serial(selected.device, baud, timeout=0.25)
    except (serial.SerialException, OSError) as exc:
        raise CsiConnectionError(
            f"Cannot open {selected.device}: {exc}\nClose Serial Monitor/Plotter and other serial readers."
        ) from exc
    byte_count = csi_lines = valid = 0
    first_valid_time = None
    previews = []
    last_status = None
    try:
        # A port can retain CSI from before TX powered off or RX rebooted.
        # Discard the OS backlog and require records spread over real time.
        ser.reset_input_buffer()
        start = time.monotonic()
        while time.monotonic() - start < check_seconds:
            raw = ser.readline()
            byte_count += len(raw)
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("# RX STATUS"):
                last_status = line
            if line.startswith("CSI_DATA"):
                csi_lines += 1
                if parse_csi_line(line) is not None:
                    valid += 1
                    received_at = time.monotonic()
                    if first_valid_time is None:
                        first_valid_time = received_at
                    if valid >= 5 and received_at - first_valid_time >= 1.0:
                        ser.timeout = 1
                        print(f"Serial check passed: {valid} valid CSI records over at least 1 second.", flush=True)
                        return ser
            if line and len(previews) < 4:
                previews.append(repr(line[:240]))
        if byte_count == 0:
            reason = (
                f"{selected.device} opened but received ZERO BYTES.\n"
                "Use RX's native USB, enable USB CDC On Boot, upload RX firmware, then press RESET."
            )
        elif csi_lines == 0:
            reason = (
                f"Received {byte_count} bytes but no CSI_DATA records.\n"
                "Check RX firmware and TX power; RX packets and peer_csi must increase."
            )
        elif valid == 0:
            reason = (
                f"Received {csi_lines} CSI_DATA lines but the parser rejected all of them.\n"
                "Check the 15-field CSV format, complete quoted I/Q list and baud rate."
            )
        else:
            reason = (f"Received {valid} valid CSI records, but no sustained live stream was confirmed "
                      f"within {check_seconds:g}s. Check TX power before calibration.")
        details = "\nRaw output preview:\n" + "\n".join(previews) if previews else ""
        if last_status:
            details += "\nLast RX status:\n" + last_status
        raise CsiConnectionError(reason + details + "\nRun check_esp32.py on this port before training.")
    except BaseException:
        ser.close()
        raise
