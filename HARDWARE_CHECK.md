# Hardware diagnosis and repair — 14 November 2026

The connected receiver initially had `ESP32-C6-DEV-KIT-N8-DemoTest` factory
firmware (IDF `v5.4.3-1-gc94fdcdb48`), not the CSI receiver application. This was
confirmed by reading its application header at flash address `0x10000`.
COM7 and COM9 on this computer were Bluetooth ports, so opening either did not
connect the Python pipeline to the ESP32's native USB output.

## Confirmed devices and installed firmware

| Role | Chip | Factory base MAC | Native USB | UART bridge | Flash |
| --- | --- | --- | --- | --- | --- |
| RX | ESP32-C6 rev 0.2 | a0:f2:62:4c:64:a0 | COM20 | COM19 | 8 MB |
| TX | ESP32-C6 rev 0.2 | a0:f2:62:4c:68:3c | COM18 | COM17 | 8 MB |

Both boards received the compiled Arduino-ESP32 3.3.12 / IDF 5.5.5 sketches.
esptool verified the hashes of all written bootloader, partition and application
data. The tested 4 MB layout uses the first 4 MB of each 8 MB device.
No full-chip erase was performed. The sketches assign separate local Wi-Fi
MACs `02:49:4f:54:41:02` (RX) and `02:49:4f:54:41:01` (TX); these differ from
the factory identities used to verify the physical boards.

Complete original flash backups were made before programming:

- `.build/receiver_before_csi.bin`: 8388608 bytes,
  SHA-256 `28EE0082441EE94445E501C3ED4D07BC1A679210C195BA0BBB7EF7ACEC80557D`.
- `.build/transmitter_before_csi.bin`: 8388608 bytes,
  SHA-256 `B9DE96182902BA192603057A297871096843E6F63E09E63CF4D08671D41FE191`.

Windows temporarily reported that COM20 was not functioning. A receiver USB
unplug/reconnect restored access; resetting through COM19 alone did not resolve
that host connection error.

## Measured initial acquisition

With both boards connected to laptop USB:

- TX sent approximately 100 probes/second. One status observation reported
  `submitted=1984`, `mac_ack_ok=1984`, `mac_ack_fail=0`, `submit_errors=0`.
- RX diagnostic captured **510 valid CSI records in a five-second read**, with
  **zero parser rejections**. That diagnostic includes startup/backlogged output;
  use the separate sustained verifier for an accurate steady acquisition rate.
- Real callbacks reported `raw_len=128`, `rx_format=1`, channel 6. Exported
  vectors contained 124 signed values / 62 complex carrier amplitudes.
- Both original Python parsers were run over all 510 real captured records.
  Both accepted every record and produced identical amplitude arrays.
- RX callback and matching-source counters increased. `invalid_csi=0`,
  `wrong_format=0`, `serial_errors=0`, `bad_probes=0`.
- Cumulative USB/queue drops existed from periods when the port was closed;
  sustained verification checks that those counters do not grow while reading.

The real raw capture is `.build/receiver_reconnected_live.txt`.

## Python repair

- `csi_serial.py` selects an unambiguous native USB candidate, rejects Bluetooth
  and checks for actual parser-compatible input before calibration.
- Both training scripts now use that check, with default `--port auto`. When
  both native USB ports are present, use explicit `--port COM20` for RX.
- `check_esp32.py` now accepts `--port`, `--baud`, `--seconds`, `--list` and
  `--capture`, and reports byte and valid/rejected CSI counts.
- Original files are preserved in `.build/python_before_serial_fix/`.
- AST comparison confirmed every non-main function in both training scripts is
  unchanged, including parsing, collection, features, training and live detection.
- Syntax checks and port/error-handling tests passed. The COM7 training command
  now stops immediately with an accurate Bluetooth-port explanation.

## Power-bank verification

The user returned TX to the power bank, reported approximately two metres of
separation, and cleared the sensing region. The following real command passed:

```powershell
python verify_csi.py --port COM20 --baud 921600 --seconds 30 --capture .build\powerbank_2m_30s.txt
```

| Measurement | Actual result | Existing pipeline requirement |
| --- | --- | --- |
| Valid CSI records | **2961 in 30.0 seconds** | old.py initial EMPTY: 1000; four-class: 700 |
| Valid receive rate | **98.7 packets/second** | Enough packets in each 2-second window |
| Minimum records per full 2-second window | **168** | 80 |
| Active carriers under EMPTY criterion | **53 / 62** | At least 40 |
| Invalid serial CSI records | **0** | No malformed records |
| New invalid CSI / wrong format / serial errors / bad probes | **0 each** | No acquisition errors |
| New queue / USB drops between status samples | **0 each** | Sustained delivery while reading |

Both original parsers accepted the records. Matching TX payload and CSI callback
counters advanced. Complete measured counter changes between first and last RX
status samples were: `packets +2716`, `peer_csi +2741`, `serial_records +2741`.
Those status samples span less than the full capture because they occur every
two seconds; CSI and payload callbacks need not have identical counts (for
example, radio retries can produce additional CSI).

**Real CSI acquisition is verified for this power-bank setup.** No model was
trained during this repair, so activity classification accuracy is untested.

Keep RX on laptop USB and TX on its bank, with placement fixed. Close any serial
monitor or other Python reader, then run one of:

```powershell
python old.py --port COM20 --baud 921600
python iota_csi_4class_har.py --port COM20 --baud 921600
```

Run only one command at a time. COM numbers can change after changing USB ports
or computers; `python check_esp32.py --list` reports the current devices.
