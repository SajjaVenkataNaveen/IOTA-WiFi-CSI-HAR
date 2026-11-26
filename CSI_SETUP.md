# ESP32-C6 CSI firmware and hardware verification

The existing Python files were read completely. Both training scripts now check
the actual serial input before calibration and reject Bluetooth ports. Their
serial parsers remain unchanged. The four-class classifier has since been
updated and measured; see [HAR_CLASSIFICATION_NOTES.md](HAR_CLASSIFICATION_NOTES.md)
for its model comparisons, current defaults and validation limitations.
`check_esp32.py` now accepts command-line arguments and
reports actual byte/CSI counts. Original Python files are backed up under
`.build/python_before_serial_fix/`.

**Local port discovery on 14 November 2026 found COM9 to be a Bluetooth port,
not the ESP32 receiver USB connection.** The USB devices were:

| Port | Windows description | Hardware identity |
| --- | --- | --- |
| COM9 | Standard Serial over Bluetooth link | BTHENUM |
| COM19 | USB-Enhanced-SERIAL CH343 | USB VID:PID 1A86:55D3 |
| COM20 | USB Serial Device | Espressif USB VID:PID 303A:1001 |

During the subsequent hardware repair, COM20 was confirmed as the receiver
(factory MAC `a0:f2:62:4c:64:a0`) and COM19 as that same board's UART bridge.
When the second board was connected, its native USB appeared as COM18 (factory
MAC `a0:f2:62:4c:68:3c`), with UART bridge COM17. Use COM20 for receiver data.
COM7 is also a Bluetooth port on this computer.

**Hardware acquisition now verified:** after programming both boards and
returning TX to its power bank about two metres away, a 30-second real capture
passed with 2961 valid packets, 98.7 packets/s, 53 active carriers, at least 168
packets per two-second window, and zero invalid records or new USB/queue drops.
See [HARDWARE_CHECK.md](HARDWARE_CHECK.md) for device identities, backups and results.

Port numbers can change. Unplug and reconnect the receiver to establish which
entry belongs to it. COM20 is the current native Espressif USB candidate, not
proof of which physical board is RX. COM19 is a UART bridge; it might belong to
another device or another connector. These sketches send `Serial` through the
ESP32-C6's **native USB Serial/JTAG CDC connector**, with CDC On Boot enabled.
On a board with two connectors, choose the one connected to the chip's native
USB, often marked USB rather than UART. Check the board's labels/schematic.

## Files

| Complete source file | Purpose |
| --- | --- |
| [esp32_c6_tx/esp32_c6_tx.ino](esp32_c6_tx/esp32_c6_tx.ino) | Continuous radio probes and TX delivery counters |
| [esp32_c6_rx/esp32_c6_rx.ino](esp32_c6_rx/esp32_c6_rx.ino) | Real CSI callbacks, parser-compatible serial output, RX counters |
| [verify_csi.py](verify_csi.py) | Check real serial records with both existing parsers and collection thresholds |
| [csi_serial.py](csi_serial.py) | Shared receiver-port selection and real-stream check before calibration; keep beside both training scripts |
| [check_esp32.py](check_esp32.py) | Raw serial diagnostics with `--port`, `--seconds`, `--list` and optional capture |

Each `.ino` is self-contained. Keep the TX and RX sketches in their separate,
matching Arduino sketch folders. Opening both `.ino` files in one sketch would
produce duplicate `setup()`/`loop()` definitions.

## Exact serial contract

Both `parse_csi_line()` implementations use `line.split(",", 14)`. This means
15 fields, with all commas in the final list retained in field 14:

```text
CSI_DATA,seq,mac,rssi,rate,noise_floor,fft_gain,agc_gain,channel,local_timestamp,sig_len,rx_format,len,first_word,"[I0,Q0,I1,Q1,...]"
```

The line above describes the schema; its labels/ellipsis are not a data record.
No sample measurement or fabricated training data is included in this project.

| Zero-based field | Meaning / firmware behavior | Existing parser behavior |
| --- | --- | --- |
| 0 | Literal `CSI_DATA` | Checks prefix |
| 1 | RX-local matching CSI callback sequence | Ignored |
| 2 | TX source MAC `02:49:4f:54:41:01` | Ignored |
| 3 | Actual RSSI from `rx_ctrl.rssi` | Converts to float |
| 4 | Actual `rx_ctrl.rate` encoding, not a Mbps number | Ignored |
| 5 | Actual noise floor from RX metadata | Ignored |
| 6 | FFT gain unavailable: constant `0` placeholder | Converts to float; used in features |
| 7 | AGC gain unavailable: constant `0` placeholder | Converts to float; used in features |
| 8 | Actual received channel; must be 6 | Ignored |
| 9 | Actual RX local timestamp, microseconds | Ignored; Python timestamps arrival |
| 10 | Actual received Wi-Fi packet length including FCS | Ignored |
| 11 | Actual `cur_bb_format`; 11g is 1 | Ignored |
| 12 | Number of exported signed scalar values: 124 | Ignored |
| 13 | `0`: exported list already excludes invalid first word | Ignored |
| 14 | Quoted Python-compatible numeric list, 124 signed integers | Parses with `ast.literal_eval`; computes 62 amplitudes |

The parsers require an even numeric list with at least four elements, and reject
nonfinite amplitudes. They compute `sqrt(raw[0::2]**2 + raw[1::2]**2)`. The receiver
adds stricter guards: fixed packet format/channel, a valid buffer, exactly 128 raw
CSI bytes and an error-free radio receive state. It emits one complete line per
accepted callback. Comments/startup/status messages begin with `#`, so the Python
parsers ignore them.

Espressif's raw buffer stores **imaginary then real** signed bytes. RX exports
**real (I), imaginary (Q)** pairs, matching the Python names. This swap preserves
amplitude. The first four raw bytes can be invalid according to
`first_word_invalid`. Because the existing Python parsers ignore that flag, RX
always omits these first two complex bins, even when the flag is false. That
keeps a fixed 62-bin vector without adding substitute measurements. The hardware
flag is counted separately in `first_word_flags`. Hardware null/guard bins in the
remaining data are left as received; the existing EMPTY carrier mask handles them.

The installed C6 public `wifi_pkt_rx_ctrl_t` has no FFT/AGC gain fields. RX does
not read reserved bits or call private gain functions. CSV zeros in fields 6/7
mean **unavailable**, not measured gain. Those constant input features have no
variation for the scaler/model. All I/Q values, RSSI and other radio metadata
come from the actual callback. Retrain after changing firmware, packet rate,
placement or transport; do not mix this stream with old recordings.

## Radio configuration and API checks

- Direct, unencrypted **unicast ESP-NOW**, without a router, SSID or password.
- Channel **6**, 20 MHz, modem power saving off on both boards.
- TX uses the public `esp_now_set_peer_rate_config()` with
  `WIFI_PHY_MODE_11G` and `WIFI_PHY_RATE_6M`. ESP-NOW's default 1 Mbps DSSS mode
  is deliberately replaced with OFDM so legacy L-LTF CSI can be acquired.
- Target interval **10 ms / 100 Hz**. TX waits for the preceding send callback;
  it skips a busy interval rather than queuing a burst. Loss/interference may
  lower the actual receive rate; the verifier measures it.
- Fixed locally administered STA MACs: TX `02:49:4f:54:41:01`, RX
  `02:49:4f:54:41:02`. They are assigned before Wi-Fi starts. No MAC editing or
  pairing operation is needed for one pair. Change both sketches for more pairs.
- The 32-byte probe payload contains only a magic value, sequence, TX uptime and
  reserved bytes. It stimulates real radio reception; **it is not CSI**. CSI is
  the radio's channel estimate, delivered separately to the CSI callback.
- RX separately counts validated ESP-NOW payload reception and CSI callbacks.
  It filters CSI by source/destination MAC, channel and 11g format. ACK CSI is off.
- RX enables promiscuous reception with management and data frames included;
  ESP-NOW packets are management action frames. A DATA-only filter would be wrong.
- CSI callbacks copy into a bounded 16-entry FreeRTOS queue. They never print,
  wait for USB or retain IDF buffer pointers after return. `loop()` serializes.
- Serial has an 8192-byte TX buffer. Host backpressure drops complete records
  with a counter. Neither board waits indefinitely for a USB host, so TX boots
  on a power bank. Heartbeats repeat every two seconds even with no radio traffic.

Verified against the **installed** Arduino-ESP32 3.3.12 and C6 libraries, whose
`esp_idf_version.h` reports **5.5.5**:

```text
C:\Users\karpu\AppData\Local\Arduino15\packages\esp32\hardware\esp32\3.3.12\boards.txt
C:\Users\karpu\AppData\Local\Arduino15\packages\esp32\tools\esp32c6-libs\3.3.12\include\esp_wifi\include\esp_wifi.h
C:\Users\karpu\AppData\Local\Arduino15\packages\esp32\tools\esp32c6-libs\3.3.12\include\esp_wifi\include\esp_wifi_he_types.h
C:\Users\karpu\AppData\Local\Arduino15\packages\esp32\tools\esp32c6-libs\3.3.12\include\esp_wifi\include\local\esp_wifi_types_native.h
C:\Users\karpu\AppData\Local\Arduino15\packages\esp32\tools\esp32c6-libs\3.3.12\include\esp_wifi\include\esp_now.h
C:\Users\karpu\AppData\Local\Arduino15\packages\esp32\tools\esp32c6-libs\3.3.12\dio_qspi\include\sdkconfig.h
```

`CONFIG_ESP_WIFI_CSI_ENABLED=1` is already enabled in this framework. On C6,
`wifi_csi_config_t` aliases `wifi_csi_acquire_config_t`; the sketch uses its
`enable` / `acquire_csi_legacy` fields. Older ESP32 examples using `lltf_en`,
`htltf_en` or `manu_scale` are incompatible. Registered callback signatures are:

```cpp
void onCsi(void *context, wifi_csi_info_t *info);
void onProbe(const esp_now_recv_info_t *info, const uint8_t *data, int len);
void onSent(const esp_now_send_info_t *info, esp_now_send_status_t status);
```

The C6 CSI structure contains `rx_ctrl`, `mac`, `dmac`, `first_word_invalid`,
`buf` and `len`, among other members. RX does not guess packet payload offsets.
CSI is configured and enabled using the checked public functions
`esp_wifi_set_csi_rx_cb()`, `esp_wifi_set_csi_config()` and `esp_wifi_set_csi()`.

Official references:

- [Espressif C6 CSI layout, invalid first word and callback guidance](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32c6/api-guides/wifi.html#wi-fi-channel-state-information)
- [Espressif CSI API reference](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32c6/api-reference/network/esp_wifi.html)
- [ESP-NOW rate configuration and callback delivery semantics](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32c6/api-reference/network/esp_now.html)
- [Arduino native USB CDC requirements](https://docs.espressif.com/projects/arduino-esp32/en/latest/tutorials/cdc_dfu_flash.html)

## Arduino IDE settings

Use Arduino IDE 2.3.11 and installed **esp32 by Espressif Systems 3.3.12**.
For both sketches, select the following generic C6 configuration:

| Setting | Value |
| --- | --- |
| Board | esp32 -> **ESP32C6 Dev Module** (not ESP32, C3, C5 or C61) |
| USB CDC On Boot | **Enabled**, then rebuild and upload |
| CPU Frequency | **160MHz (WiFi)** |
| Flash Mode | **DIO** |
| Flash Frequency | **80MHz** |
| Flash Size | **4MB (32Mb)** for a board with at least 4 MB flash |
| Partition Scheme | **Default 4MB with spiffs (1.2MB APP/1.5MB SPIFFS)** |
| Upload Speed | **921600**; use **115200** if uploads are unreliable |
| Core Debug Level | **None** |
| Erase All Flash Before Sketch Upload | **Disabled** |
| JTAG Adapter | **Disabled** (debug adapter choice; native USB serial still works) |
| Zigbee Mode | **Disabled** |
| Port | Receiver's verified native USB port (currently COM20 candidate); TX's own port when flashing TX |
| Serial Monitor baud | **921600** |

The generic C6 definition in this installed core does not expose separate
"USB Mode" or "Upload Mode" menus. Do not copy S3 TinyUSB/DFU settings; C6 uses
hardware USB Serial/JTAG CDC. The compile-time checks reject CDC Disabled.

The exact physical dev-board model/flash capacity has not been identified. Check
its product specification or upload chip/flash report. The tested 4 MB partition
layout also fits an 8/16 MB board while using only its first 4 MB; it must not be
used on a 2 MB board. For 2 MB hardware use a board definition and partition
layout verified for that model before flashing. Both sketches need about 886 KB
app space.

The Upload Speed setting concerns flashing. `Serial.begin(921600)` and the Python
baud argument concern the application. Native USB CDC transfers USB packets,
so its throughput is not a UART bit clock; matching 921600 throughout avoids
confusion. An external UART bridge really does require the correct baud and
firmware serial transport.

## Flash and test in this order

1. **Identify RX's port.** Disconnect TX from the laptop. In PowerShell run
   `python -m serial.tools.list_ports -v`, unplug RX, run it again, reconnect RX,
   and run it again. Use the native Espressif USB port that disappears/reappears.
   Device Manager -> Ports also shows it. Do not use the Bluetooth COM9 entry.
   All COM20 commands below assume you confirmed it; substitute the actual port.

2. **Flash RX first.** Open `esp32_c6_rx/esp32_c6_rx.ino`, select the settings
   above and RX's verified port, then click Upload. This replaces that board's
   installed application firmware. Close Python serial readers before uploading.
   If automatic download mode fails: hold BOOT, press/release RESET, release
   BOOT, select the resulting port and upload again. After upload press RESET
   without holding BOOT and recheck the application port.

3. **Verify USB output without TX.** Open Serial Monitor at **921600** on RX's
   application port and press RESET. Look for `# IOTA RX boot`, `# RX ready` and
   recurring `# RX STATUS` lines. Before TX is powered, `packets=0` / `peer_csi=0`
   are normal. A repeating heartbeat proves that the intended firmware/USB
   output is running. `CSI_API_enabled=1` means the API accepted configuration;
   it does **not** prove measurements are being received. Stop here if USB output
   is blank or there is a `FATAL` message.

4. **Flash TX second.** Leave RX powered. Connect the second board to the laptop
   with a data cable, determine its port and open `esp32_c6_tx/esp32_c6_tx.ino` as
   a separate sketch. Apply the same settings, select **TX's port**, then Upload.
   Briefly inspect TX Serial Monitor at 921600 for `# TX ready` and `# TX STATUS`.
   If RX is on, `mac_ack_ok` should increase. This is MAC-layer acknowledgement,
   not proof of CSI or recognition. Close the TX monitor after checking.

5. **Run TX from the power bank.** Disconnect TX from the laptop, connect its
   power input to the bank and turn it on. No host or monitor is needed. Verify
   the bank stays on under the board's load. Keep RX connected to laptop USB.
   Place boards about **2-3 m apart** with fixed orientation/height, antennas
   clear of metal and USB wiring, and a defined sensing region between them.

6. **Verify TX packets at RX.** Reopen RX Serial Monitor on its application port.
   `# RX STATUS packets` and `last_probe_seq` should advance. `packets` counts
   validated probes with the correct source, destination, payload size and magic.
   Approximate target is 200 packets per two-second status interval; measure the
   actual rate rather than assuming it. If this stays zero, troubleshoot the
   radio link before considering CSI or training.

7. **Verify actual CSI.** On RX, `peer_csi` and `serial_records` must increase,
   along with actual `CSI_DATA,...,"[...]"` lines containing signed values.
   `raw_len` must be **128**, `rx_format` **1**, channel **6**. Exported field
   `len` must be **124**, representing **62 I/Q pairs**. `invalid_csi`,
   `wrong_format` and `serial_errors` should stay zero. `first_word_flags` may
   increase: those bytes have already been omitted. `csi_callbacks` can include
   unrelated nearby traffic; only matching `peer_csi` confirms this source.
   Power TX off briefly: probe and matching-CSI counters should stop increasing
   after any queued output drains. Power it back on: they should resume. Observe
   the real measurements while moving in the sensing region; values should be
   responsive, although this alone does not demonstrate activity classification.

8. **Run serial diagnostics.** Close Serial Monitor **and** Serial Plotter so
   Python has exclusive access. The diagnostic now accepts the actual port:

   ```powershell
   python check_esp32.py --port COM20 --baud 921600 --seconds 10
   ```

   It prints real serial output and separate byte, line, valid CSI and rejected
   CSI counts. `python check_esp32.py --list` lists ports without opening them.
   An open port alone is not a CSI validation result.

   Then, with the sensing region EMPTY, run the stricter check:

   ```powershell
   python verify_csi.py --port COM20 --baud 921600 --seconds 30 --capture real_csi_capture.txt
   ```

   The capture is exclusively data actually read from serial. The command
   refuses to overwrite an existing capture; use a new filename for each run.
   A pass requires both original parsers to accept the records, the expected
   metadata and signed byte range, a consistent 62-bin amplitude vector, zero
   invalid CSI lines, **at least 700 records in 30 seconds**, **at least 80 in
   every 2-second window** (0.5-second stride), and **at least 40 active carriers**
   under your existing EMPTY criterion. It also requires at least two status
   reports with advancing packet/CSI/serial counters, no board reset, and no new
   errors or queue/USB drops between those reports. Shorter runs diagnose output
   but cannot pass. This is an acquisition check for the current setup, not an
   activity-recognition benchmark.

9. **Only after the preceding checks pass, train the four-class model:**

   ```powershell
   python iota_csi_4class_har.py --port COM20 --baud 921600
   ```

   Follow EMPTY, SITTING, STANDING and WALKING prompts. Keep the boards fixed.
   The existing script requires 700 packets per class, 80 packets per 2-second
   window, enough usable windows and at least 40 active carriers. Use its
   validation and live results to assess performance; firmware/compilation
   success does not imply that sitting and standing will be distinguishable in
   every room. The previous presence demo is still available unchanged:

   ```powershell
   python old.py --port COM20 --baud 921600
   ```

   `old.py` additionally requires at least 1000 packets in its initial 30-second
   EMPTY recording. Do not run multiple serial readers at once.

## Troubleshooting

| Symptom | What to check / action |
| --- | --- |
| Port opens but nothing arrives | Verify the device description. COM9 was Bluetooth in local discovery. Confirm the native USB RX port by unplug/replug. Opening a port is not a board/firmware check. |
| Access denied / PermissionError on COM port | Close Arduino Serial Monitor, Serial Plotter, other terminal apps and previous Python readers. Stop the prior program with Ctrl+C. Unplug/replug if necessary, then rediscover the port. Do not terminate unrelated processes. |
| Port missing / wrong COM after upload | Check a known data-capable cable, USB connection and Device Manager. Download-mode and application-mode port numbers can differ. Select the application port after RESET. |
| Blank Serial Monitor | Use the native USB connector, CDC On Boot Enabled, correct C6 board, correct port, and 921600; rebuild and upload after changing CDC. Press RESET without holding BOOT. Wait for the two-second heartbeat. Check power and whether the board is stuck in download mode. If using a CH343/UART connector, these CDC sketches' `Serial` logs appear on native USB instead. |
| Compile error naming `lltf_en`, `htltf_en` or an old ESP-NOW callback | Verify these provided C6 sketches are open and core 3.3.12 is selected. Do not combine with older ESP32 CSI examples or put TX/RX in one sketch. |
| RX prints `FATAL` | Read the named API and error code. Verify C6 target/core version. `ESP_ERR_WIFI_NOT_INIT` indicates initialization failed; `ESP_ERR_INVALID_ARG` can mean configuration/core mismatch. This version has CSI enabled in its prebuilt libraries. Do not ignore API errors. |
| TX `mac_ack_fail` rises; RX `packets=0` | Verify the correct firmware is on each board, RX is powered, bank has not shut down, both channel constants are 6 and both MAC arrays match the pair. Inspect TX on laptop USB if needed. Do not connect either sketch to a router or run scans that move the channel. Check range/antenna clearance; try 1-2 m and a less congested common channel in both sketches, then reflash both. |
| RX `packets>0`, `peer_csi=0` | A packet link alone does not establish CSI. Confirm TX reports OFDM 6 Mbps and its rate-setting call succeeded; default 1 Mbps DSSS is unsuitable. Confirm RX reports CSI enabled, uses `acquire_csi_legacy=true`, promiscuous management reception and the right source/destination filter. Check API errors and exact installed core. |
| `csi_callbacks>0` but `peer_csi=0` | Other devices can trigger callbacks. Verify TX/RX MACs and that TX is running the paired sketch. Do not remove filtering and train on unrelated traffic. |
| `peer_csi>0`, `serial_records=0` | Check `raw_len`, `rx_format`, `invalid_csi`, `wrong_format`, `usb_drops`. This firmware accepts exactly 128-byte 11g estimates. Unexpected lengths/formats are evidence to inspect, not data to pad or fabricate. Verify both sketches and fixed rate configuration. |
| `invalid_csi` or `wrong_format` rises | Inspect `raw_len` and `rx_format`; expected 128 and 1. Check TX rate, channel and firmware versions. RX rejects null/error/unexpected records; do not bypass those guards. |
| `first_word_flags` rises | Expected hardware flag handling: first four raw bytes are always omitted. Exported length stays 124; no Python parser change is needed. |
| Malformed/truncated CSI lines | Use only one serial reader, Core Debug Level None, and complete new firmware. Check `serial_errors`, USB connection/cable and port changes. Lines must have 14 metadata commas followed by the entire quoted list. Save an actual raw capture for inspection. |
| `queue_drops` / `usb_drops` rises | Compare increments during an actively reading session. Old `usb_drops` from a closed monitor are normal cumulative history. Queue drops indicate consumer/backpressure trouble. Keep Python draining output, close heavy Serial Plotter views, use native USB. If necessary increase TX interval to 15 or 20 ms and recheck >=80 packets per 2s; slower than 25 ms cannot reliably meet that threshold. Retrain after changing rate. |
| Baud confusion / garbled boot messages | Keep application firmware, monitor and Python at 921600. ROM/UART boot messages can use 115200 and are not CSI records. Native CDC does not use a UART baud clock. Changing upload baud alone does not change application baud or route CDC output onto a UART bridge. |
| Too few EMPTY packets/windows | Check actual valid rate and minimum per-window counts with `verify_csi.py` before training. A 30s run may meet 700 overall yet still have gaps below 80 per 2s. Fix packet/USB delivery first. |
| Too few active carriers | Inspect real EMPTY amplitudes, power, packet configuration, board placement/antennas and signal quality. At least 40 carriers must exceed the existing thresholds. Do not invent carriers, fill missing CSI with noise, or weaken ML checks to hide failed acquisition. |

## Initial compilation and software validation

- Both full sketches compiled and linked successfully with the installed
  Arduino-ESP32 **3.3.12**, C6 IDF **5.5.5**, CDC Enabled, 160 MHz, DIO, 4 MB,
  default partition and `--warnings all`.
- TX application: **887208 bytes**, static RAM **41796 bytes**.
- RX application: **885714 bytes**, static RAM **41788 bytes**.
- Python syntax checks passed for all three existing scripts and `verify_csi.py`.
- Verifier help and refusal of the discovered Bluetooth COM9 were exercised.
- Initial Python file SHA-256 hashes remained unchanged. The later serial fix
  changes only imports, default port selection and serial opening/checking in
  the training scripts. AST comparison confirmed all their non-main functions
  remain identical to the original backups.
- Port-selection checks cover native USB selection, Bluetooth rejection and
  ambiguous devices. Serial checks cover silence and diagnostic-only output,
  and confirm the port closes after a failed check.
- Hardware repair subsequently identified factory demo firmware on the
  connected receiver, backed up both 8 MB devices and installed the receiver
  and transmitter sketches. Consult `HARDWARE_CHECK.md` for the latest measured
  acquisition state. No classifier performance is inferred from compilation.

The firmware binaries/build intermediates are under ignored `.build/tx` and
`.build/rx`; rebuild from the complete sketches in Arduino IDE before upload.
