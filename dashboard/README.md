# IOTA local activity dashboard

This optional, dependency-free dashboard displays the exact finalized activity
already printed by `iota_csi_4class_har.py`. It never opens the ESP32 serial
port and performs no classification.

## Run with the verified saved calibration

```powershell
cd C:\Users\NANI\Downloads\endiota\IOTA
python iota_csi_4class_har.py --evaluate recordings\har_three_class_20261124_171627_920919_UTC --live --port COM10 --baud 921600 --dashboard
```

Open <http://127.0.0.1:8000>. Substitute the actual RX COM port shown by
`python check_esp32.py --list`.

Use `--dashboard-port 8080` to choose another local port. Omit `--dashboard`
for the unchanged terminal-only workflow.

The production classes are `EMPTY`, `SITTING`, and `WALKING`. Test utilities
use only explicitly generated software events and never start serial acquisition.

For visual testing without hardware, run the explicitly labelled simulator:

```powershell
python -m dashboard.demo_dashboard --port 8001
```

This simulator is never imported or activated by the production command.
