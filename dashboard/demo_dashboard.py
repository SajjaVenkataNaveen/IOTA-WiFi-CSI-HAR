"""Explicit software-only visual demo. Never opens serial or loads the HAR model."""

import argparse
import itertools
import time

from dashboard.server import ACTIVITIES, DashboardServer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    server = DashboardServer(port=args.port).start()
    print("SOFTWARE TEST MODE ONLY - values are not model predictions.", flush=True)
    print("Dashboard:", server.url, flush=True)
    server.publish_lifecycle("live", "Software-only dashboard test sequence is active.")
    try:
        for activity in itertools.cycle((*ACTIVITIES, "EMPTY")):
            probabilities = {name: (.96 if name == activity else .02) for name in ACTIVITIES}
            server.publish_prediction(activity, .96, probabilities)
            print("Test event:", activity, flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nTest mode stopped.")
    finally:
        server.publish_lifecycle("stopped", "Software-only test mode stopped.")
        server.stop()


if __name__ == "__main__":
    main()
