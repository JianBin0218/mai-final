"""Replay frozen report code while comparing JSON histogram keys as stored on disk."""
import json

import budget_control
import pcm_report
import recovery
import requester_report
from intake_meetings import fixed


def write_report(path, data):
    # JSON converts integer histogram keys to strings even on the first write.
    fixed(path, json.loads(json.dumps(data, allow_nan=False)))


def main():
    recovery.fixed = budget_control.fixed = write_report
    pcm_report.report("report")
    for model in pcm_report.MODELS:
        recovery.run(model)
    requester_report.run("pcm")
    budget_control.run()


if __name__ == "__main__":
    main()
