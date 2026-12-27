"""Check the public Comfy Registry without a publisher token."""

import json
import os
from pathlib import Path
import re
import time
import tomllib
from urllib.request import urlopen


PROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")


def policy_reason(raw):
    # status_reason can include reviewer identities, scan results and source snippets.
    if not isinstance(raw, str):
        return ""
    try:
        reason = json.loads(raw)
    except ValueError:
        reason = raw
    if isinstance(reason, dict):
        reason = reason.get("message")
    if isinstance(reason, str) and re.fullmatch(r"policy-v[0-9.]+: [a-z-]+", reason):
        return reason
    return ""


def lookup(url, version):
    with urlopen(url, timeout=20) as response:
        versions = json.load(response)
    if not isinstance(versions, list) or not all(isinstance(item, dict) for item in versions):
        raise ValueError("Invalid version list")
    active = [item["version"] for item in versions
              if item.get("status") == "NodeVersionStatusActive" and VERSION.fullmatch(str(item.get("version")))]
    latest = max(active, key=lambda v: tuple(map(int, v.split("."))), default="none")
    for item in versions:
        if item.get("version") == version:
            match = re.fullmatch(r"NodeVersionStatus([A-Za-z]+)", str(item.get("status")))
            status = match[1] if match else "Unknown"
            return status, policy_reason(item.get("status_reason")), latest
    return "Missing", "", latest


def main():
    with PROJECT.open("rb") as stream:
        project = tomllib.load(stream)["project"]
    name, version = project["name"], project["version"]
    if not re.fullmatch(r"[a-z0-9-]+", name) or not VERSION.fullmatch(version):
        raise ValueError("Expected a Registry node ID and a major.minor.patch version")
    url = f"https://api.comfy.org/nodes/{name}/versions?include_status_reason=true"
    after_upload = os.environ.get("AFTER_UPLOAD") == "true"
    attempts = 5 if after_upload else 3
    for attempt in range(attempts):
        try:
            status, reason, latest = lookup(url, version)
        except (OSError, ValueError):
            status, reason, latest = "Unavailable", "", "unknown"
        if status != "Unavailable" and not (after_upload and status in ("Missing", "Pending")):
            break
        if attempt + 1 < attempts:
            time.sleep(30 if after_upload else 5)

    message = f"{name} {version} — {status}"
    if reason:
        message += f" ({reason})"
    message += f". Latest active version: {latest}."
    if status == "Flagged":
        message += " Review the flag in the Comfy Registry and request manual review if appropriate."
    elif status != "Active":
        message += " Availability is unconfirmed. Run this workflow with check_only enabled to recheck."
    print(f"::{'notice' if status == 'Active' else 'error'}::{message}")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as stream:
            print(f"### Comfy Registry\n\n{message}\n\n[View node](https://registry.comfy.org/nodes/{name})", file=stream)
    return int(status != "Active")


if __name__ == "__main__":
    raise SystemExit(main())
