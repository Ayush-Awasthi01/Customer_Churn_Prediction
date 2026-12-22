"""Check exact runtime and offline training pins against PyPI release metadata."""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def pins():
    for manifest in ("requirements.txt", "requirements-training.txt"):
        for line in (ROOT / manifest).read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                if not re.fullmatch(r"[A-Za-z0-9._-]+==[0-9][A-Za-z0-9.]*", line):
                    raise ValueError(f"Require exact version pins in {manifest}")
                yield line.split("==")


def check(item):
    name, version = item
    try:
        with urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=20) as response:
            data = json.load(response)
        issues = [v["id"] for v in data["vulnerabilities"] if not v.get("withdrawn")]
        if data["info"]["yanked"] or not data["urls"]:
            issues.append("release unavailable or yanked")
        if data["info"]["version"] != version:
            issues.append("version mismatch")
        if issues:
            return f"{name} {version} | {', '.join(issues)}"
    except Exception as exc:
        return f"{name} {version} | could not verify ({type(exc).__name__})"
    return None


def main():
    packages = list(pins())
    if not packages:
        raise ValueError("No packages to check")
    with ThreadPoolExecutor(max_workers=4) as pool:
        errors = list(filter(None, pool.map(check, packages)))
    for message in errors:
        print(message, file=sys.stderr)
    print(f"Checked {len(packages)} PyPI releases. {len(errors)} require review.")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
