#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"

version="v1.1.0"
archive="g1_policies_${version}.zip"
url="https://github.com/zanshi-dev/g1-rl-locomotion/releases/download/${version}/${archive}"
expected_sha256="387bd0e1c85e800df4ade246b33bb244697906649830ae6b88619d0b00565170"

for tool in curl python3 sha256sum; do
    command -v "$tool" >/dev/null || {
        echo "Missing dependency: $tool" >&2
        exit 1
    }
done

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

echo "[1/3] Downloading pretrained policies..."

curl -q --fail --location --retry 3 \
    "$url" -o "$tmp/$archive"

echo "[2/3] Verifying archive SHA-256..."

printf '%s  %s\n' "$expected_sha256" "$tmp/$archive" \
    | sha256sum -c -

echo "[3/3] Verifying and installing policies..."

python3 - "$tmp/$archive" "$root" <<'PY'
from pathlib import Path
import hashlib
import sys
import zipfile

archive = Path(sys.argv[1])
root = Path(sys.argv[2])

policies = [
    "full",
    "noestimator",
    "symmetric",
    "nodr",
    "noclearance",
]

expected = {
    f"logs/{policy}_v2_seed42/{suffix}"
    for policy in policies
    for suffix in (
        "exported/policy.onnx",
        "params/deploy.yaml",
    )
}

def sha256(data):
    return hashlib.sha256(data).hexdigest()

with zipfile.ZipFile(archive) as z:
    names = z.namelist()

    if (
        len(names) != 12
        or set(names) != expected | {"SHA256SUMS", "MODEL_INFO.txt"}
    ):
        raise SystemExit("ERROR: Unexpected archive contents")

    manifest = {}

    for line in z.read("SHA256SUMS").decode().splitlines():
        digest, name = line.split(maxsplit=1)
        if name in manifest:
            raise SystemExit(f"ERROR: Duplicate checksum: {name}")
        manifest[name] = digest

    if set(manifest) != expected:
        raise SystemExit("ERROR: Invalid checksum manifest")

    payloads = {}

    # Verify everything before writing any file.
    for name in sorted(expected):
        data = z.read(name)

        if not data or sha256(data) != manifest[name]:
            raise SystemExit(f"ERROR: Checksum mismatch: {name}")

        target = root / name

        if target.is_symlink():
            raise SystemExit(f"ERROR: Unexpected symlink: {target}")

        if target.exists():
            if not target.is_file() or sha256(target.read_bytes()) != manifest[name]:
                raise SystemExit(
                    f"ERROR: Existing file differs; refusing to overwrite: {target}"
                )

        payloads[name] = data

    # Install verified files without overwriting existing ones.
    for name, data in payloads.items():
        target = root / name

        if target.exists():
            print(f"SKIP: {name} (already verified)")
            continue

        target.parent.mkdir(parents=True, exist_ok=True)

        with target.open("xb") as f:
            f.write(data)

        print(f"OK: {name}")

print("\nSUCCESS: All five pretrained policies are ready.")
PY
