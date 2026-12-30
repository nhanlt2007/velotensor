"""Record verified wheel digests and build identity. No upload or signing keys."""
import argparse
from email.parser import BytesParser
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from zipfile import ZipFile


def identity(wheel, required_platform=None):
    with ZipFile(wheel) as archive:
        entries = archive.namelist()
        if len(entries) != len(set(entries)) or archive.testzip():
            raise ValueError("invalid wheel archive")
        if required_platform:
            header, = (n for n in entries if n.endswith(".dist-info/WHEEL"))
            tags = BytesParser().parsebytes(archive.read(header)).get_all("Tag", [])
            platforms = wheel.stem.rsplit("-", 1)[-1].split(".")
            if (required_platform not in platforms or not tags
                    or any(required_platform not in tag.rsplit("-", 1)[-1].split(".") for tag in tags)):
                raise ValueError("unexpected wheel platform")
        metadata, = (name for name in entries if name.endswith(".dist-info/METADATA"))
        info = BytesParser().parsebytes(archive.read(metadata))
        if info["Name"] != "velotensor" or not wheel.name.startswith(f"velotensor-{info['Version']}-"):
            raise ValueError("unexpected package identity")
        if not any(s.startswith("velotensor/_core.") and s.endswith((".so", ".pyd")) for s in entries):
            raise ValueError("missing native module")
        if any(s.endswith((".pem", ".key", ".env", ".pyc")) for s in entries):
            raise ValueError("unexpected artifact in wheel")
    return dict(filename=wheel.name, version=info["Version"], sha256=sha256(wheel.read_bytes()).hexdigest())


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--require-platform")
    args = parser.parse_args()
    wheel, = args.folder.glob("*.whl")
    record = identity(wheel, args.require_platform)
    manifest = args.folder / "manifest.json"
    checksum = args.folder / "SHA256SUMS"
    line = f"{record['sha256']}  {wheel.name}\n"
    if args.verify:
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["wheel"] != record or checksum.read_text(encoding="ascii") != line:
            raise ValueError("wheel or manifest mismatch")
    else:
        if output("git", "status", "--porcelain", "--untracked-files=no"):
            raise ValueError("commit tracked changes before recording build provenance")
        data = dict(wheel=record, commit=output("git", "rev-parse", "HEAD"),
                    cargo_lock_sha256=sha256(Path("Cargo.lock").read_bytes()).hexdigest(),
                    python=sys.version.split()[0], platform=platform.platform(),
                    rustc=output("rustc", "--version"), maturin=output("maturin", "--version"))
        manifest.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
        checksum.write_text(line, encoding="ascii", newline="\n")
    print(line.strip())


if __name__ == "__main__":
    main()
