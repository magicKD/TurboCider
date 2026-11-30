#!/usr/bin/env python3
"""Validate and publish the macOS package assembled by package.sh."""
import argparse
import fcntl
from pathlib import Path
import re
import subprocess

from check_package_in_use import require_package_idle


def parse_version(value):
    if not re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{1,3}){0,2}", value):
        raise ValueError(f"invalid macOS version {value!r}")
    parts = tuple(int(part) for part in value.split("."))
    return parts + (0,) * (3 - len(parts))


def minimum_macos(binary):
    load_commands = subprocess.check_output(["otool", "-arch", "arm64", "-l", str(binary)], text=True)
    versions = []
    for command in re.split(r"(?m)^Load command [0-9]+\s*$", load_commands):
        fields = dict(line.split(None, 1) for line in command.splitlines() if len(line.split(None, 1)) == 2)
        if fields.get("cmd") == "LC_BUILD_VERSION" and fields.get("platform", "").lower() in {"1", "macos"}:
            versions.append(fields["minos"])
        elif fields.get("cmd") == "LC_VERSION_MIN_MACOSX":
            versions.append(fields["version"])
    if not versions:
        raise ValueError(f"{binary.name} has no arm64 macOS deployment version")
    return max(versions, key=parse_version)


def package_minimum(binaries, requested):
    floors = [(binary, minimum_macos(binary)) for binary in binaries]
    binary, required = max(floors, key=lambda entry: parse_version(entry[1]))
    if requested and parse_version(requested) < parse_version(required):
        raise ValueError(f"macOS {requested} is below {required}, the minimum required by {binary.name}")
    return requested or required


def publish(stage, destination, include_zip=False):
    names = ["TurboCider.app", "cli", "comfyui"]
    if include_zip:
        names.append("TurboCider-macOS.zip")
    for name in names:
        if not (stage / name).exists():
            raise ValueError(f"staged package did not create {name}")
    with (destination / ".turbocider-package.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require_package_idle(destination / "TurboCider.app", destination / "cli")
        previous = stage / ".previous"
        previous.mkdir()
        moves = []
        try:
            for name in names:
                target = destination / name
                if target.exists() or target.is_symlink():
                    target.rename(previous / name)
                    moves.append((target, previous / name))
                (stage / name).rename(target)
                moves.append((stage / name, target))
        except (OSError, KeyboardInterrupt) as error:
            failures = []
            for source, target in reversed(moves):
                try:
                    target.rename(source)
                except OSError as rollback_error:
                    failures.append(str(rollback_error))
            if failures:
                raise OSError(f"{error}. Package restoration failed: {', '.join(failures)}") from error
            previous.rmdir()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    minimum = commands.add_parser("minimum")
    minimum.add_argument("--requested", default="")
    minimum.add_argument("binaries", nargs="+", type=Path)
    publication = commands.add_parser("publish")
    publication.add_argument("--include-zip", action="store_true")
    publication.add_argument("stage", type=Path)
    publication.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "minimum":
            print(package_minimum(args.binaries, args.requested))
        else:
            publish(args.stage, args.destination, args.include_zip)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Cannot package TurboCider: {error}\n")


if __name__ == "__main__":
    main()
