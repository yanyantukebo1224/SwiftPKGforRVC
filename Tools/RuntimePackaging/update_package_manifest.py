#!/usr/bin/env python3
"""Generate the SwiftPM manifest for the built ONNX Runtime iOS training pods."""
from __future__ import annotations
import argparse
import subprocess
from pathlib import Path

REPOSITORY = "yanyantukebo1224/SwiftPKGforRVC"

def checksum(path: Path) -> str:
    return subprocess.check_output(
        ["swift", "package", "compute-checksum", str(path)],
        text=True,
    ).strip()

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--c-archive", type=Path, required=True)
    parser.add_argument("--objc-archive", type=Path, required=True)
    args = parser.parse_args()

    c_name = args.c_archive.name
    objc_name = args.objc_archive.name
    c_sum = checksum(args.c_archive)
    objc_sum = checksum(args.objc_archive)
    base = f"https://github.com/{REPOSITORY}/releases/download/{args.tag}"

    manifest = f'''// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "SwiftPKGforRVC",
    platforms: [
        .iOS(.v17),
        .macOS(.v11)
    ],
    products: [
        .library(name: "RVCKit", targets: ["RVCKit"])
    ],
    targets: [
        .binaryTarget(
            name: "onnxruntime",
            url: "{base}/{c_name}",
            checksum: "{c_sum}"
        ),
        .binaryTarget(
            name: "onnxruntime_objc",
            url: "{base}/{objc_name}",
            checksum: "{objc_sum}"
        ),
        .target(
            name: "RVCKit",
            dependencies: [
                .target(name: "onnxruntime", condition: .when(platforms: [.iOS])),
                .target(name: "onnxruntime_objc", condition: .when(platforms: [.iOS]))
            ]
        ),
        .testTarget(name: "RVCKitTests", dependencies: ["RVCKit"])
    ]
)
'''
    Path("Package.swift").write_text(manifest, encoding="utf-8")
    print(f"Updated Package.swift with ONNX Runtime training binaries from {args.tag}")

if __name__ == "__main__":
    main()
