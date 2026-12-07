#!/usr/bin/env python3
"""Generate an iOS-only SwiftPM manifest for ONNX Runtime Training.

The native C/C++ XCFramework is a binary target. The matching Objective-C
bindings are compiled from the same ONNX Runtime source revision so the
training headers and implementations are available to Swift.
"""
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
    args = parser.parse_args()

    archive_name = args.c_archive.name
    archive_checksum = checksum(args.c_archive)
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
            url: "{base}/{archive_name}",
            checksum: "{archive_checksum}"
        ),
        .target(
            name: "OnnxRuntimeBindings",
            dependencies: ["onnxruntime"],
            path: "Vendor/ONNXRuntimeObjectiveC",
            exclude: ["ReadMe.md", "format_objc.sh", "test", "docs"],
            publicHeadersPath: "include",
            cxxSettings: [.define("SPM_BUILD")]
        ),
        .target(
            name: "RVCKit",
            dependencies: [
                .target(name: "OnnxRuntimeBindings", condition: .when(platforms: [.iOS])),
                .target(name: "onnxruntime", condition: .when(platforms: [.iOS]))
            ]
        ),
        .testTarget(name: "RVCKitTests", dependencies: ["RVCKit"])
    ],
    cxxLanguageStandard: .cxx17
)
'''
    Path("Package.swift").write_text(manifest, encoding="utf-8")
    print(f"Updated Package.swift with ONNX Runtime Training C framework from {args.tag}")


if __name__ == "__main__":
    main()
