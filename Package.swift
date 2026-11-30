// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "SwiftPKGforRVC",
    platforms: [
        .iOS(.v17),
        .macOS(.v14)
    ],
    products: [
        .library(
            name: "RVCKit",
            targets: ["RVCKit"]
        )
    ],
    dependencies: [
        .package(
            url: "https://github.com/microsoft/onnxruntime-swift-package-manager",
            from: "1.24.2"
        )
    ],
    targets: [
        .target(
            name: "RVCKit",
            dependencies: [
                .product(name: "onnxruntime", package: "onnxruntime-swift-package-manager")
            ]
        ),
        .testTarget(
            name: "RVCKitTests",
            dependencies: ["RVCKit"]
        )
    ]
)
