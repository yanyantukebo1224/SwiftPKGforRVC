// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "SwiftPKGforRVC",
    platforms: [
        .iOS(.v17),
        .macOS(.v11)
    ],
    products: [
        .library(
            name: "RVCKit",
            targets: ["RVCKit"]
        )
    ],
    targets: [
        .target(
            name: "RVCKit"
        ),
        .testTarget(
            name: "RVCKitTests",
            dependencies: ["RVCKit"]
        )
    ]
)
