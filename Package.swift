// swift-tools-version: 6.3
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
        .package(url: "https://github.com/ml-explore/mlx-swift.git", from: "0.33.1", traits: [])
    ],
    targets: [
        .target(
            name: "RVCKit",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift")
            ]
        ),
        .testTarget(
            name: "RVCKitTests",
            dependencies: ["RVCKit"]
        )
    ]
)
