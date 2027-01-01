// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "ViASR",
    platforms: [.iOS(.v18), .macOS(.v15)],
    products: [
        .library(name: "ViASR", targets: ["ViASR"])
    ],
    targets: [
        .target(name: "ViASR", dependencies: ["ViASRInference", "ViASR2B"]),
        .target(name: "ViASR2B", dependencies: ["ViASRInference"], resources: [.process("Assets.json")]),
        .target(name: "ViASRInference"),
        .testTarget(name: "ViASRTests", dependencies: ["ViASR", "ViASRInference", "ViASR2B"])
    ],
    swiftLanguageModes: [.v6]
)
