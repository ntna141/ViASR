// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "ViASR",
    platforms: [.iOS(.v18), .macOS(.v15)],
    products: [
        .library(name: "ViASR", targets: ["ViASR"]),
        .executable(name: "viasr-dictate", targets: ["ViASRDictate"])
    ],
    targets: [
        .target(name: "ViASR", dependencies: ["ViASRInference", "ViASR2B"]),
        .target(name: "ViASR2B", dependencies: ["ViASRInference"], resources: [
            .process("Assets.json"),
            .copy("Encoder128.deflate"),
            .copy("silero_vad_16k.safetensors"),
            .copy("Silero-LICENSE.txt")
        ]),
        .target(name: "ViASRInference"),
        .executableTarget(
            name: "ViASRDictate", dependencies: ["ViASR"], path: "Tools/Dictate",
            exclude: ["Info.plist"],
            linkerSettings: [
                .unsafeFlags([
                    "-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__info_plist",
                    "-Xlinker", "\(Context.packageDirectory)/Tools/Dictate/Info.plist"
                ], .when(platforms: [.macOS]))
            ]
        ),
        .testTarget(name: "ViASRTests", dependencies: ["ViASR", "ViASRInference", "ViASR2B"])
    ],
    swiftLanguageModes: [.v6]
)
