// swift-tools-version: 5.9
import PackageDescription
let package = Package(name: "SentinelCore", platforms: [.iOS(.v17), .macOS(.v13)],
    products: [.library(name: "SentinelCore", targets: ["SentinelCore"])],
    targets: [.target(name: "SentinelCore"), .executableTarget(name: "CoreChecks", dependencies: ["SentinelCore"]), .executableTarget(name: "ParityRunner", dependencies: ["SentinelCore"]), .testTarget(name: "SentinelCoreTests", dependencies: ["SentinelCore"])])
