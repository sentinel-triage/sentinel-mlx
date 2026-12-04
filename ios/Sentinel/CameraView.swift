import SwiftUI
import AVFoundation
import SentinelCore

struct CameraView: View {
    @StateObject private var camera = CameraController()
    @Environment(\.scenePhase) private var scenePhase
    @State private var options = false
    @State private var showBlood = true
    @State private var showPosture = true
    @State private var scores = false
    var body: some View {
        GeometryReader { geometry in
            let landscape = geometry.size.width > geometry.size.height
            VStack(spacing: 8) {
                HStack {
                    Text("SENTINEL").font(.system(.headline, design: .monospaced)).tracking(3)
                    Spacer()
                    Button { options = true } label: { Image(systemName: "slider.horizontal.3").frame(width: 44, height: 44) }
                        .accessibilityLabel("Options")
                }
                if landscape {
                    HStack(spacing: 12) { viewport; control.frame(width: 100) }
                } else {
                    viewport
                    control.frame(height: 56)
                }
            }.padding(.horizontal, 16).padding(.bottom, 8)
        }
        .background(Color.black)
        .sheet(isPresented: $options) {
            NavigationStack {
                Form {
                    Section("Layers") {
                        Toggle("Posture", isOn: $showPosture)
                        Toggle("Visible blood", isOn: $showBlood)
                        Toggle("Confidence scores", isOn: $scores)
                    }
                    Section("Posture colors") {
                        Label("Lying", systemImage: "circle.fill").foregroundStyle(.red)
                        Label("Sitting", systemImage: "circle.fill").foregroundStyle(.yellow)
                        Label("Standing", systemImage: "circle.fill").foregroundStyle(.green)
                    }
                    Section {
                        Text("Research preview. Colors describe posture, not medical urgency. Blood may be missed. Wounds and scars are not supported yet.")
                        Text("On-device analysis · No recording")
                        if camera.elapsedMS > 0 { Text("Last frame: \(camera.elapsedMS) ms") }
                    }
                }.navigationTitle("Options").toolbar { Button("Done") { options = false } }
            }.presentationDetents([.medium, .large])
        }
        .onAppear {
            UIDevice.current.beginGeneratingDeviceOrientationNotifications()
            camera.updateOrientation(UIDevice.current.orientation)
        }
        .onReceive(NotificationCenter.default.publisher(for: UIDevice.orientationDidChangeNotification)) { _ in
            camera.updateOrientation(UIDevice.current.orientation)
        }
        .onReceive(NotificationCenter.default.publisher(for: AVCaptureSession.wasInterruptedNotification)) { _ in camera.stop() }
        .onReceive(NotificationCenter.default.publisher(for: AVCaptureSession.runtimeErrorNotification)) { _ in camera.stop() }
        .onChange(of: scenePhase) { _, value in if value != .active { camera.stop() } }
        .onDisappear { camera.stop(); UIDevice.current.endGeneratingDeviceOrientationNotifications() }
    }
    private var viewport: some View {
        GeometryReader { proxy in
            ZStack {
                Color(white: 0.06)
                if let frame = camera.frame {
                    let scale = min(proxy.size.width/CGFloat(frame.width), proxy.size.height/CGFloat(frame.height))
                    let size = CGSize(width: CGFloat(frame.width)*scale, height: CGFloat(frame.height)*scale)
                    ZStack(alignment: .topLeading) {
                        Image(decorative: frame, scale: 1).resizable().frame(width: size.width, height: size.height)
                        ForEach(camera.detections.filter { $0.label == "Blood" ? showBlood : showPosture }) { detection in
                            let rect = CGRect(x: detection.box.minX*size.width, y: detection.box.minY*size.height,
                                              width: detection.box.width*size.width, height: detection.box.height*size.height)
                            Rectangle().stroke(color(detection.label), style: StrokeStyle(lineWidth: 2, dash: detection.label == "Blood" ? [5,3] : []))
                                .frame(width: rect.width, height: rect.height).offset(x: rect.minX, y: rect.minY)
                            Text(detection.label + (scores ? " \(Int(detection.score*100))%" : ""))
                                .font(.caption.bold()).padding(3).background(.black.opacity(0.8)).foregroundStyle(color(detection.label))
                                .offset(x: rect.minX, y: max(0, rect.minY-22))
                        }
                    }.frame(width: size.width, height: size.height)
                } else { Text(camera.message).foregroundStyle(.secondary).multilineTextAlignment(.center).padding() }
            }.frame(maxWidth: .infinity, maxHeight: .infinity).clipShape(RoundedRectangle(cornerRadius: 16))
        }
    }
    private var control: some View {
        Button {
            if camera.running || camera.busy { camera.stop() } else { camera.start() }
        } label: {
            Text(camera.running || camera.busy ? "Stop" : "Start").font(.headline)
                .frame(maxWidth: .infinity, minHeight: 48).background(.white).foregroundStyle(.black).clipShape(Capsule())
        }.accessibilityHint("Camera analysis stays on this device")
    }
    private func color(_ label: String) -> Color {
        switch label { case "Lying": return .red; case "Sitting": return .yellow; case "Standing": return .green; case "Blood": return .pink; default: return .gray }
    }
}
