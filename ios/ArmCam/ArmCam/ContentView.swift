import SwiftUI

struct ContentView: View {
    @ObservedObject var model: AppModel
    @ObservedObject var camera: CameraController

    var body: some View {
        ZStack(alignment: .topLeading) {
            CameraPreview(session: camera.session, device: camera.device)
                .ignoresSafeArea()
            panel
                .padding(12)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
                .padding()
        }
        .background(Color.black)
    }

    private var panel: some View {
        let s = camera.status
        let allLocked = s.focusLocked && s.exposureLocked && s.whiteBalanceLocked
        return VStack(alignment: .leading, spacing: 8) {
            Text(model.url)
                .font(.system(.title2, design: .monospaced).bold())
                .textSelection(.enabled)
            Label(allLocked ? "BLOQUEADO (enfoque, exposición, balance)" :
                    "Libre: enfoque \(s.focusLocked ? "🔒" : "auto"), exposición \(s.exposureLocked ? "🔒" : "auto"), balance \(s.whiteBalanceLocked ? "🔒" : "auto")",
                  systemImage: allLocked ? "lock.fill" : "lock.open")
                .foregroundStyle(allLocked ? .green : .orange)
            Text(String(format: "lente %.3f · ISO %.0f · exp 1/%.0f s · %.1f/%d fps · clientes %d",
                        s.lensPosition, s.iso, s.exposureS > 0 ? 1 / s.exposureS : 0,
                        s.measuredFPS, s.fps, model.streamClients))
                .font(.system(.footnote, design: .monospaced))
            Text("1920×1080 · gran angular · estabilización OFF · K de iOS: \(s.intrinsicsAvailable ? "sí" : "no")")
                .font(.footnote)
                .foregroundStyle(.secondary)
            HStack {
                Button { model.lock() } label: { Label("Bloquear", systemImage: "lock") }
                    .buttonStyle(.borderedProminent)
                Button { model.unlock() } label: { Label("Desbloquear", systemImage: "lock.open") }
                    .buttonStyle(.bordered)
            }
            Picker("FPS", selection: Binding(get: { s.fps }, set: { model.setFPS($0) })) {
                ForEach(Router.allowedFPS, id: \.self) { Text("\($0) fps").tag($0) }
            }
            .pickerStyle(.segmented)
            .frame(maxWidth: 320)
            if let e = s.error ?? model.serverError {
                Text(e).foregroundStyle(.red).font(.footnote)
            }
        }
    }
}
