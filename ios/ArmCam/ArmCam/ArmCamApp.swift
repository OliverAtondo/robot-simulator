import SwiftUI
import UIKit

final class AppModel: ObservableObject {
    static let port: UInt16 = 8080

    let camera: CameraController
    @Published private(set) var url = "sin Wi-Fi"
    @Published private(set) var streamClients = 0
    @Published private(set) var serverError: String?

    private let router: Router          // created up front: the HTTP queue only reads it
    private var server: HTTPServer?
    private var timer: Timer?

    init() {
        let cam = CameraController()
        camera = cam
        router = Router(camera: cam)
    }

    func start() {
        UIApplication.shared.isIdleTimerDisabled = true      // screen always on
        camera.start()
        if server == nil {
            let s = HTTPServer(port: Self.port) { [weak self] req, conn in self?.router.handle(req, conn) }
            s.onStateChange = { [weak self] state in
                DispatchQueue.main.async {
                    self?.serverError = state.hasPrefix("failed") ? "Servidor HTTP: \(state)" : nil
                }
            }
            do { try s.start(); server = s } catch { serverError = "No se pudo abrir el puerto \(Self.port): \(error)" }
        }
        refresh()
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { [weak self] _ in self?.refresh() }
    }

    func becameActive() {
        UIApplication.shared.isIdleTimerDisabled = true
        camera.resume()
        refresh()
    }

    private func refresh() {
        url = NetworkInfo.wifiIPv4().map { "http://\($0):\(Self.port)" } ?? "sin Wi-Fi"
        streamClients = router.streamClientCount
    }

    func lock() { camera.lock {} }
    func unlock() { camera.unlock {} }
    func setFPS(_ fps: Int) { camera.setFPS(fps) { _ in } }
}

@main
struct ArmCamApp: App {
    @StateObject private var model = AppModel()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView(model: model, camera: model.camera)
                .onAppear { model.start() }
                .statusBarHidden()
                .persistentSystemOverlays(.hidden)
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active { model.becameActive() }
        }
    }
}
