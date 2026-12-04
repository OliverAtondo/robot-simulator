// HTTP routes. Platform-neutral: talks to the camera through the CameraControl protocol,
// so it compiles (and is tested) on macOS with a fake camera.
//
//   GET  /            small HTML page with the live stream and the endpoint list
//   GET  /stream      MJPEG (?fps=15&width=1280&quality=0.6)
//   GET  /snapshot    JPEG of the NEXT frame at full resolution (?quality=0.95) + headers
//   GET  /intrinsics  JSON: 3x3 matrix reported by iOS for the current frame
//   GET  /status      JSON: locks, lens position, ISO, exposure, fps, clients
//   POST /lock        lock focus + exposure + white balance at their current values
//   POST /unlock      back to continuous auto
//   POST /fps         ?value=15|24|30|60
//   GET  /depth       501 for now (LiDAR placeholder, see DepthSource.swift)

import Foundation

protocol CameraControl: AnyObject {
    var hub: FrameHub { get }
    var lensName: String { get }
    var fps: Int { get }
    var measuredFPS: Double { get }
    /// Live device state (not the last frame's), so /lock answers with the new state.
    var lockState: (focus: Bool, exposure: Bool, whiteBalance: Bool) { get }
    func lock(completion: @escaping () -> Void)
    func unlock(completion: @escaping () -> Void)
    func setFPS(_ fps: Int, completion: @escaping (Bool) -> Void)
}

final class Router {
    private weak var camera: CameraControl?
    private var clients: [ObjectIdentifier: MJPEGClient] = [:]
    private let lock = NSLock()
    static let allowedFPS = [15, 24, 30, 60]

    init(camera: CameraControl) { self.camera = camera }

    func handle(_ req: HTTPRequest, _ conn: HTTPConnection) {
        guard let cam = camera else { conn.respondText(503, "Service Unavailable", "no camera"); return }
        switch (req.method, req.path) {
        case ("GET", "/"):
            conn.respond(200, "OK", body: Data(Self.indexHTML.utf8), contentType: "text/html; charset=utf-8")
        case ("GET", "/stream"):
            stream(req, conn, cam)
        case ("GET", "/snapshot"):
            snapshot(req, conn, cam)
        case ("GET", "/intrinsics"):
            conn.respondJSON(intrinsicsJSON(cam))
        case ("GET", "/status"):
            conn.respondJSON(statusJSON(cam))
        case ("POST", "/lock"):
            cam.lock { conn.respondJSON(self.statusJSON(cam)) }
        case ("POST", "/unlock"):
            cam.unlock { conn.respondJSON(self.statusJSON(cam)) }
        case ("POST", "/fps"):
            guard let v = Int(req.query["value"] ?? ""), Self.allowedFPS.contains(v) else {
                conn.respondJSON(["error": "use /fps?value=15|24|30|60"], status: 400, reason: "Bad Request")
                return
            }
            cam.setFPS(v) { ok in
                if ok { conn.respondJSON(self.statusJSON(cam)) }
                else { conn.respondJSON(["error": "format not available at \(v) fps"], status: 409, reason: "Conflict") }
            }
        case ("GET", "/depth"):
            conn.respondJSON(["error": "LiDAR depth not implemented yet"], status: 501, reason: "Not Implemented")
        case (_, "/lock"), (_, "/unlock"), (_, "/fps"):
            conn.respondText(405, "Method Not Allowed", "use POST")
        default:
            conn.respondText(404, "Not Found", "endpoints: / /stream /snapshot /intrinsics /status POST /lock /unlock /fps")
        }
    }

    var streamClientCount: Int { lock.lock(); defer { lock.unlock() }; return clients.count }

    private func stream(_ req: HTTPRequest, _ conn: HTTPConnection, _ cam: CameraControl) {
        var s = cam.hub.streamSettings     // the last client that sets a parameter wins
        if let v = Double(req.query["fps"] ?? "") { s.fps = max(1, min(60, v)) }
        if let v = Int(req.query["width"] ?? "") { s.width = max(320, min(4096, v)) }
        if let v = Double(req.query["quality"] ?? "") { s.quality = max(0.1, min(1, v)) }
        cam.hub.streamSettings = s
        let client = MJPEGClient(conn: conn, maxFPS: Double(req.query["fps"] ?? ""))
        lock.lock(); clients[ObjectIdentifier(client)] = client; lock.unlock()
        client.onClose = { [weak self, weak hub = cam.hub] c in
            hub?.remove(c)
            self?.lock.lock(); self?.clients[ObjectIdentifier(c)] = nil; self?.lock.unlock()
        }
        client.start()
        cam.hub.add(client)
    }

    private func snapshot(_ req: HTTPRequest, _ conn: HTTPConnection, _ cam: CameraControl) {
        let quality = Double(req.query["quality"] ?? "") ?? 0.95
        let state = NSLock()
        var answered = false
        func answerOnce() -> Bool {
            state.lock(); defer { state.unlock() }
            if answered { return false }
            answered = true
            return true
        }
        cam.hub.requestSnapshot(quality: quality) { jpeg, info in
            guard answerOnce() else { return }
            guard let jpeg else { conn.respondText(500, "Internal Server Error", "JPEG encoding failed"); return }
            var h: [String: String] = [
                "X-Timestamp-Ns": "\(info.timestampNs)",
                "X-Capture-Unix-Ns": "\(info.unixNs)",
                "X-Lens": cam.lensName,
                "X-Lens-Position": String(format: "%.4f", info.lensPosition),
                "X-Lock": info.lockSummary,
                "X-Focus-Locked": info.focusLocked ? "1" : "0",
                "X-Exposure-Locked": info.exposureLocked ? "1" : "0",
                "X-WB-Locked": info.whiteBalanceLocked ? "1" : "0",
                "X-ISO": String(format: "%.1f", info.iso),
                "X-Exposure-S": String(format: "%.6f", info.exposureS),
                "X-Width": "\(info.width)",
                "X-Height": "\(info.height)",
                "X-FPS": "\(info.fps)",
            ]
            if let K = info.intrinsics {
                h["X-Intrinsics"] = String(format: "fx=%.3f fy=%.3f cx=%.3f cy=%.3f", K[0][0], K[1][1], K[0][2], K[1][2])
            }
            conn.respond(200, "OK", body: jpeg, contentType: "image/jpeg", headers: h)
        }
        DispatchQueue.global().asyncAfter(deadline: .now() + 2.0) {
            if answerOnce() { conn.respondText(503, "Service Unavailable", "no camera frame in 2 s (app in background?)") }
        }
    }

    func intrinsicsJSON(_ cam: CameraControl) -> [String: Any] {
        guard let info = cam.hub.latestInfo else { return ["available": false, "error": "no frame yet"] }
        var out: [String: Any] = [
            "available": info.intrinsics != nil,
            "source": "iOS kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix (per frame)",
            "image_size": [info.width, info.height],
            "lens": cam.lensName,
            "lens_position": info.lensPosition,
            "focus_locked": info.focusLocked,
            "timestamp_ns": info.timestampNs,
            "note": "pixels of the delivered frame, row-major K. fx/fy change with focus: lock it before comparing.",
        ]
        if let K = info.intrinsics {
            out["K"] = K
            out["fx"] = K[0][0]; out["fy"] = K[1][1]; out["cx"] = K[0][2]; out["cy"] = K[1][2]
        }
        return out
    }

    func statusJSON(_ cam: CameraControl) -> [String: Any] {
        var out: [String: Any] = [
            "fps": cam.fps,
            "measured_fps": (cam.measuredFPS * 10).rounded() / 10,
            "stream_clients": streamClientCount,
            "lens": cam.lensName,
        ]
        let l = cam.lockState
        let n = [l.focus, l.exposure, l.whiteBalance].filter { $0 }.count
        out["lock"] = n == 3 ? "locked" : (n == 0 ? "unlocked" : "partial")
        out["focus_locked"] = l.focus
        out["exposure_locked"] = l.exposure
        out["white_balance_locked"] = l.whiteBalance
        if let i = cam.hub.latestInfo {
            out["lens_position"] = i.lensPosition
            out["iso"] = i.iso
            out["exposure_s"] = i.exposureS
            out["image_size"] = [i.width, i.height]
            out["intrinsics_available"] = i.intrinsics != nil
        }
        return out
    }

    static let indexHTML = """
    <!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>ArmCam</title><style>body{font-family:-apple-system,sans-serif;margin:16px;background:#111;color:#eee}
    img{max-width:100%;border:1px solid #444}code{color:#9cf}</style></head><body>
    <h3>ArmCam</h3><img src="/stream?fps=10&width=960">
    <p><code>GET /stream</code> MJPEG &middot; <code>GET /snapshot</code> full-res JPEG &middot;
    <code>GET /intrinsics</code> &middot; <code>GET /status</code> &middot;
    <code>POST /lock</code> &middot; <code>POST /unlock</code> &middot; <code>POST /fps?value=30</code></p>
    </body></html>
    """
}
