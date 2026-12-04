// Minimal HTTP/1.1 server on Network.framework (no dependencies). One request per
// connection ("Connection: close"), except /stream, which stays open (MJPEG).
// Platform-neutral: also compiles on macOS (that is how it is tested without Xcode).

import Foundation
import Network

struct HTTPRequest {
    let method: String
    let path: String
    let query: [String: String]
}

final class HTTPServer {
    typealias Handler = (HTTPRequest, HTTPConnection) -> Void

    let port: UInt16
    private let handler: Handler
    private let queue = DispatchQueue(label: "armcam.http", qos: .userInitiated)
    private var listener: NWListener?
    var onStateChange: ((String) -> Void)?

    init(port: UInt16, handler: @escaping Handler) {
        self.port = port
        self.handler = handler
    }

    func start() throws {
        guard listener == nil else { return }
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        if let tcp = params.defaultProtocolStack.transportProtocol as? NWProtocolTCP.Options {
            tcp.noDelay = true   // small headers + frames go out immediately (lower latency)
        }
        let l = try NWListener(using: params, on: NWEndpoint.Port(rawValue: port)!)
        // Bonjour: lets the computer find the phone as "_armcam._tcp" without typing the IP.
        l.service = NWListener.Service(name: "ArmCam", type: "_armcam._tcp")
        l.stateUpdateHandler = { [weak self] state in self?.onStateChange?("\(state)") }
        l.newConnectionHandler = { [weak self] nw in self?.accept(nw) }
        l.start(queue: queue)
        listener = l
    }

    func stop() {
        listener?.cancel()
        listener = nil
    }

    private func accept(_ nw: NWConnection) {
        let conn = HTTPConnection(nw, queue: queue)
        conn.readRequest { [weak self] req in
            guard let self, let req else { conn.close(); return }
            self.handler(req, conn)
        }
    }
}

final class HTTPConnection {
    let nw: NWConnection
    private var buffer = Data()
    private static let headerEnd = Data("\r\n\r\n".utf8)
    private static let maxHeader = 16 * 1024

    init(_ nw: NWConnection, queue: DispatchQueue) {
        self.nw = nw
        nw.start(queue: queue)
    }

    func readRequest(_ done: @escaping (HTTPRequest?) -> Void) {
        nw.receive(minimumIncompleteLength: 1, maximumLength: Self.maxHeader) { data, _, isComplete, error in
            if let data { self.buffer.append(data) }
            if let r = self.buffer.range(of: Self.headerEnd) {
                done(Self.parse(self.buffer.subdata(in: 0..<r.lowerBound)))
            } else if error != nil || isComplete || self.buffer.count > Self.maxHeader {
                done(nil)
            } else {
                self.readRequest(done)
            }
        }
    }

    static func parse(_ head: Data) -> HTTPRequest? {
        guard let text = String(data: head, encoding: .utf8),
              let first = text.components(separatedBy: "\r\n").first else { return nil }
        let parts = first.split(separator: " ")
        guard parts.count >= 2 else { return nil }
        let target = String(parts[1])
        let comps = URLComponents(string: target)
        var query: [String: String] = [:]
        for item in comps?.queryItems ?? [] { query[item.name] = item.value ?? "" }
        return HTTPRequest(method: parts[0].uppercased(), path: comps?.path ?? target, query: query)
    }

    /// Complete response, then close.
    func respond(_ status: Int, _ reason: String, body: Data = Data(),
                 contentType: String = "text/plain; charset=utf-8", headers: [String: String] = [:]) {
        var head = "HTTP/1.1 \(status) \(reason)\r\nContent-Type: \(contentType)\r\n"
        head += "Content-Length: \(body.count)\r\nCache-Control: no-store\r\nConnection: close\r\n"
        head += "Access-Control-Allow-Origin: *\r\n"
        for (k, v) in headers.sorted(by: { $0.key < $1.key }) { head += "\(k): \(v)\r\n" }
        head += "\r\n"
        var out = Data(head.utf8)
        out.append(body)
        nw.send(content: out, completion: .contentProcessed { _ in self.close() })
    }

    func respondText(_ status: Int, _ reason: String, _ text: String) {
        respond(status, reason, body: Data((text + "\n").utf8))
    }

    func respondJSON(_ object: Any, status: Int = 200, reason: String = "OK") {
        let body = (try? JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys]))
            ?? Data("{}".utf8)
        respond(status, reason, body: body, contentType: "application/json")
    }

    /// Raw send (MJPEG). completion(false) = the client is gone.
    func send(_ data: Data, completion: @escaping (Bool) -> Void) {
        nw.send(content: data, completion: .contentProcessed { error in completion(error == nil) })
    }

    func close() { nw.cancel() }
}

/// One /stream client: multipart/x-mixed-replace. A frame is dropped (not queued) while
/// the previous one is still being sent, so a slow client never builds up latency.
final class MJPEGClient: StreamSink {
    static let boundary = "armcamframe"
    private let conn: HTTPConnection
    private let lock = NSLock()
    private var busy = false
    private var closed = false
    private var lastSentNs: UInt64 = 0
    private let minIntervalNs: UInt64
    var onClose: ((MJPEGClient) -> Void)?

    /// maxFPS: this client's own limit (nil = every encoded stream frame).
    init(conn: HTTPConnection, maxFPS: Double?) {
        self.conn = conn
        // 75 % of the period: frames arrive with jitter, a strict limit would skip one too many
        self.minIntervalNs = maxFPS.map { UInt64(1e9 / max(0.5, $0) * 0.75) } ?? 0
    }

    func start() {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=\(Self.boundary)\r\n"
            + "Cache-Control: no-store\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n"
        conn.send(Data(head.utf8)) { ok in if !ok { self.finish() } }
        watchForDisconnect()
    }

    private func watchForDisconnect() {
        conn.nw.receive(minimumIncompleteLength: 1, maximumLength: 1024) { _, _, isComplete, error in
            if isComplete || error != nil { self.finish() } else { self.watchForDisconnect() }
        }
    }

    func send(jpeg: Data, info: FrameInfo) {
        lock.lock()
        if busy || closed || (lastSentNs != 0 && info.timestampNs &- lastSentNs < minIntervalNs) {
            lock.unlock()
            return
        }
        busy = true
        lastSentNs = info.timestampNs
        lock.unlock()
        var part = Data(("--\(Self.boundary)\r\nContent-Type: image/jpeg\r\nContent-Length: \(jpeg.count)\r\n"
            + "X-Timestamp-Ns: \(info.timestampNs)\r\nX-Capture-Unix-Ns: \(info.unixNs)\r\n\r\n").utf8)
        part.append(jpeg)
        part.append(Data("\r\n".utf8))
        conn.send(part) { ok in
            self.lock.lock(); self.busy = false; self.lock.unlock()
            if !ok { self.finish() }
        }
    }

    private func finish() {
        lock.lock()
        let wasClosed = closed
        closed = true
        lock.unlock()
        if !wasClosed {
            conn.close()
            onClose?(self)
        }
    }
}
