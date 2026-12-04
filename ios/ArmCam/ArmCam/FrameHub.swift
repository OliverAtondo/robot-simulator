// Frame distribution: the camera pushes every frame here; snapshots and MJPEG clients pull.
// Platform-neutral (Foundation / CoreImage / CoreVideo): it also compiles on macOS, which
// is how it is tested without Xcode.

import CoreImage
import CoreVideo
import Foundation
import ImageIO

/// Metadata of one frame. Sent as HTTP headers (/snapshot) and JSON (/intrinsics, /status).
struct FrameInfo {
    /// Presentation time on the host clock (CMClockGetHostTimeClock = mach time), ns.
    var timestampNs: UInt64
    /// Same instant converted to wall-clock time (ns since 1970), to match logs on the computer.
    var unixNs: UInt64
    var width: Int
    var height: Int
    var lensPosition: Float
    var iso: Float
    var exposureS: Double
    var focusLocked: Bool
    var exposureLocked: Bool
    var whiteBalanceLocked: Bool
    var fps: Int
    /// 3x3 intrinsic matrix reported by iOS for THIS frame, row-major, in pixels of this frame.
    var intrinsics: [[Float]]?

    var lockSummary: String {
        let n = [focusLocked, exposureLocked, whiteBalanceLocked].filter { $0 }.count
        return n == 3 ? "locked" : (n == 0 ? "unlocked" : "partial")
    }
}

protocol StreamSink: AnyObject {
    func send(jpeg: Data, info: FrameInfo)
}

final class JPEGEncoder {
    private let context = CIContext(options: [.cacheIntermediates: false])
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!

    /// maxWidth: downscale (keeps the aspect ratio) when the frame is wider.
    func encode(_ pixelBuffer: CVPixelBuffer, quality: Double, maxWidth: Int? = nil) -> Data? {
        var image = CIImage(cvPixelBuffer: pixelBuffer)
        let w = CVPixelBufferGetWidth(pixelBuffer)
        if let maxWidth, maxWidth > 0, maxWidth < w {
            let s = CGFloat(maxWidth) / CGFloat(w)
            image = image.transformed(by: CGAffineTransform(scaleX: s, y: s))
        }
        let key = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        return context.jpegRepresentation(of: image, colorSpace: colorSpace,
                                          options: [key: max(0.05, min(1.0, quality))])
    }
}

final class FrameHub {
    struct StreamSettings {
        var fps: Double = 15        // encoded stream frames per second (camera may run faster)
        var width: Int = 1280       // stream width; /snapshot is always full resolution
        var quality: Double = 0.6
    }

    private let lock = NSLock()
    private var snapshotWaiters: [(quality: Double, done: (Data?, FrameInfo) -> Void)] = []
    private var sinks: [ObjectIdentifier: StreamSink] = [:]
    private var settings = StreamSettings()
    private var lastStreamNs: Int64 = 0
    private var streamEncoding = false
    private var latest: FrameInfo?
    private let encoder = JPEGEncoder()
    private let encodeQueue = DispatchQueue(label: "armcam.encode", qos: .userInitiated)

    var latestInfo: FrameInfo? { lock.lock(); defer { lock.unlock() }; return latest }
    var streamClientCount: Int { lock.lock(); defer { lock.unlock() }; return sinks.count }
    var streamSettings: StreamSettings {
        get { lock.lock(); defer { lock.unlock() }; return settings }
        set { lock.lock(); settings = newValue; lock.unlock() }
    }

    /// The NEXT frame (captured after this call) is encoded at full resolution and handed over.
    func requestSnapshot(quality: Double, done: @escaping (Data?, FrameInfo) -> Void) {
        lock.lock(); snapshotWaiters.append((quality, done)); lock.unlock()
    }

    func add(_ sink: StreamSink) { lock.lock(); sinks[ObjectIdentifier(sink)] = sink; lock.unlock() }
    func remove(_ sink: StreamSink) { lock.lock(); sinks[ObjectIdentifier(sink)] = nil; lock.unlock() }

    /// Called by the camera for every frame (video queue). Never blocks it: encoding runs on
    /// its own queue, and a stream frame is skipped while the previous one is still encoding.
    func push(_ pixelBuffer: CVPixelBuffer, info: FrameInfo) {
        lock.lock()
        latest = info
        let waiters = snapshotWaiters
        snapshotWaiters.removeAll()
        let targets = Array(sinks.values)
        let s = settings
        var doStream = false
        // 25 % tolerance: with the camera at 30 fps and the stream at 15, frame jitter would
        // otherwise skip one frame too many now and then (12 fps instead of 15).
        let interval = Int64(1e9 / max(1, s.fps) * 0.75)
        if !targets.isEmpty && !streamEncoding && Int64(info.timestampNs) - lastStreamNs >= interval {
            doStream = true
            streamEncoding = true
            lastStreamNs = Int64(info.timestampNs)
        }
        lock.unlock()

        if !waiters.isEmpty {
            encodeQueue.async {
                for w in waiters { w.done(self.encoder.encode(pixelBuffer, quality: w.quality), info) }
            }
        }
        if doStream {
            encodeQueue.async {
                let jpeg = self.encoder.encode(pixelBuffer, quality: s.quality, maxWidth: s.width)
                self.lock.lock(); self.streamEncoding = false; self.lock.unlock()
                if let jpeg { for t in targets { t.send(jpeg: jpeg, info: info) } }
            }
        }
    }
}
