// Back wide-angle camera, fixed 1920x1080, configurable FPS, for metric calibration:
//   - only .builtInWideAngleCamera (never a virtual multi-camera that switches lenses),
//   - video stabilization OFF (it crops/warps every frame differently → breaks calibration),
//   - no geometric distortion correction, no HDR, no low-light boost, zoom 1.0,
//   - frames always delivered in the sensor's native landscape orientation (rotation 0),
//     whatever the phone's orientation, so the image geometry never changes,
//   - focus / exposure / white balance lock that PERSISTS (UserDefaults) across interruptions
//     and app restarts: same lens position = same focal length = calibration stays valid,
//   - iOS intrinsic matrix delivered with every frame (isCameraIntrinsicMatrixDeliveryEnabled).

import AVFoundation
import Combine
import simd
import UIKit

struct CameraStatus {
    var running = false
    var focusLocked = false
    var exposureLocked = false
    var whiteBalanceLocked = false
    var lensPosition: Float = 0
    var iso: Float = 0
    var exposureS: Double = 0
    var fps = 30
    var measuredFPS = 0.0
    var intrinsicsAvailable = false
    var error: String?
}

/// What the lock restores: exact values, not just "locked", so it survives restarts.
private struct SavedLock: Codable {
    var lensPosition: Float
    var exposureS: Double
    var iso: Float
    var red: Float, green: Float, blue: Float
}

final class CameraController: NSObject, ObservableObject, CameraControl,
                              AVCaptureVideoDataOutputSampleBufferDelegate {
    static let width: Int32 = 1920
    static let height: Int32 = 1080

    @Published private(set) var status = CameraStatus()
    @Published private(set) var device: AVCaptureDevice?

    let session = AVCaptureSession()
    let hub = FrameHub()
    let lensName = "back-builtInWideAngleCamera"
    private(set) var fps: Int
    private(set) var measuredFPS = 0.0

    private let sessionQueue = DispatchQueue(label: "armcam.session")
    private let videoQueue = DispatchQueue(label: "armcam.video", qos: .userInitiated)
    private let output = AVCaptureVideoDataOutput()
    private var configured = false
    private var frameCount = 0
    private var statsStart = CACurrentMediaTime()
    private var lastIntrinsics: [[Float]]?
    private var observers: [NSObjectProtocol] = []

    private static let lockKey = "armcam.savedLock"
    private static let fpsKey = "armcam.fps"

    override init() {
        let f = UserDefaults.standard.integer(forKey: Self.fpsKey)
        fps = Router.allowedFPS.contains(f) ? f : 30
        super.init()
        let nc = NotificationCenter.default
        // After a phone call / Control Center / runtime error: restart and re-apply the lock.
        observers.append(nc.addObserver(forName: AVCaptureSession.interruptionEndedNotification,
                                        object: session, queue: nil) { [weak self] _ in self?.resume() })
        observers.append(nc.addObserver(forName: AVCaptureSession.runtimeErrorNotification,
                                        object: session, queue: nil) { [weak self] _ in self?.resume() })
    }

    // ------------------------------------------------------------------ lifecycle
    func start() {
        AVCaptureDevice.requestAccess(for: .video) { granted in
            guard granted else { self.publish { $0.error = "Sin permiso de cámara (Ajustes → ArmCam)" }; return }
            self.sessionQueue.async {
                self.configureIfNeeded()
                if !self.session.isRunning { self.session.startRunning() }
                self.restoreSavedLock()
                self.publishDeviceState()
            }
        }
    }

    func resume() {
        sessionQueue.async {
            guard self.configured else { return }
            if !self.session.isRunning { self.session.startRunning() }
            self.restoreSavedLock()
            self.publishDeviceState()
        }
    }

    private func configureIfNeeded() {
        guard !configured else { return }
        guard let dev = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            publish { $0.error = "No hay cámara gran angular trasera" }
            return
        }
        session.beginConfiguration()
        session.sessionPreset = .inputPriority          // we choose the exact format below
        do {
            let input = try AVCaptureDeviceInput(device: dev)
            guard session.canAddInput(input) else { throw NSError(domain: "ArmCam", code: 1) }
            session.addInput(input)
        } catch {
            session.commitConfiguration()
            publish { $0.error = "No se pudo abrir la cámara: \(error.localizedDescription)" }
            return
        }
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true      // never queue old frames (latency)
        output.setSampleBufferDelegate(self, queue: videoQueue)
        if session.canAddOutput(output) { session.addOutput(output) }

        if !applyFormat(dev, fps: fps), fps != 30 { fps = 30; _ = applyFormat(dev, fps: 30) }

        if let c = output.connection(with: .video) {
            if c.isVideoStabilizationSupported { c.preferredVideoStabilizationMode = .off }
            if c.isCameraIntrinsicMatrixDeliverySupported { c.isCameraIntrinsicMatrixDeliveryEnabled = true }
            if c.isVideoRotationAngleSupported(0) { c.videoRotationAngle = 0 }   // sensor-native landscape
            if c.isVideoMirroringSupported { c.automaticallyAdjustsVideoMirroring = false; c.isVideoMirrored = false }
        }
        session.commitConfiguration()
        currentDevice = dev
        configured = true
        DispatchQueue.main.async { self.device = dev }
    }

    /// 1920x1080 format that supports `fps`; prefers non-binned, full-range 420f.
    @discardableResult
    private func applyFormat(_ dev: AVCaptureDevice, fps: Int) -> Bool {
        let candidates = dev.formats.filter { f in
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            return d.width == Self.width && d.height == Self.height
                && f.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= Double(fps) && Double(fps) <= $0.maxFrameRate }
        }
        func score(_ f: AVCaptureDevice.Format) -> Int {
            (f.isVideoBinned ? 0 : 2)
                + (CMFormatDescriptionGetMediaSubType(f.formatDescription) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ? 1 : 0)
        }
        guard let format = candidates.max(by: { score($0) < score($1) }) else { return false }
        do {
            try dev.lockForConfiguration()
            dev.activeFormat = format
            let d = CMTime(value: 1, timescale: CMTimeScale(fps))
            dev.activeVideoMinFrameDuration = d
            dev.activeVideoMaxFrameDuration = d
            dev.videoZoomFactor = 1.0
            if dev.isGeometricDistortionCorrectionSupported { dev.isGeometricDistortionCorrectionEnabled = false }
            if format.isVideoHDRSupported {
                dev.automaticallyAdjustsVideoHDREnabled = false
                dev.isVideoHDREnabled = false
            }
            if dev.isLowLightBoostSupported { dev.automaticallyEnablesLowLightBoostWhenAvailable = false }
            dev.isSubjectAreaChangeMonitoringEnabled = false   // no auto refocus "events"
            dev.unlockForConfiguration()
            return true
        } catch {
            publish { $0.error = "No se pudo configurar el formato: \(error.localizedDescription)" }
            return false
        }
    }

    // ------------------------------------------------------------------ FPS
    func setFPS(_ newFPS: Int, completion: @escaping (Bool) -> Void) {
        sessionQueue.async {
            guard let dev = self.device ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                  self.applyFormat(dev, fps: newFPS) else { completion(false); return }
            self.fps = newFPS
            UserDefaults.standard.set(newFPS, forKey: Self.fpsKey)
            self.restoreSavedLock()                  // a format change can reset exposure
            self.publishDeviceState()
            completion(true)
        }
    }

    // ------------------------------------------------------------------ lock
    var lockState: (focus: Bool, exposure: Bool, whiteBalance: Bool) {
        guard let d = currentDevice else { return (false, false, false) }
        return (d.focusMode == .locked,
                d.exposureMode == .locked || d.exposureMode == .custom,
                d.whiteBalanceMode == .locked)
    }

    /// Set once in configureIfNeeded (before the session starts), then only read.
    private var currentDevice: AVCaptureDevice?

    /// Freezes focus, exposure and white balance at their CURRENT values and saves them.
    func lock(completion: @escaping () -> Void) {
        sessionQueue.async {
            guard let d = self.currentDevice else { completion(); return }
            let g = d.deviceWhiteBalanceGains
            let saved = SavedLock(lensPosition: d.lensPosition, exposureS: d.exposureDuration.seconds,
                                  iso: d.iso, red: g.redGain, green: g.greenGain, blue: g.blueGain)
            self.apply(saved, to: d)
            if let data = try? JSONEncoder().encode(saved) { UserDefaults.standard.set(data, forKey: Self.lockKey) }
            self.publishDeviceState()
            completion()
        }
    }

    func unlock(completion: @escaping () -> Void) {
        sessionQueue.async {
            UserDefaults.standard.removeObject(forKey: Self.lockKey)
            if let d = self.currentDevice, (try? d.lockForConfiguration()) != nil {
                if d.isFocusModeSupported(.continuousAutoFocus) { d.focusMode = .continuousAutoFocus }
                if d.isExposureModeSupported(.continuousAutoExposure) { d.exposureMode = .continuousAutoExposure }
                if d.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) { d.whiteBalanceMode = .continuousAutoWhiteBalance }
                d.unlockForConfiguration()
            }
            self.publishDeviceState()
            completion()
        }
    }

    private func restoreSavedLock() {
        guard let data = UserDefaults.standard.data(forKey: Self.lockKey),
              let saved = try? JSONDecoder().decode(SavedLock.self, from: data),
              let d = currentDevice else { return }
        apply(saved, to: d)
    }

    private func apply(_ s: SavedLock, to d: AVCaptureDevice) {
        do { try d.lockForConfiguration() } catch { return }
        defer { d.unlockForConfiguration() }
        if d.isLockingFocusWithCustomLensPositionSupported {
            d.setFocusModeLocked(lensPosition: min(max(s.lensPosition, 0), 1), completionHandler: nil)
        } else if d.isFocusModeSupported(.locked) {
            d.focusMode = .locked
        }
        let f = d.activeFormat
        if d.isExposureModeSupported(.custom) {
            let maxS = min(f.maxExposureDuration.seconds, 1.0 / Double(fps))   // must fit in one frame
            let secs = min(max(s.exposureS, f.minExposureDuration.seconds), maxS)
            let iso = min(max(s.iso, f.minISO), f.maxISO)
            d.setExposureModeCustom(duration: CMTime(seconds: secs, preferredTimescale: 1_000_000_000),
                                    iso: iso, completionHandler: nil)
        } else if d.isExposureModeSupported(.locked) {
            d.exposureMode = .locked
        }
        if d.isLockingWhiteBalanceWithCustomDeviceGainsSupported {
            let m = d.maxWhiteBalanceGain
            let g = AVCaptureDevice.WhiteBalanceGains(redGain: min(max(s.red, 1), m),
                                                      greenGain: min(max(s.green, 1), m),
                                                      blueGain: min(max(s.blue, 1), m))
            d.setWhiteBalanceModeLocked(with: g, completionHandler: nil)
        } else if d.isWhiteBalanceModeSupported(.locked) {
            d.whiteBalanceMode = .locked
        }
    }

    // ------------------------------------------------------------------ frames
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer), let d = currentDevice else { return }

        if let att = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix,
                                     attachmentModeOut: nil) as? Data,
           att.count >= MemoryLayout<matrix_float3x3>.size {
            let m = att.withUnsafeBytes { $0.loadUnaligned(as: matrix_float3x3.self) }
            // simd is column-major: columns.2 = (cx, cy, 1). Exported row-major.
            lastIntrinsics = [[m.columns.0.x, m.columns.1.x, m.columns.2.x],
                              [m.columns.0.y, m.columns.1.y, m.columns.2.y],
                              [m.columns.0.z, m.columns.1.z, m.columns.2.z]]
        }

        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds    // host clock
        let hostNow = CMClockGetTime(CMClockGetHostTimeClock()).seconds
        let unix = Date().timeIntervalSince1970 - (hostNow - pts)
        let st = lockState
        let info = FrameInfo(timestampNs: UInt64(max(0, pts) * 1e9), unixNs: UInt64(unix * 1e9),
                             width: CVPixelBufferGetWidth(pb), height: CVPixelBufferGetHeight(pb),
                             lensPosition: d.lensPosition, iso: d.iso, exposureS: d.exposureDuration.seconds,
                             focusLocked: st.focus, exposureLocked: st.exposure, whiteBalanceLocked: st.whiteBalance,
                             fps: fps, intrinsics: lastIntrinsics)
        hub.push(pb, info: info)

        frameCount += 1
        let now = CACurrentMediaTime()
        if now - statsStart >= 1.0 {
            measuredFPS = Double(frameCount) / (now - statsStart)
            frameCount = 0
            statsStart = now
            publishDeviceState()
        }
    }

    // ------------------------------------------------------------------ UI state
    private func publishDeviceState() {
        guard let d = currentDevice else { return }
        let st = lockState
        let snapshot = (d.lensPosition, d.iso, d.exposureDuration.seconds)
        let running = session.isRunning
        let k = lastIntrinsics != nil
        publish {
            $0.running = running
            $0.focusLocked = st.focus
            $0.exposureLocked = st.exposure
            $0.whiteBalanceLocked = st.whiteBalance
            $0.lensPosition = snapshot.0
            $0.iso = snapshot.1
            $0.exposureS = snapshot.2
            $0.fps = self.fps
            $0.measuredFPS = self.measuredFPS
            $0.intrinsicsAvailable = k
        }
    }

    private func publish(_ change: @escaping (inout CameraStatus) -> Void) {
        DispatchQueue.main.async { change(&self.status) }
    }
}
