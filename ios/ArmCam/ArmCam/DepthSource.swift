// LiDAR depth: NOT implemented yet. This is where it plugs in later.
//
// Plan (iPhone 12 Pro has a LiDAR scanner):
//   Option A, AVFoundation (keeps this app's architecture):
//     - device = AVCaptureDevice.default(.builtInLiDARDepthCamera, for: .video, position: .back)
//       (a virtual device: wide-angle color + LiDAR depth, already registered to each other)
//     - add AVCaptureDepthDataOutput next to the video output and pair them with
//       AVCaptureDataOutputSynchronizer, so every color frame gets its depth map
//     - depth arrives as AVDepthData (float16/32 meters, ~256x192 → upsample), with its own
//       cameraCalibrationData (intrinsics + lens distortion lookup table)
//     - CameraController would switch device when `CaptureConfiguration.videoAndLiDARDepth`
//     - Router: GET /depth → depth PNG (16-bit mm) or .npy with the same timestamp header
//   Option B, ARKit sceneDepth: easier, but ARKit owns the camera (no manual lock of focus /
//     exposure, its own resolution), which conflicts with the calibration requirements here.
//
// Until then the server answers GET /depth with 501.

import Foundation

enum CaptureConfiguration {
    case video                 // current: color only
    case videoAndLiDARDepth    // future
}

protocol DepthSource: AnyObject {
    var isAvailable: Bool { get }
    func start()
    func stop()
}
