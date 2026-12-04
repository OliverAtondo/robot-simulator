// Live preview. Only the PREVIEW follows the phone's orientation (RotationCoordinator);
// the frames sent over HTTP always stay in the sensor's native landscape orientation.
// With the phone looking straight down the horizon is undefined, so the preview may flip:
// that is cosmetic, the images served are not affected.

import AVFoundation
import SwiftUI
import UIKit

struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    let device: AVCaptureDevice?

    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.previewLayer.session = session
        v.previewLayer.videoGravity = .resizeAspect
        v.backgroundColor = .black
        return v
    }

    func updateUIView(_ view: PreviewView, context: Context) {
        if let device { view.attach(device: device) }
    }
}

final class PreviewView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    private var coordinator: AVCaptureDevice.RotationCoordinator?
    private var observation: NSKeyValueObservation?

    func attach(device: AVCaptureDevice) {
        guard coordinator == nil else { return }
        let c = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: previewLayer)
        coordinator = c
        previewLayer.connection?.videoRotationAngle = c.videoRotationAngleForHorizonLevelPreview
        observation = c.observe(\.videoRotationAngleForHorizonLevelPreview, options: [.new]) { [weak self] c, _ in
            let angle = c.videoRotationAngleForHorizonLevelPreview
            DispatchQueue.main.async { self?.previewLayer.connection?.videoRotationAngle = angle }
        }
    }
}
