import AVFoundation
import CoreImage
import UIKit
import Vision

enum NVGFilter: String, CaseIterable {
    case green = "Yeşil"
    case whitePhosphor = "Fosfor"
    case red = "Kırmızı"
    case normal = "Normal"
}

class CameraManager: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published var currentFrame: CGImage?
    @Published var detectedHumans: [CGRect] = []
    @Published var minISO: Float = 50
    @Published var maxISO: Float = 2000

    @Published var iso: Float = 1600 {
        didSet { updateExposure() }
    }
    @Published var shutterSpeed: Double = 1.0 / 20.0 {
        didSet { updateExposure() }
    }
    @Published var shadowLift: Double = 0.75
    @Published var digitalBoost: Float = 0.6
    @Published var denoiseStrength: Double = 0.45
    @Published var selectedFilter: NVGFilter = .green
    @Published var enableVisionAI: Bool = true
    @Published var autoSync: Bool = true

    private let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let sessionQueue = DispatchQueue(label: "nvg.camera.session")
    private let frameQueue = DispatchQueue(label: "nvg.camera.frames", qos: .userInteractive)
    private let visionQueue = DispatchQueue(label: "nvg.camera.vision", qos: .userInitiated)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    private var captureDevice: AVCaptureDevice?
    private var isProcessingVision = false
    private var lastAutoSyncTime: TimeInterval = 0

    override init() {
        super.init()
        checkPermissionsAndSetup()
    }

    private func checkPermissionsAndSetup() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            setupCamera()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                if granted {
                    self.setupCamera()
                }
            }
        default:
            break
        }
    }

    private func setupCamera() {
        sessionQueue.async {
            self.session.beginConfiguration()
            self.session.sessionPreset = .hd1280x720

            guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                  let input = try? AVCaptureDeviceInput(device: device),
                  self.session.canAddInput(input) else {
                self.session.commitConfiguration()
                return
            }

            self.captureDevice = device
            self.session.addInput(input)

            self.videoOutput.setSampleBufferDelegate(self, queue: self.frameQueue)
            self.videoOutput.alwaysDiscardsLateVideoFrames = true

            if self.session.canAddOutput(self.videoOutput) {
                self.session.addOutput(self.videoOutput)
            }

            // Dikey yön ve düşük gecikmeli donanımsal stabilizasyon
            if let connection = self.videoOutput.connection(with: .video) {
                if connection.isVideoOrientationSupported {
                    connection.videoOrientation = .portrait
                }
                if connection.isVideoStabilizationSupported {
                    connection.preferredVideoStabilizationMode = .standard
                }
            }

            self.session.commitConfiguration()

            let formatMinISO = device.activeFormat.minISO
            let formatMaxISO = device.activeFormat.maxISO

            DispatchQueue.main.async {
                self.minISO = formatMinISO
                self.maxISO = formatMaxISO
                self.iso = formatMaxISO * 0.85
            }

            self.session.startRunning()
            self.updateExposure()
        }
    }

    private func updateExposure() {
        sessionQueue.async {
            guard let device = self.captureDevice else { return }
            do {
                try device.lockForConfiguration()
                let format = device.activeFormat
                let clampedISO = max(format.minISO, min(self.iso, format.maxISO))

                let desiredDuration = CMTimeMakeWithSeconds(self.shutterSpeed, preferredTimescale: 1_000_000)
                let minDuration = format.minExposureDuration
                let maxDuration = format.maxExposureDuration
                let clampedDuration = max(minDuration, min(desiredDuration, maxDuration))

                device.setExposureModeCustom(duration: clampedDuration, iso: clampedISO, completionHandler: nil)
                device.unlockForConfiguration()
            } catch {
                print("Pozlama hatası: \(error.localizedDescription)")
            }
        }
    }

    private func runAutoSync(on rawImage: CIImage) {
        let now = CACurrentMediaTime()
        guard autoSync, now - lastAutoSyncTime >= 0.3 else { return }
        lastAutoSyncTime = now

        let extentVector = CIVector(
            x: rawImage.extent.origin.x,
            y: rawImage.extent.origin.y,
            z: rawImage.extent.size.width,
            w: rawImage.extent.size.height
        )
        guard let avgFilter = CIFilter(name: "CIAreaAverage", parameters: [
            kCIInputImageKey: rawImage,
