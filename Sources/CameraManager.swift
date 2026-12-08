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
    @Published var shutterSpeed: Double = 1.0 / 15.0 {
        didSet { updateExposure() }
    }
    @Published var shadowLift: Double = 0.85
    @Published var digitalBoost: Float = 0.8
    @Published var denoiseStrength: Double = 0.35
    @Published var selectedFilter: NVGFilter = .green
    @Published var enableVisionAI: Bool = true

    private let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let sessionQueue = DispatchQueue(label: "nvg.camera.session")
    private let frameQueue = DispatchQueue(label: "nvg.camera.frames", qos: .userInteractive)
    private let visionQueue = DispatchQueue(label: "nvg.camera.vision", qos: .userInitiated)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    private var captureDevice: AVCaptureDevice?
    private var lastRenderedCGImage: CGImage?
    private var isProcessingVision = false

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

            if let connection = self.videoOutput.connection(with: .video), connection.isVideoOrientationSupported {
                connection.videoOrientation = .portrait
            }

            self.session.commitConfiguration()

            let formatMinISO = device.activeFormat.minISO
            let formatMaxISO = device.activeFormat.maxISO

            DispatchQueue.main.async {
                self.minISO = formatMinISO
                self.maxISO = formatMaxISO
                self.iso = formatMaxISO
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

    private func runHumanDetection(on pixelBuffer: CVPixelBuffer) {
        guard enableVisionAI else {
            if !detectedHumans.isEmpty {
                DispatchQueue.main.async { self.detectedHumans = [] }
            }
            return
        }
        guard !isProcessingVision else { return }
        isProcessingVision = true

        visionQueue.async {
            defer { self.isProcessingVision = false }
            let request = VNDetectHumanRectanglesRequest()
            request.upperBodyOnly = false

            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
            do {
                try handler.perform([request])
                let boxes = (request.results ?? []).map { $0.boundingBox }
                DispatchQueue.main.async {
                    self.detectedHumans = boxes
                }
            } catch {
                DispatchQueue.main.async {
                    self.detectedHumans = []
                }
            }
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        // 1. Arka planda Apple Vision İnsan Tespiti
        runHumanDetection(on: pixelBuffer)

        var image = CIImage(cvPixelBuffer: pixelBuffer)
        let extent = image.extent

        // 2. Akıllı Gölge Açma
        if shadowLift > 0.05, let shadowFilter = CIFilter(name: "CIHighlightShadowAdjust") {
            shadowFilter.setValue(image, forKey: kCIInputImageKey)
            shadowFilter.setValue(shadowLift, forKey: "inputShadowAmount")
            shadowFilter.setValue(0.85, forKey: "inputHighlightAmount")
            if let out = shadowFilter.outputImage { image = out }
        }

        // 3. Ekstra Dijital Işık Artırma (EV Boost)
        if digitalBoost > 0.05, let exposureFilter = CIFilter(name: "CIExposureAdjust") {
            exposureFilter.setValue(image, forKey: kCIInputImageKey)
            exposureFilter.setValue(digitalBoost, forKey: kCIInputEVKey)
            if let out = exposureFilter.outputImage { image = out }
        }

        // 4. Kontrast Artırma
        if let contrastFilter = CIFilter(name: "CIColorControls") {
            contrastFilter.setValue(image, forKey: kCIInputImageKey)
            contrastFilter.setValue(1.15, forKey: kCIInputContrastKey)
            if let out = contrastFilter.outputImage { image = out }
        }

        // 5. Gece Görüş Renk Filtresi
        if selectedFilter != .normal, let monoFilter = CIFilter(name: "CIColorMonochrome") {
            let color: CIColor
            switch selectedFilter {
            case .green:
                color = CIColor(red: 0.15, green: 1.0, blue: 0.25)
            case .whitePhosphor:
                color = CIColor(red: 0.72, green: 0.90, blue: 1.0)
            case .red:
                color = CIColor(red: 1.0, green: 0.08, blue: 0.08)
            case .normal:
                color = CIColor.white
            }
            monoFilter.setValue(image, forKey: kCIInputImageKey)
            monoFilter.setValue(color, forKey: kCIInputColorKey)
            monoFilter.setValue(1.0, forKey: kCIInputIntensityKey)
            if let out = monoFilter.outputImage { image = out }
        }

        // 6. Zamansal Denoise (Bellek havuzunu kilitlemeden kare harmanlama)
        if denoiseStrength > 0.05, let prevCG = lastRenderedCGImage,
           let dissolve = CIFilter(name: "CIDissolveTransition") {
            let prevCI = CIImage(cgImage: prevCG)
            dissolve.setValue(image, forKey: kCIInputImageKey)
            dissolve.setValue(prevCI, forKey: kCIInputTargetImageKey)
            dissolve.setValue(denoiseStrength, forKey: kCIInputTimeKey)
            if let blended = dissolve.outputImage {
                image = blended
            }
        }

        if let cgImage = ciContext.createCGImage(image, from: extent) {
            lastRenderedCGImage = cgImage
            DispatchQueue.main.async {
                self.currentFrame = cgImage
            }
        }
    }
}
