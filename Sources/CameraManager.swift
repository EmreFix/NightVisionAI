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
            kCIInputExtentKey: extentVector
        ]), let outputImage = avgFilter.outputImage else { return }

        var bitmap = [UInt8](repeating: 0, count: 4)
        ciContext.render(
            outputImage,
            toBitmap: &bitmap,
            rowBytes: 4,
            bounds: CGRect(x: 0, y: 0, width: 1, height: 1),
            format: .RGBA8,
            colorSpace: nil
        )

        let luma = (0.299 * Double(bitmap[0]) + 0.587 * Double(bitmap[1]) + 0.114 * Double(bitmap[2])) / 255.0

        let targetISO: Float
        let targetShutter: Double
        let targetShadow: Double
        let targetBoost: Float
        let targetDenoise: Double

        if luma < 0.08 {
            // Çok karanlık ortam
            targetISO = maxISO
            targetShutter = 1.0 / 12.0
            targetShadow = 0.95
            targetBoost = 1.4
            targetDenoise = 0.65
        } else if luma < 0.22 {
            // Loş ortam
            targetISO = minISO + (maxISO - minISO) * 0.75
            targetShutter = 1.0 / 24.0
            targetShadow = 0.70
            targetBoost = 0.6
            targetDenoise = 0.45
        } else if luma < 0.38 {
            // Yarı aydınlık iç mekan
            targetISO = minISO + (maxISO - minISO) * 0.25
            targetShutter = 1.0 / 40.0
            targetShadow = 0.25
            targetBoost = 0.1
            targetDenoise = 0.15
        } else if luma < 0.55 {
            // Normal aydınlık ortam (tüm yapay destekler 0)
            targetISO = minISO
            targetShutter = min(1.0 / 60.0, max(1.0 / 2000.0, self.shutterSpeed))
            targetShadow = 0.0
            targetBoost = 0.0
            targetDenoise = 0.0
        } else {
            // Güneşli / Çok parlak ortam (patlama gidene kadar enstantaneyi hızlandırır)
            targetISO = minISO
            targetShutter = max(1.0 / 4000.0, self.shutterSpeed * 0.45)
            targetShadow = 0.0
            targetBoost = 0.0
            targetDenoise = 0.0
        }

        let smooth: Double = 0.45
        let smoothF: Float = 0.45

        DispatchQueue.main.async {
            self.iso = self.iso + (targetISO - self.iso) * smoothF
            self.shutterSpeed = self.shutterSpeed + (targetShutter - self.shutterSpeed) * smooth
            self.shadowLift = self.shadowLift + (targetShadow - self.shadowLift) * smooth
            self.digitalBoost = self.digitalBoost + (targetBoost - self.digitalBoost) * smoothF
            self.denoiseStrength = self.denoiseStrength + (targetDenoise - self.denoiseStrength) * smooth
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

        // 2. Ortama Göre Otomatik Senkronizasyon
        runAutoSync(on: image)

        // 3. Hareket Bulanıklığı Yapmayan Tek Kare Denoise
        if denoiseStrength > 0.05, let noiseFilter = CIFilter(name: "CINoiseReduction") {
            noiseFilter.setValue(image, forKey: kCIInputImageKey)
            noiseFilter.setValue(denoiseStrength * 0.08, forKey: "inputNoiseLevel")
            noiseFilter.setValue(0.45, forKey: "inputSharpness")
            if let out = noiseFilter.outputImage { image = out }
        }

        // 4. Akıllı Gölge Açma
        if shadowLift > 0.05, let shadowFilter = CIFilter(name: "CIHighlightShadowAdjust") {
            shadowFilter.setValue(image, forKey: kCIInputImageKey)
            shadowFilter.setValue(shadowLift, forKey: "inputShadowAmount")
            shadowFilter.setValue(0.85, forKey: "inputHighlightAmount")
            if let out = shadowFilter.outputImage { image = out }
        }

        // 5. Ekstra Dijital Işık Artırma (EV Boost)
        if digitalBoost > 0.05, let exposureFilter = CIFilter(name: "CIExposureAdjust") {
            exposureFilter.setValue(image, forKey: kCIInputImageKey)
            exposureFilter.setValue(digitalBoost, forKey: kCIInputEVKey)
            if let out = exposureFilter.outputImage { image = out }
        }

        // 6. Kontrast Artırma
        if let contrastFilter = CIFilter(name: "CIColorControls") {
            contrastFilter.setValue(image, forKey: kCIInputImageKey)
            contrastFilter.setValue(1.15, forKey: kCIInputContrastKey)
            if let out = contrastFilter.outputImage { image = out }
        }

        // 7. Gece Görüş Renk Filtresi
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

        if let cgImage = ciContext.createCGImage(image, from: extent) {
            DispatchQueue.main.async {
                self.currentFrame = cgImage
            }
        }
    }
}
