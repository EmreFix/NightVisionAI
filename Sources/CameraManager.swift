import AVFoundation
import CoreImage
import Metal
import UIKit
import Vision

enum NVGFilter: String, CaseIterable {
    case green = "YEŞİL"
    case whitePhosphor = "FOSFOR"
    case red = "KIRMIZI"
    case normal = "NORMAL"
}

enum CameraLens: String, CaseIterable {
    case ultraWide = "0.5x"
    case wide = "1x"
    case telephoto = "2x"

    var deviceType: AVCaptureDevice.DeviceType {
        switch self {
        case .ultraWide: return .builtInUltraWideCamera
        case .wide: return .builtInWideAngleCamera
        case .telephoto: return .builtInTelephotoCamera
        }
    }
}

enum PerformanceMode: String {
    case turbo60 = "60FPS"
    case eco = "EKO"
}

class CameraManager: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published var currentFrame: CGImage?
    @Published var detectedHumans: [CGRect] = []
    @Published var minISO: Float = 50
    @Published var maxISO: Float = 2000

    @Published var iso: Float = 400 {
        didSet { updateExposure() }
    }
    @Published var shutterSpeed: Double = 1.0 / 60.0 {
        didSet { updateExposure() }
    }
    @Published var shadowLift: Double = 0.25
    @Published var digitalBoost: Float = 0.0
    @Published var denoiseStrength: Double = 0.25
    @Published var selectedFilter: NVGFilter = .green
    @Published var selectedLens: CameraLens = .wide
    @Published var performanceMode: PerformanceMode = .turbo60
    @Published var enableVisionAI: Bool = true
    @Published var autoSync: Bool = true

    private let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let sessionQueue = DispatchQueue(label: "nvg.camera.session")
    private let frameQueue = DispatchQueue(label: "nvg.camera.frames", qos: .userInteractive)
    private let visionQueue = DispatchQueue(label: "nvg.camera.vision", qos: .utility)

    private let ciContext: CIContext = {
        if let device = MTLCreateSystemDefaultDevice() {
            return CIContext(mtlDevice: device, options: [
                .cacheIntermediates: false,
                .priorityRequestLow: false
            ])
        }
        return CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    }()

    private let noiseFilter = CIFilter(name: "CINoiseReduction")
    private let shadowFilter = CIFilter(name: "CIHighlightShadowAdjust")
    private let exposureFilter = CIFilter(name: "CIExposureAdjust")
    private let contrastFilter = CIFilter(name: "CIColorControls")
    private let monoFilter = CIFilter(name: "CIColorMonochrome")
    private let areaAvgFilter = CIFilter(name: "CIAreaAverage")

    private var captureDevice: AVCaptureDevice?
    private var isProcessingVision = false
    private var lastVisionTime: TimeInterval = 0
    private var lastAutoSyncTime: TimeInterval = 0

    override init() {
        super.init()
        checkPermissionsAndSetup()
    }

    private func checkPermissionsAndSetup() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            setupCamera(lens: .wide)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                if granted {
                    self.setupCamera(lens: .wide)
                }
            }
        default:
            break
        }
    }

    func switchLens(to lens: CameraLens) {
        guard lens != selectedLens else { return }
        DispatchQueue.main.async {
            self.selectedLens = lens
        }
        setupCamera(lens: lens)
    }

    func togglePerformanceMode() {
        let nextMode: PerformanceMode = (performanceMode == .turbo60) ? .eco : .turbo60
        DispatchQueue.main.async {
            self.performanceMode = nextMode
        }
        applyFrameRate(for: nextMode)
    }

    private func applyFrameRate(for mode: PerformanceMode) {
        sessionQueue.async {
            guard let device = self.captureDevice else { return }
            let targetFPS: Double = (mode == .turbo60) ? 60.0 : 24.0
            do {
                try device.lockForConfiguration()
                let bestFormat = device.formats.first { format in
                    let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
                    let supportsFPS = format.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= targetFPS }
                    return dims.width == 1280 && dims.height == 720 && supportsFPS
                }
                if let format = bestFormat {
                    device.activeFormat = format
                }
                let maxSupported = device.activeFormat.videoSupportedFrameRateRanges.map { $0.maxFrameRate }.max() ?? 30.0
                let clampedFPS = min(targetFPS, maxSupported)
                let duration = CMTime(value: 1, timescale: CMTimeScale(clampedFPS))
                device.activeVideoMinFrameDuration = duration
                device.activeVideoMaxFrameDuration = duration

                // Merkezdeki nişangaha kalıcı odaklama
                if device.isFocusPointOfInterestSupported {
                    device.focusPointOfInterest = CGPoint(x: 0.5, y: 0.5)
                }
                if device.isFocusModeSupported(.continuousAutoFocus) {
                    device.focusMode = .continuousAutoFocus
                }
                if device.isAutoFocusRangeRestrictionSupported {
                    device.autoFocusRangeRestriction = .none
                }

                device.unlockForConfiguration()

                let formatMinISO = device.activeFormat.minISO
                let formatMaxISO = device.activeFormat.maxISO
                DispatchQueue.main.async {
                    self.minISO = formatMinISO
                    self.maxISO = formatMaxISO
                    self.iso = max(formatMinISO, min(self.iso, formatMaxISO))
                }
                self.updateExposure()
            } catch {
                print("FPS/Fokus ayarlama hatası: \(error.localizedDescription)")
            }
        }
    }

    private func setupCamera(lens: CameraLens) {
        sessionQueue.async {
            self.session.beginConfiguration()
            self.session.sessionPreset = .hd1280x720

            for existingInput in self.session.inputs {
                self.session.removeInput(existingInput)
            }

            guard let device = AVCaptureDevice.default(lens.deviceType, for: .video, position: .back)
                    ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                  let input = try? AVCaptureDeviceInput(device: device),
                  self.session.canAddInput(input) else {
                self.session.commitConfiguration()
                return
            }

            self.captureDevice = device
            self.session.addInput(input)

            if self.session.outputs.isEmpty {
                self.videoOutput.setSampleBufferDelegate(self, queue: self.frameQueue)
                self.videoOutput.alwaysDiscardsLateVideoFrames = true
                if self.session.canAddOutput(self.videoOutput) {
                    self.session.addOutput(self.videoOutput)
                }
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

            if !self.session.isRunning {
                self.session.startRunning()
            }
            self.applyFrameRate(for: self.performanceMode)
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
        let interval = (performanceMode == .eco) ? 0.25 : 0.12
        guard autoSync, now - lastAutoSyncTime >= interval else { return }
        lastAutoSyncTime = now

        guard let avgFilter = areaAvgFilter else { return }

        // Sadece merkezdeki nişangah bölgesini (%30 x %30) ölç
        let w = rawImage.extent.width
        let h = rawImage.extent.height
        let centerRect = CGRect(
            x: rawImage.extent.origin.x + w * 0.35,
            y: rawImage.extent.origin.y + h * 0.35,
            width: w * 0.30,
            height: h * 0.30
        )

        avgFilter.setValue(rawImage, forKey: kCIInputImageKey)
        avgFilter.setValue(CIVector(cgRect: centerRect), forKey: kCIInputExtentKey)
        guard let outputImage = avgFilter.outputImage else { return }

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

        // Parlamayı önleyen dengeli hedef aralığı (0.18 - 0.32)
        if luma >= 0.18 && luma <= 0.32 {
            return
        }

        let targetLuma = 0.24
        let safeLuma = max(luma, 0.02)
        let factor = min(3.5, max(0.25, targetLuma / safeLuma))

        let minSh = 1.0 / 4000.0
        let maxSh = (performanceMode == .turbo60) ? (1.0 / 30.0) : (1.0 / 24.0)
        let baseSh = (performanceMode == .turbo60) ? (1.0 / 60.0) : (1.0 / 24.0)

        let currentExposure = Double(iso) * shutterSpeed
        let newExposure = currentExposure * factor

        var nextISO = minISO
        var nextShutter = minSh

        if newExposure <= Double(minISO) * baseSh {
            nextISO = minISO
            nextShutter = max(minSh, min(baseSh, newExposure / Double(minISO)))
        } else if newExposure <= Double(maxISO) * baseSh {
            nextShutter = baseSh
            nextISO = Float(max(Double(minISO), min(Double(maxISO), newExposure / baseSh)))
        } else {
            nextISO = maxISO
            nextShutter = min(maxSh, newExposure / Double(maxISO))
        }

        // Yapay destekler sadece donanım sınırına yaklaşıldığında ve parlama yapmayacak dozda açılır
        let isoRatio = Double((nextISO - minISO) / max(1.0, maxISO - minISO))
        let nextShadow: Double
        let nextBoost: Float
        let nextDenoise: Double

        if isoRatio < 0.35 {
            // Normal / Aydınlık: tüm yapay destekler kapalı
            nextShadow = 0.0
            nextBoost = 0.0
            nextDenoise = 0.0
        } else if isoRatio < 0.90 {
            // Loş ortam: sadece hafif gölge açma, boost kapalı (parlama yapmaz)
            nextShadow = (isoRatio - 0.35) * 0.55
            nextBoost = 0.0
            nextDenoise = isoRatio * 0.35
        } else {
            // Çok karanlık ortam: donanım tavan yaptığında devreye girer
            nextShadow = 0.55
            nextBoost = luma < 0.10 ? 0.6 : 0.2
            nextDenoise = 0.50
        }

        DispatchQueue.main.async {
            self.iso = nextISO
            self.shutterSpeed = nextShutter
            self.shadowLift = nextShadow
            self.digitalBoost = nextBoost
            self.denoiseStrength = nextDenoise
        }
    }

    private func runHumanDetection(on pixelBuffer: CVPixelBuffer) {
        guard enableVisionAI else {
            if !detectedHumans.isEmpty {
                DispatchQueue.main.async { self.detectedHumans = [] }
            }
            return
        }

        let now = CACurrentMediaTime()
        let visionInterval = (performanceMode == .eco) ? 0.45 : 0.22
        guard !isProcessingVision, now - lastVisionTime >= visionInterval else { return }

        isProcessingVision = true
        lastVisionTime = now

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

        runHumanDetection(on: pixelBuffer)

        var image = CIImage(cvPixelBuffer: pixelBuffer)
        let extent = image.extent

        runAutoSync(on: image)

        if denoiseStrength > 0.05, let filter = noiseFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(denoiseStrength * 0.08, forKey: "inputNoiseLevel")
            filter.setValue(0.45, forKey: "inputSharpness")
            if let out = filter.outputImage { image = out }
        }

        // Parlak noktaları (ışıkları) bastırıp sadece gölgeleri açar
        if shadowLift > 0.05, let filter = shadowFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(shadowLift, forKey: "inputShadowAmount")
            filter.setValue(0.70, forKey: "inputHighlightAmount")
            if let out = filter.outputImage { image = out }
        }

        if digitalBoost > 0.05, let filter = exposureFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(digitalBoost, forKey: kCIInputEVKey)
            if let out = filter.outputImage { image = out }
        }

        if let filter = contrastFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(1.10, forKey: kCIInputContrastKey)
            if let out = filter.outputImage { image = out }
        }

        if selectedFilter != .normal, let filter = monoFilter {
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
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(color, forKey: kCIInputColorKey)
            filter.setValue(1.0, forKey: kCIInputIntensityKey)
            if let out = filter.outputImage { image = out }
        }

        if let cgImage = ciContext.createCGImage(image, from: extent) {
            DispatchQueue.main.async {
                self.currentFrame = cgImage
            }
        }
    }
}
