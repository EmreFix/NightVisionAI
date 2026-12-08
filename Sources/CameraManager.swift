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

enum PerformanceMode: String, CaseIterable {
    case night = "GECE"
    case turbo60 = "60FPS"
    case eco = "EKO"
}

class CameraManager: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published var currentFrame: CGImage?
    @Published var detectedHumans: [CGRect] = []
    @Published var minISO: Float = 50
    @Published var maxISO: Float = 2000

    @Published var iso: Float = 800 {
        didSet { updateExposure() }
    }
    @Published var shutterSpeed: Double = 1.0 / 30.0 {
        didSet { updateExposure() }
    }
    @Published var shadowLift: Double = 0.20
    @Published var digitalBoost: Float = 0.0
    @Published var denoiseStrength: Double = 0.25
    @Published var selectedFilter: NVGFilter = .green
    @Published var selectedLens: CameraLens = .wide
    @Published var performanceMode: PerformanceMode = .night
    @Published var enableVisionAI: Bool = true
    @Published var autoSync: Bool = true

    // Gece moduna otomatik geçerken kullanılacak tercih edilen fosfor rengi
    private var preferredNightFilter: NVGFilter = .green

    // Odak Kilidi: true = Sonsuz/Hiperfokal (∞), false = Otomatik Odak (AF)
    @Published var infinityFocusLocked: Bool = true {
        didSet { applyFocusMode() }
    }

    // Yapay Zeka Destekli Otomatik Fener (Bantlı kullanım için optimize)
    @Published var autoTorchEnabled: Bool = false {
        didSet {
            if !autoTorchEnabled {
                torchEnabled = false
            }
        }
    }
    @Published var torchEnabled: Bool = false {
        didSet { updateTorch() }
    }
    @Published var torchLevel: Float = 0.05 {
        didSet {
            if torchEnabled { updateTorch() }
        }
    }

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
    private let gammaFilter = CIFilter(name: "CIGammaAdjust")
    private let shadowFilter = CIFilter(name: "CIHighlightShadowAdjust")
    private let exposureFilter = CIFilter(name: "CIExposureAdjust")
    private let sharpenFilter = CIFilter(name: "CIUnsharpMask")
    private let contrastFilter = CIFilter(name: "CIColorControls")
    private let monoFilter = CIFilter(name: "CIColorMonochrome")
    private let areaAvgFilter = CIFilter(name: "CIAreaAverage")

    private var captureDevice: AVCaptureDevice?
    private var isProcessingVision = false
    private var lastVisionTime: TimeInterval = 0
    private var lastAutoSyncTime: TimeInterval = 0
    private var lastModeSwitchTime: TimeInterval = 0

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

    func selectFilter(_ filter: NVGFilter) {
        DispatchQueue.main.async {
            self.selectedFilter = filter
            if filter != .normal {
                self.preferredNightFilter = filter
            }
        }
    }

    func switchLens(to lens: CameraLens) {
        guard lens != selectedLens else { return }
        DispatchQueue.main.async {
            self.selectedLens = lens
        }
        setupCamera(lens: lens)
    }

    func cyclePerformanceMode() {
        let all = PerformanceMode.allCases
        let nextIndex = ((all.firstIndex(of: performanceMode) ?? 0) + 1) % all.count
        let nextMode = all[nextIndex]
        DispatchQueue.main.async {
            self.performanceMode = nextMode
        }
        applyFrameRate(for: nextMode)
    }

    private func updateTorch() {
        sessionQueue.async {
            guard let device = self.captureDevice, device.hasTorch, device.isTorchAvailable else { return }
            do {
                try device.lockForConfiguration()
                if self.torchEnabled {
                    let level = max(0.01, min(1.0, self.torchLevel))
                    try device.setTorchModeOn(level: level)
                } else {
                    device.torchMode = .off
                }
                device.unlockForConfiguration()
            } catch {
                print("Fener hatası: \(error.localizedDescription)")
            }
        }
    }

    private func applyFocusMode() {
        sessionQueue.async {
            guard let device = self.captureDevice else { return }
            do {
                try device.lockForConfiguration()
                if self.infinityFocusLocked {
                    if device.isLockingFocusWithCustomLensPositionSupported {
                        device.setFocusModeLocked(lensPosition: 0.80, completionHandler: nil)
                    } else if device.isFocusModeSupported(.locked) {
                        device.focusMode = .locked
                    }
                } else {
                    if device.isFocusPointOfInterestSupported {
                        device.focusPointOfInterest = CGPoint(x: 0.5, y: 0.5)
                    }
                    if device.isFocusModeSupported(.continuousAutoFocus) {
                        device.focusMode = .continuousAutoFocus
                    }
                }
                device.unlockForConfiguration()
            } catch {
                print("Fokus hatası: \(error.localizedDescription)")
            }
        }
    }

    private func applyFrameRate(for mode: PerformanceMode) {
        sessionQueue.async {
            guard let device = self.captureDevice else { return }
            let targetFPS: Double
            switch mode {
            case .night: targetFPS = 30.0
            case .turbo60: targetFPS = 60.0
            case .eco: targetFPS = 24.0
            }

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
                let minDuration = CMTime(value: 1, timescale: CMTimeScale(clampedFPS))
                // GECE modunda enstantanenin 1/12s'ye kadar açılmasına izin ver (maksimum ışık)
                let maxDuration = (mode == .night) ? CMTime(value: 1, timescale: 12) : minDuration
                device.activeVideoMinFrameDuration = minDuration
                device.activeVideoMaxFrameDuration = maxDuration

                if device.isLowLightBoostSupported {
                    device.automaticallyEnablesLowLightBoostWhenAvailable = true
                }

                device.unlockForConfiguration()

                let formatMinISO = device.activeFormat.minISO
                let formatMaxISO = device.activeFormat.maxISO
                DispatchQueue.main.async {
                    self.minISO = formatMinISO
                    self.maxISO = formatMaxISO
                    self.iso = max(formatMinISO, min(self.iso, formatMaxISO))
                }
                self.applyFocusMode()
                self.updateExposure()
                self.updateTorch()
            } catch {
                print("FPS ayarlama hatası: \(error.localizedDescription)")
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

        avgFilter.setValue(rawImage, forKey: kCIInputImageKey)
        avgFilter.setValue(CIVector(cgRect: rawImage.extent), forKey: kCIInputExtentKey)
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

        let targetLuma = 0.23
        let safeLuma = max(luma, 0.012)
        let factor = min(3.2, max(0.25, targetLuma / safeLuma))

        let currentExposure = Double(iso) * shutterSpeed
        let newExposure = currentExposure * factor

        // Ortam ışığına göre otomatik GECE (Fosfor) <-> 60FPS (Normal) geçiş eşikleri
        let dayExposureThreshold = Double(minISO + (maxISO - minISO) * 0.30) * (1.0 / 60.0)
        let nightExposureThreshold = Double(minISO + (maxISO - minISO) * 0.50) * (1.0 / 30.0)

        var activeMode = performanceMode

        if now - lastModeSwitchTime >= 1.0 {
            if newExposure < dayExposureThreshold {
                // İnsan gözünün rahat görebileceği kadar ışık var -> 60FPS + NORMAL
                if performanceMode != .turbo60 && performanceMode != .eco {
                    activeMode = .turbo60
                    lastModeSwitchTime = now
                    DispatchQueue.main.async {
                        self.performanceMode = .turbo60
                        self.selectedFilter = .normal
                        if self.autoTorchEnabled && self.torchEnabled {
                            self.torchEnabled = false
                        }
                    }
                    applyFrameRate(for: .turbo60)
                } else if selectedFilter != .normal {
                    lastModeSwitchTime = now
                    DispatchQueue.main.async {
                        self.selectedFilter = .normal
                        if self.autoTorchEnabled && self.torchEnabled {
                            self.torchEnabled = false
                        }
                    }
                }
            } else if newExposure > nightExposureThreshold {
                // Işık yetersiz -> GECE modu + Tercih edilen Fosfor filtresi
                if performanceMode != .night && performanceMode != .eco {
                    activeMode = .night
                    lastModeSwitchTime = now
                    let nightFilter = preferredNightFilter
                    DispatchQueue.main.async {
                        self.performanceMode = .night
                        self.selectedFilter = nightFilter
                    }
                    applyFrameRate(for: .night)
                } else if selectedFilter == .normal {
                    lastModeSwitchTime = now
                    let nightFilter = preferredNightFilter
                    DispatchQueue.main.async {
                        self.selectedFilter = nightFilter
                    }
                }
            }
        }

        // Bantlı Otomatik Gizli Fener Kontrolü (Sadece zifiri karanlıkta açılır)
        if autoTorchEnabled && activeMode != .turbo60 {
            let isMaxedOut = iso >= maxISO * 0.90
            if !torchEnabled {
                if isMaxedOut && luma < 0.11 {
                    DispatchQueue.main.async {
                        self.torchLevel = 0.05
                        self.torchEnabled = true
                    }
                }
            } else {
                if luma > 0.34 || iso < maxISO * 0.65 {
                    if torchLevel > 0.06 {
                        let nextLevel = max(0.03, torchLevel - 0.05)
                        DispatchQueue.main.async { self.torchLevel = nextLevel }
                    } else {
                        DispatchQueue.main.async { self.torchEnabled = false }
                    }
                } else if isMaxedOut && luma < 0.10 && torchLevel < 0.45 {
                    // Bant ışığı kıstığı için karanlık sürerse %45'e kadar kademeli destek verir
                    let nextLevel = min(0.45, torchLevel + 0.05)
                    DispatchQueue.main.async { self.torchLevel = nextLevel }
                }
            }
        }

        // Dengeli parlaklık aralığındaysa pozlamayı değiştirme
        if luma >= 0.17 && luma <= 0.30 {
            return
        }

        let minSh = 1.0 / 4000.0
        let maxSh: Double
        let baseSh: Double
        switch activeMode {
        case .night:
            maxSh = 1.0 / 12.0
            baseSh = 1.0 / 30.0
        case .turbo60:
            maxSh = 1.0 / 30.0
            baseSh = 1.0 / 60.0
        case .eco:
            maxSh = 1.0 / 24.0
            baseSh = 1.0 / 24.0
        }

        var nextISO = minISO
        var nextShutter = minSh

        if newExposure <= Double(minISO) * baseSh {
            nextISO = minISO
            nextShutter = max(minSh, min(baseSh, newExposure / Double(minISO)))
        } else if newExposure <= Double(maxISO) * baseSh {
            nextShutter = baseSh
            nextISO = Float(max(Double(minISO), min(Double(maxISO), newExposure / baseSh)))
        } else {
            // Işık yetersiz -> ISO ve Enstantaneyi sonuna kadar aç
            nextISO = maxISO
            nextShutter = min(maxSh, newExposure / Double(maxISO))
        }

        let isoRatio = Double((nextISO - minISO) / max(1.0, maxISO - minISO))
        let nextShadow: Double
        let nextBoost: Float
        let nextDenoise: Double

        if activeMode == .turbo60 || isoRatio < 0.45 {
            // Aydınlık / 60FPS Normal Mod: tüm yapay destekler 0
            nextShadow = 0.0
            nextBoost = 0.0
            nextDenoise = 0.0
        } else if isoRatio < 0.85 {
            // Loş ortam
            nextShadow = (isoRatio - 0.45) * 1.1
            nextBoost = Float((isoRatio - 0.45) * 0.6)
            nextDenoise = (isoRatio - 0.35) * 0.6
        } else {
            // Karanlık Gece Modu: ayarları fulle
            nextShadow = 1.0
            nextBoost = luma < 0.14 ? 1.8 : 1.0
            nextDenoise = 0.65
        }

        DispatchQueue.main.async {
            self.iso = nextISO
            self.shutterSpeed = nextShutter
            self.shadowLift = nextShadow
            self.digitalBoost = nextBoost
            self.denoiseStrength = nextDenoise
        }
    }

    private func runHumanDetection(on enhancedImage: CIImage) {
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

            let handler = VNImageRequestHandler(ciImage: enhancedImage, orientation: .up, options: [:])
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

        var image = CIImage(cvPixelBuffer: pixelBuffer)
        let extent = image.extent

        runAutoSync(on: image)

        // 1. Tek Kare GPU Denoise
        if denoiseStrength > 0.05, let filter = noiseFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(denoiseStrength * 0.09, forKey: "inputNoiseLevel")
            filter.setValue(0.50, forKey: "inputSharpness")
            if let out = filter.outputImage { image = out }
        }

        // 2. Gece Görüş Gama Eğrisi
        if shadowLift > 0.35, let filter = gammaFilter {
            let gammaPower = max(0.52, 1.0 - ((shadowLift - 0.35) * 0.65))
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(gammaPower, forKey: "inputPower")
            if let out = filter.outputImage { image = out }
        }

        // 3. Gölge Açma + Parlama Bastırma
        if shadowLift > 0.05 || torchEnabled, let filter = shadowFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(shadowLift, forKey: "inputShadowAmount")
            filter.setValue(torchEnabled ? 0.35 : 0.60, forKey: "inputHighlightAmount")
            if let out = filter.outputImage { image = out }
        }

        // 4. Dijital Kazanç (EV Boost)
        if digitalBoost > 0.05, let filter = exposureFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(digitalBoost, forKey: kCIInputEVKey)
            if let out = filter.outputImage { image = out }
        }

        // 5. Kenar Keskinleştirme
        if let filter = sharpenFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(1.5, forKey: kCIInputRadiusKey)
            filter.setValue(0.45, forKey: kCIInputIntensityKey)
            if let out = filter.outputImage { image = out }
        }

        // 6. Aydınlatılmış görüntü üzerinde İnsan Algılama
        runHumanDetection(on: image)

        // 7. NVG Kontrast & Siyah Dengesi
        if let filter = contrastFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(selectedFilter == .normal ? 1.05 : 1.18, forKey: kCIInputContrastKey)
            filter.setValue(selectedFilter == .normal ? 0.0 : -0.02, forKey: kCIInputBrightnessKey)
            if let out = filter.outputImage { image = out }
        }

        // 8. Fosfor Renk Matrisi
        if selectedFilter != .normal, let filter = monoFilter {
            let color: CIColor
            switch selectedFilter {
            case .green:
                color = CIColor(red: 0.10, green: 1.0, blue: 0.22)
            case .whitePhosphor:
                color = CIColor(red: 0.65, green: 0.92, blue: 1.0)
            case .red:
                color = CIColor(red: 1.0, green: 0.06, blue: 0.06)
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
