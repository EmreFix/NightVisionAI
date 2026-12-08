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
    case fusion = "0.5+1x"
    case ultraWide = "0.5x"
    case wide = "1x"
    case telephoto = "2x"

    var deviceType: AVCaptureDevice.DeviceType {
        switch self {
        case .fusion, .wide: return .builtInWideAngleCamera
        case .ultraWide: return .builtInUltraWideCamera
        case .telephoto: return .builtInTelephotoCamera
        }
    }
}

enum PerformanceMode: String, CaseIterable {
    case night = "GECE"
    case auto = "OTO"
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
    @Published var shadowLift: Double = 0.0
    @Published var digitalBoost: Float = 0.0
    @Published var denoiseStrength: Double = 0.0

    @Published var selectedFilter: NVGFilter = .green
    @Published var selectedLens: CameraLens = .wide
    @Published var performanceMode: PerformanceMode = .night
    @Published var enableVisionAI: Bool = true
    @Published var autoExposure: Bool = true

    private var autoIsNightActive: Bool = true
    private var preferredNightFilter: NVGFilter = .green

    @Published var infinityFocusLocked: Bool = true {
        didSet { applyFocusMode() }
    }

    @Published var autoTorchEnabled: Bool = true {
        didSet {
            if !autoTorchEnabled {
                torchEnabled = false
            }
        }
    }
    @Published var torchEnabled: Bool = false {
        didSet { updateTorch() }
    }
    @Published var torchLevel: Float = 0.01 {
        didSet {
            if torchEnabled { updateTorch() }
        }
    }

    private let session: AVCaptureSession = AVCaptureMultiCamSession.isMultiCamSupported
        ? AVCaptureMultiCamSession()
        : AVCaptureSession()

    private let videoOutput = AVCaptureVideoDataOutput()
    private let ultraWideOutput = AVCaptureVideoDataOutput()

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
    private let areaMaxFilter = CIFilter(name: "CIAreaMaximum")
    private let blendMaskFilter = CIFilter(name: "CIBlendWithMask")

    private var cachedRectMask: CIImage?
    private var cachedMaskExtent: CGRect = .zero

    private var captureDevice: AVCaptureDevice?
    private var ultraWideDevice: AVCaptureDevice?
    private var latestUltraWideImage: CIImage?

    private var isProcessingVision = false
    private var lastVisionTime: TimeInterval = 0
    private var lastAutoSyncTime: TimeInterval = 0
    private var lastModeSwitchTime: TimeInterval = 0
    private var currentHighlightCompression: Double = 0.65

    override init() {
        super.init()
        checkPermissionsAndSetup()
    }

    private func checkPermissionsAndSetup() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            setupCamera(lens: selectedLens)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                if granted {
                    self.setupCamera(lens: self.selectedLens)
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
            if nextMode == .night {
                self.selectedFilter = self.preferredNightFilter
            } else if nextMode == .turbo60 {
                self.selectedFilter = .normal
            }
        }
        applyFrameRate(for: nextMode)
    }

    private func effectiveMode() -> PerformanceMode {
        if performanceMode == .auto {
            return autoIsNightActive ? .night : .turbo60
        }
        return performanceMode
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

    private func configureDeviceFormat(_ device: AVCaptureDevice, targetFPS: Double, isMultiCam: Bool, allowSlowShutter: Bool) {
        do {
            try device.lockForConfiguration()

            let bestFormat = device.formats.first { format in
                let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
                let supportsFPS = format.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= targetFPS }
                let multiCamOK = !isMultiCam || format.isMultiCamSupported
                return dims.width == 1280 && dims.height == 720 && supportsFPS && multiCamOK
            } ?? device.formats.first { format in
                let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
                let multiCamOK = !isMultiCam || format.isMultiCamSupported
                return dims.width == 1280 && dims.height == 720 && multiCamOK
            }

            if let format = bestFormat {
                device.activeFormat = format
            }

            let maxSupported = device.activeFormat.videoSupportedFrameRateRanges.map { $0.maxFrameRate }.max() ?? 30.0
            let clampedFPS = min(targetFPS, maxSupported)
            let minDuration = CMTime(value: 1, timescale: CMTimeScale(clampedFPS))
            let maxDuration = allowSlowShutter ? CMTime(value: 1, timescale: 15) : minDuration
            device.activeVideoMinFrameDuration = minDuration
            device.activeVideoMaxFrameDuration = maxDuration

            if device.isLowLightBoostSupported {
                device.automaticallyEnablesLowLightBoostWhenAvailable = true
            }

            device.unlockForConfiguration()
        } catch {
            print("Format hatası: \(error.localizedDescription)")
        }
    }

    private func applyFrameRate(for mode: PerformanceMode) {
        sessionQueue.async {
            guard let device = self.captureDevice else { return }
            let isMultiCam = (self.session is AVCaptureMultiCamSession)
            let isFusion = (self.selectedLens == .fusion && isMultiCam)
            let resolved = (mode == .auto) ? (self.autoIsNightActive ? PerformanceMode.night : PerformanceMode.turbo60) : mode

            let targetFPS: Double
            switch resolved {
            case .night: targetFPS = 30.0
            case .turbo60: targetFPS = isFusion ? 30.0 : 60.0
            case .eco: targetFPS = 24.0
            case .auto: targetFPS = 30.0
            }

            self.configureDeviceFormat(device, targetFPS: targetFPS, isMultiCam: isMultiCam, allowSlowShutter: resolved == .night)

            if isFusion, let uwDevice = self.ultraWideDevice {
                self.configureDeviceFormat(uwDevice, targetFPS: min(targetFPS, 30.0), isMultiCam: true, allowSlowShutter: resolved == .night)
            }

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
        }
    }

    private func setupCamera(lens: CameraLens) {
        sessionQueue.async {
            self.session.beginConfiguration()

            let isMultiCam = (self.session is AVCaptureMultiCamSession)
            if !isMultiCam {
                self.session.sessionPreset = .hd1280x720
            }

            for existingInput in self.session.inputs {
                self.session.removeInput(existingInput)
            }
            for existingOutput in self.session.outputs {
                self.session.removeOutput(existingOutput)
            }

            self.ultraWideDevice = nil
            self.latestUltraWideImage = nil

            guard let primaryDevice = AVCaptureDevice.default(lens.deviceType, for: .video, position: .back)
                    ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                  let primaryInput = try? AVCaptureDeviceInput(device: primaryDevice) else {
                self.session.commitConfiguration()
                return
            }

            self.captureDevice = primaryDevice
            self.videoOutput.setSampleBufferDelegate(self, queue: self.frameQueue)
            self.videoOutput.alwaysDiscardsLateVideoFrames = true

            if isMultiCam {
                if self.session.canAddInput(primaryInput) {
                    self.session.addInputWithNoConnections(primaryInput)
                }
                if self.session.canAddOutput(self.videoOutput) {
                    self.session.addOutputWithNoConnections(self.videoOutput)
                }
                if let port = primaryInput.ports(for: .video, sourceDeviceType: primaryDevice.deviceType, sourceDevicePosition: .back).first {
                    let conn = AVCaptureConnection(inputPorts: [port], output: self.videoOutput)
                    if conn.isVideoOrientationSupported { conn.videoOrientation = .portrait }
                    if conn.isVideoStabilizationSupported { conn.preferredVideoStabilizationMode = .standard }
                    if self.session.canAddConnection(conn) {
                        self.session.addConnection(conn)
                    }
                }

                if lens == .fusion,
                   let uwDevice = AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back),
                   let uwInput = try? AVCaptureDeviceInput(device: uwDevice) {
                    self.ultraWideDevice = uwDevice
                    self.ultraWideOutput.setSampleBufferDelegate(self, queue: self.frameQueue)
                    self.ultraWideOutput.alwaysDiscardsLateVideoFrames = true

                    if self.session.canAddInput(uwInput) {
                        self.session.addInputWithNoConnections(uwInput)
                    }
                    if self.session.canAddOutput(self.ultraWideOutput) {
                        self.session.addOutputWithNoConnections(self.ultraWideOutput)
                    }
                    if let uwPort = uwInput.ports(for: .video, sourceDeviceType: .builtInUltraWideCamera, sourceDevicePosition: .back).first {
                        let uwConn = AVCaptureConnection(inputPorts: [uwPort], output: self.ultraWideOutput)
                        if uwConn.isVideoOrientationSupported { uwConn.videoOrientation = .portrait }
                        if uwConn.isVideoStabilizationSupported { uwConn.preferredVideoStabilizationMode = .standard }
                        if self.session.canAddConnection(uwConn) {
                            self.session.addConnection(uwConn)
                        }
                    }
                }
            } else {
                if self.session.canAddInput(primaryInput) { self.session.addInput(primaryInput) }
                if self.session.canAddOutput(self.videoOutput) { self.session.addOutput(self.videoOutput) }
                if let conn = self.videoOutput.connection(with: .video) {
                    if conn.isVideoOrientationSupported { conn.videoOrientation = .portrait }
                    if conn.isVideoStabilizationSupported { conn.preferredVideoStabilizationMode = .standard }
                }
            }

            self.session.commitConfiguration()

            if !self.session.isRunning {
                self.session.startRunning()
            }
            self.applyFrameRate(for: self.performanceMode)
        }
    }

    private func applyExposureToDevice(_ device: AVCaptureDevice, iso: Float, shutter: Double) {
        do {
            try device.lockForConfiguration()
            let format = device.activeFormat
            let clampedISO = max(format.minISO, min(iso, format.maxISO))

            let desiredDuration = CMTimeMakeWithSeconds(shutter, preferredTimescale: 1_000_000)
            let clampedDuration = max(format.minExposureDuration, min(desiredDuration, format.maxExposureDuration))

            device.setExposureModeCustom(duration: clampedDuration, iso: clampedISO, completionHandler: nil)
            device.unlockForConfiguration()
        } catch {
            print("Pozlama hatası: \(error.localizedDescription)")
        }
    }

    private func updateExposure() {
        sessionQueue.async {
            if let device = self.captureDevice {
                self.applyExposureToDevice(device, iso: self.iso, shutter: self.shutterSpeed)
            }
            // Füzyon modunda çevredeki 0.5x kamerayı da eşzamanlı aydınlat (f/2.4 farkını kapatmak için ISO'yu biraz daha yüksek tut)
            if let uwDevice = self.ultraWideDevice {
                let uwISO = min(uwDevice.activeFormat.maxISO, self.iso * 1.4)
                self.applyExposureToDevice(uwDevice, iso: uwISO, shutter: self.shutterSpeed)
            }
        }
    }

    private func measureLuma(filter: CIFilter?, image: CIImage) -> Double {
        guard let filter = filter else { return 0.25 }
        filter.setValue(image, forKey: kCIInputImageKey)
        filter.setValue(CIVector(cgRect: image.extent), forKey: kCIInputExtentKey)
        guard let outputImage = filter.outputImage else { return 0.25 }

        var bitmap = [UInt8](repeating: 0, count: 4)
        ciContext.render(
            outputImage,
            toBitmap: &bitmap,
            rowBytes: 4,
            bounds: CGRect(x: 0, y: 0, width: 1, height: 1),
            format: .RGBA8,
            colorSpace: nil
        )
        return (0.299 * Double(bitmap[0]) + 0.587 * Double(bitmap[1]) + 0.114 * Double(bitmap[2])) / 255.0
    }

    private func runSmartSceneAnalysis(on rawImage: CIImage) {
        let now = CACurrentMediaTime()
        let activeMode = effectiveMode()
        let interval = (activeMode == .eco) ? 0.22 : 0.12
        guard autoExposure, now - lastAutoSyncTime >= interval else { return }
        lastAutoSyncTime = now

        let avgLuma = measureLuma(filter: areaAvgFilter, image: rawImage)
        let maxLuma = measureLuma(filter: areaMaxFilter, image: rawImage)
        let highlightRisk = max(0.0, min(1.0, (maxLuma - 0.72) / 0.28))

        currentHighlightCompression = torchEnabled ? 0.35 : (0.72 - highlightRisk * 0.32)

        let targetLuma = 0.22
        let safeLuma = max(avgLuma, 0.012)
        let factor = min(2.8, max(0.30, targetLuma / safeLuma))

        let currentExposure = Double(iso) * shutterSpeed
        let desiredExposure = currentExposure * factor

        if performanceMode == .auto && now - lastModeSwitchTime >= 1.0 {
            let dayThreshold = Double(minISO + (maxISO - minISO) * 0.28) * (1.0 / 60.0)
            let nightThreshold = Double(minISO + (maxISO - minISO) * 0.45) * (1.0 / 30.0)

            if desiredExposure < dayThreshold && autoIsNightActive {
                autoIsNightActive = false
                lastModeSwitchTime = now
                DispatchQueue.main.async {
                    self.selectedFilter = .normal
                    if self.autoTorchEnabled && self.torchEnabled {
                        self.torchEnabled = false
                    }
                }
                applyFrameRate(for: .auto)
            } else if desiredExposure > nightThreshold && !autoIsNightActive {
                autoIsNightActive = true
                lastModeSwitchTime = now
                let nightFilter = preferredNightFilter
                DispatchQueue.main.async {
                    self.selectedFilter = nightFilter
                }
                applyFrameRate(for: .auto)
            }
        }

        let resolvedMode = effectiveMode()

        let minSh = 1.0 / 4000.0
        let baseSh: Double
        let maxSh: Double
        switch resolvedMode {
        case .night:
            baseSh = 1.0 / 30.0
            maxSh = 1.0 / 15.0
        case .turbo60:
            baseSh = 1.0 / 60.0
            maxSh = 1.0 / 30.0
        case .eco:
            baseSh = 1.0 / 24.0
            maxSh = 1.0 / 24.0
        case .auto:
            baseSh = 1.0 / 30.0
            maxSh = 1.0 / 15.0
        }

        // SON ÇARE DİNAMİK FENER (Max %10 ile kilitli, ortama göre sürekli artıp azalır)
        if autoTorchEnabled && resolvedMode != .turbo60 {
            let isSensorMaxed = (iso >= maxISO * 0.96) && (shutterSpeed >= maxSh * 0.90)
            if !torchEnabled {
                if isSensorMaxed && avgLuma < 0.055 {
                    DispatchQueue.main.async {
                        self.torchLevel = 0.01
                        self.torchEnabled = true
                    }
                }
            } else {
                if avgLuma > 0.18 || iso < maxISO * 0.85 {
                    DispatchQueue.main.async { self.torchEnabled = false }
                } else {
                    let lumaError = 0.095 - avgLuma
                    if abs(lumaError) > 0.015 {
                        let step = Float(lumaError * 0.12)
                        let nextLevel = max(0.01, min(0.10, torchLevel + step))

                        if nextLevel <= 0.012 && avgLuma > 0.11 {
                            DispatchQueue.main.async { self.torchEnabled = false }
                        } else {
                            DispatchQueue.main.async { self.torchLevel = nextLevel }
                        }
                    }
                }
            }
        }

        var targetISO = minISO
        var targetShutter = minSh

        if desiredExposure <= Double(minISO) * baseSh {
            targetISO = minISO
            targetShutter = max(minSh, min(baseSh, desiredExposure / Double(minISO)))
        } else if desiredExposure <= Double(maxISO) * baseSh {
            targetShutter = baseSh
            targetISO = Float(max(Double(minISO), min(Double(maxISO), desiredExposure / baseSh)))
        } else {
            targetISO = maxISO
            targetShutter = min(maxSh, desiredExposure / Double(maxISO))
        }

        let isoNorm = Double((targetISO - minISO) / max(1.0, maxISO - minISO))
        let shutterExtra = max(0.0, (targetShutter - baseSh) / max(0.0001, maxSh - baseSh))
        let darknessScore = max(0.0, min(1.0, (isoNorm * 0.72) + (shutterExtra * 0.28)))

        let targetShadow: Double
        let targetDenoise: Double
        let targetBoost: Float

        if resolvedMode == .turbo60 && darknessScore < 0.35 {
            targetShadow = 0.0
            targetDenoise = 0.0
            targetBoost = 0.0
        } else {
            let activeDark = max(0.0, min(1.0, (darknessScore - 0.20) / 0.80))
            targetShadow = min(1.0, activeDark * 1.05)
            targetDenoise = min(0.65, activeDark * 0.65)

            let boostBase = max(0.0, (activeDark - 0.45) / 0.55)
            let safeBoost = boostBase * (1.0 - highlightRisk * 0.45)
            targetBoost = Float(min(1.6, safeBoost * 1.6))
        }

        let alpha: Double = 0.40
        let alphaF: Float = 0.40

        DispatchQueue.main.async {
            self.iso = self.iso + (targetISO - self.iso) * alphaF
            self.shutterSpeed = self.shutterSpeed + (targetShutter - self.shutterSpeed) * alpha
            self.shadowLift = self.shadowLift + (targetShadow - self.shadowLift) * alpha
            self.digitalBoost = self.digitalBoost + (targetBoost - self.digitalBoost) * alphaF
            self.denoiseStrength = self.denoiseStrength + (targetDenoise - self.denoiseStrength) * alpha
        }
    }

    // Yumuşak kenarlı dikdörtgen maske (1x görüntünün tamamını korur)
    private func getRectMask(for extent: CGRect) -> CIImage {
        if let mask = cachedRectMask, cachedMaskExtent == extent {
            return mask
        }

        let innerRect = CGRect(
            x: extent.width * 0.26,
            y: extent.height * 0.26,
            width: extent.width * 0.48,
            height: extent.height * 0.48
        )
        let whiteBox = CIImage(color: .white).cropped(to: innerRect)
        let blackBg = CIImage(color: .black).cropped(to: extent)
        let composed = whiteBox.composited(over: blackBg)

        let blurred = composed
            .clampedToExtent()
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 16.0])
            .cropped(to: extent)

        cachedRectMask = blurred
        cachedMaskExtent = extent
        return blurred
    }

    private func compositeFusion(wideImage: CIImage, ultraWideImage: CIImage) -> CIImage {
        let extent = ultraWideImage.extent
        let scaledWide = wideImage
            .transformed(by: CGAffineTransform(scaleX: 0.5, y: 0.5))
            .transformed(by: CGAffineTransform(translationX: extent.width * 0.25, y: extent.height * 0.25))

        guard let blender = blendMaskFilter else {
            return scaledWide.composited(over: ultraWideImage)
        }

        let mask = getRectMask(for: extent)
        blender.setValue(scaledWide, forKey: kCIInputImageKey)
        blender.setValue(ultraWideImage, forKey: kCIInputBackgroundImageKey)
        blender.setValue(mask, forKey: kCIInputMaskImageKey)

        return blender.outputImage?.cropped(to: extent) ?? scaledWide.composited(over: ultraWideImage)
    }

    private func runHumanDetection(on enhancedImage: CIImage) {
        guard enableVisionAI else {
            if !detectedHumans.isEmpty {
                DispatchQueue.main.async { self.detectedHumans = [] }
            }
            return
        }

        let now = CACurrentMediaTime()
        let visionInterval = (effectiveMode() == .eco) ? 0.45 : 0.22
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

        if output == ultraWideOutput {
            latestUltraWideImage = CIImage(cvPixelBuffer: pixelBuffer)
            return
        }

        var image = CIImage(cvPixelBuffer: pixelBuffer)
        let extent = image.extent

        runSmartSceneAnalysis(on: image)

        if selectedLens == .fusion, let uwImage = latestUltraWideImage {
            image = compositeFusion(wideImage: image, ultraWideImage: uwImage)
        }

        // 1. Tek Kare GPU Denoise
        if denoiseStrength > 0.03, let filter = noiseFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(denoiseStrength * 0.09, forKey: "inputNoiseLevel")
            filter.setValue(0.50, forKey: "inputSharpness")
            if let out = filter.outputImage { image = out }
        }

        // 2. Sürekli Gama Eğrisi
        if shadowLift > 0.25, let filter = gammaFilter {
            let gammaPower = max(0.55, 1.0 - ((shadowLift - 0.25) * 0.55))
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(gammaPower, forKey: "inputPower")
            if let out = filter.outputImage { image = out }
        }

        // 3. Gölge Açma + Dinamik Parlama Bastırma
        if shadowLift > 0.03 || torchEnabled || currentHighlightCompression < 0.70, let filter = shadowFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(shadowLift, forKey: "inputShadowAmount")
            filter.setValue(currentHighlightCompression, forKey: "inputHighlightAmount")
            if let out = filter.outputImage { image = out }
        }

        // 4. Dijital Kazanç (EV Boost)
        if digitalBoost > 0.03, let filter = exposureFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(digitalBoost, forKey: kCIInputEVKey)
            if let out = filter.outputImage { image = out }
        }

        // 5. Kenar Keskinleştirme
        if let filter = sharpenFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(1.5, forKey: kCIInputRadiusKey)
            filter.setValue(0.42, forKey: kCIInputIntensityKey)
            if let out = filter.outputImage { image = out }
        }

        // 6. Aydınlatılmış görüntü üzerinde İnsan Algılama
        runHumanDetection(on: image)

        // 7. NVG Kontrast & Siyah Dengesi
        if let filter = contrastFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(selectedFilter == .normal ? 1.04 : 1.18, forKey: kCIInputContrastKey)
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
