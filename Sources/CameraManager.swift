import AVFoundation
import CoreImage
import Metal
import UIKit
import Vision

enum NVGFilter: String, CaseIterable {
    case green = "YEŞİL"
    case whitePhosphor = "BEYAZ"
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
    case auto = "OTO"
    case night = "GECE"
    case turbo60 = "60FPS"
    case eco = "EKO"
}

private enum PrefKeys {
    static let initialized = "nvg_prefs_initialized_v1"
    static let filter = "nvg_selected_filter"
    static let lens = "nvg_selected_lens"
    static let perfMode = "nvg_perf_mode"
    static let visionAI = "nvg_vision_ai"
    static let autoExp = "nvg_auto_exp"
    static let focusLocked = "nvg_focus_locked"
    static let autoTorch = "nvg_auto_torch"
    static let stealthDim = "nvg_stealth_dim"
    static let autoStealth = "nvg_auto_stealth"
    static let iso = "nvg_iso"
    static let shutter = "nvg_shutter"
}

class CameraManager: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published var currentFrame: CGImage?
    @Published var detectedHumans: [CGRect] = []
    @Published var detectedBodyPoints: [CGPoint] = []
    @Published var gestureFeedback: String? = nil
    @Published var minISO: Float = 45
    @Published var maxISO: Float = 2000

    private var isRestoringState = false
    private var isSystemTransitioning = false

    @Published var iso: Float = 45 {
        didSet {
            updateExposure()
            persistState()
        }
    }
    @Published var shutterSpeed: Double = 1.0 / 30.0 {
        didSet {
            updateExposure()
            persistState()
        }
    }
    @Published var shadowLift: Double = 0.0
    @Published var digitalBoost: Float = 0.0
    @Published var denoiseStrength: Double = 0.0

    @Published var stealthDim: Double = 0.0 {
        didSet { persistState() }
    }
    @Published var autoStealthDim: Bool = true {
        didSet { persistState() }
    }

    @Published var selectedFilter: NVGFilter = .green {
        didSet { persistState() }
    }
    @Published var selectedLens: CameraLens = .fusion {
        didSet { persistState() }
    }
    @Published var performanceMode: PerformanceMode = .auto {
        didSet { persistState() }
    }
    @Published var enableVisionAI: Bool = true {
        didSet { persistState() }
    }
    @Published var autoExposure: Bool = true {
        didSet { persistState() }
    }

    private var autoIsNightActive: Bool = false
    private var preferredNightFilter: NVGFilter = .green
    private var preferredNightLens: CameraLens = .fusion

    @Published var infinityFocusLocked: Bool = false {
        didSet {
            applyFocusMode()
            persistState()
        }
    }

    @Published var autoTorchEnabled: Bool = true {
        didSet {
            if !autoTorchEnabled {
                torchEnabled = false
            }
            persistState()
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

    private let maskLock = NSLock()
    private var latestPersonMask: CIImage?
    private var previousPersonMask: CIImage?

    private var isProcessingVision = false
    private var lastVisionTime: TimeInterval = 0
    private var lastGestureTime: TimeInterval = 0
    private var lastAutoSyncTime: TimeInterval = 0
    private var smoothedLuma: Double = 0.20
    private var lastTorchToggleTime: TimeInterval = 0
    private var lastTorchAdjustTime: TimeInterval = 0
    private var smoothedNormalizedExposure: Double = 0.006
    private var currentHighlightCompression: Double = 0.65

    override init() {
        super.init()
        loadInitialOrSavedState()
        checkPermissionsAndSetup()
    }

    private func loadInitialOrSavedState() {
        let defaults = UserDefaults.standard
        isRestoringState = true
        defer { isRestoringState = false }

        if !defaults.bool(forKey: PrefKeys.initialized) {
            selectedFilter = .green
            selectedLens = .fusion
            performanceMode = .auto
            enableVisionAI = true
            autoExposure = true
            infinityFocusLocked = false
            autoTorchEnabled = true
            stealthDim = 0.0
            autoStealthDim = true
            iso = 45.0
            shutterSpeed = 1.0 / 30.0
            preferredNightFilter = .green
            preferredNightLens = .fusion
            defaults.set(true, forKey: PrefKeys.initialized)
            persistState()
            return
        }

        if let rawFilter = defaults.string(forKey: PrefKeys.filter),
           let filter = NVGFilter(rawValue: rawFilter) {
            selectedFilter = filter
            if filter != .normal {
                preferredNightFilter = filter
            }
        }
        if let rawLens = defaults.string(forKey: PrefKeys.lens),
           let lens = CameraLens(rawValue: rawLens) {
            selectedLens = lens
            if lens != .ultraWide {
                preferredNightLens = lens
            }
        }
        if let rawMode = defaults.string(forKey: PrefKeys.perfMode),
           let mode = PerformanceMode(rawValue: rawMode) {
            performanceMode = mode
        }
        if defaults.object(forKey: PrefKeys.visionAI) != nil {
            enableVisionAI = defaults.bool(forKey: PrefKeys.visionAI)
        }
        if defaults.object(forKey: PrefKeys.autoExp) != nil {
            autoExposure = defaults.bool(forKey: PrefKeys.autoExp)
        }
        if defaults.object(forKey: PrefKeys.focusLocked) != nil {
            infinityFocusLocked = defaults.bool(forKey: PrefKeys.focusLocked)
        }
        if defaults.object(forKey: PrefKeys.autoTorch) != nil {
            autoTorchEnabled = defaults.bool(forKey: PrefKeys.autoTorch)
        }
        if defaults.object(forKey: PrefKeys.stealthDim) != nil {
            stealthDim = min(0.88, max(0.0, defaults.double(forKey: PrefKeys.stealthDim)))
        }
        if defaults.object(forKey: PrefKeys.autoStealth) != nil {
            autoStealthDim = defaults.bool(forKey: PrefKeys.autoStealth)
        }
        if defaults.object(forKey: PrefKeys.iso) != nil {
            let savedISO = defaults.float(forKey: PrefKeys.iso)
            if savedISO > 0 { iso = savedISO }
        }
        if defaults.object(forKey: PrefKeys.shutter) != nil {
            let savedShutter = defaults.double(forKey: PrefKeys.shutter)
            if savedShutter > 0 { shutterSpeed = savedShutter }
        }
    }

    func persistState() {
        guard !isRestoringState && !isSystemTransitioning else { return }
        let defaults = UserDefaults.standard
        defaults.set(true, forKey: PrefKeys.initialized)
        defaults.set(selectedFilter.rawValue, forKey: PrefKeys.filter)
        defaults.set(selectedLens.rawValue, forKey: PrefKeys.lens)
        defaults.set(performanceMode.rawValue, forKey: PrefKeys.perfMode)
        defaults.set(enableVisionAI, forKey: PrefKeys.visionAI)
        defaults.set(autoExposure, forKey: PrefKeys.autoExp)
        defaults.set(infinityFocusLocked, forKey: PrefKeys.focusLocked)
        defaults.set(autoTorchEnabled, forKey: PrefKeys.autoTorch)
        defaults.set(stealthDim, forKey: PrefKeys.stealthDim)
        defaults.set(autoStealthDim, forKey: PrefKeys.autoStealth)
        defaults.set(iso, forKey: PrefKeys.iso)
        defaults.set(shutterSpeed, forKey: PrefKeys.shutter)
    }

    private func showGestureBanner(_ text: String) {
        DispatchQueue.main.async {
            self.gestureFeedback = text
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) {
                if self.gestureFeedback == text {
                    self.gestureFeedback = nil
                }
            }
        }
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

    func cycleFilter() {
        let all = NVGFilter.allCases
        let nextIndex = ((all.firstIndex(of: selectedFilter) ?? 0) + 1) % all.count
        let nextFilter = all[nextIndex]
        selectFilter(nextFilter)
        showGestureBanner("FİLTRE: \(nextFilter.rawValue)")
    }

    func switchLens(to lens: CameraLens, userInitiated: Bool = true) {
        guard lens != selectedLens else { return }
        if userInitiated && lens != .ultraWide {
            preferredNightLens = lens
        }
        DispatchQueue.main.async {
            if !userInitiated {
                self.isSystemTransitioning = true
            }
            self.selectedLens = lens
            if !userInitiated {
                self.isSystemTransitioning = false
            }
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
                self.infinityFocusLocked = true
            } else if nextMode == .turbo60 {
                self.infinityFocusLocked = false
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
                        device.setFocusModeLocked(lensPosition: 0.75, completionHandler: nil)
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
        let interval = (activeMode == .eco) ? 0.15 : 0.08
        guard autoExposure, now - lastAutoSyncTime >= interval else { return }
        lastAutoSyncTime = now

        let avgLuma = measureLuma(filter: areaAvgFilter, image: rawImage)
        smoothedLuma = smoothedLuma * 0.80 + avgLuma * 0.20

        let maxLuma = measureLuma(filter: areaMaxFilter, image: rawImage)
        let highlightRisk = max(0.0, min(1.0, (maxLuma - 0.72) / 0.28))

        currentHighlightCompression = torchEnabled ? 0.35 : (0.72 - highlightRisk * 0.32)

        let targetLuma = 0.22
        let safeLuma = max(avgLuma, 0.012)
        let factor = min(2.0, max(0.45, targetLuma / safeLuma))

        let currentExposure = Double(iso) * shutterSpeed
        let desiredExposure = currentExposure * factor

        let lensApertureFactor: Double = (selectedLens == .ultraWide) ? 1.8 : 1.0
        let normalizedExposure = desiredExposure / lensApertureFactor
        smoothedNormalizedExposure = smoothedNormalizedExposure * 0.70 + normalizedExposure * 0.30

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

        // Kararlı Dinamik Fener Kontrolü (%1 - %30, aç-kapa döngüsünü engeller)
        if autoTorchEnabled && resolvedMode != .turbo60 {
            let isSensorMaxed = (iso >= maxISO * 0.94) && (shutterSpeed >= maxSh * 0.88)
            let canToggle = (now - lastTorchToggleTime) >= 2.0

            if !torchEnabled {
                if canToggle && isSensorMaxed && smoothedLuma < 0.05 {
                    lastTorchToggleTime = now
                    lastTorchAdjustTime = now
                    DispatchQueue.main.async {
                        self.torchLevel = 0.02
                        self.torchEnabled = true
                    }
                }
            } else {
                let shouldTurnOff = canToggle && (
                    (torchLevel <= 0.015 && smoothedLuma > 0.18) ||
                    (smoothedLuma > 0.30) ||
                    (iso < maxISO * 0.65 && torchLevel <= 0.02)
                )
                if shouldTurnOff {
                    lastTorchToggleTime = now
                    DispatchQueue.main.async { self.torchEnabled = false }
                } else if (now - lastTorchAdjustTime) >= 0.25 {
                    let lumaError = 0.12 - smoothedLuma
                    if abs(lumaError) > 0.035 {
                        lastTorchAdjustTime = now
                        let step = Float(lumaError * 0.10)
                        let nextLevel = max(0.01, min(0.30, torchLevel + step))
                        if abs(nextLevel - torchLevel) >= 0.005 {
                            DispatchQueue.main.async { self.torchLevel = nextLevel }
                        }
                    }
                }
            }
        }

        if avgLuma >= 0.19 && avgLuma <= 0.26 {
            return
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

        if resolvedMode == .turbo60 && darknessScore < 0.30 {
            targetShadow = 0.0
            targetDenoise = 0.0
            targetBoost = 0.0
        } else {
            let activeDark = max(0.0, min(1.0, (darknessScore - 0.15) / 0.85))
            targetShadow = min(1.0, activeDark * 1.05)
            targetDenoise = min(0.55, activeDark * 0.55)

            let boostBase = max(0.0, min(1.0, (activeDark - 0.30) / 0.70))
            let safeBoost = boostBase * (1.0 - highlightRisk * 0.40)
            targetBoost = Float(min(1.85, safeBoost * 1.85))
        }

        // Otomatik Gizlilik: Fener açıksa fener şiddetine göre (%5 -> %85, %10 -> %75, %30 -> %60)
        let targetStealth: Double
        if torchEnabled {
            let t = Double(torchLevel)
            if t <= 0.05 {
                let ratio = max(0.0, (t - 0.01) / 0.04)
                targetStealth = 0.88 - ratio * 0.03
            } else if t <= 0.10 {
                let ratio = (t - 0.05) / 0.05
                targetStealth = 0.85 - ratio * 0.10
            } else {
                let ratio = min(1.0, (t - 0.10) / 0.20)
                targetStealth = 0.75 - ratio * 0.15
            }
        } else {
            targetStealth = max(0.0, min(0.88, max(0.0, (darknessScore - 0.15) / 0.85) * 0.88))
        }

        let alphaISO: Float = 0.50
        let alphaShutter: Double = 0.40
        let alphaFilter: Double = 0.45
        let alphaBoost: Float = 0.45

        DispatchQueue.main.async {
            self.isSystemTransitioning = true
            self.iso = self.iso + (targetISO - self.iso) * alphaISO
            self.shutterSpeed = self.shutterSpeed + (targetShutter - self.shutterSpeed) * alphaShutter
            self.shadowLift = self.shadowLift + (targetShadow - self.shadowLift) * alphaFilter
            self.digitalBoost = self.digitalBoost + (targetBoost - self.digitalBoost) * alphaBoost
            self.denoiseStrength = self.denoiseStrength + (targetDenoise - self.denoiseStrength) * alphaFilter
            if self.autoStealthDim {
                self.stealthDim = self.stealthDim + (targetStealth - self.stealthDim) * 0.35
            }
            self.isSystemTransitioning = false
        }
    }

    private func getRectMask(for extent: CGRect) -> CIImage {
        if let mask = cachedRectMask, cachedMaskExtent == extent {
            return mask
        }

        let innerRect = CGRect(
            x: extent.width * 0.195,
            y: extent.height * 0.195,
            width: extent.width * 0.61,
            height: extent.height * 0.61
        )
        let whiteBox = CIImage(color: .white).cropped(to: innerRect)
        let blackBg = CIImage(color: .black).cropped(to: extent)
        let composed = whiteBox.composited(over: blackBg)

        let blurred = composed
            .clampedToExtent()
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 3.5])
            .cropped(to: extent)

        cachedRectMask = blurred
        cachedMaskExtent = extent
        return blurred
    }

    private func compositeFusion(wideImage: CIImage, ultraWideImage: CIImage) -> CIImage {
        let extent = ultraWideImage.extent
        let bgScale: CGFloat = 1.25
        let bgOffset = (1.0 - bgScale) / 2.0

        let scaledUW = ultraWideImage
            .transformed(by: CGAffineTransform(scaleX: bgScale, y: bgScale))
            .transformed(by: CGAffineTransform(translationX: extent.width * bgOffset, y: extent.height * bgOffset))
            .cropped(to: extent)

        let wideScale: CGFloat = 0.50 * bgScale
        let wideOffset = (1.0 - wideScale) / 2.0
        let scaledWide = wideImage
            .transformed(by: CGAffineTransform(scaleX: wideScale, y: wideScale))
            .transformed(by: CGAffineTransform(translationX: extent.width * wideOffset, y: extent.height * wideOffset))

        guard let blender = blendMaskFilter else {
            return scaledWide.composited(over: scaledUW)
        }

        let mask = getRectMask(for: extent)
        blender.setValue(scaledWide, forKey: kCIInputImageKey)
        blender.setValue(scaledUW, forKey: kCIInputBackgroundImageKey)
        blender.setValue(mask, forKey: kCIInputMaskImageKey)

        return blender.outputImage?.cropped(to: extent) ?? scaledWide.composited(over: scaledUW)
    }

    // Seçenek A (İskelet + Yumuşatılmış Silüet) + Seçenek B (El Hareketi Kontrolü)
    private func runHumanDetection(on enhancedImage: CIImage) {
        guard enableVisionAI else {
            maskLock.lock()
            latestPersonMask = nil
            previousPersonMask = nil
            maskLock.unlock()
            if !detectedHumans.isEmpty || !detectedBodyPoints.isEmpty {
                DispatchQueue.main.async {
                    self.detectedHumans = []
                    self.detectedBodyPoints = []
                }
            }
            return
        }

        let now = CACurrentMediaTime()
        let visionInterval = (effectiveMode() == .eco) ? 0.35 : 0.16
        guard !isProcessingVision, now - lastVisionTime >= visionInterval else { return }

        isProcessingVision = true
        lastVisionTime = now

        visionQueue.async {
            defer { self.isProcessingVision = false }

            let bodyPoseRequest = VNDetectHumanBodyPoseRequest()
            let handPoseRequest = VNDetectHumanHandPoseRequest()
            handPoseRequest.maximumHandCount = 1

            var requests: [VNRequest] = [bodyPoseRequest, handPoseRequest]
            var segRequest: VNGeneratePersonSegmentationRequest?

            if #available(iOS 15.0, *) {
                let req = VNGeneratePersonSegmentationRequest()
                req.qualityLevel = .balanced
                req.outputPixelFormat = kCVPixelFormatType_OneComponent8
                segRequest = req
                requests.append(req)
            }

            let handler = VNImageRequestHandler(ciImage: enhancedImage, orientation: .up, options: [:])
            do {
                try handler.perform(requests)

                // 1. İskelet Takibi: Kafa/Boyun noktalarını çıkar (Yarım görünse bile yakalar)
                var points: [CGPoint] = []
                var boxes: [CGRect] = []
                for obs in (bodyPoseRequest.results ?? []) {
                    if let neck = try? obs.recognizedPoint(.neck), neck.confidence > 0.35 {
                        points.append(neck.location)
                        boxes.append(CGRect(x: neck.location.x - 0.1, y: neck.location.y - 0.1, width: 0.2, height: 0.2))
                    } else if let nose = try? obs.recognizedPoint(.nose), nose.confidence > 0.35 {
                        points.append(nose.location)
                        boxes.append(CGRect(x: nose.location.x - 0.1, y: nose.location.y - 0.1, width: 0.2, height: 0.2))
                    }
                }

                // 2. El Hareketi Algılama (1.2 saniye bekleme süreli)
                if let hand = handPoseRequest.results?.first, (now - self.lastGestureTime) >= 1.2 {
                    if let thumbTip = try? hand.recognizedPoint(.thumbTip), thumbTip.confidence > 0.6 {
                        if let indexTip = try? hand.recognizedPoint(.indexTip), indexTip.confidence > 0.6 {
                            let distIndex = hypot(thumbTip.location.x - indexTip.location.x, thumbTip.location.y - indexTip.location.y)
                            if distIndex < 0.055 {
                                self.lastGestureTime = now
                                DispatchQueue.main.async {
                                    self.autoTorchEnabled = false
                                    self.torchEnabled.toggle()
                                    if self.torchEnabled && self.torchLevel < 0.05 {
                                        self.torchLevel = 0.10
                                    }
                                    self.showGestureBanner(self.torchEnabled ? "EL: FENER AÇIK" : "EL: FENER KAPALI")
                                }
                            }
                        }
                        if (now - self.lastGestureTime) >= 1.2,
                           let middleTip = try? hand.recognizedPoint(.middleTip), middleTip.confidence > 0.6 {
                            let distMiddle = hypot(thumbTip.location.x - middleTip.location.x, thumbTip.location.y - middleTip.location.y)
                            if distMiddle < 0.055 {
                                self.lastGestureTime = now
                                DispatchQueue.main.async {
                                    self.cycleFilter()
                                }
                            }
                        }
                    }
                }

                // 3. Silüet Maskesi + Temporal Smoothing (Titreme Önleyici Yumuşatma)
                var newMask: CIImage? = nil
                if #available(iOS 15.0, *),
                   let pixelBuffer = segRequest?.results?.first?.pixelBuffer {
                    newMask = CIImage(cvPixelBuffer: pixelBuffer)
                }

                self.maskLock.lock()
                if let current = newMask, let prev = self.previousPersonMask, current.extent == prev.extent {
                    let blended = prev.applyingFilter("CIDissolveTransition", parameters: [
                        kCIInputTargetImageKey: current,
                        kCIInputTimeKey: 0.55
                    ])
                    self.latestPersonMask = blended
                    self.previousPersonMask = blended
                } else {
                    self.latestPersonMask = newMask
                    self.previousPersonMask = newMask
                }
                self.maskLock.unlock()

                DispatchQueue.main.async {
                    self.detectedBodyPoints = points
                    self.detectedHumans = boxes
                }
            } catch {
                self.maskLock.lock()
                self.latestPersonMask = nil
                self.previousPersonMask = nil
                self.maskLock.unlock()
                DispatchQueue.main.async {
                    self.detectedBodyPoints = []
                    self.detectedHumans = []
                }
            }
        }
    }

    // Algılanan insan silüetine parlak dış şerit (kontur) + hafif termal vurgu uygular
    private func applyPersonOutlineOverlay(to baseImage: CIImage, extent: CGRect) -> CIImage {
        guard enableVisionAI else { return baseImage }

        maskLock.lock()
        let rawMask = latestPersonMask
        maskLock.unlock()

        guard let mask = rawMask, mask.extent.width > 0, mask.extent.height > 0 else {
            return baseImage
        }

        let scaleX = extent.width / mask.extent.width
        let scaleY = extent.height / mask.extent.height

        let cleanMask = mask
            .transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
            .applyingFilter("CIColorControls", parameters: [
                kCIInputContrastKey: 2.2,
                kCIInputBrightnessKey: -0.25
            ])
            .cropped(to: extent)

        let dilated = cleanMask
            .clampedToExtent()
            .applyingFilter("CIMorphologyMaximum", parameters: [kCIInputRadiusKey: 3.0])
            .cropped(to: extent)

        let outlineMask = dilated
            .applyingFilter("CIDifferenceBlendMode", parameters: [kCIInputBackgroundImageKey: cleanMask])
            .cropped(to: extent)

        let outlineColor: CIColor
        let fillColor: CIColor
        switch selectedFilter {
        case .green, .whitePhosphor, .normal:
            outlineColor = CIColor(red: 1.0, green: 0.45, blue: 0.05, alpha: 1.0)
            fillColor = CIColor(red: 1.0, green: 0.65, blue: 0.10, alpha: 0.24)
        case .red:
            outlineColor = CIColor(red: 0.10, green: 0.95, blue: 1.0, alpha: 1.0)
            fillColor = CIColor(red: 0.15, green: 0.85, blue: 1.0, alpha: 0.22)
        }

        let thermalFill = CIImage(color: fillColor).cropped(to: extent)
        let tintedPerson = thermalFill.composited(over: baseImage)
        var result = tintedPerson.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: baseImage,
            kCIInputMaskImageKey: cleanMask
        ]).cropped(to: extent)

        let ribbonImage = CIImage(color: outlineColor).cropped(to: extent)
        result = ribbonImage.applyingFilter("CIBlendWithMask", parameters: [
            kCIInputBackgroundImageKey: result,
            kCIInputMaskImageKey: outlineMask
        ]).cropped(to: extent)

        return result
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

        if denoiseStrength > 0.08, let filter = noiseFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(denoiseStrength * 0.055, forKey: "inputNoiseLevel")
            filter.setValue(0.60, forKey: "inputSharpness")
            if let out = filter.outputImage { image = out }
        }

        if shadowLift > 0.25, let filter = gammaFilter {
            let gammaPower = max(0.58, 1.0 - ((shadowLift - 0.25) * 0.50))
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(gammaPower, forKey: "inputPower")
            if let out = filter.outputImage { image = out }
        }

        if shadowLift > 0.03 || torchEnabled || currentHighlightCompression < 0.70, let filter = shadowFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(shadowLift, forKey: "inputShadowAmount")
            filter.setValue(currentHighlightCompression, forKey: "inputHighlightAmount")
            if let out = filter.outputImage { image = out }
        }

        if digitalBoost > 0.02, let filter = exposureFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(digitalBoost * 0.75, forKey: kCIInputEVKey)
            if let out = filter.outputImage { image = out }
        }

        if let filter = sharpenFilter {
            let adaptiveSharpness = max(0.38, 0.62 - (denoiseStrength * 0.30))
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(1.15, forKey: kCIInputRadiusKey)
            filter.setValue(adaptiveSharpness, forKey: kCIInputIntensityKey)
            if let out = filter.outputImage { image = out }
        }

        runHumanDetection(on: image)

        if let filter = contrastFilter {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(selectedFilter == .normal ? 1.05 : 1.22, forKey: kCIInputContrastKey)
            filter.setValue(selectedFilter == .normal ? 0.0 : -0.04, forKey: kCIInputBrightnessKey)
            if let out = filter.outputImage { image = out }
        }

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

        image = applyPersonOutlineOverlay(to: image, extent: extent)

        if let cgImage = ciContext.createCGImage(image, from: extent) {
            DispatchQueue.main.async {
                self.currentFrame = cgImage
            }
        }
    }
}
