import SwiftUI

private let reticlePrefKey = "nvg_show_reticle"
private let reticleInitKey = "nvg_reticle_initialized_v1"

@main
struct NightVisionApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
                .onAppear {
                    UIApplication.shared.isIdleTimerDisabled = true
                }
        }
    }
}

struct ContentView: View {
    @StateObject private var camera = CameraManager()
    @State private var showHUD = true
    @State private var showSettings = false
    @State private var showReticle: Bool = {
        let defaults = UserDefaults.standard
        if !defaults.bool(forKey: reticleInitKey) {
            defaults.set(true, forKey: reticleInitKey)
            defaults.set(false, forKey: reticlePrefKey)
            return false
        }
        return defaults.bool(forKey: reticlePrefKey)
    }()

    private var targetColor: Color {
        switch camera.selectedFilter {
        case .green: return .red
        case .whitePhosphor: return .orange
        case .red: return .cyan
        case .normal: return .green
        }
    }

    private var hudAccent: Color {
        switch camera.selectedFilter {
        case .green: return Color(red: 0.2, green: 1.0, blue: 0.35)
        case .whitePhosphor: return Color(red: 0.75, green: 0.92, blue: 1.0)
        case .red: return Color(red: 1.0, green: 0.25, blue: 0.25)
        case .normal: return .white
        }
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            // Canlı Kamera Görüntüsü + Tam Ölçekli Hedef Kutuları
            GeometryReader { geo in
                ZStack {
                    if let frame = camera.currentFrame {
                        Image(decorative: frame, scale: 1.0)
                            .resizable()
                            .scaledToFill()
                            .frame(width: geo.size.width, height: geo.size.height)
                            .clipped()

                        if camera.enableVisionAI {
                            let imgW = CGFloat(frame.width)
                            let imgH = CGFloat(frame.height)
                            let scale = max(geo.size.width / imgW, geo.size.height / imgH)
                            let renderedW = imgW * scale
                            let renderedH = imgH * scale
                            let xOffset = (geo.size.width - renderedW) / 2.0
                            let yOffset = (geo.size.height - renderedH) / 2.0

                            ForEach(Array(camera.detectedHumans.enumerated()), id: \.offset) { _, box in
                                let rect = CGRect(
                                    x: xOffset + box.origin.x * renderedW,
                                    y: yOffset + (1.0 - box.origin.y - box.height) * renderedH,
                                    width: box.width * renderedW,
                                    height: box.height * renderedH
                                )
                                ZStack(alignment: .topLeading) {
                                    Rectangle()
                                        .stroke(targetColor, lineWidth: 2)
                                    Text("HEDEF")
                                        .font(.system(size: 9, weight: .heavy, design: .monospaced))
                                        .padding(.horizontal, 4)
                                        .padding(.vertical, 1)
                                        .background(targetColor)
                                        .foregroundColor(.black)
                                }
                                .frame(width: rect.width, height: rect.height)
                                .position(x: rect.midX, y: rect.midY)
                            }
                        }
                    } else {
                        Text("SİSTEM BAŞLATILIYOR...")
                            .foregroundColor(hudAccent)
                            .font(.system(size: 13, weight: .bold, design: .monospaced))
                            .frame(width: geo.size.width, height: geo.size.height)
                    }
                }
            }
            .ignoresSafeArea()

            // Taktik Nişangah
            if showReticle {
                ZStack {
                    Circle()
                        .stroke(targetColor.opacity(0.45), lineWidth: 1)
                        .frame(width: 84, height: 84)
                    Rectangle()
                        .fill(targetColor.opacity(0.75))
                        .frame(width: 22, height: 1)
                    Rectangle()
                        .fill(targetColor.opacity(0.75))
                        .frame(width: 1, height: 22)
                }
                .allowsHitTesting(false)
            }

            // Otomatik Gizlilik Karartma Katmanı
            Color.black
                .opacity(camera.stealthDim)
                .ignoresSafeArea()
                .allowsHitTesting(false)

            // Modern Taktik HUD
            if showHUD {
                VStack(spacing: 0) {
                    // Üst Telemetri & Hızlı Mod Barı
                    HStack(spacing: 4) {
                        HStack(spacing: 5) {
                            Text("ISO \(Int(camera.iso))")
                            Text("1/\(Int(round(1.0 / camera.shutterSpeed)))s")
                            if camera.enableVisionAI {
                                Text("HD:\(camera.detectedHumans.count)")
                                    .foregroundColor(camera.detectedHumans.isEmpty ? hudAccent : targetColor)
                            }
                        }
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundColor(hudAccent)

                        Spacer()

                        HStack(spacing: 4) {
                            // Otomatik Fener Anahtarı
                            Button(action: { camera.autoTorchEnabled.toggle() }) {
                                HStack(spacing: 2) {
                                    Image(systemName: camera.torchEnabled ? "flashlight.on.fill" : "flashlight.off.fill")
                                        .font(.system(size: 10, weight: .bold))
                                    Text(camera.torchEnabled ? "\(Int(round(camera.torchLevel * 100)))%" : "A")
                                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                }
                                .padding(.horizontal, 5)
                                .frame(height: 26)
                                .background(camera.torchEnabled ? Color.yellow : (camera.autoTorchEnabled ? hudAccent.opacity(0.85) : Color.black.opacity(0.55)))
                                .foregroundColor((camera.torchEnabled || camera.autoTorchEnabled) ? .black : hudAccent)
                                .overlay(RoundedRectangle(cornerRadius: 6).stroke(hudAccent.opacity(0.45), lineWidth: 1))
                                .cornerRadius(6)
                            }

                            // Odak Kilidi (∞ = Sonsuz Kilitli, AF = Otomatik)
                            HudToggleButton(
                                label: camera.infinityFocusLocked ? "∞" : "AF",
                                isActive: camera.infinityFocusLocked,
                                accent: hudAccent
                            ) {
                                camera.infinityFocusLocked.toggle()
                            }

                            // 4'lü Mod Seçici: OTO -> GECE -> 60FPS -> EKO
                            HudToggleButton(
                                label: camera.performanceMode.rawValue,
                                isActive: camera.performanceMode != .eco,
                                accent: hudAccent
                            ) {
                                camera.cyclePerformanceMode()
                            }

                            // Otomatik Pozlama (AE)
                            HudToggleButton(label: "AE", isActive: camera.autoExposure, accent: hudAccent) {
                                camera.autoExposure.toggle()
                            }

                            HudToggleButton(label: "AI", isActive: camera.enableVisionAI, accent: hudAccent) {
                                camera.enableVisionAI.toggle()
                            }
                        }
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 8)
                    .background(Color.black.opacity(0.60))
                    .overlay(RoundedRectangle(cornerRadius: 12).stroke(hudAccent.opacity(0.3), lineWidth: 1))
                    .cornerRadius(12)
                    .padding(.horizontal, 10)
                    .padding(.top, 52)

                    Spacer()

                    // Açılır/Kapanır Manuel Ayar Paneli
                    if showSettings {
                        VStack(spacing: 7) {
                            SliderRow(
                                title: "FENER",
                                valueText: camera.torchEnabled ? "%\(Int(round(camera.torchLevel * 100)))" : (camera.autoTorchEnabled ? "BEKLİYOR" : "KAPALI"),
                                value: $camera.torchLevel,
                                range: 0.01...1.0,
                                accent: camera.torchEnabled ? .yellow : hudAccent
                            )

                            SliderRow(
                                title: "ISO",
                                valueText: "\(Int(camera.iso))",
                                value: $camera.iso,
                                range: camera.minISO...max(camera.minISO + 1, camera.maxISO),
                                accent: hudAccent
                            )

                            SliderRowDouble(
                                title: "ENSTANTANE",
                                valueText: "1/\(Int(round(1.0 / camera.shutterSpeed)))s",
                                value: $camera.shutterSpeed,
                                range: (1.0 / 4000.0)...(1.0 / 15.0),
                                accent: hudAccent
                            )

                            SliderRowDouble(
                                title: "AI IŞIK",
                                valueText: "%\(Int(camera.shadowLift * 100))",
                                value: $camera.shadowLift,
                                range: 0.0...1.0,
                                accent: hudAccent
                            )

                            SliderRowDouble(
                                title: "DENOISE",
                                valueText: "%\(Int(camera.denoiseStrength * 100))",
                                value: $camera.denoiseStrength,
                                range: 0.0...1.0,
                                accent: hudAccent
                            )

                            SliderRow(
                                title: "BOOST",
                                valueText: String(format: "+%.1f", camera.digitalBoost),
                                value: $camera.digitalBoost,
                                range: 0.0...2.5,
                                accent: hudAccent
                            )

                            // Otomatik / Manuel Gizlilik Satırı
                            HStack(spacing: 6) {
                                Text("GİZLİLİK")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .foregroundColor(hudAccent)
                                    .frame(width: 54, alignment: .leading)

                                Button(action: { camera.autoStealthDim.toggle() }) {
                                    Text("OTO")
                                        .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                        .padding(.horizontal, 5)
                                        .frame(height: 20)
                                        .background(camera.autoStealthDim ? hudAccent : Color.black.opacity(0.55))
                                        .foregroundColor(camera.autoStealthDim ? .black : hudAccent)
                                        .overlay(RoundedRectangle(cornerRadius: 4).stroke(hudAccent.opacity(0.5), lineWidth: 1))
                                        .cornerRadius(4)
                                }

                                Slider(value: $camera.stealthDim, in: 0.0...0.85)
                                    .accentColor(hudAccent)

                                Text("%\(Int(camera.stealthDim * 100))")
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(hudAccent)
                                    .frame(width: 38, alignment: .trailing)
                            }
                        }
                        .padding(12)
                        .background(Color.black.opacity(0.78))
                        .overlay(RoundedRectangle(cornerRadius: 14).stroke(hudAccent.opacity(0.35), lineWidth: 1))
                        .cornerRadius(14)
                        .padding(.horizontal, 12)
                        .padding(.bottom, 10)
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                    }

                    // Lens Seçici (0.5+1x / 0.5x / 1x / 2x) + Nişangah
                    HStack(spacing: 6) {
                        ForEach(CameraLens.allCases, id: \.self) { lens in
                            Button(action: { camera.switchLens(to: lens) }) {
                                Text(lens.rawValue)
                                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 10)
                                    .frame(height: 30)
                                    .background(camera.selectedLens == lens ? hudAccent : Color.black.opacity(0.65))
                                    .foregroundColor(camera.selectedLens == lens ? .black : hudAccent)
                                    .overlay(Capsule().stroke(hudAccent.opacity(0.5), lineWidth: 1))
                                    .clipShape(Capsule())
                            }
                        }

                        Button(action: {
                            showReticle.toggle()
                            UserDefaults.standard.set(showReticle, forKey: reticlePrefKey)
                        }) {
                            Image(systemName: "scope")
                                .font(.system(size: 12, weight: .bold))
                                .frame(width: 34, height: 30)
                                .background(showReticle ? hudAccent : Color.black.opacity(0.65))
                                .foregroundColor(showReticle ? .black : hudAccent)
                                .overlay(Capsule().stroke(hudAccent.opacity(0.5), lineWidth: 1))
                                .clipShape(Capsule())
                        }
                    }
                    .padding(.bottom, 10)

                    // Alt Filtre & Ayarlar Barı
                    HStack(spacing: 6) {
                        ForEach(NVGFilter.allCases, id: \.self) { filter in
                            Button(action: { camera.selectFilter(filter) }) {
                                Text(filter.rawValue)
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 8)
                                    .background(camera.selectedFilter == filter ? hudAccent : Color.clear)
                                    .foregroundColor(camera.selectedFilter == filter ? .black : hudAccent)
                                    .cornerRadius(8)
                            }
                        }

                        Button(action: {
                            withAnimation(.easeInOut(duration: 0.18)) {
                                showSettings.toggle()
                            }
                        }) {
                            Image(systemName: showSettings ? "chevron.down" : "slider.horizontal.3")
                                .font(.system(size: 13, weight: .bold))
                                .frame(width: 38, height: 30)
                                .background(showSettings ? hudAccent : Color.black.opacity(0.5))
                                .foregroundColor(showSettings ? .black : hudAccent)
                                .overlay(RoundedRectangle(cornerRadius: 8).stroke(hudAccent.opacity(0.45), lineWidth: 1))
                                .cornerRadius(8)
                        }
                    }
                    .padding(6)
                    .background(Color.black.opacity(0.65))
                    .overlay(RoundedRectangle(cornerRadius: 12).stroke(hudAccent.opacity(0.3), lineWidth: 1))
                    .cornerRadius(12)
                    .padding(.horizontal, 12)
                    .padding(.bottom, 26)
                }
            }
        }
        .contentShape(Rectangle())
        .onTapGesture {
            withAnimation(.easeInOut(duration: 0.15)) {
                showHUD.toggle()
            }
        }
    }
}

struct HudToggleButton: View {
    let label: String
    let isActive: Bool
    let accent: Color
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Text(label)
                .font(.system(size: 9, weight: .bold, design: .monospaced))
                .padding(.horizontal, 6)
                .frame(height: 26)
                .background(isActive ? accent : Color.black.opacity(0.55))
                .foregroundColor(isActive ? .black : accent)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(accent.opacity(0.45), lineWidth: 1))
                .cornerRadius(6)
        }
    }
}

struct SliderRow: View {
    let title: String
    let valueText: String
    @Binding var value: Float
    let range: ClosedRange<Float>
    let accent: Color

    var body: some View {
        HStack {
            Text(title)
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundColor(accent)
                .frame(width: 74, alignment: .leading)
            Slider(value: $value, in: range)
                .accentColor(accent)
            Text(valueText)
                .font(.system(size: 10, design: .monospaced))
                .foregroundColor(accent)
                .frame(width: 56, alignment: .trailing)
        }
    }
}

struct SliderRowDouble: View {
    let title: String
    let valueText: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    let accent: Color

    var body: some View {
        HStack {
            Text(title)
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundColor(accent)
                .frame(width: 74, alignment: .leading)
            Slider(value: $value, in: range)
                .accentColor(accent)
            Text(valueText)
                .font(.system(size: 10, design: .monospaced))
                .foregroundColor(accent)
                .frame(width: 56, alignment: .trailing)
        }
    }
}
