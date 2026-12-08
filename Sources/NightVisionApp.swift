import SwiftUI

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
    @State private var showReticle = false
    @State private var stealthDim: Double = 0.0

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            // Canlı Kamera Görüntüsü + AI Hedef Kutuları
            GeometryReader { geo in
                ZStack {
                    if let frame = camera.currentFrame {
                        Image(decorative: frame, scale: 1.0)
                            .resizable()
                            .scaledToFill()
                            .frame(width: geo.size.width, height: geo.size.height)
                            .clipped()
                    } else {
                        Text("Kamera başlatılıyor...")
                            .foregroundColor(.green)
                            .font(.system(.body, design: .monospaced))
                            .frame(width: geo.size.width, height: geo.size.height)
                    }

                    // Apple Vision İnsan Tespiti Kutuları
                    if camera.enableVisionAI {
                        ForEach(Array(camera.detectedHumans.enumerated()), id: \.offset) { _, box in
                            let rect = CGRect(
                                x: box.origin.x * geo.size.width,
                                y: (1.0 - box.origin.y - box.height) * geo.size.height,
                                width: box.width * geo.size.width,
                                height: box.height * geo.size.height
                            )
                            ZStack(alignment: .topLeading) {
                                Rectangle()
                                    .stroke(Color.green, lineWidth: 2)
                                Text("HEDEF")
                                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                                    .padding(.horizontal, 4)
                                    .background(Color.green)
                                    .foregroundColor(.black)
                            }
                            .frame(width: rect.width, height: rect.height)
                            .position(x: rect.midX, y: rect.midY)
                        }
                    }
                }
            }
            .ignoresSafeArea()

            // Taktik Nişangah
            if showReticle {
                ZStack {
                    Circle()
                        .stroke(Color.green.opacity(0.45), lineWidth: 1)
                        .frame(width: 90, height: 90)
                    Rectangle()
                        .fill(Color.green.opacity(0.6))
                        .frame(width: 24, height: 1)
                    Rectangle()
                        .fill(Color.green.opacity(0.6))
                        .frame(width: 1, height: 24)
                }
                .allowsHitTesting(false)
            }

            // Gizlilik Karartma Katmanı
            Color.black
                .opacity(stealthDim)
                .ignoresSafeArea()
                .allowsHitTesting(false)

            // Kontrol Arayüzü (Ekrana dokununca gizlenir/açılır)
            if showHUD {
                VStack {
                    HStack(spacing: 6) {
                        ForEach(NVGFilter.allCases, id: \.self) { filter in
                            Button(action: { camera.selectedFilter = filter }) {
                                Text(filter.rawValue)
                                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                                    .padding(.vertical, 6)
                                    .padding(.horizontal, 8)
                                    .background(camera.selectedFilter == filter ? Color.green.opacity(0.85) : Color.black.opacity(0.65))
                                    .foregroundColor(camera.selectedFilter == filter ? .black : .green)
                                    .cornerRadius(6)
                            }
                        }

                        Button(action: { camera.enableVisionAI.toggle() }) {
                            Text("AI")
                                .font(.system(size: 11, weight: .bold, design: .monospaced))
                                .padding(.vertical, 6)
                                .padding(.horizontal, 8)
                                .background(camera.enableVisionAI ? Color.green.opacity(0.85) : Color.black.opacity(0.65))
                                .foregroundColor(camera.enableVisionAI ? .black : .green)
                                .cornerRadius(6)
                        }

                        Button(action: { showReticle.toggle() }) {
                            Image(systemName: "scope")
                                .font(.system(size: 13, weight: .bold))
                                .padding(6)
                                .background(showReticle ? Color.green.opacity(0.85) : Color.black.opacity(0.65))
                                .foregroundColor(showReticle ? .black : .green)
                                .cornerRadius(6)
                        }
                    }
                    .padding(.top, 50)

                    Spacer()

                    VStack(spacing: 8) {
                        SliderRow(
                            title: "ISO",
                            valueText: "\(Int(camera.iso))",
                            value: $camera.iso,
                            range: camera.minISO...camera.maxISO
                        )

                        SliderRowDouble(
                            title: "ENSTANTANE",
                            valueText: "1/\(Int(round(1.0 / camera.shutterSpeed)))s",
                            value: $camera.shutterSpeed,
                            range: (1.0 / 60.0)...(1.0 / 8.0)
                        )

                        SliderRowDouble(
                            title: "AI IŞIK",
                            valueText: "%\(Int(camera.shadowLift * 100))",
                            value: $camera.shadowLift,
                            range: 0.0...1.0
                        )

                        SliderRowDouble(
                            title: "DENOISE",
                            valueText: "%\(Int(camera.denoiseStrength * 100))",
                            value: $camera.denoiseStrength,
                            range: 0.0...0.65
                        )

                        SliderRow(
                            title: "BOOST",
                            valueText: String(format: "+%.1f", camera.digitalBoost),
                            value: $camera.digitalBoost,
                            range: 0.0...2.5
                        )

                        SliderRowDouble(
                            title: "GİZLİLİK",
                            valueText: "%\(Int(stealthDim * 100))",
                            value: $stealthDim,
                            range: 0.0...0.85
                        )
                    }
                    .padding(12)
                    .background(Color.black.opacity(0.68))
                    .cornerRadius(14)
                    .padding(.horizontal, 14)
                    .padding(.bottom, 25)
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

struct SliderRow: View {
    let title: String
    let valueText: String
    @Binding var value: Float
    let range: ClosedRange<Float>

    var body: some View {
        HStack {
            Text(title)
                .font(.system(size: 11, weight: .bold, design: .monospaced))
                .foregroundColor(.green)
                .frame(width: 78, alignment: .leading)
            Slider(value: $value, in: range)
                .accentColor(.green)
            Text(valueText)
                .font(.system(size: 11, design: .monospaced))
                .foregroundColor(.green)
                .frame(width: 50, alignment: .trailing)
        }
    }
}

struct SliderRowDouble: View {
    let title: String
    let valueText: String
    @Binding var value: Double
    let range: ClosedRange<Double>

    var body: some View {
        HStack {
            Text(title)
                .font(.system(size: 11, weight: .bold, design: .monospaced))
                .foregroundColor(.green)
                .frame(width: 78, alignment: .leading)
            Slider(value: $value, in: range)
                .accentColor(.green)
            Text(valueText)
                .font(.system(size: 11, design: .monospaced))
                .foregroundColor(.green)
                .frame(width: 50, alignment: .trailing)
        }
    }
}
