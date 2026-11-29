import SwiftUI
import InklingCore

/// Multi-row Claude/ChatGPT-style floating composer. Liquid Glass on controls only; plain material with Reduce Transparency.
struct ComposerBar: View {
    @Binding var draft: String
    @Binding var effort: String
    let isRunning: Bool
    let speed: Double?
    let details: [String]?
    let send: @MainActor () -> Void
    let stop: @MainActor () -> Void
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @FocusState private var focused: Bool

    var body: some View {
        GlassEffectContainer(spacing: 10) {
            VStack(alignment: .leading, spacing: 8) {
                TextField("Message Inkling…", text: $draft, axis: .vertical)
                    .font(.body)
                    .lineLimit(1...8)
                    .focused($focused)
                    .padding(.horizontal, 16)
                    .padding(.top, 12)
                    .onSubmit { if !isRunning { send() } }
                    .accessibilityLabel("Message")

                HStack(spacing: 8) {
                    Menu {
                        Picker("Thinking effort", selection: $effort) {
                            ForEach(ReasoningEffort.allCases, id: \.self) {
                                Text($0.rawValue.capitalized).tag($0.rawValue)
                            }
                        }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "brain")
                                .font(.caption2.weight(.semibold))
                            Text(effort.capitalized)
                                .font(.caption.weight(.medium))
                            Image(systemName: "chevron.down")
                                .font(.system(size: 9, weight: .semibold))
                                .foregroundStyle(.tertiary)
                        }
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(Color(.secondarySystemFill).opacity(0.75), in: Capsule())
                    }
                    .accessibilityLabel("Thinking effort, \(effort)")

                    HStack(spacing: 5) {
                        Circle()
                            .fill(Color.accentColor)
                            .frame(width: 6, height: 6)
                        Text("OpenUI")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(Color(.secondarySystemFill).opacity(0.55), in: Capsule())
                    .accessibilityLabel("OpenUI Native enabled")

                    Spacer(minLength: 4)

                    if speed != nil || isRunning {
                        SpeedHUD(tokensPerSecond: speed, isRunning: isRunning, details: details)
                    }

                    if isRunning {
                        Button(action: stop) {
                            Image(systemName: "stop.fill")
                                .font(.subheadline.weight(.semibold))
                                .frame(width: 34, height: 34)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.primary)
                        .buttonBorderShape(.circle)
                        .keyboardShortcut(".", modifiers: .command)
                        .accessibilityLabel("Stop")
                    } else {
                        Button(action: send) {
                            Image(systemName: "arrow.up")
                                .font(.subheadline.weight(.bold))
                                .frame(width: 34, height: 34)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.primary)
                        .buttonBorderShape(.circle)
                        .disabled(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        .keyboardShortcut(.return, modifiers: .command)
                        .accessibilityLabel("Send")
                    }
                }
                .padding(.horizontal, 10)
                .padding(.bottom, 10)
            }
            .modifier(GlassOrMaterial(shape: RoundedRectangle(cornerRadius: 24, style: .continuous), reduce: reduceTransparency))
        }
        .onAppear { focused = true }
    }
}

struct GlassOrMaterial<S: Shape>: ViewModifier {
    let shape: S
    let reduce: Bool

    func body(content: Content) -> some View {
        if reduce {
            content.background(.thickMaterial, in: shape)
        } else {
            content.glassEffect(.regular.interactive(), in: shape)
        }
    }
}
