import SwiftUI

struct ThinkingSection: View {
    let text: String
    let isStreaming: Bool
    @State private var expanded = false
    @State private var startedAt = Date()
    @State private var elapsed: Double = 0
    @State private var pulse = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button {
                withAnimation(.easeInOut(duration: 0.18)) { expanded.toggle() }
            } label: {
                HStack(spacing: 7) {
                    if isStreaming {
                        Circle()
                            .fill(Color.accentColor)
                            .frame(width: 7, height: 7)
                            .opacity(pulse ? 1.0 : 0.3)
                            .animation(.easeInOut(duration: 0.7).repeatForever(autoreverses: true), value: pulse)
                    } else {
                        Image(systemName: "sparkles")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.secondary)
                    }
                    Text(statusTitle)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                    Image(systemName: expanded ? "chevron.down" : "chevron.right")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.tertiary)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(Color(.secondarySystemFill).opacity(0.65), in: Capsule())
            }
            .buttonStyle(.plain)
            .accessibilityHint(expanded ? "Hides the model's reasoning" : "Shows the model's reasoning")

            if expanded {
                HStack(alignment: .top, spacing: 10) {
                    RoundedRectangle(cornerRadius: 1.5)
                        .fill(Color.accentColor.opacity(0.35))
                        .frame(width: 2.5)
                    Text(text)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(.leading, 4)
            }
        }
        .onAppear {
            startedAt = Date()
            if isStreaming { pulse = true }
        }
        .task(id: isStreaming) {
            if isStreaming {
                pulse = true
                while !Task.isCancelled && isStreaming {
                    elapsed = Date().timeIntervalSince(startedAt)
                    try? await Task.sleep(for: .milliseconds(200))
                }
            } else {
                pulse = false
                if elapsed == 0 { elapsed = max(0.1, Date().timeIntervalSince(startedAt)) }
            }
        }
    }

    private var statusTitle: String {
        if isStreaming {
            return elapsed >= 0.5 ? String(format: "Thinking… %.1fs", elapsed) : "Thinking…"
        }
        if elapsed >= 0.5 {
            return String(format: "Thought for %.1fs", elapsed)
        }
        return "Thought"
    }
}
