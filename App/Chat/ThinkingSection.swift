import SwiftUI

struct ThinkingSection: View {
    let text: String
    let isStreaming: Bool
    @State private var expanded = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button {
                withAnimation(.easeInOut(duration: 0.18)) { expanded.toggle() }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: isStreaming ? "sparkles" : "brain")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Text(isStreaming ? "Thinking…" : "Thought")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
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
                        .fill(Color.secondary.opacity(0.3))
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
    }
}
