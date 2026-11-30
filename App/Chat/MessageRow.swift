import SwiftUI
import InklingCore
import AgentCore
import PocketMemory
import OpenUICore
import OpenUIViews
#if canImport(UIKit)
import UIKit
#endif

struct MessageRow: View {
    let message: MessageRecord
    let onAction: @MainActor (String) -> Void

    var body: some View {
        switch message.role {
        case "user":
            HStack {
                Spacer(minLength: 72)
                Text(message.content)
                    .font(.body)
                    .textSelection(.enabled)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 11)
                    .background(Color(.secondarySystemFill), in: RoundedRectangle(cornerRadius: 20, style: .continuous))
                    .accessibilityLabel("You said: \(message.content)")
            }
        case "tool":
            let chip = ToolChipState(id: 0, title: toolTitle, status: message.isToolError ? .failed : .done,
                                     preview: String(message.content.prefix(200)))
            ToolChip(chip: chip)
        default:
            if !message.content.isEmpty || message.reasoning != nil {
                AssistantReply(thinking: message.reasoning ?? "", answer: message.content, chips: [],
                               streaming: false, stopped: message.stopped, onAction: onAction)
            }
        }
    }

    private var toolTitle: String {
        switch message.toolName {
        case "web_search": "Searched the web"
        case "open_url": "Read a page"
        case "memory_save": "Remembered"
        case "memory_search": "Recalled"
        case "memory_forget": "Forgot"
        case "chat_search": "Searched chats"
        case "current_time": "Checked the time"
        case "calculator": "Calculated"
        case let name?: "Ran \(name)"
        case nil: "Tool"
        }
    }
}

/// Thinking + tool chips + borderless editorial answer (markdown and native OpenUI blocks) + subtle action bar.
struct AssistantReply: View {
    let thinking: String
    let answer: String
    let chips: [ToolChipState]
    let streaming: Bool
    let stopped: Bool
    let onAction: @MainActor (String) -> Void
    @Environment(\.openURL) private var openURL
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if !thinking.isEmpty {
                ThinkingSection(text: thinking, isStreaming: streaming && answer.isEmpty)
            }
            if !chips.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(chips) { ToolChip(chip: $0) }
                }
            }
            let segments = AnswerSegmenter.segments(answer)
            ForEach(Array(segments.enumerated()), id: \.offset) { idx, segment in
                let isLast = idx == segments.count - 1
                switch segment {
                case .markdown(let text):
                    MarkdownView(text: streaming && isLast ? text + " ▍" : text)
                case .openUI(let source, let complete):
                    OpenUIView(document: complete ? OpenUIParser.parse(source) : partial(source), onAction: { handle($0) })
                }
            }
            if streaming && answer.isEmpty && thinking.isEmpty && chips.isEmpty {
                ReplyLoadingSkeleton()
                    .accessibilityLabel("Writing reply")
            }
            if !streaming && !answer.isEmpty {
                HStack(spacing: 14) {
                    Button {
                        #if canImport(UIKit)
                        UIPasteboard.general.string = answer
                        #endif
                        copied = true
                        Task {
                            try? await Task.sleep(for: .seconds(1.5))
                            copied = false
                        }
                    } label: {
                        Label(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Copy reply")

                    if stopped {
                        Label("Stopped", systemImage: "stop.circle")
                            .font(.caption)
                            .foregroundStyle(.tertiary)
                    }
                }
                .padding(.top, 2)
            } else if stopped {
                Label("Stopped", systemImage: "stop.circle").font(.caption).foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func partial(_ source: String) -> OpenUIDocument {
        var parser = OpenUIParser()
        return parser.feed(source)
    }

    private func handle(_ action: OpenUIAction) {
        if case .openURL(let s) = action {
            if let url = URL(string: s), url.scheme == "https" || url.scheme == "http" { openURL(url) }
            return
        }
        onAction(actionMessage(action))
    }
}

/// Animated shimmer skeleton shown while waiting for the first token of a reply.
private struct ReplyLoadingSkeleton: View {
    @State private var shimmer = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 7) {
                Circle()
                    .fill(Color.accentColor)
                    .frame(width: 7, height: 7)
                    .opacity(shimmer ? 1.0 : 0.3)
                Text("Preparing reply…")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
            }
            VStack(alignment: .leading, spacing: 8) {
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(Color(.secondarySystemFill))
                    .frame(height: 12)
                    .frame(maxWidth: 420)
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(Color(.secondarySystemFill))
                    .frame(height: 12)
                    .frame(maxWidth: 340)
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(Color(.secondarySystemFill))
                    .frame(height: 12)
                    .frame(maxWidth: 220)
            }
            .opacity(shimmer ? 0.85 : 0.35)
        }
        .animation(.easeInOut(duration: 0.9).repeatForever(autoreverses: true), value: shimmer)
        .onAppear { shimmer = true }
    }
}
