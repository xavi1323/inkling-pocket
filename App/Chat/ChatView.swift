import SwiftUI
import InklingCore
import PocketMemory

struct ChatView: View {
    @Environment(AppModel.self) private var app
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Bindable var session: ChatSession
    @State private var draft = ""

    private var isCompact: Bool { sizeClass == .compact }
    private var horizontalPadding: CGFloat { isCompact ? 14 : 28 }
    private var contentMaxWidth: CGFloat { 740 }

    private static let starters: [(title: String, subtitle: String, prompt: String)] = [
        ("Compare iPad Air M4 vs Pro M4", "Specs table & local AI chart", "Compare iPad Air M4 vs iPad Pro M4 for running local AI models."),
        ("Plan a 3-day Tokyo itinerary", "Step-by-step schedule", "Plan a 3-day Tokyo itinerary with food and transit tips."),
        ("Monthly budget breakdown", "Visual chart & savings tips", "Break down a $3,500 monthly budget with housing, food, transit, and savings."),
        ("Weekly workout planner", "Interactive form & routine", "Help me design a 4-day weekly workout routine based on my goals.")
    ]

    var body: some View {
        Group {
            if session.messages.isEmpty && session.turn == nil {
                emptyState
            } else {
                conversationScroll
            }
        }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            ComposerBar(
                draft: $draft,
                effort: Binding(get: { session.chat.effort }, set: { session.chat.effort = $0 }),
                isRunning: session.isRunning,
                speed: session.tokensPerSecond,
                details: session.lastReply?.lines,
                send: { session.send(draft); draft = "" },
                stop: session.stop
            )
            .frame(maxWidth: contentMaxWidth)
            .padding(.horizontal, horizontalPadding)
            .padding(.top, 8)
            .padding(.bottom, isCompact ? 8 : 14)
            .frame(maxWidth: .infinity)
        }
        .navigationTitle(session.messages.isEmpty ? "" : session.chat.title)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button("New Chat", systemImage: "square.and.pencil") { app.newChat() }
                    .accessibilityLabel("New chat")
            }
        }
    }

    private var emptyState: some View {
        ScrollView {
            VStack(spacing: isCompact ? 18 : 26) {
                Spacer(minLength: isCompact ? 28 : 72)

                VStack(spacing: 10) {
                    HStack(spacing: 6) {
                        Circle().fill(.green).frame(width: 7, height: 7)
                        Text("Inkling 2 Mini · On-Device")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 5)
                    .background(Color(.secondarySystemFill).opacity(0.6), in: Capsule())

                    Text("What can I help you explore?")
                        .font(isCompact ? .title2.weight(.semibold) : .title.weight(.semibold))
                        .multilineTextAlignment(.center)
                }

                let columns = isCompact
                    ? [GridItem(.flexible())]
                    : [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)]

                LazyVGrid(columns: columns, spacing: 12) {
                    ForEach(Self.starters, id: \.title) { item in
                        Button {
                            session.send(item.prompt)
                        } label: {
                            VStack(alignment: .leading, spacing: 4) {
                                Text(item.title)
                                    .font(.subheadline.weight(.medium))
                                    .foregroundStyle(.primary)
                                Text(item.subtitle)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(14)
                            .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 14, style: .continuous)
                                    .stroke(Color.primary.opacity(0.08), lineWidth: 1)
                            )
                        }
                        .buttonStyle(.plain)
                    }
                }
                .frame(maxWidth: 660)
            }
            .padding(.horizontal, horizontalPadding)
            .padding(.bottom, 24)
            .frame(maxWidth: .infinity)
        }
        .scrollDismissesKeyboard(.interactively)
    }

    private var conversationScroll: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: isCompact ? 18 : 24) {
                    ForEach(session.messages, id: \.id) { message in
                        MessageRow(message: message, onAction: session.sendFollowUp)
                    }
                    if let turn = session.turn {
                        AssistantReply(thinking: turn.thinking, answer: turn.answer, chips: turn.chips,
                                       streaming: true, stopped: false, onAction: session.sendFollowUp)
                    }
                    if let error = session.errorMessage {
                        Label(error, systemImage: "exclamationmark.triangle").foregroundStyle(.red).font(.callout)
                    }
                    Color.clear.frame(height: 12).id("bottom")
                }
                .padding(.horizontal, horizontalPadding)
                .padding(.top, 18)
                .frame(maxWidth: contentMaxWidth)
                .frame(maxWidth: .infinity)
            }
            .scrollDismissesKeyboard(.interactively)
            .onChange(of: session.streamingAnswer.count + session.messages.count) {
                proxy.scrollTo("bottom", anchor: .bottom)
            }
        }
    }
}
