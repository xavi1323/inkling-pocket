import SwiftUI
import SwiftData
import PocketMemory

struct SidebarView: View {
    @Environment(AppModel.self) private var app
    @Query(sort: \ChatRecord.updated, order: .reverse) private var chats: [ChatRecord]

    private var groupedChats: [(label: String, items: [ChatRecord])] {
        let cal = Calendar.current
        var today: [ChatRecord] = [], yesterday: [ChatRecord] = [], earlier: [ChatRecord] = []
        for chat in chats {
            if cal.isDateInToday(chat.updated) {
                today.append(chat)
            } else if cal.isDateInYesterday(chat.updated) {
                yesterday.append(chat)
            } else {
                earlier.append(chat)
            }
        }
        var groups: [(String, [ChatRecord])] = []
        if !today.isEmpty { groups.append(("Today", today)) }
        if !yesterday.isEmpty { groups.append(("Yesterday", yesterday)) }
        if !earlier.isEmpty { groups.append(("Earlier", earlier)) }
        return groups
    }

    var body: some View {
        @Bindable var app = app
        List(selection: $app.selection) {
            Section {
                Button {
                    app.newChat()
                } label: {
                    HStack {
                        Label("New Chat", systemImage: "square.and.pencil")
                            .font(.subheadline.weight(.medium))
                        Spacer()
                        Text("⌘N")
                            .font(.caption2)
                            .foregroundStyle(.tertiary)
                    }
                }
                .accessibilityLabel("New chat")
            }

            ForEach(groupedChats, id: \.label) { group in
                Section(group.label) {
                    ForEach(group.items) { chat in
                        NavigationLink(value: SidebarItem.chat(chat.id)) {
                            Text(chat.title)
                                .font(.subheadline)
                                .lineLimit(1)
                        }
                        .contextMenu {
                            Button("Delete", systemImage: "trash", role: .destructive) { app.delete(chat) }
                        }
                    }
                    .onDelete { offsets in
                        for chat in offsets.map({ group.items[$0] }) { app.delete(chat) }
                    }
                }
            }

            Section("Workspace") {
                NavigationLink(value: SidebarItem.memory) { Label("Memory", systemImage: "brain.head.profile") }
                NavigationLink(value: SidebarItem.benchmark) { Label("Benchmark", systemImage: "speedometer") }
                NavigationLink(value: SidebarItem.settings) { Label("Settings", systemImage: "gearshape") }
                NavigationLink(value: SidebarItem.diagnostics) { Label("Diagnostics", systemImage: "stethoscope") }
            }
        }
        .listStyle(.sidebar)
        .navigationTitle("Inkling Pocket")
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button("New Chat", systemImage: "square.and.pencil") { app.newChat() }
                    .accessibilityLabel("New chat")
            }
        }
    }
}
