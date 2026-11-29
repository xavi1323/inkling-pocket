// Component library + system prompt for OpenUI Lang. Prompt wording adapted from
// @openuidev/lang-core prompt.ts (MIT License, Copyright (c) Thesys Inc.).
import Foundation

public indirect enum ParamType: Equatable, Sendable {
    case string, number, boolean, any
    case enumeration([String])
    case array(ParamType)
    /// Allowed component names; empty = any component.
    case component([String])
    case action
    case object([(String, ParamType)])
    case oneOf([ParamType])

    public static func == (a: ParamType, b: ParamType) -> Bool { a.text == b.text }

    /// Signature text (OpenUI prompt spec §5.1).
    public var text: String {
        switch self {
        case .string: "string"
        case .number: "number"
        case .boolean: "boolean"
        case .any: "any"
        case .enumeration(let v): v.map { "\"\($0)\"" }.joined(separator: " | ")
        case .array(let t):
            if case .oneOf = t { "(\(t.text))[]" } else if case .enumeration = t { "(\(t.text))[]" } else { "\(t.text)[]" }
        case .component(let names): names.isEmpty ? "Component" : names.joined(separator: " | ")
        case .action: "ActionExpression"
        case .object(let fields): "{" + fields.map { "\($0.0): \($0.1.text)" }.joined(separator: ", ") + "}"
        case .oneOf(let types): types.map(\.text).joined(separator: " | ")
        }
    }
}

public struct ComponentParam: Sendable, Equatable {
    public var name: String
    public var type: ParamType
    public var required: Bool
}

public struct ComponentSpec: Sendable, Equatable {
    public var name: String
    public var summary: String
    public var params: [ComponentParam]

    public var signature: String {
        name + "(" + params.map { "\($0.name)\($0.required ? "" : "?"): \($0.type.text)" }.joined(separator: ", ") + ")"
    }
}

public enum ComponentRegistry {
    static func p(_ name: String, _ type: ParamType, _ required: Bool = true) -> ComponentParam {
        ComponentParam(name: name, type: type, required: required)
    }

    static let content: ParamType = .oneOf([.component([]), .string, .number])

    /// The v1 components (first ten) plus the child-only Button and Field.
    public static let v1: [ComponentSpec] = [
        ComponentSpec(name: "Card", summary: "Container; children stack vertically. Strings render as text paragraphs.",
                      params: [p("children", .array(content)), p("title", .string, false)]),
        ComponentSpec(name: "Table", summary: "Rows of data under column headers. Use for comparisons and specs.",
                      params: [p("columns", .array(.string)), p("rows", .array(.array(.any))), p("caption", .string, false)]),
        ComponentSpec(name: "List", summary: "Bulleted list, or numbered when ordered is true.",
                      params: [p("items", .array(content)), p("ordered", .boolean, false)]),
        ComponentSpec(name: "Chart", summary: "bar/line: one value per label per series. pie: first series only.",
                      params: [p("type", .enumeration(["bar", "line", "pie"])), p("labels", .array(.string)),
                               p("series", .array(.object([("name", .string), ("values", .array(.number))]))), p("title", .string, false)]),
        ComponentSpec(name: "Callout", summary: "Highlighted note. kind sets the color and icon.",
                      params: [p("text", .string), p("kind", .enumeration(["info", "success", "warning", "error"]), false), p("title", .string, false)]),
        ComponentSpec(name: "CodeBlock", summary: "Monospaced code with a copy button.",
                      params: [p("code", .string), p("language", .string, false)]),
        ComponentSpec(name: "Steps", summary: "Numbered steps; current is the 1-based step in progress.",
                      params: [p("items", .array(.string)), p("current", .number, false)]),
        ComponentSpec(name: "Buttons", summary: "Row of buttons the user can tap to reply.",
                      params: [p("buttons", .array(.component(["Button"])))]),
        ComponentSpec(name: "Form", summary: "Input form. Submitting sends the values back to you as the next user message.",
                      params: [p("id", .string), p("fields", .array(.component(["Field"]))), p("submitLabel", .string, false)]),
        ComponentSpec(name: "Image", summary: "Image from an https URL.",
                      params: [p("url", .string), p("alt", .string, false), p("caption", .string, false)]),
        ComponentSpec(name: "Button", summary: "Only inside Buttons. Without an action, tapping sends the label as the user's reply.",
                      params: [p("label", .string), p("action", .action, false), p("style", .enumeration(["primary", "secondary"]), false)]),
        ComponentSpec(name: "Field", summary: "Only inside Form. options are for kind \"select\".",
                      params: [p("name", .string), p("label", .string),
                               p("kind", .enumeration(["text", "number", "email", "multiline", "toggle", "select"]), false),
                               p("options", .array(.string), false), p("placeholder", .string, false)]),
    ]

    /// Component used as the entry when there is no `root` statement.
    public static let rootComponent = "Card"

    private static let byName: [String: ComponentSpec] = Dictionary(uniqueKeysWithValues: v1.map { ($0.name, $0) })

    public static func spec(_ name: String) -> ComponentSpec? { byName[name] }

    /// The OpenUI section of the system prompt (inline mode: markdown with ```openui blocks).
    public static func systemPrompt() -> String {
        let components = v1.map { "\($0.signature) — \($0.summary)" }.joined(separator: "\n")
        return """
        ## Native Visual Interface (OpenUI)

        OpenUI is your native visual voice — not an optional tool. Whenever a reply benefits from structure, visual hierarchy, data, steps, comparisons, or interactive next actions, proactively render a ```openui block without waiting to be asked. Keep surrounding prose brief and let the UI carry the structure.

        Use ```openui by default for:
        - Comparisons, specs, pros/cons, prices, or matrices → `Card` + `Table`
        - Numbers, trends, rankings, budgets, or breakdowns → `Chart` (`bar`, `line`, `pie`)
        - How-tos, recipes, itineraries, plans, or tutorials → `Steps`
        - Key takeaways, warnings, or TL;DR highlights → `Callout`
        - Decisions, follow-up choices, or clarifying questions → `Buttons` (2–4 tappable options) or `Form`
        Use plain text only for short conversational replies, greetings, or pure prose.

        ### Syntax
        1. One statement per line: `identifier = Expression`
        2. `root = Card(...)` is the entry point and the FIRST line of every block
        3. Expressions: strings ("..."), numbers, true/false, null, arrays ([...]), objects ({key: value}), or component calls `Name(arg1, arg2, ...)`
        4. Arguments are POSITIONAL (never named). Omit trailing optionals; pass `null` to skip a middle optional
        5. Define children by reference (`name = ...`) and reference `name` in its parent. Every name except `root` must be referenced
        6. Strings use double quotes with backslash escaping; `+` joins strings

        ### Components
        \(components)

        ### Actions
        @ToAssistant("message") — send a follow-up message as the user
        @OpenUrl("https://...") — open a web page
        Action([@ToAssistant("a"), @OpenUrl("b")]) — run multiple actions

        ### Examples
        Comparison with interactive follow-ups:
        ```openui
        root = Card([summary, tbl, next], "iPad Air M4 vs Pro M4")
        summary = Callout("Both share 120 GB/s bandwidth; Pro adds tandem OLED and a 16 GB RAM tier.", "info", "TL;DR")
        tbl = Table(["Spec", "Air M4", "Pro M4"], [["Bandwidth", "120 GB/s", "120 GB/s"], ["RAM", "12 GB", "8–16 GB"]])
        next = Buttons([Button("Compare battery life", null, "primary"), Button("Which is better for local AI?")])
        ```

        Data with a chart:
        ```openui
        root = Card([chart, note], "Monthly Budget")
        chart = Chart("bar", ["Housing", "Food", "Transit", "Savings"], [{name: "USD", values: [1800, 600, 220, 900]}])
        note = Callout("Savings is 25.6% of total spend.", "success")
        ```

        Write `root` first, then its children, then data, so the UI streams in live.
        """
    }
}
