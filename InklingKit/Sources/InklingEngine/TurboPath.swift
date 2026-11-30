import MLX

/// The turbo engine: the fast path with routing kept on the GPU. A token runs start to end without waiting for the
/// CPU or storage: experts not in a slot are swapped for the best ones that are, and read in after the token for the
/// next ones. Not bit-exact with `.fast`; the self-test measures how close it is. Prompt chunks run exact.
public final class TurboPath: CausalLM {
    public let base: Inkling2LanguageModel
    /// Redo a token exact when it swapped too much (off when drafting for a speculative check, which is exact anyway).
    public let redo: Bool
    public init(_ base: Inkling2LanguageModel, redo: Bool = true) {
        self.base = base
        self.redo = redo
    }

    public func callAsFunction(_ tokens: MLXArray, cache: [LayerVisitCache]?) -> MLXArray {
        run(tokens, cache: cache, lastOnly: false)
    }

    public func lastLogits(_ tokens: MLXArray, cache: [LayerVisitCache]?) -> MLXArray {
        run(tokens, cache: cache, lastOnly: true)[0, -1]
    }

    /// A token whose swapped experts carried more than this share of one visit's routing weight, or more than
    /// `maxTokenMiss` summed over its visits, is rewound and run exact.
    nonisolated(unsafe) static var maxVisitMiss: Float = 0.35
    nonisolated(unsafe) static var maxTokenMiss: Float = 2.0
    /// Refresh resident-expert tables and trigger background reads every N tokens (keeps GPU pipelined between boundaries).
    static let boundaryInterval = 4
    /// Active experts per visit in direct TurboPath: 6 of 8 keeps quality rock-solid across multi-turn chats.
    static let directTurboSlidingK = 6
    static let directTurboGlobalK = 6
    private var stepsSinceBoundary = 0
    /// Last queued output; drained before `turboBoundary()` so pipelined GPU work never races with background slot reads.
    private var pendingOut: MLXArray?

    private func run(_ tokens: MLXArray, cache: [LayerVisitCache]?, lastOnly: Bool) -> MLXArray {
        guard tokens.dim(1) == 1, !base.expertCaches.isEmpty else {
            if let prev = pendingOut { eval(prev); pendingOut = nil }
            stepsSinceBoundary = 0
            base.setTurboRunK(nil)
            base.turboReset()
            return base(tokens, cache: cache, fast: true, compiled: true, lastOnly: lastOnly)
        }
        if !redo { base.setTurboRunK(sliding: Self.directTurboSlidingK, global: Self.directTurboGlobalK) }
        if stepsSinceBoundary == 0 || stepsSinceBoundary >= Self.boundaryInterval {
            if let prev = pendingOut { eval(prev); pendingOut = nil }
            base.turboBoundary()
            stepsSinceBoundary = 0
        }
        stepsSinceBoundary += 1
        let visits = cache?.compactMap { $0 as? InklingVisitCache } ?? []
        let points = visits.map { $0.checkpoint() }
        let out = base(tokens, cache: cache, fast: true, compiled: true, lastOnly: lastOnly)
        pendingOut = out
        guard redo, let missed = base.turboMissed() else { return out }
        eval(out, missed)
        pendingOut = nil
        let m = missed.asArray(Float.self)
        let rewindable = visits.count == cache?.count && zip(visits, points).allSatisfy { $0.canRewind(to: $1) }
        guard m[0] > Self.maxVisitMiss || m[1] > Self.maxTokenMiss, rewindable else { return out }
        for (v, p) in zip(visits, points) { v.rewind(to: p) }
        stepsSinceBoundary = 0
        base.turboWillRedo()
        return base(tokens, cache: cache, fast: true, compiled: true, lastOnly: lastOnly)
    }

    public func makeCache() -> [LayerVisitCache] { base.makeCache() }
}

/// Turbo drafts run back to back on the GPU: the expert tables stay fixed for the whole run and each guessed token
/// feeds the next step without being read back, so there is one wait per run instead of one per token (Strata
/// queues a token's whole work up front the same way). Misses are counted and read in after the run.
extension TurboPath: ChainedDraft {
    /// Drafts with top-4 resident experts (half the MoE weight reads = ~2× faster drafting);
    /// the subsequent exact verification pass still runs full top-8 so output is 100% exact.
    public func propose(after token: Int32, count: Int, cache: [LayerVisitCache]) -> [Int32] {
        guard !base.expertCaches.isEmpty else { return TokenGenerator.stepDraft(self, after: token, count: count, cache: cache) }
        base.setTurboRunK(3)
        defer { base.setTurboRunK(nil) }
        base.turboBoundary()
        var t = MLXArray([token]).reshaped([1, 1])
        var out: [MLXArray] = []
        for _ in 0..<count {
            t = argMax(base(t, cache: cache, fast: true, compiled: true, lastOnly: true)[0, -1]).asType(.int32).reshaped([1, 1])
            asyncEval(t)
            out.append(t)
        }
        eval(out)
        base.turboBoundary(tables: false)
        return out.map { $0.item(Int32.self) }
    }
}
