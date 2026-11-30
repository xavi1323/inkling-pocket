// Ported from mlx-vlm inkling2/language.py LanguageModel (MIT) at d998a62: text-only, single device.
import Foundation
import MLX
import InklingCore

/// Reference (portable MLX ops) implementation of the inkling2_loop text model.
public final class Inkling2LanguageModel: CausalLM {
    public let config: InklingTextConfig
    let model: TextModel
    let lmHead: QLinear
    /// When set, every layer visit records its routed experts (slow: reads ids back to the CPU).
    public var routing: RoutingStats? {
        get { model.routing }
        set { model.routing = newValue }
    }
    /// When set, routed expert ids are kept (not read back) for residency bookkeeping after each step.
    public var collector: RouteCollector? {
        get { model.collector }
        set { model.collector = newValue }
    }

    init(config: InklingTextConfig, loader: WeightLoader) throws {
        guard config.numSharedExperts == 0 else { throw ModelLoadError.unsupported("shared experts") }
        if let loop = config.loopConfig, loop.isVarloop { throw ModelLoadError.unsupported("varloop") }
        self.config = config
        model = try TextModel(config, loader: loader)
        lmHead = try loader.linear("lm_head")
        let caches = model.layers.compactMap { $0.moe.cache }
        profile = caches.isEmpty ? nil : StreamProfile()
        for c in caches { c.profile = profile }
    }

    /// Streaming time and reads, shared by every layer's cache (nil when experts are not streamed).
    let profile: StreamProfile?

    /// `expertSlots`: stream experts through that many slots per layer instead of handing MLX the mapped tensors.
    public static func load(config: InklingModelConfig, weights: WeightSource, expertSlots: Int) throws -> Inkling2LanguageModel {
        try load(config: config, weights: weights, slotPlan: Array(repeating: expertSlots, count: config.text.numHiddenLayers))
    }

    /// `slotPlan`: expert slots for each layer (nil = hand MLX the whole expert tensors).
    public static func load(config: InklingModelConfig, weights: WeightSource, slotPlan: [Int]? = nil) throws -> Inkling2LanguageModel {
        var loader = WeightLoader(source: weights, quant: config.quantization)
        loader.expertSlots = slotPlan
        return try Inkling2LanguageModel(config: config.text, loader: loader)
    }

    public static func load(manifest: ModelManifest, weights: WeightSource) throws -> Inkling2LanguageModel {
        let data = try Data(contentsOf: manifest.folder.appending(path: "config.json"))
        return try load(config: InklingModelConfig.decode(data), weights: weights)
    }

    /// Benchmark only: see `SparseMoE.ignoreRouting`.
    var ignoreRouting: Bool {
        get { model.layers.first?.moe.ignoreRouting ?? false }
        set { for l in model.layers { l.moe.ignoreRouting = newValue } }
    }

    /// One per MoE layer when experts are streamed.
    var expertCaches: [ExpertCache] { model.layers.compactMap { $0.moe.cache } }

    /// Smart expert picks (`SparseMoE.smartRoute`) for decode steps and checks.
    var smartRouting: Bool {
        get { model.layers.first?.moe.smartRouting ?? false }
        set { for l in model.layers { l.moe.smartRouting = newValue } }
    }
    var smartKeepTop: Int {
        get { model.layers.first?.moe.smartKeepTop ?? 3 }
        set { for l in model.layers { l.moe.smartKeepTop = newValue } }
    }

    /// Expert use counts per streamed layer, saved between launches.
    struct HeatFile: Codable, Equatable {
        var identity: String
        var layers: [[Int]]
    }

    func heat(identity: String) -> HeatFile { HeatFile(identity: identity, layers: expertCaches.map { $0.heat() }) }

    /// Reads each layer's most-used experts (per `file`) into its slots in the background; false when it does not fit.
    @discardableResult
    func warm(from file: HeatFile, identity: String) -> Bool {
        let caches = expertCaches
        guard file.identity == identity, file.layers.count == caches.count else { return false }
        for (cache, uses) in zip(caches, file.layers) { cache.warm(uses: uses) }
        return true
    }

    /// Turbo: expert picks replaced by a ready expert, and experts read in after a token (totals).
    private(set) var turboSkipped = 0, turboLoaded = 0, turboPicks = 0, turboRedone = 0

    /// Turbo: [largest, total] share of a visit's routing weight swapped this token (nil: no turbo visit ran).
    func turboMissed() -> MLXArray? {
        let all = model.layers.flatMap(\.moe.turboMisses)
        guard !all.isEmpty else { return nil }
        let shares = concatenated(all)
        return stacked([shares.max(), shares.sum()])
    }

    /// Turbo: the token just run is being redone exact (its routing still counts toward reads).
    func turboWillRedo() {
        turboRedone += 1
        turboBoundary(tables: false)
    }

    /// Turbo: set how many experts run per visit during turbo steps (nil = full topK).
    func setTurboRunK(_ k: Int?) {
        for l in model.layers { l.moe.turboRunK = k }
    }

    /// Turbo: layer-aware expert count — `slidingK` on sliding layers (20/24) and `globalK` on global layers (5, 11, 17, 23).
    func setTurboRunK(sliding slidingK: Int, global globalK: Int) {
        for (i, l) in model.layers.enumerated() {
            l.moe.turboRunK = config.isSliding(i) ? slidingK : globalK
        }
    }

    /// Turbo, between tokens (no GPU work in flight): reads the last token's routing, counts uses, starts reading the
    /// experts it missed, then gives every streamed layer its table for the next token.
    func turboBoundary(tables: Bool = true) {
        let moes = model.layers.map(\.moe).filter { $0.cache != nil }
        var slices: [(moe: SparseMoE, entries: [(wantedLen: Int, usedLen: Int)])] = []
        var flatArrays: [MLXArray] = []
        for moe in moes {
            if !moe.turboRoutes.isEmpty {
                var entries: [(Int, Int)] = []
                for r in moe.turboRoutes {
                    let w = r.wanted.reshaped([-1]).asType(.uint32)
                    let u = r.used.reshaped([-1]).asType(.uint32)
                    entries.append((w.size, u.size))
                    flatArrays.append(w)
                    flatArrays.append(u)
                }
                slices.append((moe, entries))
            }
            moe.turboRoutes = []
            moe.turboMisses = []
        }
        let allValues: [UInt32]
        if !flatArrays.isEmpty {
            let packed = concatenated(flatArrays, axis: 0)
            eval(packed)
            allValues = packed.asArray(UInt32.self)
        } else {
            allValues = []
        }
        var cursor = 0
        var byMoe: [ObjectIdentifier: (wanted: [Int], used: [Int])] = [:]
        for (moe, entries) in slices {
            var wanted: [Int] = [], used: [Int] = []
            for (wl, ul) in entries {
                for j in 0..<wl { wanted.append(Int(allValues[cursor + j])) }
                cursor += wl
                for j in 0..<ul { used.append(Int(allValues[cursor + j])) }
                cursor += ul
            }
            byMoe[ObjectIdentifier(moe)] = (wanted, used)
        }
        for moe in moes {
            guard let cache = moe.cache else { continue }
            if let pair = byMoe[ObjectIdentifier(moe)], !pair.wanted.isEmpty {
                cache.touch(wanted: pair.wanted, used: pair.used)
                turboPicks += pair.wanted.count
                let ran = Set(pair.used)
                let missed = pair.wanted.filter { !ran.contains($0) }
                turboSkipped += missed.count
                if !missed.isEmpty {
                    let distinct = Array(Set(missed))
                    turboLoaded += distinct.count
                    cache.readIn(distinct, keepReady: moe.topK)
                }
            }
            if tables {
                let (slots, ready) = cache.turboTable()
                moe.turboTable = (MLXArray(slots), MLXArray(ready))
            } else {
                moe.turboTable = nil
            }
        }
    }

    /// Back to exact routing (prompt chunks): drops the tables and pending routes.
    func turboReset() {
        for l in model.layers {
            l.moe.turboTable = nil
            l.moe.turboRoutes = []
            l.moe.turboMisses = []
        }
    }

    /// Waits for turbo's background reads (tests).
    func finishTurboLoads() { for c in expertCaches { c.waitForLoads() } }

    /// One cache per layer visit (48 for Inkling 2 Mini).
    public func makeCache() -> [LayerVisitCache] {
        config.layerVisits.map { InklingVisitCache(window: config.isSliding($0) ? config.slidingWindowSize : nil) }
    }

    /// Logits [B, L, outputVocabSize] (FP32, softcapped) for token ids [B, L]; advances `cache`.
    public func callAsFunction(_ tokens: MLXArray, cache: [LayerVisitCache]?) -> MLXArray {
        callAsFunction(tokens, cache: cache, fast: false)
    }

    /// `fast`: single-token steps use the fused MoE kernels. `compiled`: and run each layer's pure parts compiled
    /// (fused elementwise kernels: far fewer GPU dispatches per token).
    public func lastLogits(_ tokens: MLXArray, cache: [LayerVisitCache]?) -> MLXArray {
        callAsFunction(tokens, cache: cache, fast: false, lastOnly: true)[0, -1]
    }

    /// `lastOnly`: the LM head runs on the last position only (logits [B, 1, V]).
    public func callAsFunction(_ tokens: MLXArray, cache: [LayerVisitCache]?, fast: Bool, compiled: Bool = false,
                               lastOnly: Bool = false) -> MLXArray {
        var h = model(tokens, cache: cache, fast: fast, compiled: compiled)
        if lastOnly, h.dim(1) > 1 { h = h[0..., (h.dim(1) - 1)..., 0...] }
        // Round through the embedding dtype like the reference, then project in FP32.
        let normed = Ops.rmsNorm(h, weight: model.norm, eps: config.rmsNormEps)
            .asType(model.embedNorm.dtype).asType(.float32)
        var logits = lmHead(normed)
        let cap = config.finalLogitSoftcapping
        if cap > 0 { logits = tanh(logits / cap) * cap }
        return logits[.ellipsis, ..<config.outputVocabSize]
    }
}
