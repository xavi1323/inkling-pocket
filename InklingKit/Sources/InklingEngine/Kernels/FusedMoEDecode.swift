import MLX

/// Fused MoE for single tokens and small speculative batches (L <= 16): gather + affine dequant + gate/up +
/// softcapped SwiGLU + down + weighted sum (E6).
/// On an Apple GPU this is two Metal kernels (the down projection needs every intermediate row first, and Metal has
/// no grid-wide barrier); elsewhere it is a dequantize + matmul composition that never calls `gatherQuantizedMM`.
final class FusedMoEDecode {
    let gate, up, down: QLinear
    let gateCap, upCap: Float

    /// Softcaps as one array, made once (not copied to the GPU every step).
    private lazy var caps = MLXArray([gateCap, upCap])

    init(gate: QLinear, up: QLinear, down: QLinear, gateCap: Float, upCap: Float) {
        self.gate = gate; self.up = up; self.down = down
        self.gateCap = gateCap; self.upCap = upCap
    }

    /// x [D] or [B, L, D], expert ids [k] or [B, L, k], route weights [k] or [B, L, k] (FP32) → [L * D] in x's dtype.
    func callAsFunction(x: MLXArray, expertIDs: MLXArray, weights: MLXArray) -> MLXArray {
        let d = down.weight.dim(1)
        let k = expertIDs.dim(-1)
        let l = x.size / d
        let xf = x.reshaped([-1])
        let ids = expertIDs.reshaped([-1]).asType(.int32)
        let w = weights.reshaped([-1]).asType(.float32)
        if kernelSupported, Device.defaultDevice().deviceType == .gpu { return kernel(xf, ids, w, tokens: l, k: k) }
        return fallback(xf, ids, w, tokens: l, k: k)
    }

    /// Shapes the kernels handle: quantized with biases, 8-aligned dims and groups, ≤ 8 bits.
    var kernelSupported: Bool {
        #if canImport(Metal)
        let all = [gate, up, down]
        guard all.allSatisfy({ $0.scales != nil && $0.biases != nil && $0.bits <= 8 && $0.groupSize % 8 == 0 }) else { return false }
        let d = down.weight.dim(1), i = gate.weight.dim(1)
        return d % 8 == 0 && i % 8 == 0
        #else
        return false
        #endif
    }

    func kernel(_ x: MLXArray, _ ids: MLXArray, _ w: MLXArray, tokens l: Int = 1, k: Int? = nil) -> MLXArray {
        let k = k ?? (ids.dim(0) / max(l, 1))
        let config = KernelTuning.shared.moe
        return downStep(gateUpStep(x, ids, config.gateUp, tokens: l, k: k), ids, w, config.down, tokens: l, k: k)
    }

    /// The gate/up kernel with `launch`: [L * K * I] activations.
    func gateUpStep(_ x: MLXArray, _ ids: MLXArray, _ launch: KernelTuning.Launch, tokens l: Int = 1, k: Int? = nil) -> MLXArray {
        #if canImport(Metal)
        let d = down.weight.dim(1), i = gate.weight.dim(1)
        let k = k ?? (ids.dim(0) / max(l, 1))
        let v = supportsVector32(inputs: d, bits: [gate.bits, up.bits], groups: [gate.groupSize, up.groupSize]) ? 32 : 8
        let nr = i % 4 == 0 ? 4 : 1
        return Self.gateUpKernel(
            [x, ids, gate.weight, gate.scales!, gate.biases!, up.weight, up.scales!, up.biases!, caps],
            template: [("T", x.dtype), ("D", d), ("I", i), ("K", k), ("GB", gate.bits), ("GG", gate.groupSize),
                       ("UB", up.bits), ("UG", up.groupSize), ("V", v), ("NR", nr)],
            grid: (32 * (i / nr), l * k, 1), threadGroup: (launch.threads, 1, 1),
            outputShapes: [[l * k * i]], outputDTypes: [x.dtype])[0]
        #else
        fatalError("Metal kernels need an Apple GPU")
        #endif
    }

    /// The down kernel with `launch`: [L * D] weighted sum over the k experts per token.
    func downStep(_ h: MLXArray, _ ids: MLXArray, _ w: MLXArray, _ launch: KernelTuning.Launch, tokens l: Int = 1, k: Int? = nil) -> MLXArray {
        #if canImport(Metal)
        let d = down.weight.dim(1), i = gate.weight.dim(1)
        let k = k ?? (ids.dim(0) / max(l, 1))
        let v = supportsVector32(inputs: i, bits: [down.bits], groups: [down.groupSize]) ? 32 : 8
        let nr = d % 4 == 0 ? 4 : 1
        return Self.downKernel(
            [h, ids, w, down.weight, down.scales!, down.biases!],
            template: [("T", h.dtype), ("D", d), ("I", i), ("K", k), ("DB", down.bits), ("DG", down.groupSize), ("V", v), ("NR", nr)],
            grid: (32 * (d / nr), l, 1), threadGroup: (launch.threads, 1, 1),
            outputShapes: [[l * d]], outputDTypes: [h.dtype])[0]
        #else
        fatalError("Metal kernels need an Apple GPU")
        #endif
    }

    /// Vectorized 32-value loads support 2-, 3-, 4-, and 8-bit rows (including mixed gate/up widths) when inputs
    /// and group sizes are multiples of 32 and each row starts on the required alignment (8 bytes for 2-bit,
    /// 4 bytes for 3-bit, 16 bytes for 4/8-bit).
    func supportsVector32(inputs: Int, bits: [Int], groups: [Int]) -> Bool {
        guard inputs % 32 == 0, groups.allSatisfy({ $0 >= 32 && $0 % 32 == 0 }) else { return false }
        return bits.allSatisfy { b in
            guard b == 2 || b == 3 || b == 4 || b == 8 else { return false }
            let rowBytes = inputs * b / 8
            let align = b == 3 ? 4 : (b == 2 ? 8 : 16)
            return rowBytes % align == 0
        }
    }

    /// Kept for `KernelTuning` compatibility.
    func supports(_ values: Int, inputs: Int, bits: [Int]) -> Bool {
        guard values > 8 else { return true }
        return supportsVector32(inputs: inputs, bits: bits, groups: [32])
    }

    #if canImport(Metal)
    static let gateUpKernel = MLXFast.metalKernel(
        name: "inkling_moe_gate_up", inputNames: ["x", "ids", "gw", "gs", "gbias", "uw", "us", "ubias", "caps"],
        outputNames: ["h"], source: FusedMoESource.gateUp)
    static let downKernel = MLXFast.metalKernel(
        name: "inkling_moe_down", inputNames: ["h", "ids", "rw", "dw", "ds", "dbias"],
        outputNames: ["out"], source: FusedMoESource.down)
    #endif

    /// Same maths with stock ops: dequantize only the routed experts' rows in FP32, plain matmuls, and round to x's
    /// dtype at the same points as `gather_qmm` (each projection's output).
    func fallback(_ x: MLXArray, _ ids: MLXArray, _ w: MLXArray, tokens l: Int = 1, k: Int? = nil) -> MLXArray {
        let d = down.weight.dim(1)
        let k = k ?? (ids.dim(0) / max(l, 1))
        let x2 = x.reshaped([l, d]), ids2 = ids.reshaped([l, k]), w2 = w.reshaped([l, k])
        var outs: [MLXArray] = []
        for t in 0..<l {
            let xt = x2[t], idt = ids2[t], wt = w2[t]
            func rows(_ l: QLinear) -> MLXArray {
                let q = take(l.weight, idt, axis: 0)
                guard let scales = l.scales else { return q.asType(.float32) }
                return dequantized(q, scales: take(scales, idt, axis: 0).asType(.float32),
                                   biases: l.biases.map { take($0, idt, axis: 0).asType(.float32) },
                                   groupSize: l.groupSize, bits: l.bits)
            }
            func project(_ l: QLinear, _ v: MLXArray) -> MLXArray {
                let input = (v.ndim == 1 ? broadcast(v, to: [k, v.dim(0)]) : v).asType(.float32)
                return matmul(rows(l), input.expandedDimensions(axis: -1)).squeezed(axis: -1).asType(x.dtype)
            }
            let g = project(gate, xt).asType(.float32), u = project(up, xt).asType(.float32)
            let h = (tanh(g / gateCap) * gateCap * sigmoid(g) * tanh(u / upCap) * upCap).asType(x.dtype)
            let out = project(down, h)
            outs.append((out.asType(.float32) * wt.expandedDimensions(axis: -1)).sum(axis: 0).asType(x.dtype))
        }
        return l == 1 ? outs[0] : concatenated(outs, axis: 0)
    }
}
