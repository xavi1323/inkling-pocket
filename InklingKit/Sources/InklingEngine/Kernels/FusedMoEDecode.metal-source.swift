// Metal sources for the fused MoE (fast path, single token and small speculative batches L <= 16).
// Affine-quantized rows are a little-endian bit stream: value j sits at bits [j*BITS, j*BITS+BITS),
// for every width 2–8, so 8 values always fill exactly BITS bytes, and 32 values fill 4*BITS bytes.

enum FusedMoESource {
    /// One simdgroup per (token * K + k, intermediate row): gate and up dot products, then softcapped SwiGLU.
    /// Grid (32*I, L*K, 1). Template: T, D, I, K, GB, GG, UB, UG, V (32 for vectorized 2/3/4/8-bit rows, else 8).
    static let gateUp = """
        uint gid = thread_position_in_grid.x;
        uint r = gid / 32, lane = gid % 32;
        uint tk = thread_position_in_grid.y;
        uint t = tk / (uint)K;
        if (r >= (uint)I) return;
        size_t row = (size_t)ids[tk] * I + r;
        const device T* xt = x + (size_t)t * D;
        const device uint8_t* gp = (const device uint8_t*)gw + row * (D * GB / 8);
        const device uint8_t* up = (const device uint8_t*)uw + row * (D * UB / 8);
        size_t gsb = row * (D / GG), usb = row * (D / UG);
        float ga = 0.0f, ua = 0.0f;
        if (V == 32 && (GB == 2 || GB == 3 || GB == 4 || GB == 8) && (UB == 2 || UB == 3 || UB == 4 || UB == 8) && GG >= 32 && UG >= 32) {
            for (uint c = lane; c < (uint)(D / 32); c += 32) {
                uint gw_w[8], uw_w[8];
                if (GB == 2) {
                    uint2 v = *(const device uint2*)((const device uint*)gp + c * 2);
                    gw_w[0] = v.x; gw_w[1] = v.y;
                } else if (GB == 3) {
                    const device uint* p32 = (const device uint*)gp + c * 3;
                    gw_w[0] = p32[0]; gw_w[1] = p32[1]; gw_w[2] = p32[2];
                } else if (GB == 4) {
                    uint4 v = *(const device uint4*)((const device uint*)gp + c * 4);
                    gw_w[0] = v.x; gw_w[1] = v.y; gw_w[2] = v.z; gw_w[3] = v.w;
                } else {
                    const device uint4* p4 = (const device uint4*)gp + c * 2;
                    uint4 a = p4[0], b = p4[1];
                    gw_w[0] = a.x; gw_w[1] = a.y; gw_w[2] = a.z; gw_w[3] = a.w;
                    gw_w[4] = b.x; gw_w[5] = b.y; gw_w[6] = b.z; gw_w[7] = b.w;
                }
                if (UB == 2) {
                    uint2 v = *(const device uint2*)((const device uint*)up + c * 2);
                    uw_w[0] = v.x; uw_w[1] = v.y;
                } else if (UB == 3) {
                    const device uint* p32 = (const device uint*)up + c * 3;
                    uw_w[0] = p32[0]; uw_w[1] = p32[1]; uw_w[2] = p32[2];
                } else if (UB == 4) {
                    uint4 v = *(const device uint4*)((const device uint*)up + c * 4);
                    uw_w[0] = v.x; uw_w[1] = v.y; uw_w[2] = v.z; uw_w[3] = v.w;
                } else {
                    const device uint4* p4 = (const device uint4*)up + c * 2;
                    uint4 a = p4[0], b = p4[1];
                    uw_w[0] = a.x; uw_w[1] = a.y; uw_w[2] = a.z; uw_w[3] = a.w;
                    uw_w[4] = b.x; uw_w[5] = b.y; uw_w[6] = b.z; uw_w[7] = b.w;
                }
                float xs = 0.0f, gq = 0.0f, uq = 0.0f;
                const device T* xc = xt + c * 32;
                for (int j = 0; j < 32; ++j) {
                    float xv = float(xc[j]);
                    xs += xv;
                    uint gval, uval;
                    if (GB == 2) {
                        gval = (gw_w[j >> 4] >> ((j & 15) * 2)) & 3u;
                    } else if (GB == 3) {
                        uint bit = uint(j) * 3u;
                        uint wi = bit >> 5, sh = bit & 31u;
                        gval = (sh <= 29u ? (gw_w[wi] >> sh) : ((gw_w[wi] >> sh) | (gw_w[wi + 1] << (32u - sh)))) & 7u;
                    } else if (GB == 4) {
                        gval = (gw_w[j >> 3] >> ((j & 7) * 4)) & 15u;
                    } else {
                        gval = (gw_w[j >> 2] >> ((j & 3) * 8)) & 255u;
                    }
                    if (UB == 2) {
                        uval = (uw_w[j >> 4] >> ((j & 15) * 2)) & 3u;
                    } else if (UB == 3) {
                        uint bit = uint(j) * 3u;
                        uint wi = bit >> 5, sh = bit & 31u;
                        uval = (sh <= 29u ? (uw_w[wi] >> sh) : ((uw_w[wi] >> sh) | (uw_w[wi + 1] << (32u - sh)))) & 7u;
                    } else if (UB == 4) {
                        uval = (uw_w[j >> 3] >> ((j & 7) * 4)) & 15u;
                    } else {
                        uval = (uw_w[j >> 2] >> ((j & 3) * 8)) & 255u;
                    }
                    gq += float(gval) * xv;
                    uq += float(uval) * xv;
                }
                uint g = (c * 32) / GG, u = (c * 32) / UG;
                ga += float(gs[gsb + g]) * gq + float(gbias[gsb + g]) * xs;
                ua += float(us[usb + u]) * uq + float(ubias[usb + u]) * xs;
            }
        } else
        for (uint c = lane; c < (uint)(D / 8); c += 32) {
            float xv[8]; float xs = 0.0f;
            for (int j = 0; j < 8; ++j) { xv[j] = float(xt[c * 8 + j]); xs += xv[j]; }
            ulong gv = 0, uv = 0;
            if (GB == 4) gv = ulong(*(const device uint*)(gp + c * 4));
            else if (GB == 8) gv = *(const device ulong*)(gp + c * 8);
            else for (int b = 0; b < GB; ++b) gv |= ulong(gp[c * GB + b]) << (8 * b);
            if (UB == 4) uv = ulong(*(const device uint*)(up + c * 4));
            else if (UB == 8) uv = *(const device ulong*)(up + c * 8);
            else for (int b = 0; b < UB; ++b) uv |= ulong(up[c * UB + b]) << (8 * b);
            float gq = 0.0f, uq = 0.0f;
            for (int j = 0; j < 8; ++j) {
                gq += float((gv >> (j * GB)) & ((1ul << GB) - 1)) * xv[j];
                uq += float((uv >> (j * UB)) & ((1ul << UB) - 1)) * xv[j];
            }
            uint g = (c * 8) / GG, u = (c * 8) / UG;
            ga += float(gs[gsb + g]) * gq + float(gbias[gsb + g]) * xs;
            ua += float(us[usb + u]) * uq + float(ubias[usb + u]) * xs;
        }
        ga = simd_sum(ga);
        ua = simd_sum(ua);
        if (lane == 0) {
            float g = float(T(ga)), u = float(T(ua));
            float gc = caps[0], uc = caps[1];
            float a = precise::tanh(g / gc) * gc * (1.0f / (1.0f + precise::exp(-g))) * precise::tanh(u / uc) * uc;
            h[tk * I + r] = T(a);
        }
        """

    /// One simdgroup per (token, output row): down dot product for each routed expert, weighted sum in FP32.
    /// Grid (32*D, L, 1). Template: T, D, I, K, DB, DG, V (32 for vectorized 2/3/4/8-bit rows, else 8).
    static let down = """
        uint gid = thread_position_in_grid.x;
        uint r = gid / 32, lane = gid % 32;
        uint t = thread_position_in_grid.y;
        if (r >= (uint)D) return;
        float total = 0.0f;
        uint baseK = t * (uint)K;
        for (int k = 0; k < K; ++k) {
            uint tk = baseK + uint(k);
            size_t row = (size_t)ids[tk] * D + r;
            const device uint8_t* p = (const device uint8_t*)dw + row * (I * DB / 8);
            const device T* ht = h + (size_t)tk * I;
            size_t sb = row * (I / DG);
            float acc = 0.0f;
            if (V == 32 && (DB == 2 || DB == 3 || DB == 4 || DB == 8) && DG >= 32) {
                for (uint c = lane; c < (uint)(I / 32); c += 32) {
                    uint w[8];
                    if (DB == 2) {
                        uint2 v = *(const device uint2*)((const device uint*)p + c * 2);
                        w[0] = v.x; w[1] = v.y;
                    } else if (DB == 3) {
                        const device uint* p32 = (const device uint*)p + c * 3;
                        w[0] = p32[0]; w[1] = p32[1]; w[2] = p32[2];
                    } else if (DB == 4) {
                        uint4 v = *(const device uint4*)((const device uint*)p + c * 4);
                        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
                    } else {
                        const device uint4* p4 = (const device uint4*)p + c * 2;
                        uint4 a = p4[0], b = p4[1];
                        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
                        w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
                    }
                    float hs = 0.0f, q = 0.0f;
                    const device T* hc = ht + c * 32;
                    for (int j = 0; j < 32; ++j) {
                        float hv = float(hc[j]);
                        hs += hv;
                        uint val;
                        if (DB == 2) {
                            val = (w[j >> 4] >> ((j & 15) * 2)) & 3u;
                        } else if (DB == 3) {
                            uint bit = uint(j) * 3u;
                            uint wi = bit >> 5, sh = bit & 31u;
                            val = (sh <= 29u ? (w[wi] >> sh) : ((w[wi] >> sh) | (w[wi + 1] << (32u - sh)))) & 7u;
                        } else if (DB == 4) {
                            val = (w[j >> 3] >> ((j & 7) * 4)) & 15u;
                        } else {
                            val = (w[j >> 2] >> ((j & 3) * 8)) & 255u;
                        }
                        q += float(val) * hv;
                    }
                    uint g = (c * 32) / DG;
                    acc += float(ds[sb + g]) * q + float(dbias[sb + g]) * hs;
                }
            } else
            for (uint c = lane; c < (uint)(I / 8); c += 32) {
                float hv[8]; float hs = 0.0f;
                for (int j = 0; j < 8; ++j) { hv[j] = float(ht[c * 8 + j]); hs += hv[j]; }
                ulong v = 0;
                if (DB == 4) v = ulong(*(const device uint*)(p + c * 4));
                else if (DB == 8) v = *(const device ulong*)(p + c * 8);
                else for (int b = 0; b < DB; ++b) v |= ulong(p[c * DB + b]) << (8 * b);
                float q = 0.0f;
                for (int j = 0; j < 8; ++j) q += float((v >> (j * DB)) & ((1ul << DB) - 1)) * hv[j];
                uint g = (c * 8) / DG;
                acc += float(ds[sb + g]) * q + float(dbias[sb + g]) * hs;
            }
            acc = simd_sum(acc);
            total += float(T(acc)) * rw[tk];
        }
        if (lane == 0) out[(size_t)t * D + r] = T(total);
        """
}
