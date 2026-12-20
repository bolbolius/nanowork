// work_1 compression: one work-item per nonce. Round-0 column Gs 1..3 depend
// only on the root, so p0..p11 carry those 12 outputs from the host.

#define WORK_IV0 0x6a09e667f2bdc900UL
#define WORK_IV4 0x510e527fade682f9UL
#define WORK_IV6 0xe07c265404be4294UL
#define IV0 0x6a09e667f3bcc908UL
#define IV1 0xbb67ae8584caa73bUL
#define IV2 0x3c6ef372fe94f82bUL
#define IV3 0xa54ff53a5f1d36f1UL
#define IV4 0x510e527fade682d1UL
#define IV5 0x9b05688c2b3e6c1fUL
#define IV6 0x1f83d9abfb41bd6bUL
#define IV7 0x5be0cd19137e2179UL

static inline ulong rotr64(ulong x, uint n)
{
    return rotate(x, (ulong)(64 - n));
}

#define G_BOTH(va, vb, vc, vd, mx, my) do { \
    va += vb + (mx); \
    vd = rotr64(vd ^ va, 32); \
    vc += vd; \
    vb = rotr64(vb ^ vc, 24); \
    va += vb + (my); \
    vd = rotr64(vd ^ va, 16); \
    vc += vd; \
    vb = rotr64(vb ^ vc, 63); \
} while (0)

#define G_MX(va, vb, vc, vd, mx) do { \
    va += vb + (mx); \
    vd = rotr64(vd ^ va, 32); \
    vc += vd; \
    vb = rotr64(vb ^ vc, 24); \
    va += vb; \
    vd = rotr64(vd ^ va, 16); \
    vc += vd; \
    vb = rotr64(vb ^ vc, 63); \
} while (0)

#define G_MY(va, vb, vc, vd, my) do { \
    va += vb; \
    vd = rotr64(vd ^ va, 32); \
    vc += vd; \
    vb = rotr64(vb ^ vc, 24); \
    va += vb + (my); \
    vd = rotr64(vd ^ va, 16); \
    vc += vd; \
    vb = rotr64(vb ^ vc, 63); \
} while (0)

#define G_NONE(va, vb, vc, vd) do { \
    va += vb; \
    vd = rotr64(vd ^ va, 32); \
    vc += vd; \
    vb = rotr64(vb ^ vc, 24); \
    va += vb; \
    vd = rotr64(vd ^ va, 16); \
    vc += vd; \
    vb = rotr64(vb ^ vc, 63); \
} while (0)

static inline void nano_work_impl(__global ulong *result,
                                  const ulong r0, const ulong r1, const ulong r2, const ulong r3,
                                  const ulong difficulty, const ulong base,
                                  const ulong p0, const ulong p1, const ulong p2, const ulong p3,
                                  const ulong p4, const ulong p5, const ulong p6, const ulong p7,
                                  const ulong p8, const ulong p9, const ulong p10, const ulong p11)
{
    const ulong nonce = base + get_global_id(0);
    ulong v0 = WORK_IV0, v1 = p0, v2 = p4, v3 = p8;
    ulong v4 = IV4, v5 = p1, v6 = p5, v7 = p9;
    ulong v8 = IV0, v9 = p2, v10 = p6, v11 = p10;
    ulong v12 = WORK_IV4, v13 = p3, v14 = p7, v15 = p11;
    G_BOTH(v0, v4, v8, v12, nonce, r0);
    // round 0 diagonals (all message words are zero)
    G_NONE(v0, v5, v10, v15);
    G_NONE(v1, v6, v11, v12);
    G_NONE(v2, v7, v8, v13);
    G_NONE(v3, v4, v9, v14);
    // round 2
    G_NONE(v0, v4, v8, v12);
    G_MX(v1, v5, v9, v13, r3);
    G_NONE(v2, v6, v10, v14);
    G_NONE(v3, v7, v11, v15);
    G_MX(v0, v5, v10, v15, r0);
    G_BOTH(v1, v6, v11, v12, nonce, r1);
    G_NONE(v2, v7, v8, v13);
    G_MY(v3, v4, v9, v14, r2);
    // round 3
    G_NONE(v0, v4, v8, v12);
    G_MY(v1, v5, v9, v13, nonce);
    G_MY(v2, v6, v10, v14, r1);
    G_NONE(v3, v7, v11, v15);
    G_NONE(v0, v5, v10, v15);
    G_MX(v1, v6, v11, v12, r2);
    G_MY(v2, v7, v8, v13, r0);
    G_MY(v3, v4, v9, v14, r3);
    // round 4
    G_NONE(v0, v4, v8, v12);
    G_BOTH(v1, v5, v9, v13, r2, r0);
    G_NONE(v2, v6, v10, v14);
    G_NONE(v3, v7, v11, v15);
    G_MX(v0, v5, v10, v15, r1);
    G_NONE(v1, v6, v11, v12);
    G_BOTH(v2, v7, v8, v13, r3, nonce);
    G_NONE(v3, v4, v9, v14);
    // round 5
    G_MY(v0, v4, v8, v12, nonce);
    G_NONE(v1, v5, v9, v13);
    G_BOTH(v2, v6, v10, v14, r1, r3);
    G_NONE(v3, v7, v11, v15);
    G_MY(v0, v5, v10, v15, r0);
    G_NONE(v1, v6, v11, v12);
    G_NONE(v2, v7, v8, v13);
    G_MX(v3, v4, v9, v14, r2);
    // round 6
    G_MX(v0, v4, v8, v12, r1);
    G_NONE(v1, v5, v9, v13);
    G_MX(v2, v6, v10, v14, nonce);
    G_MY(v3, v7, v11, v15, r2);
    G_MX(v0, v5, v10, v15, r3);
    G_NONE(v1, v6, v11, v12);
    G_NONE(v2, v7, v8, v13);
    G_MX(v3, v4, v9, v14, r0);
    // round 7
    G_NONE(v0, v4, v8, v12);
    G_MX(v1, v5, v9, v13, r0);
    G_NONE(v2, v6, v10, v14);
    G_MX(v3, v7, v11, v15, r3);
    G_MX(v0, v5, v10, v15, nonce);
    G_MY(v1, v6, v11, v12, r2);
    G_MY(v2, v7, v8, v13, r1);
    G_NONE(v3, v4, v9, v14);
    // round 8
    G_NONE(v0, v4, v8, v12);
    G_NONE(v1, v5, v9, v13);
    G_MY(v2, v6, v10, v14, r0);
    G_MX(v3, v7, v11, v15, r2);
    G_MY(v0, v5, v10, v15, nonce);
    G_MY(v1, v6, v11, v12, r3);
    G_NONE(v2, v7, v8, v13);
    G_MX(v3, v4, v9, v14, r1);
    // round 9
    G_NONE(v0, v4, v8, v12);
    G_NONE(v1, v5, v9, v13);
    G_MY(v2, v6, v10, v14, r2);
    G_MX(v3, v7, v11, v15, nonce);
    G_MY(v0, v5, v10, v15, r1);
    G_NONE(v1, v6, v11, v12);
    G_BOTH(v2, v7, v8, v13, r0, r3);
    G_NONE(v3, v4, v9, v14);
    // round 10
    G_MY(v0, v4, v8, v12, r1);
    G_MY(v1, v5, v9, v13, r3);
    G_NONE(v2, v6, v10, v14);
    G_MX(v3, v7, v11, v15, r0);
    G_NONE(v0, v5, v10, v15);
    G_NONE(v1, v6, v11, v12);
    G_MX(v2, v7, v8, v13, r2);
    G_MY(v3, v4, v9, v14, nonce);
    // round 11
    G_BOTH(v0, v4, v8, v12, nonce, r0);
    G_BOTH(v1, v5, v9, v13, r1, r2);
    G_MX(v2, v6, v10, v14, r3);
    G_NONE(v3, v7, v11, v15);
    G_NONE(v0, v5, v10, v15);
    G_NONE(v1, v6, v11, v12);
    G_NONE(v2, v7, v8, v13);
    G_NONE(v3, v4, v9, v14);
    // round 12
    G_NONE(v0, v4, v8, v12);
    G_MX(v1, v5, v9, v13, r3);
    G_NONE(v2, v6, v10, v14);
    G_NONE(v3, v7, v11, v15);
    G_MX(v0, v5, v10, v15, r0);
    G_NONE(v2, v7, v8, v13);

    const ulong value = WORK_IV0 ^ v0 ^ v8;
    if (value >= difficulty) {
        if (atomic_cmpxchg((volatile __global uint *)result, 0u, 1u) == 0u) {
            result[1] = nonce;
            result[2] = value;
        }
    }
}

__kernel void nano_work(__global ulong *result,
                        const ulong r0, const ulong r1, const ulong r2, const ulong r3,
                        const ulong difficulty, const ulong base,
                        const ulong p0, const ulong p1, const ulong p2, const ulong p3,
                        const ulong p4, const ulong p5, const ulong p6, const ulong p7,
                        const ulong p8, const ulong p9, const ulong p10, const ulong p11)
{
    nano_work_impl(result, r0, r1, r2, r3, difficulty, base,
                   p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11);
}

__kernel void nano_work_checked(__global ulong *result,
                                const ulong r0, const ulong r1, const ulong r2, const ulong r3,
                                const ulong difficulty, const ulong base,
                                const ulong p0, const ulong p1, const ulong p2, const ulong p3,
                                const ulong p4, const ulong p5, const ulong p6, const ulong p7,
                                const ulong p8, const ulong p9, const ulong p10, const ulong p11)
{
    if (((volatile __global uint *)result)[0] != 0)
        return;
    nano_work_impl(result, r0, r1, r2, r3, difficulty, base,
                   p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11);
}
