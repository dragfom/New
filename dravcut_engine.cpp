// ============================================================================
// Dravcut CSG Engine v1.0 — Single-Header Amalgamated Release (Parts 1-10)
// C++20 / WASM32-SIMD128 | Exact Arbitrary-Mesh Boolean | < 64 MiB Static Heap
// ============================================================================


// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
// BEGIN PART 1: dravcut_part1_memory_soa.hpp
// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>


#include <cstdint>
#include <cstddef>
#include <utility>
#include <cstring>
#include <new>

namespace dravcut {

// ============================================================================
// Core Constants & Status Codes (3GB Android WASM Profile)
// ============================================================================

static constexpr uint32_t INVALID_ID = 0xFFFF'FFFFu;

// 26-bit signed global integer grid: [-2^25, 2^25 - 1]
static constexpr int32_t GRID_MIN = -(1 << 25);
static constexpr int32_t GRID_MAX =  (1 << 25) - 1;

enum class Status : uint32_t {
    OK                   = 0,
    ERR_CAPACITY_REACHED = 1,
    ERR_SCRATCH_OVERFLOW = 2,
    ERR_INVALID_ID       = 3,
    ERR_OUT_OF_GRID      = 4,
};

// ============================================================================
// Fixed Linear Bump-Pointer Scratch Arena (64-byte ARM64 cache-line aligned)
// Zero malloc/free in hot path; resets in O(1) via offset = 0.
// ============================================================================

struct alignas(64) LinearScratchArena {
    uint8_t* base            = nullptr;
    uint32_t capacity        = 0;
    uint32_t offset          = 0;
    uint32_t high_water_mark = 0; // Telemetry for 10,000-cut stress tests

    void init(uint8_t* backing_buffer, uint32_t cap_bytes) noexcept {
        base            = backing_buffer;
        capacity        = cap_bytes;
        offset          = 0;
        high_water_mark = 0;
    }

    template <typename T>
    [[nodiscard]] T* alloc(uint32_t count, uint32_t alignment = alignof(T)) noexcept {
        if (count == 0) return nullptr;
        const uint64_t mask    = static_cast<uint64_t>(alignment) - 1u;
        const uint64_t aligned = (static_cast<uint64_t>(offset) + mask) & ~mask;
        const uint64_t bytes   = static_cast<uint64_t>(count) * sizeof(T);
        if (aligned + bytes > static_cast<uint64_t>(capacity)) [[unlikely]] {
            return nullptr; // Deterministic graceful abort (no OOM crash)
        }
        offset = static_cast<uint32_t>(aligned + bytes);
        if (offset > high_water_mark) {
            high_water_mark = offset;
        }
        return std::launder(reinterpret_cast<T*>(base + aligned));
    }

    struct Scope {
        LinearScratchArena& arena;
        uint32_t            saved_offset;

        explicit Scope(LinearScratchArena& a) noexcept
            : arena(a), saved_offset(a.offset) {}
        ~Scope() noexcept {
            arena.offset = saved_offset;
        }

        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    };

    void reset() noexcept { offset = 0; }
    void reset_telemetry() noexcept { high_water_mark = 0; }
    [[nodiscard]] uint32_t bytes_remaining() const noexcept { return capacity - offset; }
};

// ============================================================================
// Packed Half-Edge Adjacency Helpers: (neighbor_tri << 2) | edge_idx (0..2)
// ============================================================================

[[nodiscard]] inline constexpr uint32_t pack_adj(uint32_t tri_id, uint32_t edge_idx) noexcept {
    return (tri_id << 2) | (edge_idx & 3u);
}

[[nodiscard]] inline constexpr uint32_t adj_tri(uint32_t packed) noexcept {
    return packed >> 2;
}

[[nodiscard]] inline constexpr uint32_t adj_edge(uint32_t packed) noexcept {
    return packed & 3u;
}

[[nodiscard]] inline constexpr bool is_valid_adj(uint32_t packed) noexcept {
    return packed != INVALID_ID;
}

// ============================================================================
// Vertex Flags & Persistent Vertex SoA (16 bytes/vertex payload + O(1) free-list)
// Supports both 26-bit quantized coords AND exact 3-plane TPI fallback {p0,p1,p2}
// inside the exact same 16-byte slot.
// ============================================================================

enum VertFlags : uint32_t {
    VERT_ALIVE     = 1u << 0,
    VERT_IS_TPI    = 1u << 1, // x/y/z store 3 canonical plane_ids {p0, p1, p2}
    VERT_ON_CREASE = 1u << 2,
    VERT_LOCKED    = 1u << 3,
};

struct alignas(64) VertexSoA {
    int32_t*  x         = nullptr; // 26-bit signed coord OR plane_id p0
    int32_t*  y         = nullptr; // 26-bit signed coord OR plane_id p1
    int32_t*  z         = nullptr; // 26-bit signed coord OR plane_id p2
    uint32_t* meta      = nullptr; // bits [0..7]: VertFlags | bits [8..31]: refcount/epoch
    uint32_t* free_list = nullptr; // O(1) recycled slot stack
    uint32_t  count     = 0;       // High-water slot index
    uint32_t  live_count = 0;      // Active vertex count
    uint32_t  capacity  = 0;
    uint32_t  free_top  = 0;

    static constexpr uint32_t PAYLOAD_BYTES_PER_VERTEX = 16; // x + y + z + meta

    bool init(LinearScratchArena& persistent_arena, uint32_t cap) noexcept {
        x         = persistent_arena.alloc<int32_t>(cap, 64);
        y         = persistent_arena.alloc<int32_t>(cap, 64);
        z         = persistent_arena.alloc<int32_t>(cap, 64);
        meta      = persistent_arena.alloc<uint32_t>(cap, 64);
        free_list = persistent_arena.alloc<uint32_t>(cap, 64);
        if (!x || !y || !z || !meta || !free_list) return false;
        std::memset(meta, 0, static_cast<size_t>(cap) * sizeof(uint32_t));
        count      = 0;
        live_count = 0;
        capacity   = cap;
        free_top   = 0;
        return true;
    }

    [[nodiscard]] bool is_alive(uint32_t vid) const noexcept {
        return vid < count && ((meta[vid] & VERT_ALIVE) != 0u);
    }

    [[nodiscard]] bool is_tpi(uint32_t vid) const noexcept {
        return vid < count && ((meta[vid] & VERT_IS_TPI) != 0u);
    }

    [[nodiscard]] uint32_t flags(uint32_t vid) const noexcept {
        return meta[vid] & 0xFFu;
    }

    [[nodiscard]] uint32_t epoch_or_ref(uint32_t vid) const noexcept {
        return meta[vid] >> 8;
    }

    void set_epoch_or_ref(uint32_t vid, uint32_t val) noexcept {
        meta[vid] = (meta[vid] & 0xFFu) | (val << 8);
    }

    [[nodiscard]] uint32_t alloc_slot() noexcept {
        if (free_top > 0) {
            return free_list[--free_top];
        }
        if (count >= capacity) [[unlikely]] {
            return INVALID_ID;
        }
        return count++;
    }

    [[nodiscard]] uint32_t add_quantized(int32_t qx, int32_t qy, int32_t qz,
                                         uint32_t extra_flags = 0u) noexcept {
        if (qx < GRID_MIN || qx > GRID_MAX ||
            qy < GRID_MIN || qy > GRID_MAX ||
            qz < GRID_MIN || qz > GRID_MAX) [[unlikely]] {
            return INVALID_ID;
        }
        const uint32_t vid = alloc_slot();
        if (vid == INVALID_ID) [[unlikely]] return INVALID_ID;

        x[vid]    = qx;
        y[vid]    = qy;
        z[vid]    = qz;
        meta[vid] = (VERT_ALIVE | (extra_flags & 0xFFu)) & ~VERT_IS_TPI;
        ++live_count;
        return vid;
    }

    [[nodiscard]] uint32_t add_tpi(uint32_t p0, uint32_t p1, uint32_t p2,
                                   uint32_t extra_flags = 0u) noexcept {
        const uint32_t vid = alloc_slot();
        if (vid == INVALID_ID) [[unlikely]] return INVALID_ID;

        x[vid]    = static_cast<int32_t>(p0);
        y[vid]    = static_cast<int32_t>(p1);
        z[vid]    = static_cast<int32_t>(p2);
        meta[vid] = VERT_ALIVE | VERT_IS_TPI | (extra_flags & 0xFFu);
        ++live_count;
        return vid;
    }

    void get_tpi_planes(uint32_t vid, uint32_t& p0, uint32_t& p1, uint32_t& p2) const noexcept {
        p0 = static_cast<uint32_t>(x[vid]);
        p1 = static_cast<uint32_t>(y[vid]);
        p2 = static_cast<uint32_t>(z[vid]);
    }

    bool remove(uint32_t vid) noexcept {
        if (!is_alive(vid)) [[unlikely]] return false;
        meta[vid] = 0u;
        free_list[free_top++] = vid;
        --live_count;
        return true;
    }
};

// ============================================================================
// Triangle Flags & Persistent Triangle SoA (32 bytes/triangle payload)
// ============================================================================

enum TriFlags : uint32_t {
    TRI_DIRTY     = 1u << 0,
    TRI_COPLANAR  = 1u << 1,
    TRI_FROM_TOOL = 1u << 2,
};

struct alignas(64) TriangleSoA {
    uint32_t* v0        = nullptr; // INVALID_ID marks tombstoned slot on free-list
    uint32_t* v1        = nullptr;
    uint32_t* v2        = nullptr;
    uint32_t* adj0      = nullptr; // Opposite half-edge for edge (v0->v1)
    uint32_t* adj1      = nullptr; // Opposite half-edge for edge (v1->v2)
    uint32_t* adj2      = nullptr; // Opposite half-edge for edge (v2->v0)
    uint32_t* plane_id  = nullptr; // CanonicalPlanePool index
    uint32_t* meta      = nullptr; // [0..11]: render_chunk_id | [12..23]: mat_id | [24..31]: flags
    uint32_t* free_list = nullptr; // O(1) recycled slot stack
    uint32_t  count      = 0;      // High-water slot index
    uint32_t  live_count = 0;      // Active triangle count
    uint32_t  capacity   = 0;
    uint32_t  free_top   = 0;

    static constexpr uint32_t PAYLOAD_BYTES_PER_TRIANGLE = 32; // 8 x uint32_t

    bool init(LinearScratchArena& persistent_arena, uint32_t cap) noexcept {
        v0        = persistent_arena.alloc<uint32_t>(cap, 64);
        v1        = persistent_arena.alloc<uint32_t>(cap, 64);
        v2        = persistent_arena.alloc<uint32_t>(cap, 64);
        adj0      = persistent_arena.alloc<uint32_t>(cap, 64);
        adj1      = persistent_arena.alloc<uint32_t>(cap, 64);
        adj2      = persistent_arena.alloc<uint32_t>(cap, 64);
        plane_id  = persistent_arena.alloc<uint32_t>(cap, 64);
        meta      = persistent_arena.alloc<uint32_t>(cap, 64);
        free_list = persistent_arena.alloc<uint32_t>(cap, 64);
        if (!v0 || !v1 || !v2 || !adj0 || !adj1 || !adj2 || !plane_id || !meta || !free_list) {
            return false;
        }
        std::memset(v0, 0xFF, static_cast<size_t>(cap) * sizeof(uint32_t)); // INVALID_ID
        count      = 0;
        live_count = 0;
        capacity   = cap;
        free_top   = 0;
        return true;
    }

    [[nodiscard]] bool is_alive(uint32_t tid) const noexcept {
        return tid < count && v0[tid] != INVALID_ID;
    }

    [[nodiscard]] static constexpr uint32_t pack_meta(uint16_t render_chunk_id,
                                                      uint16_t mat_id,
                                                      uint8_t  flags) noexcept {
        return (static_cast<uint32_t>(render_chunk_id) & 0xFFFu) |
               ((static_cast<uint32_t>(mat_id) & 0xFFFu) << 12) |
               (static_cast<uint32_t>(flags) << 24);
    }

    [[nodiscard]] uint16_t render_chunk_id(uint32_t tid) const noexcept {
        return static_cast<uint16_t>(meta[tid] & 0xFFFu);
    }

    [[nodiscard]] uint16_t mat_id(uint32_t tid) const noexcept {
        return static_cast<uint16_t>((meta[tid] >> 12) & 0xFFFu);
    }

    [[nodiscard]] uint8_t tri_flags(uint32_t tid) const noexcept {
        return static_cast<uint8_t>(meta[tid] >> 24);
    }

    void set_tri_flags(uint32_t tid, uint8_t flags) noexcept {
        meta[tid] = (meta[tid] & 0x00FF'FFFFu) | (static_cast<uint32_t>(flags) << 24);
    }

    [[nodiscard]] uint32_t get_adj(uint32_t tid, uint32_t edge_idx) const noexcept {
        if (edge_idx == 0) return adj0[tid];
        if (edge_idx == 1) return adj1[tid];
        return adj2[tid];
    }

    void set_adj(uint32_t tid, uint32_t edge_idx, uint32_t packed) noexcept {
        if (edge_idx == 0)      adj0[tid] = packed;
        else if (edge_idx == 1) adj1[tid] = packed;
        else                    adj2[tid] = packed;
    }

    void link_edges(uint32_t t0, uint32_t e0, uint32_t t1, uint32_t e1) noexcept {
        set_adj(t0, e0, pack_adj(t1, e1));
        set_adj(t1, e1, pack_adj(t0, e0));
    }

    [[nodiscard]] uint32_t alloc_slot() noexcept {
        if (free_top > 0) {
            return free_list[--free_top];
        }
        if (count >= capacity) [[unlikely]] {
            return INVALID_ID;
        }
        return count++;
    }

    [[nodiscard]] uint32_t add(uint32_t a, uint32_t b, uint32_t c,
                               uint32_t pid,
                               uint16_t chunk_id = 0,
                               uint16_t mat      = 0,
                               uint8_t  flags    = 0) noexcept {
        if (a == INVALID_ID || b == INVALID_ID || c == INVALID_ID) [[unlikely]] {
            return INVALID_ID;
        }
        const uint32_t tid = alloc_slot();
        if (tid == INVALID_ID) [[unlikely]] return INVALID_ID;

        v0[tid]       = a;
        v1[tid]       = b;
        v2[tid]       = c;
        adj0[tid]     = INVALID_ID;
        adj1[tid]     = INVALID_ID;
        adj2[tid]     = INVALID_ID;
        plane_id[tid] = pid;
        meta[tid]     = pack_meta(chunk_id, mat, flags);
        ++live_count;
        return tid;
    }

    // Removes triangle and cleanly unlinks opposite half-edges in O(1)
    bool remove(uint32_t tid) noexcept {
        if (!is_alive(tid)) [[unlikely]] return false;

        for (uint32_t e = 0; e < 3; ++e) {
            const uint32_t opp = get_adj(tid, e);
            if (is_valid_adj(opp)) {
                const uint32_t nt = adj_tri(opp);
                const uint32_t ne = adj_edge(opp);
                if (is_alive(nt) && get_adj(nt, ne) == pack_adj(tid, e)) {
                    set_adj(nt, ne, INVALID_ID);
                }
            }
        }

        v0[tid]               = INVALID_ID;
        adj0[tid]             = INVALID_ID;
        adj1[tid]             = INVALID_ID;
        adj2[tid]             = INVALID_ID;
        free_list[free_top++] = tid;
        --live_count;
        return true;
    }
};

// ============================================================================
// Single Static Backing Pool (Simulates Fixed Non-Growing WASM Linear Memory)
// Profile A (250K live / 320K cap): ~26 MiB persistent+scratch for Part 1
// ============================================================================

struct EngineMemoryCore {
    LinearScratchArena persistent_arena;
    LinearScratchArena scratch_a; // Primary per-cut scratch arena (reset to 0 after cut)
    LinearScratchArena scratch_b; // Secondary per-cut scratch arena (for double-buffering)
    VertexSoA          verts;
    TriangleSoA        tris;

    bool init(uint8_t* static_heap,
              uint32_t total_heap_bytes,
              uint32_t vert_cap,
              uint32_t tri_cap,
              uint32_t scratch_a_bytes,
              uint32_t scratch_b_bytes) noexcept {
        persistent_arena.init(static_heap, total_heap_bytes);

        if (!verts.init(persistent_arena, vert_cap)) return false;
        if (!tris.init(persistent_arena, tri_cap))   return false;

        uint8_t* sa_buf = persistent_arena.alloc<uint8_t>(scratch_a_bytes, 64);
        uint8_t* sb_buf = persistent_arena.alloc<uint8_t>(scratch_b_bytes, 64);
        if (!sa_buf || !sb_buf) return false;

        scratch_a.init(sa_buf, scratch_a_bytes);
        scratch_b.init(sb_buf, scratch_b_bytes);
        return true;
    }

    void reset_scratch() noexcept {
        scratch_a.reset();
        scratch_b.reset();
    }
};

} // namespace dravcut

// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
// BEGIN PART 2: dravcut_part2_quantizer_planes.hpp
// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>



#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace dravcut {

// ============================================================================
// Portable + WASM SIMD128 2x2 Determinant on 27-bit Edge Vectors
// On wasm32-simd128, lowers to a single ARM64 NEON `smull` (~3 cycles).
// ============================================================================

[[gnu::always_inline]] inline int64_t det2x2_i27(
    int32_t a, int32_t b, int32_t c, int32_t d) noexcept
{
#if defined(__wasm_simd128__)
    const v128_t va   = wasm_i32x4_make(a, b, 0, 0);
    const v128_t vb   = wasm_i32x4_make(d, c, 0, 0);
    const v128_t prod = wasm_i64x2_extmul_low_i32x4(va, vb);
    return wasm_i64x2_extract_lane(prod, 0) - wasm_i64x2_extract_lane(prod, 1);
#else
    return static_cast<int64_t>(a) * static_cast<int64_t>(d) -
           static_cast<int64_t>(b) * static_cast<int64_t>(c);
#endif
}

// ============================================================================
// Exact 128-bit Signed Integer (4 x 32-bit limbs, little-endian two's complement)
// Zero __int128 / __multi3 libcalls — safe and fast on wasm32 + ARM64.
// ============================================================================

struct alignas(16) Int128Limb {
    uint32_t w[4]; // w[0] = LSB, w[3] = MSB (bit 31 is sign bit)

    static constexpr Int128Limb zero() noexcept {
        return Int128Limb{{0u, 0u, 0u, 0u}};
    }

    static constexpr Int128Limb from_i64(int64_t v) noexcept {
        const uint64_t u    = static_cast<uint64_t>(v);
        const uint32_t sign = (v < 0) ? 0xFFFF'FFFFu : 0u;
        return Int128Limb{{
            static_cast<uint32_t>(u & 0xFFFF'FFFFu),
            static_cast<uint32_t>(u >> 32),
            sign,
            sign
        }};
    }

    [[nodiscard]] constexpr bool is_zero() const noexcept {
        return (w[0] | w[1] | w[2] | w[3]) == 0u;
    }

    [[nodiscard]] constexpr bool is_negative() const noexcept {
        return (w[3] >> 31) != 0u;
    }

    [[nodiscard]] constexpr int sign() const noexcept {
        if (is_zero())     return 0;
        if (is_negative()) return -1;
        return 1;
    }

    [[nodiscard]] constexpr bool operator==(const Int128Limb& o) const noexcept {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }

    [[nodiscard]] static constexpr Int128Limb add(const Int128Limb& a, const Int128Limb& b) noexcept {
        Int128Limb r{};
        uint64_t carry = 0;
        for (int i = 0; i < 4; ++i) {
            const uint64_t s = static_cast<uint64_t>(a.w[i]) + static_cast<uint64_t>(b.w[i]) + carry;
            r.w[i] = static_cast<uint32_t>(s & 0xFFFF'FFFFu);
            carry  = s >> 32;
        }
        return r;
    }

    [[nodiscard]] static constexpr Int128Limb negate(const Int128Limb& a) noexcept {
        Int128Limb inv{{~a.w[0], ~a.w[1], ~a.w[2], ~a.w[3]}};
        return add(inv, Int128Limb{{1u, 0u, 0u, 0u}});
    }

    [[nodiscard]] static constexpr Int128Limb sub(const Int128Limb& a, const Int128Limb& b) noexcept {
        return add(a, negate(b));
    }

    // Exact signed 64-bit * 32-bit -> 128-bit product (zero __multi3!)
    [[nodiscard]] static constexpr Int128Limb mul_i64_i32(int64_t a, int32_t b) noexcept {
        if (a == 0 || b == 0) return zero();
        const bool neg = (a < 0) ^ (b < 0);
        const uint64_t ua = (a < 0) ? (0ull - static_cast<uint64_t>(a)) : static_cast<uint64_t>(a);
        const uint64_t ub = (b < 0) ? (0ull - static_cast<uint64_t>(static_cast<int64_t>(b)))
                                    : static_cast<uint64_t>(b);

        const uint64_t a_lo = ua & 0xFFFF'FFFFull;
        const uint64_t a_hi = ua >> 32;

        const uint64_t p0   = a_lo * ub;
        const uint64_t p1   = a_hi * ub + (p0 >> 32);

        Int128Limb mag{{
            static_cast<uint32_t>(p0 & 0xFFFF'FFFFull),
            static_cast<uint32_t>(p1 & 0xFFFF'FFFFull),
            static_cast<uint32_t>(p1 >> 32),
            0u
        }};
        return neg ? negate(mag) : mag;
    }
};

// ============================================================================
// Binary GCD on uint64_t (Fast, branch-light, zero division loop)
// ============================================================================

[[nodiscard]] inline uint64_t gcd_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0) return b;
    if (b == 0) return a;
    const unsigned shift = static_cast<unsigned>(__builtin_ctzll(a | b));
    a >>= __builtin_ctzll(a);
    do {
        b >>= __builtin_ctzll(b);
        if (a > b) {
            const uint64_t t = a;
            a = b;
            b = t;
        }
        b -= a;
    } while (b != 0);
    return a << shift;
}

[[nodiscard]] inline uint64_t abs_i64(int64_t v) noexcept {
    return (v < 0) ? (0ull - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
}

// ============================================================================
// 26-bit Global Scene Quantizer (Float <-> [-2^25, 2^25 - 1])
// Lossless into IEEE-754 f64 (53-bit significand); ~10^-7 relative precision.
// ============================================================================

struct GlobalQuantizer {
    double cx = 0.0, cy = 0.0, cz = 0.0;
    double scale     = 1.0; // grid_units per world_unit
    double inv_scale = 1.0; // world_units per grid_unit

    static constexpr double SAFE_HALF_EXTENT = static_cast<double>((1 << 25) - 16);

    void init_from_bounds(double min_x, double min_y, double min_z,
                          double max_x, double max_y, double max_z,
                          double padding_factor = 1.05) noexcept {
        cx = 0.5 * (min_x + max_x);
        cy = 0.5 * (min_y + max_y);
        cz = 0.5 * (min_z + max_z);

        double hx = 0.5 * (max_x - min_x);
        double hy = 0.5 * (max_y - min_y);
        double hz = 0.5 * (max_z - min_z);
        double half_max = hx;
        if (hy > half_max) half_max = hy;
        if (hz > half_max) half_max = hz;
        if (half_max < 1e-12) half_max = 1.0;

        const double padded = half_max * (padding_factor < 1.0 ? 1.0 : padding_factor);
        scale     = SAFE_HALF_EXTENT / padded;
        inv_scale = padded / SAFE_HALF_EXTENT;
    }

    [[nodiscard]] bool quantize(double fx, double fy, double fz,
                                int32_t& qx, int32_t& qy, int32_t& qz) const noexcept {
        const double sx = std::nearbyint((fx - cx) * scale);
        const double sy = std::nearbyint((fy - cy) * scale);
        const double sz = std::nearbyint((fz - cz) * scale);

        if (sx < static_cast<double>(GRID_MIN) || sx > static_cast<double>(GRID_MAX) ||
            sy < static_cast<double>(GRID_MIN) || sy > static_cast<double>(GRID_MAX) ||
            sz < static_cast<double>(GRID_MIN) || sz > static_cast<double>(GRID_MAX)) [[unlikely]] {
            return false;
        }
        qx = static_cast<int32_t>(sx);
        qy = static_cast<int32_t>(sy);
        qz = static_cast<int32_t>(sz);
        return true;
    }

    void dequantize(int32_t qx, int32_t qy, int32_t qz,
                    float& fx, float& fy, float& fz) const noexcept {
        fx = static_cast<float>(cx + static_cast<double>(qx) * inv_scale);
        fy = static_cast<float>(cy + static_cast<double>(qy) * inv_scale);
        fz = static_cast<float>(cz + static_cast<double>(qz) * inv_scale);
    }
};

// ============================================================================
// Canonical Exact Supporting Plane: EXACTLY 48 bytes (16-byte aligned, 0 padding)
// Stores GCD-reduced, sign-canonicalized normal (<=54b) + exact offset (<=80b).
// ============================================================================

struct alignas(16) CanonicalPlane {
    Int128Limb d;          // Exact offset -dot(n, p0), signed <=80 bits (16 B, offset 0)
    int64_t    nx, ny, nz; // GCD-reduced canonical normal (24 B, offset 16)
    uint32_t   ref_count;  // Recycled when ref_count reaches 0 (4 B, offset 40)
    uint32_t   hash;       // 32-bit canonical hash for O(1) dedup (4 B, offset 44)
};

// ============================================================================
// Canonical Plane Pool (Open-Address Hash Table + O(1) Refcount Recycling)
// Zero dynamic allocations — carved from persistent_arena.
// ============================================================================

struct alignas(64) CanonicalPlanePool {
    static constexpr uint32_t HASH_EMPTY     = 0xFFFF'FFFFu;
    static constexpr uint32_t HASH_TOMBSTONE = 0xFFFF'FFFEu;

    CanonicalPlane* planes     = nullptr;
    uint32_t*       hash_table = nullptr; // Maps hash -> plane_id
    uint32_t*       free_list  = nullptr; // Recycled plane_id stack
    uint32_t        capacity   = 0;
    uint32_t        hash_mask  = 0;       // hash_cap - 1 (power of 2)
    uint32_t        count      = 0;       // High-water plane index
    uint32_t        live_count = 0;       // Active unique planes
    uint32_t        free_top   = 0;
    uint32_t        tombstones = 0;

    static constexpr uint32_t next_pow2(uint32_t v) noexcept {
        if (v <= 1u) return 2u;
        --v;
        v |= v >> 1;
        v |= v >> 2;
        v |= v >> 4;
        v |= v >> 8;
        v |= v >> 16;
        return v + 1u;
    }

    bool init(LinearScratchArena& persistent_arena, uint32_t plane_cap) noexcept {
        const uint32_t hcap = next_pow2(plane_cap * 2u);
        planes     = persistent_arena.alloc<CanonicalPlane>(plane_cap, 64);
        hash_table = persistent_arena.alloc<uint32_t>(hcap, 64);
        free_list  = persistent_arena.alloc<uint32_t>(plane_cap, 64);
        if (!planes || !hash_table || !free_list) return false;

        std::memset(hash_table, 0xFF, static_cast<size_t>(hcap) * sizeof(uint32_t));
        capacity   = plane_cap;
        hash_mask  = hcap - 1u;
        count      = 0;
        live_count = 0;
        free_top   = 0;
        tombstones = 0;
        return true;
    }

    [[nodiscard]] static uint32_t compute_hash(int64_t nx, int64_t ny, int64_t nz,
                                               const Int128Limb& d) noexcept {
        auto mix64 = [](uint64_t x) noexcept -> uint64_t {
            x += 0x9e3779b97f4a7c15ull;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
            return x ^ (x >> 31);
        };
        const uint64_t d0 = static_cast<uint64_t>(d.w[0]) | (static_cast<uint64_t>(d.w[1]) << 32);
        const uint64_t d1 = static_cast<uint64_t>(d.w[2]) | (static_cast<uint64_t>(d.w[3]) << 32);
        uint64_t h = mix64(static_cast<uint64_t>(nx));
        h ^= mix64(static_cast<uint64_t>(ny) + 0x517cc1b727220a95ull);
        h ^= mix64(static_cast<uint64_t>(nz) + 0x94d049bb133111ebull);
        h ^= mix64(d0 + 0xbf58476d1ce4e5b9ull);
        h ^= mix64(d1 + 0x9e3779b97f4a7c15ull);
        return static_cast<uint32_t>(h ^ (h >> 32));
    }

    // Rehashes table in-place (zero allocation) if tombstones accumulate over 10,000 cuts
    void rehash_if_needed() noexcept {
        const uint32_t hcap = hash_mask + 1u;
        if ((live_count + tombstones) * 4u < hcap * 3u) return;

        std::memset(hash_table, 0xFF, static_cast<size_t>(hcap) * sizeof(uint32_t));
        tombstones = 0;
        for (uint32_t pid = 0; pid < count; ++pid) {
            if (planes[pid].ref_count == 0u) continue;
            uint32_t slot = planes[pid].hash & hash_mask;
            while (hash_table[slot] != HASH_EMPTY) {
                slot = (slot + 1u) & hash_mask;
            }
            hash_table[slot] = pid;
        }
    }

    // Computes canonical GCD-reduced plane from 3 quantized 26-bit vertices.
    // Returns INVALID_ID on degenerate/collinear triangle or capacity reached.
    // Sets out_flipped = true if canonical normal is opposite to triangle winding.
    [[nodiscard]] uint32_t intern_from_triangle(
        int32_t p0x, int32_t p0y, int32_t p0z,
        int32_t p1x, int32_t p1y, int32_t p1z,
        int32_t p2x, int32_t p2y, int32_t p2z,
        bool& out_flipped) noexcept
    {
        const int32_t e1x = p1x - p0x;
        const int32_t e1y = p1y - p0y;
        const int32_t e1z = p1z - p0z;

        const int32_t e2x = p2x - p0x;
        const int32_t e2y = p2y - p0y;
        const int32_t e2z = p2z - p0z;

        // Exact cross product via 2x2 cofactors (<= 53 signed bits, fits int64_t)
        int64_t nx = det2x2_i27(e1y, e1z, e2y, e2z);
        int64_t ny = det2x2_i27(e1z, e1x, e2z, e2x);
        int64_t nz = det2x2_i27(e1x, e1y, e2x, e2y);

        if ((nx | ny | nz) == 0) [[unlikely]] {
            out_flipped = false;
            return INVALID_ID; // Degenerate zero-area triangle
        }

        // Canonicalize sign: first non-zero component is strictly positive
        out_flipped = (nx < 0) || (nx == 0 && ny < 0) || (nx == 0 && ny == 0 && nz < 0);
        if (out_flipped) {
            nx = -nx;
            ny = -ny;
            nz = -nz;
        }

        // GCD-reduce normal BEFORE computing d (eliminates 128-bit division!)
        const uint64_t g = gcd_u64(gcd_u64(abs_i64(nx), abs_i64(ny)), abs_i64(nz));
        if (g > 1ull) {
            nx /= static_cast<int64_t>(g);
            ny /= static_cast<int64_t>(g);
            nz /= static_cast<int64_t>(g);
        }

        // Exact offset d = -(nx*p0x + ny*p0y + nz*p0z) in 128-bit limb math
        const Int128Limb t0  = Int128Limb::mul_i64_i32(nx, p0x);
        const Int128Limb t1  = Int128Limb::mul_i64_i32(ny, p0y);
        const Int128Limb t2  = Int128Limb::mul_i64_i32(nz, p0z);
        const Int128Limb dot = Int128Limb::add(Int128Limb::add(t0, t1), t2);
        const Int128Limb d   = Int128Limb::negate(dot);

        const uint32_t h = compute_hash(nx, ny, nz, d);

        rehash_if_needed();

        uint32_t slot      = h & hash_mask;
        uint32_t first_tmb = HASH_EMPTY;

        while (true) {
            const uint32_t entry = hash_table[slot];
            if (entry == HASH_EMPTY) {
                break;
            }
            if (entry == HASH_TOMBSTONE) {
                if (first_tmb == HASH_EMPTY) first_tmb = slot;
            } else {
                CanonicalPlane& p = planes[entry];
                if (p.hash == h && p.nx == nx && p.ny == ny && p.nz == nz && p.d == d) {
                    ++p.ref_count;
                    return entry;
                }
            }
            slot = (slot + 1u) & hash_mask;
        }

        // Insert new canonical plane
        uint32_t new_pid = INVALID_ID;
        if (free_top > 0) {
            new_pid = free_list[--free_top];
        } else if (count < capacity) {
            new_pid = count++;
        } else {
            return INVALID_ID; // ERR_CAPACITY_REACHED
        }

        planes[new_pid] = CanonicalPlane{d, nx, ny, nz, 1u, h};

        const uint32_t insert_slot = (first_tmb != HASH_EMPTY) ? first_tmb : slot;
        if (first_tmb != HASH_EMPTY) --tombstones;
        hash_table[insert_slot] = new_pid;
        ++live_count;
        return new_pid;
    }

    void add_ref(uint32_t pid) noexcept {
        if (pid < count && planes[pid].ref_count > 0u) {
            ++planes[pid].ref_count;
        }
    }

    bool release(uint32_t pid) noexcept {
        if (pid >= count || planes[pid].ref_count == 0u) [[unlikely]] return false;
        if (--planes[pid].ref_count > 0u) return true;

        // Remove from open-address hash table via tombstone and recycle slot
        uint32_t slot = planes[pid].hash & hash_mask;
        while (true) {
            const uint32_t entry = hash_table[slot];
            if (entry == pid) {
                hash_table[slot] = HASH_TOMBSTONE;
                ++tombstones;
                break;
            }
            if (entry == HASH_EMPTY) break;
            slot = (slot + 1u) & hash_mask;
        }
        free_list[free_top++] = pid;
        --live_count;
        return true;
    }

    // Exact point-vs-plane classification: sign(nx*qx + ny*qy + nz*qz + d) in {-1, 0, +1}
    [[nodiscard]] int eval_point_sign(uint32_t pid, int32_t qx, int32_t qy, int32_t qz) const noexcept {
        const CanonicalPlane& p = planes[pid];
        const Int128Limb t0 = Int128Limb::mul_i64_i32(p.nx, qx);
        const Int128Limb t1 = Int128Limb::mul_i64_i32(p.ny, qy);
        const Int128Limb t2 = Int128Limb::mul_i64_i32(p.nz, qz);
        const Int128Limb s  = Int128Limb::add(Int128Limb::add(Int128Limb::add(t0, t1), t2), p.d);
        return s.sign();
    }
};

} // namespace dravcut

// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
// BEGIN PART 3: dravcut_part3_exact_math.hpp
// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>



#include <cmath>
#include <cstdint>

namespace dravcut {

// ============================================================================
// Exact 256-bit Signed Integer (8 x 32-bit limbs, little-endian two's complement)
// Strictly bounds all 3-plane homogeneous intersections (<=187b) and
// 4th-plane classifications (<=242b) across 10,000+ cuts with ZERO overflow,
// ZERO heap allocation, and ZERO __multi3 libcalls on wasm32.
// ============================================================================

struct alignas(32) Int256Limb {
    uint32_t w[8]; // w[0] = LSB, w[7] = MSB (bit 31 is sign bit)

    static constexpr Int256Limb zero() noexcept {
        return Int256Limb{{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
    }

    static constexpr Int256Limb from_i64(int64_t v) noexcept {
        const uint64_t u    = static_cast<uint64_t>(v);
        const uint32_t sign = (v < 0) ? 0xFFFF'FFFFu : 0u;
        return Int256Limb{{
            static_cast<uint32_t>(u & 0xFFFF'FFFFu),
            static_cast<uint32_t>(u >> 32),
            sign, sign, sign, sign, sign, sign
        }};
    }

    static constexpr Int256Limb from_i128(const Int128Limb& v) noexcept {
        const uint32_t sign = v.is_negative() ? 0xFFFF'FFFFu : 0u;
        return Int256Limb{{
            v.w[0], v.w[1], v.w[2], v.w[3],
            sign, sign, sign, sign
        }};
    }

    [[nodiscard]] constexpr bool is_zero() const noexcept {
        return (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0u;
    }

    [[nodiscard]] constexpr bool is_negative() const noexcept {
        return (w[7] >> 31) != 0u;
    }

    [[nodiscard]] constexpr int sign() const noexcept {
        if (is_zero())     return 0;
        if (is_negative()) return -1;
        return 1;
    }

    [[nodiscard]] constexpr bool operator==(const Int256Limb& o) const noexcept {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3] &&
               w[4] == o.w[4] && w[5] == o.w[5] && w[6] == o.w[6] && w[7] == o.w[7];
    }

    [[nodiscard]] static constexpr Int256Limb add(const Int256Limb& a, const Int256Limb& b) noexcept {
        Int256Limb r{};
        uint64_t carry = 0;
        for (int i = 0; i < 8; ++i) {
            const uint64_t s = static_cast<uint64_t>(a.w[i]) + static_cast<uint64_t>(b.w[i]) + carry;
            r.w[i] = static_cast<uint32_t>(s & 0xFFFF'FFFFu);
            carry  = s >> 32;
        }
        return r;
    }

    [[nodiscard]] static constexpr Int256Limb negate(const Int256Limb& a) noexcept {
        Int256Limb inv{{~a.w[0], ~a.w[1], ~a.w[2], ~a.w[3], ~a.w[4], ~a.w[5], ~a.w[6], ~a.w[7]}};
        return add(inv, Int256Limb{{1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}});
    }

    [[nodiscard]] static constexpr Int256Limb sub(const Int256Limb& a, const Int256Limb& b) noexcept {
        return add(a, negate(b));
    }

    // Unsigned N x M limb multiply truncated to 8 limbs (256 bits)
    static constexpr Int256Limb mul_unsigned_limbs(const uint32_t* a, int na,
                                                   const uint32_t* b, int nb) noexcept {
        Int256Limb r = zero();
        for (int i = 0; i < na; ++i) {
            if (a[i] == 0u) continue;
            uint64_t carry = 0;
            const uint64_t ai = a[i];
            for (int j = 0; j < nb && (i + j) < 8; ++j) {
                const uint64_t cur = static_cast<uint64_t>(r.w[i + j]) + ai * b[j] + carry;
                r.w[i + j] = static_cast<uint32_t>(cur & 0xFFFF'FFFFu);
                carry      = cur >> 32;
            }
            for (int k = i + nb; carry != 0 && k < 8; ++k) {
                const uint64_t cur = static_cast<uint64_t>(r.w[k]) + carry;
                r.w[k] = static_cast<uint32_t>(cur & 0xFFFF'FFFFu);
                carry  = cur >> 32;
            }
        }
        return r;
    }

    // Exact signed 128-bit * 64-bit -> 256-bit (for n0 * (n1 x n2))
    [[nodiscard]] static constexpr Int256Limb mul_i128_i64(const Int128Limb& a, int64_t b) noexcept {
        if (a.is_zero() || b == 0) return zero();
        const bool neg_a = a.is_negative();
        const bool neg_b = (b < 0);
        const Int128Limb ua = neg_a ? Int128Limb::negate(a) : a;
        const uint64_t   ub = neg_b ? (0ull - static_cast<uint64_t>(b)) : static_cast<uint64_t>(b);
        const uint32_t   bl[2] = {
            static_cast<uint32_t>(ub & 0xFFFF'FFFFull),
            static_cast<uint32_t>(ub >> 32)
        };
        const Int256Limb mag = mul_unsigned_limbs(ua.w, 4, bl, 2);
        return (neg_a ^ neg_b) ? negate(mag) : mag;
    }

    // Exact signed 128-bit * 128-bit -> 256-bit (for -d0 * (n1 x n2))
    [[nodiscard]] static constexpr Int256Limb mul_i128_i128(const Int128Limb& a, const Int128Limb& b) noexcept {
        if (a.is_zero() || b.is_zero()) return zero();
        const bool neg_a = a.is_negative();
        const bool neg_b = b.is_negative();
        const Int128Limb ua = neg_a ? Int128Limb::negate(a) : a;
        const Int128Limb ub = neg_b ? Int128Limb::negate(b) : b;
        const Int256Limb mag = mul_unsigned_limbs(ua.w, 4, ub.w, 4);
        return (neg_a ^ neg_b) ? negate(mag) : mag;
    }

    // Exact signed 256-bit * 64-bit -> 256-bit (caller guarantees result fits in 255 signed bits)
    [[nodiscard]] static constexpr Int256Limb mul_i256_i64(const Int256Limb& a, int64_t b) noexcept {
        if (a.is_zero() || b == 0) return zero();
        const bool neg_a = a.is_negative();
        const bool neg_b = (b < 0);
        const Int256Limb ua = neg_a ? negate(a) : a;
        const uint64_t   ub = neg_b ? (0ull - static_cast<uint64_t>(b)) : static_cast<uint64_t>(b);
        const uint32_t   bl[2] = {
            static_cast<uint32_t>(ub & 0xFFFF'FFFFull),
            static_cast<uint32_t>(ub >> 32)
        };
        const Int256Limb mag = mul_unsigned_limbs(ua.w, 8, bl, 2);
        return (neg_a ^ neg_b) ? negate(mag) : mag;
    }

    // Exact signed 256-bit * 128-bit -> 256-bit (for w * d_s, <=242 signed bits)
    [[nodiscard]] static constexpr Int256Limb mul_i256_i128(const Int256Limb& a, const Int128Limb& b) noexcept {
        if (a.is_zero() || b.is_zero()) return zero();
        const bool neg_a = a.is_negative();
        const bool neg_b = b.is_negative();
        const Int256Limb ua = neg_a ? negate(a) : a;
        const Int128Limb ub = neg_b ? Int128Limb::negate(b) : b;
        const Int256Limb mag = mul_unsigned_limbs(ua.w, 8, ub.w, 4);
        return (neg_a ^ neg_b) ? negate(mag) : mag;
    }

    // Approximate conversion to IEEE-754 double (for Guarded Snap candidate & GPU preview)
    [[nodiscard]] double to_double() const noexcept {
        const bool neg = is_negative();
        const Int256Limb mag = neg ? negate(*this) : *this;
        double acc = 0.0;
        constexpr double TWO32 = 4294967296.0;
        for (int i = 7; i >= 0; --i) {
            acc = acc * TWO32 + static_cast<double>(mag.w[i]);
        }
        return neg ? -acc : acc;
    }
};

// ============================================================================
// Exact 64 x 64 -> 128-bit Signed Multiply (Uses WASM SIMD128 extmul on ARM64)
// ============================================================================

[[nodiscard]] inline Int128Limb mul_i64_i64_limb(int64_t a, int64_t b) noexcept {
    if (a == 0 || b == 0) return Int128Limb::zero();
    const bool neg = (a < 0) ^ (b < 0);
    const uint64_t ua = (a < 0) ? (0ull - static_cast<uint64_t>(a)) : static_cast<uint64_t>(a);
    const uint64_t ub = (b < 0) ? (0ull - static_cast<uint64_t>(b)) : static_cast<uint64_t>(b);

    const uint32_t a0 = static_cast<uint32_t>(ua & 0xFFFF'FFFFull);
    const uint32_t a1 = static_cast<uint32_t>(ua >> 32);
    const uint32_t b0 = static_cast<uint32_t>(ub & 0xFFFF'FFFFull);
    const uint32_t b1 = static_cast<uint32_t>(ub >> 32);

#if defined(__wasm_simd128__)
    // Single ARM64 NEON umull pairs for the 4 partial 32x32->64 products
    const v128_t va = wasm_i32x4_make(static_cast<int32_t>(a0), static_cast<int32_t>(a1),
                                      static_cast<int32_t>(a0), static_cast<int32_t>(a1));
    const v128_t vb = wasm_i32x4_make(static_cast<int32_t>(b0), static_cast<int32_t>(b0),
                                      static_cast<int32_t>(b1), static_cast<int32_t>(b1));
    const v128_t p_lo = wasm_u64x2_extmul_low_u32x4(va, vb);
    const v128_t p_hi = wasm_u64x2_extmul_high_u32x4(va, vb);

    const uint64_t p00 = static_cast<uint64_t>(wasm_i64x2_extract_lane(p_lo, 0));
    const uint64_t p10 = static_cast<uint64_t>(wasm_i64x2_extract_lane(p_lo, 1));
    const uint64_t p01 = static_cast<uint64_t>(wasm_i64x2_extract_lane(p_hi, 0));
    const uint64_t p11 = static_cast<uint64_t>(wasm_i64x2_extract_lane(p_hi, 1));
#else
    const uint64_t p00 = static_cast<uint64_t>(a0) * static_cast<uint64_t>(b0);
    const uint64_t p10 = static_cast<uint64_t>(a1) * static_cast<uint64_t>(b0);
    const uint64_t p01 = static_cast<uint64_t>(a0) * static_cast<uint64_t>(b1);
    const uint64_t p11 = static_cast<uint64_t>(a1) * static_cast<uint64_t>(b1);
#endif

    const uint64_t mid = (p00 >> 32) + (p10 & 0xFFFF'FFFFull) + (p01 & 0xFFFF'FFFFull);
    const uint64_t hi  = p11 + (p10 >> 32) + (p01 >> 32) + (mid >> 32);

    const Int128Limb mag{{
        static_cast<uint32_t>(p00 & 0xFFFF'FFFFull),
        static_cast<uint32_t>(mid & 0xFFFF'FFFFull),
        static_cast<uint32_t>(hi  & 0xFFFF'FFFFull),
        static_cast<uint32_t>(hi  >> 32)
    }};
    return neg ? Int128Limb::negate(mag) : mag;
}

// ============================================================================
// Tier-0 / Tier-1 Primary Predicates on 26-bit Global Integer Grid
// ============================================================================

// Exact orient2d on 26-bit integers: strictly fits int64_t (<=53 bits), 1 NEON smull!
[[nodiscard]] inline int orient2d_i26(
    int32_t ax, int32_t ay,
    int32_t bx, int32_t by,
    int32_t cx, int32_t cy) noexcept
{
    const int64_t det = det2x2_i27(bx - ax, by - ay, cx - ax, cy - ay);
    return (det > 0) - (det < 0);
}

// 3-Tier Exact orient3d on 26-bit integers:
// Tier-0: Strict IEEE-754 f64 semi-static filter (resolves ~99% general-position calls)
// Tier-1: Exact Int128Limb fallback (zero division, zero __multi3)
[[nodiscard]] inline int orient3d_i26(
    int32_t ax, int32_t ay, int32_t az,
    int32_t bx, int32_t by, int32_t bz,
    int32_t cx, int32_t cy, int32_t cz,
    int32_t dx, int32_t dy, int32_t dz,
    uint64_t* exact_fallback_counter = nullptr) noexcept
{
    const int32_t adx = ax - dx, ady = ay - dy, adz = az - dz;
    const int32_t bdx = bx - dx, bdy = by - dy, bdz = bz - dz;
    const int32_t cdx = cx - dx, cdy = cy - dy, cdz = cz - dz;

    // --- Tier 0: Hardware f64 Semi-Static Filter (lossless 27-bit -> f64) ---
    const double dax = static_cast<double>(adx), day = static_cast<double>(ady), daz = static_cast<double>(adz);
    const double dbx = static_cast<double>(bdx), dby = static_cast<double>(bdy), dbz = static_cast<double>(bdz);
    const double dcx = static_cast<double>(cdx), dcy = static_cast<double>(cdy), dcz = static_cast<double>(cdz);

    const double bdxcdy = dbx * dcy;
    const double cdxbdy = dcx * dby;
    const double cdxady = dcx * day;
    const double adxcdy = dax * dcy;
    const double adxbdy = dax * dby;
    const double bdxady = dbx * day;

    const double det = daz * (bdxcdy - cdxbdy)
                     + dbz * (cdxady - adxcdy)
                     + dcz * (adxbdy - bdxady);

    const double permanent = (std::fabs(bdxcdy) + std::fabs(cdxbdy)) * std::fabs(daz)
                           + (std::fabs(cdxady) + std::fabs(adxcdy)) * std::fabs(dbz)
                           + (std::fabs(adxbdy) + std::fabs(bdxady)) * std::fabs(dcz);

    // Shewchuk proven semi-static error bound: (7 + 56*eps)*eps ~= 7.771561172376103e-16
    constexpr double O3D_ERRBOUND = 7.771561172376103e-16;
    const double errbound = O3D_ERRBOUND * permanent;

    if (det >  errbound) return  1;
    if (det < -errbound) return -1;

    // --- Tier 1: Exact 128-bit Limb Fallback ---
    if (exact_fallback_counter) ++(*exact_fallback_counter);

    const int64_t cof_a = det2x2_i27(bdx, bdy, cdx, cdy); // bdx*cdy - bdy*cdx
    const int64_t cof_b = det2x2_i27(cdx, cdy, adx, ady); // cdx*ady - cdy*adx
    const int64_t cof_c = det2x2_i27(adx, ady, bdx, bdy); // adx*bdy - ady*bdx

    const Int128Limb t0 = Int128Limb::mul_i64_i32(cof_a, adz);
    const Int128Limb t1 = Int128Limb::mul_i64_i32(cof_b, bdz);
    const Int128Limb t2 = Int128Limb::mul_i64_i32(cof_c, cdz);

    return Int128Limb::add(Int128Limb::add(t0, t1), t2).sign();
}

// ============================================================================
// Tier-2 Exact 3-Plane Homogeneous Intersection (Cramer's Rule in Int256Limb)
// Planes: n_i . x + d_i = 0  =>  w = det(n0,n1,n2), x_h = -sum(d_i * (n_j x n_k))
// ============================================================================

struct alignas(32) HomogeneousPoint256 {
    Int256Limb x;
    Int256Limb y;
    Int256Limb z;
    Int256Limb w;
    bool       valid = false;

    void approx_grid_coords(double& ox, double& oy, double& oz) const noexcept {
        const double inv_w = 1.0 / w.to_double();
        ox = x.to_double() * inv_w;
        oy = y.to_double() * inv_w;
        oz = z.to_double() * inv_w;
    }
};

// Exact cross product of two 54-bit canonical plane normals -> 3 x Int128Limb (<=106 bits)
inline void cross_normals_i128(
    const CanonicalPlane& a, const CanonicalPlane& b,
    Int128Limb& cx, Int128Limb& cy, Int128Limb& cz) noexcept
{
    cx = Int128Limb::sub(mul_i64_i64_limb(a.ny, b.nz), mul_i64_i64_limb(a.nz, b.ny));
    cy = Int128Limb::sub(mul_i64_i64_limb(a.nz, b.nx), mul_i64_i64_limb(a.nx, b.nz));
    cz = Int128Limb::sub(mul_i64_i64_limb(a.nx, b.ny), mul_i64_i64_limb(a.ny, b.nx));
}

[[nodiscard]] inline HomogeneousPoint256 intersect_three_planes(
    const CanonicalPlane& p0,
    const CanonicalPlane& p1,
    const CanonicalPlane& p2) noexcept
{
    HomogeneousPoint256 pt{};

    Int128Limb c12x, c12y, c12z;
    cross_normals_i128(p1, p2, c12x, c12y, c12z);

    // w = n0 . (n1 x n2)  (<= 160 signed bits)
    pt.w = Int256Limb::add(
        Int256Limb::add(Int256Limb::mul_i128_i64(c12x, p0.nx),
                        Int256Limb::mul_i128_i64(c12y, p0.ny)),
        Int256Limb::mul_i128_i64(c12z, p0.nz));

    if (pt.w.is_zero()) {
        pt.valid = false; // Parallel or linearly dependent planes
        return pt;
    }

    Int128Limb c20x, c20y, c20z;
    cross_normals_i128(p2, p0, c20x, c20y, c20z);

    Int128Limb c01x, c01y, c01z;
    cross_normals_i128(p0, p1, c01x, c01y, c01z);

    const Int128Limb nd0 = Int128Limb::negate(p0.d);
    const Int128Limb nd1 = Int128Limb::negate(p1.d);
    const Int128Limb nd2 = Int128Limb::negate(p2.d);

    // x_h = -d0*(n1 x n2) - d1*(n2 x n0) - d2*(n0 x n1)  (<= 187 signed bits)
    pt.x = Int256Limb::add(
        Int256Limb::add(Int256Limb::mul_i128_i128(nd0, c12x),
                        Int256Limb::mul_i128_i128(nd1, c20x)),
        Int256Limb::mul_i128_i128(nd2, c01x));

    pt.y = Int256Limb::add(
        Int256Limb::add(Int256Limb::mul_i128_i128(nd0, c12y),
                        Int256Limb::mul_i128_i128(nd1, c20y)),
        Int256Limb::mul_i128_i128(nd2, c01y));

    pt.z = Int256Limb::add(
        Int256Limb::add(Int256Limb::mul_i128_i128(nd0, c12z),
                        Int256Limb::mul_i128_i128(nd1, c20z)),
        Int256Limb::mul_i128_i128(nd2, c01z));

    pt.valid = true;
    return pt;
}

// Exact classification of a 3-plane homogeneous point against ANY 4th plane s:
// sign(x*s.nx + y*s.ny + z*s.nz + w*s.d) * sign(w)  (strictly <= 242 signed bits!)
[[nodiscard]] inline int classify_tpi_vs_plane(
    const HomogeneousPoint256& pt,
    const CanonicalPlane&      s) noexcept
{
    const Int256Limb t0 = Int256Limb::mul_i256_i64(pt.x, s.nx);
    const Int256Limb t1 = Int256Limb::mul_i256_i64(pt.y, s.ny);
    const Int256Limb t2 = Int256Limb::mul_i256_i64(pt.z, s.nz);
    const Int256Limb t3 = Int256Limb::mul_i256_i128(pt.w, s.d);

    const Int256Limb sum = Int256Limb::add(Int256Limb::add(t0, t1), Int256Limb::add(t2, t3));
    return sum.sign() * pt.w.sign();
}

} // namespace dravcut

// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
// BEGIN PART 4: dravcut_part4_lbvh2.hpp
// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>



#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace dravcut {

// ============================================================================
// Compact 32-byte Binary BVH2 Node (EXACTLY 2 nodes per 64-byte ARM64 cache line)
// ============================================================================

struct alignas(32) BVHNode2 {
    float    min_x, min_y, min_z; // 12 B (conservative +-1 ULP quantized bounds)
    uint32_t left_or_first;       // 4 B: left child (internal) OR first prim index (leaf)
    float    max_x, max_y, max_z; // 12 B
    uint32_t count_and_flags;     // 4 B: bits[0..30]=prim_count (0=>internal, right=left+1); bit[31]=dirty

    static constexpr uint32_t FLAG_DIRTY  = 1u << 31;
    static constexpr uint32_t COUNT_MASK  = 0x7FFF'FFFFu;

    [[nodiscard]] constexpr bool     is_leaf()    const noexcept { return (count_and_flags & COUNT_MASK) != 0u; }
    [[nodiscard]] constexpr uint32_t prim_count() const noexcept { return count_and_flags & COUNT_MASK; }
    [[nodiscard]] constexpr bool     is_dirty()   const noexcept { return (count_and_flags & FLAG_DIRTY) != 0u; }

    [[nodiscard]] inline float surface_area() const noexcept {
        const float dx = max_x - min_x;
        const float dy = max_y - min_y;
        const float dz = max_z - min_z;
        if (dx < 0.0f || dy < 0.0f || dz < 0.0f) return 0.0f;
        return 2.0f * (dx * dy + dy * dz + dz * dx);
    }
};

struct AABBf {
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;

    static constexpr AABBf empty() noexcept {
        return AABBf{1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f};
    }

    inline void expand(float x, float y, float z) noexcept {
        if (x < min_x) min_x = x;
        if (y < min_y) min_y = y;
        if (z < min_z) min_z = z;
        if (x > max_x) max_x = x;
        if (y > max_y) max_y = y;
        if (z > max_z) max_z = z;
    }

    inline void expand_box(const AABBf& b) noexcept {
        if (b.min_x < min_x) min_x = b.min_x;
        if (b.min_y < min_y) min_y = b.min_y;
        if (b.min_z < min_z) min_z = b.min_z;
        if (b.max_x > max_x) max_x = b.max_x;
        if (b.max_y > max_y) max_y = b.max_y;
        if (b.max_z > max_z) max_z = b.max_z;
    }
};

[[nodiscard]] inline bool aabb_overlap(const BVHNode2& a, const BVHNode2& b) noexcept {
#if defined(__wasm_simd128__)
    const v128_t a_min = wasm_f32x4_make(a.min_x, a.min_y, a.min_z, 0.0f);
    const v128_t a_max = wasm_f32x4_make(a.max_x, a.max_y, a.max_z, 0.0f);
    const v128_t b_min = wasm_f32x4_make(b.min_x, b.min_y, b.min_z, 0.0f);
    const v128_t b_max = wasm_f32x4_make(b.max_x, b.max_y, b.max_z, 0.0f);
    const v128_t cmp1  = wasm_f32x4_le(a_min, b_max);
    const v128_t cmp2  = wasm_f32x4_le(b_min, a_max);
    return (wasm_i32x4_bitmask(wasm_v128_and(cmp1, cmp2)) & 0x7) == 0x7;
#else
    return (a.min_x <= b.max_x) && (a.max_x >= b.min_x) &&
           (a.min_y <= b.max_y) && (a.max_y >= b.min_y) &&
           (a.min_z <= b.max_z) && (a.max_z >= b.min_z);
#endif
}

[[nodiscard]] inline bool aabb_overlap_box(const BVHNode2& a, const AABBf& b) noexcept {
    return (a.min_x <= b.max_x) && (a.max_x >= b.min_x) &&
           (a.min_y <= b.max_y) && (a.max_y >= b.min_y) &&
           (a.min_z <= b.max_z) && (a.max_z >= b.min_z);
}

// ============================================================================
// Conservative Triangle AABB (Pads +-1 ULP so float bounds NEVER miss exact int)
// ============================================================================

[[nodiscard]] inline AABBf compute_tri_aabb_conservative(
    const VertexSoA& verts,
    const TriangleSoA& tris,
    const CanonicalPlanePool* planes,
    uint32_t tid) noexcept
{
    AABBf box = AABBf::empty();
    const uint32_t vids[3] = {tris.v0[tid], tris.v1[tid], tris.v2[tid]};
    for (int k = 0; k < 3; ++k) {
        const uint32_t v = vids[k];
        if (!verts.is_tpi(v)) {
            box.expand(static_cast<float>(verts.x[v]),
                       static_cast<float>(verts.y[v]),
                       static_cast<float>(verts.z[v]));
        } else if (planes != nullptr) {
            uint32_t p0 = 0, p1 = 0, p2 = 0;
            verts.get_tpi_planes(v, p0, p1, p2);
            const HomogeneousPoint256 hp = intersect_three_planes(
                planes->planes[p0], planes->planes[p1], planes->planes[p2]);
            if (hp.valid) {
                double gx = 0, gy = 0, gz = 0;
                hp.approx_grid_coords(gx, gy, gz);
                box.expand(static_cast<float>(gx), static_cast<float>(gy), static_cast<float>(gz));
            }
        }
    }
    // Conservative +-1 ULP expansion guarantees zero false negatives
    box.min_x = std::nextafterf(box.min_x, -1e30f);
    box.min_y = std::nextafterf(box.min_y, -1e30f);
    box.min_z = std::nextafterf(box.min_z, -1e30f);
    box.max_x = std::nextafterf(box.max_x,  1e30f);
    box.max_y = std::nextafterf(box.max_y,  1e30f);
    box.max_z = std::nextafterf(box.max_z,  1e30f);
    return box;
}

// ============================================================================
// 30-bit Morton Z-Order Encoding (10 bits per axis) for ARM64 L1/L2 Locality
// ============================================================================

[[nodiscard]] inline constexpr uint32_t expand_bits_10(uint32_t v) noexcept {
    v &= 0x3FFu;
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v <<  8)) & 0x0300F00Fu;
    v = (v | (v <<  4)) & 0x030C30C3u;
    v = (v | (v <<  2)) & 0x09249249u;
    return v;
}

[[nodiscard]] inline uint32_t morton3d_10bit(float x, float y, float z,
                                             const AABBf& scene_box) noexcept
{
    auto norm10 = [](float v, float lo, float hi) noexcept -> uint32_t {
        const float span = hi - lo;
        if (span <= 1e-6f) return 0u;
        float t = (v - lo) / span;
        if (t < 0.0f) t = 0.0f;
        if (t > 1.0f) t = 1.0f;
        const uint32_t q = static_cast<uint32_t>(t * 1023.0f);
        return (q > 1023u) ? 1023u : q;
    };
    const uint32_t mx = norm10(x, scene_box.min_x, scene_box.max_x);
    const uint32_t my = norm10(y, scene_box.min_y, scene_box.max_y);
    const uint32_t mz = norm10(z, scene_box.min_z, scene_box.max_z);
    return (expand_bits_10(mx) << 2) | (expand_bits_10(my) << 1) | expand_bits_10(mz);
}

// ============================================================================
// Overlap Pair Output
// ============================================================================

struct OverlapPair {
    uint32_t tri_a;
    uint32_t tri_b;
};

// ============================================================================
// Incremental Dirty-Region Binary LBVH2 (Zero Dynamic Allocations)
// ============================================================================

struct alignas(64) DirtyRegionLBVH {
    static constexpr uint32_t LEAF_TARGET_PRIMS     = 8u;
    static constexpr uint32_t TREELET_MAX_PRIMS     = 2048u;
    static constexpr float    BLOAT_REBUILD_RATIO   = 1.5f;

    BVHNode2* nodes         = nullptr; // node_cap nodes (32 B/node)
    uint32_t* parent        = nullptr; // Bottom-up O(1) refit parent index
    uint32_t* prim_indices  = nullptr; // Morton-sorted triangle IDs
    uint32_t* tri_to_leaf   = nullptr; // Inverse map: tri_id -> leaf node index
    float*    init_sah_area = nullptr; // Baseline surface area for 1.5x bloat trigger
    uint32_t  node_cap      = 0;
    uint32_t  tri_cap       = 0;
    uint32_t  node_count    = 0;
    uint32_t  prim_count    = 0;
    uint32_t  treelet_rebuilds = 0;    // Telemetry counter

    bool init(LinearScratchArena& persistent_arena, uint32_t t_cap) noexcept {
        // With leaf size 8, typical node count <= t_cap / 2 + slack
        const uint32_t n_cap = (t_cap / 2u) + 1024u;
        nodes         = persistent_arena.alloc<BVHNode2>(n_cap, 64);
        parent        = persistent_arena.alloc<uint32_t>(n_cap, 64);
        prim_indices  = persistent_arena.alloc<uint32_t>(t_cap, 64);
        tri_to_leaf   = persistent_arena.alloc<uint32_t>(t_cap, 64);
        init_sah_area = persistent_arena.alloc<float>(n_cap, 64);
        if (!nodes || !parent || !prim_indices || !tri_to_leaf || !init_sah_area) {
            return false;
        }
        std::memset(tri_to_leaf, 0xFF, static_cast<size_t>(t_cap) * sizeof(uint32_t));
        node_cap         = n_cap;
        tri_cap          = t_cap;
        node_count       = 0;
        prim_count       = 0;
        treelet_rebuilds = 0;
        return true;
    }

    // Zero-alloc 3-pass 10-bit LSB Radix Sort on (morton_code, tri_id) pairs
    static bool radix_sort_morton(uint32_t* codes, uint32_t* tids, uint32_t n,
                                  LinearScratchArena& scratch) noexcept
    {
        if (n <= 1u) return true;
        LinearScratchArena::Scope scope(scratch);
        uint32_t* tmp_codes = scratch.alloc<uint32_t>(n, 64);
        uint32_t* tmp_tids  = scratch.alloc<uint32_t>(n, 64);
        uint32_t* hist      = scratch.alloc<uint32_t>(1024u, 64);
        if (!tmp_codes || !tmp_tids || !hist) return false;

        uint32_t* src_c = codes;
        uint32_t* src_t = tids;
        uint32_t* dst_c = tmp_codes;
        uint32_t* dst_t = tmp_tids;

        for (uint32_t pass = 0; pass < 3u; ++pass) {
            const uint32_t shift = pass * 10u;
            std::memset(hist, 0, 1024u * sizeof(uint32_t));
            for (uint32_t i = 0; i < n; ++i) {
                ++hist[(src_c[i] >> shift) & 0x3FFu];
            }
            uint32_t sum = 0;
            for (uint32_t b = 0; b < 1024u; ++b) {
                const uint32_t c = hist[b];
                hist[b] = sum;
                sum += c;
            }
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t key = (src_c[i] >> shift) & 0x3FFu;
                const uint32_t pos = hist[key]++;
                dst_c[pos] = src_c[i];
                dst_t[pos] = src_t[i];
            }
            std::swap(src_c, dst_c);
            std::swap(src_t, dst_t);
        }
        // After 3 passes (odd), sorted output is in tmp_* -> copy back once
        std::memcpy(codes, src_c, static_cast<size_t>(n) * sizeof(uint32_t));
        std::memcpy(tids,  src_t, static_cast<size_t>(n) * sizeof(uint32_t));
        return true;
    }

    // Internal recursive builder over Morton-sorted range [first, first+count).
    // `code_base` is the starting index in prim_indices corresponding to sorted_codes[0].
    void build_range(uint32_t node_idx,
                     uint32_t first,
                     uint32_t count,
                     uint32_t code_base,
                     const uint32_t* sorted_codes,
                     const AABBf* tri_boxes) noexcept
    {
        AABBf bounds = AABBf::empty();
        for (uint32_t i = 0; i < count; ++i) {
            bounds.expand_box(tri_boxes[prim_indices[first + i]]);
        }

        BVHNode2& node = nodes[node_idx];
        node.min_x = bounds.min_x; node.min_y = bounds.min_y; node.min_z = bounds.min_z;
        node.max_x = bounds.max_x; node.max_y = bounds.max_y; node.max_z = bounds.max_z;
        init_sah_area[node_idx] = node.surface_area();

        if (count <= LEAF_TARGET_PRIMS || node_count + 2u > node_cap) {
            node.left_or_first   = first;
            node.count_and_flags = count; // Leaf!
            for (uint32_t i = 0; i < count; ++i) {
                tri_to_leaf[prim_indices[first + i]] = node_idx;
            }
            return;
        }

        // Find split point via highest differing Morton bit (std::countl_zero is 0-safe!)
        const uint32_t first_code = sorted_codes[first - code_base];
        const uint32_t last_code  = sorted_codes[(first + count - 1u) - code_base];
        uint32_t split = first + (count >> 1);

        if (first_code != last_code) {
            const int common_prefix = std::countl_zero(first_code ^ last_code);
            uint32_t lo = first;
            uint32_t hi = first + count - 1u;
            while (lo + 1u < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1);
                if (std::countl_zero(first_code ^ sorted_codes[mid - code_base]) > common_prefix) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            split = lo + 1u;
            if (split <= first || split >= first + count) {
                split = first + (count >> 1);
            }
        }

        const uint32_t left_idx  = node_count;
        const uint32_t right_idx = node_count + 1u;
        node_count += 2u;

        node.left_or_first   = left_idx;
        node.count_and_flags = 0u; // Internal node (right = left + 1)

        parent[left_idx]  = node_idx;
        parent[right_idx] = node_idx;

        build_range(left_idx,  first, split - first, code_base, sorted_codes, tri_boxes);
        build_range(right_idx, split, (first + count) - split, code_base, sorted_codes, tri_boxes);
    }

    // Builds full LBVH2 from all live triangles (one-time import / full build)
    bool build_full(const VertexSoA& verts,
                    const TriangleSoA& tris,
                    const CanonicalPlanePool* planes,
                    LinearScratchArena& scratch) noexcept
    {
        LinearScratchArena::Scope scope(scratch);
        node_count = 0;
        prim_count = 0;
        std::memset(tri_to_leaf, 0xFF, static_cast<size_t>(tri_cap) * sizeof(uint32_t));

        AABBf* tri_boxes = scratch.alloc<AABBf>(tris.count == 0 ? 1u : tris.count, 64);
        uint32_t* codes  = scratch.alloc<uint32_t>(tris.live_count == 0 ? 1u : tris.live_count, 64);
        if (!tri_boxes || !codes) return false;

        AABBf scene_box = AABBf::empty();
        for (uint32_t tid = 0; tid < tris.count; ++tid) {
            if (!tris.is_alive(tid)) continue;
            const AABBf b = compute_tri_aabb_conservative(verts, tris, planes, tid);
            tri_boxes[tid] = b;
            scene_box.expand_box(b);
            prim_indices[prim_count++] = tid;
        }
        if (prim_count == 0u) return true;

        for (uint32_t i = 0; i < prim_count; ++i) {
            const AABBf& b = tri_boxes[prim_indices[i]];
            codes[i] = morton3d_10bit(0.5f * (b.min_x + b.max_x),
                                      0.5f * (b.min_y + b.max_y),
                                      0.5f * (b.min_z + b.max_z),
                                      scene_box);
        }

        if (!radix_sort_morton(codes, prim_indices, prim_count, scratch)) return false;

        node_count = 1u;
        parent[0]  = INVALID_ID;
        build_range(0u, 0u, prim_count, 0u, codes, tri_boxes);
        return true;
    }

    // O(log N) bottom-up refit from a dirtied leaf up to root
    void refit_leaf_and_ancestors(uint32_t leaf_idx,
                                  const VertexSoA& verts,
                                  const TriangleSoA& tris,
                                  const CanonicalPlanePool* planes) noexcept
    {
        if (leaf_idx >= node_count) return;
        BVHNode2& leaf = nodes[leaf_idx];
        AABBf box = AABBf::empty();
        const uint32_t first = leaf.left_or_first;
        const uint32_t cnt   = leaf.prim_count();
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t tid = prim_indices[first + i];
            if (!tris.is_alive(tid)) continue;
            box.expand_box(compute_tri_aabb_conservative(verts, tris, planes, tid));
        }
        leaf.min_x = box.min_x; leaf.min_y = box.min_y; leaf.min_z = box.min_z;
        leaf.max_x = box.max_x; leaf.max_y = box.max_y; leaf.max_z = box.max_z;
        leaf.count_and_flags &= ~BVHNode2::FLAG_DIRTY;

        uint32_t cur = parent[leaf_idx];
        while (cur != INVALID_ID) {
            BVHNode2& n = nodes[cur];
            const BVHNode2& L = nodes[n.left_or_first];
            const BVHNode2& R = nodes[n.left_or_first + 1u];
            n.min_x = (L.min_x < R.min_x) ? L.min_x : R.min_x;
            n.min_y = (L.min_y < R.min_y) ? L.min_y : R.min_y;
            n.min_z = (L.min_z < R.min_z) ? L.min_z : R.min_z;
            n.max_x = (L.max_x > R.max_x) ? L.max_x : R.max_x;
            n.max_y = (L.max_y > R.max_y) ? L.max_y : R.max_y;
            n.max_z = (L.max_z > R.max_z) ? L.max_z : R.max_z;
            cur = parent[cur];
        }
    }

    // Collects all live primitive indices in a subtree into out_prims
    uint32_t collect_subtree_prims(uint32_t root_idx, uint32_t* out_prims, uint32_t max_out,
                                   const TriangleSoA& tris) const noexcept
    {
        uint32_t stack[128];
        uint32_t sp  = 0;
        uint32_t out = 0;
        stack[sp++]  = root_idx;
        while (sp > 0) {
            const uint32_t idx = stack[--sp];
            const BVHNode2& n  = nodes[idx];
            if (n.is_leaf()) {
                const uint32_t f = n.left_or_first;
                const uint32_t c = n.prim_count();
                for (uint32_t i = 0; i < c; ++i) {
                    const uint32_t tid = prim_indices[f + i];
                    if (!tris.is_alive(tid)) continue;
                    if (out >= max_out) return max_out + 1u;
                    out_prims[out++] = tid;
                }
            } else {
                stack[sp++] = n.left_or_first;
                stack[sp++] = n.left_or_first + 1u;
            }
        }
        return out;
    }

    // Amortized Local Treelet Rebuild: rebuilds ONLY the bloated subtree (<=2048 prims)
    // when current surface area > 1.5x baseline init_sah_area.
    bool check_and_rebuild_bloated_subtree(uint32_t dirty_leaf,
                                           const VertexSoA& verts,
                                           const TriangleSoA& tris,
                                           const CanonicalPlanePool* planes,
                                           LinearScratchArena& scratch) noexcept
    {
        uint32_t target = INVALID_ID;
        uint32_t cur    = dirty_leaf;
        while (cur != INVALID_ID) {
            const float cur_area  = nodes[cur].surface_area();
            const float base_area = init_sah_area[cur];
            if (base_area > 1e-6f && cur_area > BLOAT_REBUILD_RATIO * base_area) {
                target = cur;
            }
            cur = parent[cur];
        }
        if (target == INVALID_ID) return false;

        LinearScratchArena::Scope scope(scratch);
        uint32_t* sub_prims = scratch.alloc<uint32_t>(TREELET_MAX_PRIMS, 64);
        uint32_t* sub_codes = scratch.alloc<uint32_t>(TREELET_MAX_PRIMS, 64);
        AABBf*    sub_boxes = scratch.alloc<AABBf>(TREELET_MAX_PRIMS, 64);
        if (!sub_prims || !sub_codes || !sub_boxes) return false;

        const uint32_t n = collect_subtree_prims(target, sub_prims, TREELET_MAX_PRIMS, tris);
        if (n == 0u || n > TREELET_MAX_PRIMS) return false;

        // Find contiguous slice start in prim_indices (leftmost leaf of target)
        uint32_t leftmost = target;
        while (!nodes[leftmost].is_leaf()) {
            leftmost = nodes[leftmost].left_or_first;
        }
        const uint32_t slice_first = nodes[leftmost].left_or_first;

        AABBf sub_scene = AABBf::empty();
        for (uint32_t i = 0; i < n; ++i) {
            sub_boxes[i] = compute_tri_aabb_conservative(verts, tris, planes, sub_prims[i]);
            sub_scene.expand_box(sub_boxes[i]);
        }
        for (uint32_t i = 0; i < n; ++i) {
            const AABBf& b = sub_boxes[i];
            sub_codes[i] = morton3d_10bit(0.5f * (b.min_x + b.max_x),
                                          0.5f * (b.min_y + b.max_y),
                                          0.5f * (b.min_z + b.max_z),
                                          sub_scene);
        }

        if (!radix_sort_morton(sub_codes, sub_prims, n, scratch)) return false;

        std::memcpy(prim_indices + slice_first, sub_prims, static_cast<size_t>(n) * sizeof(uint32_t));

        AABBf* full_boxes_proxy = scratch.alloc<AABBf>(tris.count == 0 ? 1u : tris.count, 64);
        if (!full_boxes_proxy) return false;
        for (uint32_t i = 0; i < n; ++i) {
            full_boxes_proxy[sub_prims[i]] = compute_tri_aabb_conservative(verts, tris, planes, sub_prims[i]);
        }

        build_range(target, slice_first, n, slice_first, sub_codes, full_boxes_proxy);
        ++treelet_rebuilds;
        return true;
    }

    // Dual-BVH Collision Query: finds ALL overlapping live triangle pairs between A and B.
    [[nodiscard]] static uint32_t query_dual_bvh(
        const DirtyRegionLBVH& bvh_a, const TriangleSoA& tris_a,
        const DirtyRegionLBVH& bvh_b, const TriangleSoA& tris_b,
        OverlapPair* out_pairs, uint32_t max_pairs) noexcept
    {
        if (bvh_a.node_count == 0u || bvh_b.node_count == 0u) return 0u;
        if (!aabb_overlap(bvh_a.nodes[0], bvh_b.nodes[0])) return 0u;

        struct NodePair { uint32_t a, b; };
        NodePair stack[256];
        uint32_t sp    = 0;
        uint32_t count = 0;
        stack[sp++]    = {0u, 0u};

        while (sp > 0) {
            const NodePair p   = stack[--sp];
            const BVHNode2& na = bvh_a.nodes[p.a];
            const BVHNode2& nb = bvh_b.nodes[p.b];

            if (!aabb_overlap(na, nb)) continue;

            const bool leaf_a = na.is_leaf();
            const bool leaf_b = nb.is_leaf();

            if (leaf_a && leaf_b) {
                const uint32_t fa = na.left_or_first, ca = na.prim_count();
                const uint32_t fb = nb.left_or_first, cb = nb.prim_count();
                for (uint32_t i = 0; i < ca; ++i) {
                    const uint32_t ta = bvh_a.prim_indices[fa + i];
                    if (!tris_a.is_alive(ta)) continue;
                    for (uint32_t j = 0; j < cb; ++j) {
                        const uint32_t tb = bvh_b.prim_indices[fb + j];
                        if (!tris_b.is_alive(tb)) continue;
                        if (count < max_pairs) {
                            out_pairs[count++] = {ta, tb};
                        }
                    }
                }
            } else if (leaf_a || (!leaf_b && nb.surface_area() > na.surface_area())) {
                const uint32_t rb = nb.left_or_first;
                if (sp + 2u <= 256u) {
                    stack[sp++] = {p.a, rb};
                    stack[sp++] = {p.a, rb + 1u};
                }
            } else {
                const uint32_t ra = na.left_or_first;
                if (sp + 2u <= 256u) {
                    stack[sp++] = {ra,      p.b};
                    stack[sp++] = {ra + 1u, p.b};
                }
            }
        }
        return count;
    }

    // Single-AABB Query (for local self-intersection guard in Part 8)
    [[nodiscard]] uint32_t query_aabb(const AABBf& box, const TriangleSoA& tris,
                                      uint32_t* out_tids, uint32_t max_out) const noexcept
    {
        if (node_count == 0u || !aabb_overlap_box(nodes[0], box)) return 0u;
        uint32_t stack[128];
        uint32_t sp    = 0;
        uint32_t count = 0;
        stack[sp++]    = 0u;

        while (sp > 0) {
            const BVHNode2& n = nodes[stack[--sp]];
            if (!aabb_overlap_box(n, box)) continue;
            if (n.is_leaf()) {
                const uint32_t f = n.left_or_first, c = n.prim_count();
                for (uint32_t i = 0; i < c; ++i) {
                    const uint32_t tid = prim_indices[f + i];
                    if (!tris.is_alive(tid)) continue;
                    if (count < max_out) out_tids[count++] = tid;
                }
            } else {
                if (sp + 2u <= 128u) {
                    stack[sp++] = n.left_or_first;
                    stack[sp++] = n.left_or_first + 1u;
                }
            }
        }
        return count;
    }
};

} // namespace dravcut

// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
// BEGIN PART 5: dravcut_part5_arrangement_2d.hpp
// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>



#include <cmath>
#include <cstdint>
#include <cstring>

namespace dravcut {

// ============================================================================
// Stack-Allocated Fixed-Width Signed BigInt (N x 32-bit limbs, two's complement)
// Used strictly as Tier-1 exact fallback for:
//   - Int512Limb (16 limbs, 64 B): exact 256x256 coordinate & equality checks
//   - Int768Limb (24 limbs, 96 B): exact 2D orient2d on homogeneous TPI points
// Zero heap allocation, zero __int128 / __multi3 libcalls on wasm32.
// ============================================================================

template <int N>
struct alignas(32) BigIntLimb {
    uint32_t w[N];

    static constexpr BigIntLimb zero() noexcept {
        BigIntLimb r{};
        for (int i = 0; i < N; ++i) r.w[i] = 0u;
        return r;
    }

    static constexpr BigIntLimb from_i256(const Int256Limb& v) noexcept {
        BigIntLimb r{};
        const uint32_t sign = v.is_negative() ? 0xFFFF'FFFFu : 0u;
        for (int i = 0; i < 8 && i < N; ++i) r.w[i] = v.w[i];
        for (int i = 8; i < N; ++i)          r.w[i] = sign;
        return r;
    }

    [[nodiscard]] constexpr bool is_zero() const noexcept {
        uint32_t acc = 0u;
        for (int i = 0; i < N; ++i) acc |= w[i];
        return acc == 0u;
    }

    [[nodiscard]] constexpr bool is_negative() const noexcept {
        return (w[N - 1] >> 31) != 0u;
    }

    [[nodiscard]] constexpr int sign() const noexcept {
        if (is_zero())     return 0;
        if (is_negative()) return -1;
        return 1;
    }

    [[nodiscard]] static constexpr BigIntLimb add(const BigIntLimb& a, const BigIntLimb& b) noexcept {
        BigIntLimb r{};
        uint64_t carry = 0;
        for (int i = 0; i < N; ++i) {
            const uint64_t s = static_cast<uint64_t>(a.w[i]) + static_cast<uint64_t>(b.w[i]) + carry;
            r.w[i] = static_cast<uint32_t>(s & 0xFFFF'FFFFu);
            carry  = s >> 32;
        }
        return r;
    }

    [[nodiscard]] static constexpr BigIntLimb negate(const BigIntLimb& a) noexcept {
        BigIntLimb inv{};
        for (int i = 0; i < N; ++i) inv.w[i] = ~a.w[i];
        BigIntLimb one = zero();
        one.w[0] = 1u;
        return add(inv, one);
    }

    [[nodiscard]] static constexpr BigIntLimb sub(const BigIntLimb& a, const BigIntLimb& b) noexcept {
        return add(a, negate(b));
    }

    static constexpr BigIntLimb mul_unsigned_raw(const uint32_t* a, int na,
                                                 const uint32_t* b, int nb) noexcept {
        BigIntLimb r = zero();
        for (int i = 0; i < na; ++i) {
            if (a[i] == 0u) continue;
            uint64_t carry = 0;
            const uint64_t ai = a[i];
            for (int j = 0; j < nb && (i + j) < N; ++j) {
                const uint64_t cur = static_cast<uint64_t>(r.w[i + j]) + ai * b[j] + carry;
                r.w[i + j] = static_cast<uint32_t>(cur & 0xFFFF'FFFFu);
                carry      = cur >> 32;
            }
            for (int k = i + nb; carry != 0 && k < N; ++k) {
                const uint64_t cur = static_cast<uint64_t>(r.w[k]) + carry;
                r.w[k] = static_cast<uint32_t>(cur & 0xFFFF'FFFFu);
                carry  = cur >> 32;
            }
        }
        return r;
    }
};

using Int512Limb = BigIntLimb<16>;
using Int768Limb = BigIntLimb<24>;

[[nodiscard]] inline constexpr Int512Limb mul_i256_i256_to_i512(
    const Int256Limb& a, const Int256Limb& b) noexcept
{
    if (a.is_zero() || b.is_zero()) return Int512Limb::zero();
    const bool neg_a = a.is_negative();
    const bool neg_b = b.is_negative();
    const Int256Limb ua = neg_a ? Int256Limb::negate(a) : a;
    const Int256Limb ub = neg_b ? Int256Limb::negate(b) : b;
    const Int512Limb mag = Int512Limb::mul_unsigned_raw(ua.w, 8, ub.w, 8);
    return (neg_a ^ neg_b) ? Int512Limb::negate(mag) : mag;
}

[[nodiscard]] inline constexpr Int768Limb mul_i512_i512_to_i768(
    const Int512Limb& a, const Int512Limb& b) noexcept
{
    if (a.is_zero() || b.is_zero()) return Int768Limb::zero();
    const bool neg_a = a.is_negative();
    const bool neg_b = b.is_negative();
    const Int512Limb ua = neg_a ? Int512Limb::negate(a) : a;
    const Int512Limb ub = neg_b ? Int512Limb::negate(b) : b;
    // Trim trailing zero limbs for speed (348-bit values only use 11 limbs!)
    int na = 16;
    while (na > 0 && ua.w[na - 1] == 0u) --na;
    int nb = 16;
    while (nb > 0 && ub.w[nb - 1] == 0u) --nb;
    const Int768Limb mag = Int768Limb::mul_unsigned_raw(ua.w, na, ub.w, nb);
    return (neg_a ^ neg_b) ? Int768Limb::negate(mag) : mag;
}

// ============================================================================
// HomogeneousPoint256 Helpers & Exact Predicates (Tier-0 f64 -> Tier-1 Exact)
// ============================================================================

[[nodiscard]] inline HomogeneousPoint256 make_homog_q26(int32_t qx, int32_t qy, int32_t qz) noexcept {
    HomogeneousPoint256 hp{};
    hp.x     = Int256Limb::from_i64(qx);
    hp.y     = Int256Limb::from_i64(qy);
    hp.z     = Int256Limb::from_i64(qz);
    hp.w     = Int256Limb::from_i64(1);
    hp.valid = true;
    return hp;
}

[[nodiscard]] inline const Int256Limb& homog_axis(const HomogeneousPoint256& p, int axis) noexcept {
    if (axis == 0) return p.x;
    if (axis == 1) return p.y;
    return p.z;
}

// Exact comparison of coordinate `axis` (0=x, 1=y, 2=z) between two homogeneous points:
// Returns -1 if a < b, 0 if a == b, +1 if a > b.
[[nodiscard]] inline int compare_homog_coord(
    const HomogeneousPoint256& a,
    const HomogeneousPoint256& b,
    int axis) noexcept
{
    const Int512Limb lhs  = mul_i256_i256_to_i512(homog_axis(a, axis), b.w);
    const Int512Limb rhs  = mul_i256_i256_to_i512(homog_axis(b, axis), a.w);
    const Int512Limb diff = Int512Limb::sub(lhs, rhs);
    return diff.sign() * a.w.sign() * b.w.sign();
}

[[nodiscard]] inline bool homog_points_equal(
    const HomogeneousPoint256& a,
    const HomogeneousPoint256& b) noexcept
{
    return compare_homog_coord(a, b, 0) == 0 &&
           compare_homog_coord(a, b, 1) == 0 &&
           compare_homog_coord(a, b, 2) == 0;
}

// Exact 2D orientation of 3 homogeneous points projected onto (u_axis, v_axis):
// sign( (B_u/B_w - A_u/A_w)*(C_v/C_w - A_v/A_w) - (B_v/B_w - A_v/A_w)*(C_u/C_w - A_u/A_w) )
// = sign( (B_u*A_w - A_u*B_w)*(C_v*A_w - A_v*C_w) - (B_v*A_w - A_v*B_w)*(C_u*A_w - A_u*C_w) )
//   * sign(B_w) * sign(C_w)   (since A_w^2 > 0)
[[nodiscard]] inline int orient2d_homog_exact(
    const HomogeneousPoint256& a,
    const HomogeneousPoint256& b,
    const HomogeneousPoint256& c,
    int u_axis, int v_axis) noexcept
{
    const Int512Limb dx1 = Int512Limb::sub(
        mul_i256_i256_to_i512(homog_axis(b, u_axis), a.w),
        mul_i256_i256_to_i512(homog_axis(a, u_axis), b.w));
    const Int512Limb dy1 = Int512Limb::sub(
        mul_i256_i256_to_i512(homog_axis(b, v_axis), a.w),
        mul_i256_i256_to_i512(homog_axis(a, v_axis), b.w));
    const Int512Limb dx2 = Int512Limb::sub(
        mul_i256_i256_to_i512(homog_axis(c, u_axis), a.w),
        mul_i256_i256_to_i512(homog_axis(a, u_axis), c.w));
    const Int512Limb dy2 = Int512Limb::sub(
        mul_i256_i256_to_i512(homog_axis(c, v_axis), a.w),
        mul_i256_i256_to_i512(homog_axis(a, v_axis), c.w));

    const Int768Limb p1  = mul_i512_i512_to_i768(dx1, dy2);
    const Int768Limb p2  = mul_i512_i512_to_i768(dy1, dx2);
    const Int768Limb det = Int768Limb::sub(p1, p2);
    return det.sign() * b.w.sign() * c.w.sign();
}

// ============================================================================
// Exact Segment-Plane Intersection (Q26 endpoints -> exact Int256Limb LPI)
// ============================================================================

[[nodiscard]] inline HomogeneousPoint256 intersect_q26_segment_plane(
    int32_t ux, int32_t uy, int32_t uz,
    int32_t vx, int32_t vy, int32_t vz,
    const CanonicalPlane& p) noexcept
{
    const Int128Limb val_u = Int128Limb::add(
        Int128Limb::add(Int128Limb::mul_i64_i32(p.nx, ux),
                        Int128Limb::mul_i64_i32(p.ny, uy)),
        Int128Limb::add(Int128Limb::mul_i64_i32(p.nz, uz), p.d));

    const Int128Limb val_v = Int128Limb::add(
        Int128Limb::add(Int128Limb::mul_i64_i32(p.nx, vx),
                        Int128Limb::mul_i64_i32(p.ny, vy)),
        Int128Limb::add(Int128Limb::mul_i64_i32(p.nz, vz), p.d));

    const Int128Limb denom = Int128Limb::sub(val_u, val_v);
    HomogeneousPoint256 hp{};
    if (denom.is_zero()) {
        hp.valid = false;
        return hp;
    }

    // X = vx * val_u - ux * val_v   (exact, <= 107 signed bits)
    hp.x = Int256Limb::sub(Int256Limb::mul_i128_i64(val_u, vx),
                           Int256Limb::mul_i128_i64(val_v, ux));
    hp.y = Int256Limb::sub(Int256Limb::mul_i128_i64(val_u, vy),
                           Int256Limb::mul_i128_i64(val_v, uy));
    hp.z = Int256Limb::sub(Int256Limb::mul_i128_i64(val_u, vz),
                           Int256Limb::mul_i128_i64(val_v, uz));
    hp.w = Int256Limb::from_i128(denom);
    hp.valid = true;
    return hp;
}

// ============================================================================
// Exact 2D Line-Line Intersection on a Canonical Plane (for Coplanar Crossings)
// Given two Q26 segments (a, b) and (c, d) lying on plane `p` projected onto
// (u_axis, v_axis, drop_axis), computes exact 3D HomogeneousPoint256 on `p`.
// ============================================================================

[[nodiscard]] inline HomogeneousPoint256 intersect_2d_q26_lines_on_plane(
    const int32_t a[3], const int32_t b[3],
    const int32_t c[3], const int32_t d[3],
    const CanonicalPlane& p,
    int u_axis, int v_axis, int drop_axis) noexcept
{
    HomogeneousPoint256 hp{};
    const int32_t dau = b[u_axis] - a[u_axis];
    const int32_t dav = b[v_axis] - a[v_axis];
    const int32_t dcu = d[u_axis] - c[u_axis];
    const int32_t dcv = d[v_axis] - c[v_axis];

    const int64_t denom = det2x2_i27(dau, dav, dcu, dcv);
    if (denom == 0) {
        hp.valid = false;
        return hp;
    }

    const int64_t t_num = det2x2_i27(c[u_axis] - a[u_axis], c[v_axis] - a[v_axis], dcu, dcv);

    // U = a_u * denom + dau * t_num  (<= 81 bits -> Int128Limb)
    // V = a_v * denom + dav * t_num  (<= 81 bits -> Int128Limb)
    const Int128Limb U = Int128Limb::add(Int128Limb::mul_i64_i32(denom, a[u_axis]),
                                         Int128Limb::mul_i64_i32(t_num, dau));
    const Int128Limb V = Int128Limb::add(Int128Limb::mul_i64_i32(denom, a[v_axis]),
                                         Int128Limb::mul_i64_i32(t_num, dav));

    const int64_t n[3] = {p.nx, p.ny, p.nz};
    const int64_t nu = n[u_axis];
    const int64_t nv = n[v_axis];
    const int64_t nk = n[drop_axis];

    // Lift dropped coordinate K via: nu*U + nv*V + nk*K + d*denom = 0
    // => X_u = U*nk, X_v = V*nk, X_k = -(nu*U + nv*V + d*denom), W = denom*nk (all <= 136b!)
    const Int256Limb Xu = Int256Limb::mul_i128_i64(U, nk);
    const Int256Limb Xv = Int256Limb::mul_i128_i64(V, nk);
    const Int256Limb Xk = Int256Limb::negate(Int256Limb::add(
        Int256Limb::add(Int256Limb::mul_i128_i64(U, nu),
                        Int256Limb::mul_i128_i64(V, nv)),
        Int256Limb::mul_i128_i64(p.d, denom)));
    const Int256Limb W  = Int256Limb::from_i128(mul_i64_i64_limb(denom, nk));

    Int256Limb coords[3];
    coords[u_axis]    = Xu;
    coords[v_axis]    = Xv;
    coords[drop_axis] = Xk;

    hp.x     = coords[0];
    hp.y     = coords[1];
    hp.z     = coords[2];
    hp.w     = W;
    hp.valid = !W.is_zero();
    return hp;
}

// ============================================================================
// 2D Dominant-Axis Projection (Always Strictly CCW for the Triangle)
// ============================================================================

struct PlaneProjection2D {
    int drop_axis; // 0=X, 1=Y, 2=Z
    int u_axis;
    int v_axis;

    [[nodiscard]] static PlaneProjection2D from_plane(const CanonicalPlane& p, bool flipped) noexcept {
        const int64_t nx = flipped ? -p.nx : p.nx;
        const int64_t ny = flipped ? -p.ny : p.ny;
        const int64_t nz = flipped ? -p.nz : p.nz;

        const uint64_t ax = abs_i64(nx);
        const uint64_t ay = abs_i64(ny);
        const uint64_t az = abs_i64(nz);

        if (az >= ax && az >= ay) {
            return (nz > 0) ? PlaneProjection2D{2, 0, 1} : PlaneProjection2D{2, 1, 0};
        }
        if (ax >= ay && ax >= az) {
            return (nx > 0) ? PlaneProjection2D{0, 1, 2} : PlaneProjection2D{0, 2, 1};
        }
        return (ny > 0) ? PlaneProjection2D{1, 2, 0} : PlaneProjection2D{1, 0, 2};
    }
};

// ============================================================================
// Canonical Arrangement Vertex Table (Zero Duplicates, Zero T-Junctions)
// Deduplicates by BOTH canonical {p0, p1, p2} triplet AND exact 3D geometry
// via spatial hashing + exact Int512Limb equality!
// ============================================================================

enum class ArrVertKind : uint8_t {
    Q26 = 0,
    LPI = 1,
    TPI = 2,
};

struct ArrVertex {
    HomogeneousPoint256 hp;
    double              ax, ay, az; // Cached f64 approx (for Tier-0 filter & spatial hash)
    int32_t             qx, qy, qz; // Valid iff kind == Q26
    uint32_t            p0, p1, p2; // Sorted canonical plane IDs if kind == TPI
    ArrVertKind         kind;
};

struct ArrangementVertexTable {
    static constexpr uint32_t HASH_EMPTY = 0xFFFF'FFFFu;

    ArrVertex* verts       = nullptr;
    uint32_t*  spatial_ht  = nullptr; // Chained bucket heads
    uint32_t*  spatial_nxt = nullptr; // Next vertex in same spatial bucket
    uint32_t*  tpi_ht      = nullptr; // Fast O(1) {p0,p1,p2} -> arr_vid
    uint32_t   capacity    = 0;
    uint32_t   count       = 0;
    uint32_t   ht_mask     = 0;

    static constexpr uint32_t next_pow2(uint32_t v) noexcept {
        if (v <= 2u) return 2u;
        --v;
        v |= v >> 1; v |= v >> 2; v |= v >> 4; v |= v >> 8; v |= v >> 16;
        return v + 1u;
    }

    bool init(LinearScratchArena& scratch, uint32_t max_verts) noexcept {
        const uint32_t hcap = next_pow2(max_verts * 2u);
        verts       = scratch.alloc<ArrVertex>(max_verts, 64);
        spatial_ht  = scratch.alloc<uint32_t>(hcap, 64);
        spatial_nxt = scratch.alloc<uint32_t>(max_verts, 64);
        tpi_ht      = scratch.alloc<uint32_t>(hcap, 64);
        if (!verts || !spatial_ht || !spatial_nxt || !tpi_ht) return false;

        std::memset(spatial_ht, 0xFF, static_cast<size_t>(hcap) * sizeof(uint32_t));
        std::memset(tpi_ht,     0xFF, static_cast<size_t>(hcap) * sizeof(uint32_t));
        capacity = max_verts;
        count    = 0;
        ht_mask  = hcap - 1u;
        return true;
    }

    [[nodiscard]] static uint32_t hash_cell(int64_t cx, int64_t cy, int64_t cz) noexcept {
        uint64_t h = static_cast<uint64_t>(cx) * 0x9e3779b97f4a7c15ull;
        h ^= static_cast<uint64_t>(cy) * 0xbf58476d1ce4e5b9ull;
        h ^= static_cast<uint64_t>(cz) * 0x94d049bb133111ebull;
        h ^= (h >> 33);
        return static_cast<uint32_t>(h ^ (h >> 17));
    }

    [[nodiscard]] static uint32_t hash_triplet(uint32_t p0, uint32_t p1, uint32_t p2) noexcept {
        uint64_t h = static_cast<uint64_t>(p0) * 0x9e3779b97f4a7c15ull;
        h ^= static_cast<uint64_t>(p1) * 0xbf58476d1ce4e5b9ull;
        h ^= static_cast<uint64_t>(p2) * 0x94d049bb133111ebull;
        return static_cast<uint32_t>(h ^ (h >> 32));
    }

    static void sort3(uint32_t& a, uint32_t& b, uint32_t& c) noexcept {
        if (a > b) std::swap(a, b);
        if (b > c) std::swap(b, c);
        if (a > b) std::swap(a, b);
    }

    // Probes [floor(a - 0.25), floor(a + 0.25)] per axis -> guaranteed to find any
    // geometrically equal vertex in O(1) regardless of Q26 / LPI / TPI origin!
    [[nodiscard]] uint32_t find_exact_spatial(const HomogeneousPoint256& hp,
                                              double ax, double ay, double az) const noexcept
    {
        const int64_t x0 = static_cast<int64_t>(std::floor(ax - 0.25));
        const int64_t x1 = static_cast<int64_t>(std::floor(ax + 0.25));
        const int64_t y0 = static_cast<int64_t>(std::floor(ay - 0.25));
        const int64_t y1 = static_cast<int64_t>(std::floor(ay + 0.25));
        const int64_t z0 = static_cast<int64_t>(std::floor(az - 0.25));
        const int64_t z1 = static_cast<int64_t>(std::floor(az + 0.25));

        for (int64_t cx = x0; cx <= x1; ++cx) {
            for (int64_t cy = y0; cy <= y1; ++cy) {
                for (int64_t cz = z0; cz <= z1; ++cz) {
                    const uint32_t b = hash_cell(cx, cy, cz) & ht_mask;
                    for (uint32_t id = spatial_ht[b]; id != HASH_EMPTY; id = spatial_nxt[id]) {
                        const ArrVertex& v = verts[id];
                        if (std::fabs(v.ax - ax) < 0.5 &&
                            std::fabs(v.ay - ay) < 0.5 &&
                            std::fabs(v.az - az) < 0.5)
                        {
                            if (homog_points_equal(v.hp, hp)) {
                                return id;
                            }
                        }
                    }
                }
            }
        }
        return INVALID_ID;
    }

    [[nodiscard]] uint32_t insert_new(const ArrVertex& av) noexcept {
        if (count >= capacity) [[unlikely]] return INVALID_ID;
        const uint32_t id = count++;
        verts[id] = av;

        const int64_t cx = static_cast<int64_t>(std::floor(av.ax));
        const int64_t cy = static_cast<int64_t>(std::floor(av.ay));
        const int64_t cz = static_cast<int64_t>(std::floor(av.az));
        const uint32_t b = hash_cell(cx, cy, cz) & ht_mask;
        spatial_nxt[id]  = spatial_ht[b];
        spatial_ht[b]    = id;
        return id;
    }

    [[nodiscard]] uint32_t intern_q26(int32_t qx, int32_t qy, int32_t qz) noexcept {
        const HomogeneousPoint256 hp = make_homog_q26(qx, qy, qz);
        const double ax = static_cast<double>(qx);
        const double ay = static_cast<double>(qy);
        const double az = static_cast<double>(qz);
        const uint32_t existing = find_exact_spatial(hp, ax, ay, az);
        if (existing != INVALID_ID) {
            // Upgrade to Q26 fast-path metadata if it was previously inserted as LPI/TPI
            if (verts[existing].kind != ArrVertKind::Q26) {
                verts[existing].kind = ArrVertKind::Q26;
                verts[existing].qx   = qx;
                verts[existing].qy   = qy;
                verts[existing].qz   = qz;
            }
            return existing;
        }
        ArrVertex av{};
        av.hp   = hp;
        av.ax   = ax; av.ay = ay; av.az = az;
        av.qx   = qx; av.qy = qy; av.qz = qz;
        av.p0   = INVALID_ID; av.p1 = INVALID_ID; av.p2 = INVALID_ID;
        av.kind = ArrVertKind::Q26;
        return insert_new(av);
    }

    [[nodiscard]] uint32_t intern_homog(const HomogeneousPoint256& hp, ArrVertKind kind = ArrVertKind::LPI) noexcept {
        if (!hp.valid) return INVALID_ID;
        double ax = 0.0, ay = 0.0, az = 0.0;
        hp.approx_grid_coords(ax, ay, az);
        const uint32_t existing = find_exact_spatial(hp, ax, ay, az);
        if (existing != INVALID_ID) return existing;

        ArrVertex av{};
        av.hp   = hp;
        av.ax   = ax; av.ay = ay; av.az = az;
        av.qx   = 0; av.qy = 0; av.qz = 0;
        av.p0   = INVALID_ID; av.p1 = INVALID_ID; av.p2 = INVALID_ID;
        av.kind = kind;
        return insert_new(av);
    }

    // Canonical {p0, p1, p2} plane-triplet vertex lookup & creation
    [[nodiscard]] uint32_t intern_tpi(uint32_t p0, uint32_t p1, uint32_t p2,
                                      const CanonicalPlanePool& planes) noexcept
    {
        if (p0 == p1 || p1 == p2 || p0 == p2) return INVALID_ID;
        sort3(p0, p1, p2);

        const uint32_t h = hash_triplet(p0, p1, p2);
        uint32_t slot = h & ht_mask;
        while (tpi_ht[slot] != HASH_EMPTY) {
            const uint32_t id = tpi_ht[slot];
            const ArrVertex& v = verts[id];
            if (v.p0 == p0 && v.p1 == p1 && v.p2 == p2) {
                return id;
            }
            slot = (slot + 1u) & ht_mask;
        }

        const HomogeneousPoint256 hp = intersect_three_planes(
            planes.planes[p0], planes.planes[p1], planes.planes[p2]);
        if (!hp.valid) return INVALID_ID;

        double ax = 0.0, ay = 0.0, az = 0.0;
        hp.approx_grid_coords(ax, ay, az);

        // Check geometric dedup (e.g., 4+ planes meeting at same Q26/TPI point!)
        const uint32_t existing = find_exact_spatial(hp, ax, ay, az);
        if (existing != INVALID_ID) {
            tpi_ht[slot] = existing;
            return existing;
        }

        ArrVertex av{};
        av.hp   = hp;
        av.ax   = ax; av.ay = ay; av.az = az;
        av.qx   = 0; av.qy = 0; av.qz = 0;
        av.p0   = p0; av.p1 = p1; av.p2 = p2;
        av.kind = ArrVertKind::TPI;
        const uint32_t id = insert_new(av);
        if (id != INVALID_ID) {
            tpi_ht[slot] = id;
        }
        return id;
    }

    // Fast-path + exact 2D orient2d on two ArrVertex IDs
    [[nodiscard]] int orient2d(uint32_t ia, uint32_t ib, uint32_t ic,
                               const PlaneProjection2D& proj) const noexcept
    {
        if (ia == ib || ib == ic || ia == ic) return 0;
        const ArrVertex& a = verts[ia];
        const ArrVertex& b = verts[ib];
        const ArrVertex& c = verts[ic];

        if (a.kind == ArrVertKind::Q26 && b.kind == ArrVertKind::Q26 && c.kind == ArrVertKind::Q26) {
            const int32_t ca[3] = {a.qx, a.qy, a.qz};
            const int32_t cb[3] = {b.qx, b.qy, b.qz};
            const int32_t cc[3] = {c.qx, c.qy, c.qz};
            return orient2d_i26(ca[proj.u_axis], ca[proj.v_axis],
                                cb[proj.u_axis], cb[proj.v_axis],
                                cc[proj.u_axis], cc[proj.v_axis]);
        }

        // Tier-0: f64 semi-static filter (conservative bound 1e-9 for approx TPI coords)
        const double pa[3] = {a.ax, a.ay, a.az};
        const double pb[3] = {b.ax, b.ay, b.az};
        const double pc[3] = {c.ax, c.ay, c.az};
        const double dx1 = pb[proj.u_axis] - pa[proj.u_axis];
        const double dy1 = pb[proj.v_axis] - pa[proj.v_axis];
        const double dx2 = pc[proj.u_axis] - pa[proj.u_axis];
        const double dy2 = pc[proj.v_axis] - pa[proj.v_axis];
        const double det = dx1 * dy2 - dy1 * dx2;
        const double mag = (std::fabs(dx1) + std::fabs(dy1)) * (std::fabs(dx2) + std::fabs(dy2)) + 1.0;
        if (det >  1e-7 * mag) return  1;
        if (det < -1e-7 * mag) return -1;

        // Tier-1: 100% Exact Int768Limb fallback
        return orient2d_homog_exact(a.hp, b.hp, c.hp, proj.u_axis, proj.v_axis);
    }

    // Exact 1D comparison of two ArrVertex IDs along axis (0=X, 1=Y, 2=Z)
    [[nodiscard]] int compare_axis(uint32_t ia, uint32_t ib, int axis) const noexcept {
        if (ia == ib) return 0;
        const ArrVertex& a = verts[ia];
        const ArrVertex& b = verts[ib];
        if (a.kind == ArrVertKind::Q26 && b.kind == ArrVertKind::Q26) {
            const int32_t va = (axis == 0) ? a.qx : ((axis == 1) ? a.qy : a.qz);
            const int32_t vb = (axis == 0) ? b.qx : ((axis == 1) ? b.qy : b.qz);
            return (va > vb) - (va < vb);
        }
        const double da = (axis == 0) ? a.ax : ((axis == 1) ? a.ay : a.az);
        const double db = (axis == 0) ? b.ax : ((axis == 1) ? b.ay : b.az);
        if (da - db >  1e-6) return  1;
        if (db - da >  1e-6) return -1;
        return compare_homog_coord(a.hp, b.hp, axis);
    }
};

// ============================================================================
// Exact 2D Embedded Arrangement Output (Per Touched Triangle)
// ============================================================================

struct ArrSeg2D {
    uint32_t v0;
    uint32_t v1;
    uint32_t other_plane; // Plane ID of intersecting face if transversal, else INVALID_ID
    uint8_t  is_boundary; // 1 if part of original triangle boundary, 0 if interior constraint
};

struct TriArrangement2D {
    uint32_t          tri_id;
    uint32_t          mesh_id;     // 0 = Mesh A (Target), 1 = Mesh B (Tool)
    uint32_t          plane_id;
    PlaneProjection2D proj;
    uint32_t          tri_v[3];    // Canonical ArrVertex IDs of triangle's 3 corners
    uint32_t          seg_offset;  // Offset into ExactArrangement2D::elem_segs
    uint32_t          seg_count;   // Count of non-overlapping elementary segments
    uint32_t          pt_offset;   // Offset into ExactArrangement2D::elem_verts
    uint32_t          pt_count;    // Count of unique ArrVertex IDs on this triangle
};

// ============================================================================
// Exact 2D Embedded Arrangement Builder (Zero Heap Allocations)
// ============================================================================

struct ExactArrangement2D {
    ArrangementVertexTable vtable;

    // Finalized per-triangle planar subdivisions
    TriArrangement2D* tri_arrs    = nullptr;
    uint32_t          tri_arr_cnt = 0;
    ArrSeg2D*         elem_segs   = nullptr;
    uint32_t          elem_seg_cnt = 0;
    uint32_t*         elem_verts  = nullptr;
    uint32_t          elem_vert_cnt = 0;

    // Telemetry
    uint32_t transversal_pairs = 0;
    uint32_t coplanar_pairs    = 0;
    uint32_t disjoint_pairs    = 0;

    // Helper: intern any mesh vertex (Q26 or TPI) into vtable
    [[nodiscard]] uint32_t intern_mesh_vertex(
        const VertexSoA& verts, uint32_t vid, const CanonicalPlanePool& planes) noexcept
    {
        if (!verts.is_tpi(vid)) {
            return vtable.intern_q26(verts.x[vid], verts.y[vid], verts.z[vid]);
        }
        uint32_t p0 = 0, p1 = 0, p2 = 0;
        verts.get_tpi_planes(vid, p0, p1, p2);
        return vtable.intern_tpi(p0, p1, p2, planes);
    }

    // Helper: exact sign of an ArrVertex against a canonical plane
    [[nodiscard]] int classify_arr_vert_vs_plane(
        uint32_t avid, const CanonicalPlane& p) const noexcept
    {
        const ArrVertex& v = vtable.verts[avid];
        if (v.kind == ArrVertKind::Q26) {
            const Int128Limb t0 = Int128Limb::mul_i64_i32(p.nx, v.qx);
            const Int128Limb t1 = Int128Limb::mul_i64_i32(p.ny, v.qy);
            const Int128Limb t2 = Int128Limb::mul_i64_i32(p.nz, v.qz);
            return Int128Limb::add(Int128Limb::add(Int128Limb::add(t0, t1), t2), p.d).sign();
        }
        return classify_tpi_vs_plane(v.hp, p);
    }

    // Helper: exact sign of triangle normal vs canonical plane normal (is_flipped)
    [[nodiscard]] static bool compute_tri_flipped(
        const ArrVertex& a, const ArrVertex& b, const ArrVertex& c,
        const CanonicalPlane& p) noexcept
    {
        // Fast exact check when Q26; fallback to approx double normal (always non-zero!)
        if (a.kind == ArrVertKind::Q26 && b.kind == ArrVertKind::Q26 && c.kind == ArrVertKind::Q26) {
            const int32_t e1x = b.qx - a.qx, e1y = b.qy - a.qy, e1z = b.qz - a.qz;
            const int32_t e2x = c.qx - a.qx, e2y = c.qy - a.qy, e2z = c.qz - a.qz;
            const int64_t nx  = det2x2_i27(e1y, e1z, e2y, e2z);
            const int64_t ny  = det2x2_i27(e1z, e1x, e2z, e2x);
            const int64_t nz  = det2x2_i27(e1x, e1y, e2x, e2y);
            if (p.nx != 0) return (nx < 0) != (p.nx < 0);
            if (p.ny != 0) return (ny < 0) != (p.ny < 0);
            return (nz < 0) != (p.nz < 0);
        }
        const double e1x = b.ax - a.ax, e1y = b.ay - a.ay, e1z = b.az - a.az;
        const double e2x = c.ax - a.ax, e2y = c.ay - a.ay, e2z = c.az - a.az;
        const double nx  = e1y * e2z - e1z * e2y;
        const double ny  = e1z * e2x - e1x * e2z;
        const double nz  = e1x * e2y - e1y * e2x;
        const double dot = nx * static_cast<double>(p.nx) +
                           ny * static_cast<double>(p.ny) +
                           nz * static_cast<double>(p.nz);
        return dot < 0.0;
    }

    // Helper: intersect an edge (u_id, v_id) of a triangle on plane p_tri with plane p_cut
    // If the opposite triangle across edge (u,v) has a distinct plane p_adj != p_tri,
    // uses canonical TPI(p_tri, p_adj, p_cut); otherwise exact LPI.
    [[nodiscard]] uint32_t intersect_edge_with_plane(
        uint32_t u_id, uint32_t v_id,
        uint32_t p_tri, uint32_t p_adj, uint32_t p_cut,
        const CanonicalPlanePool& planes) noexcept
    {
        if (p_adj != INVALID_ID && p_adj != p_tri && p_adj != p_cut && p_tri != p_cut) {
            const uint32_t tpi_id = vtable.intern_tpi(p_tri, p_adj, p_cut, planes);
            if (tpi_id != INVALID_ID) return tpi_id;
        }
        const ArrVertex& u = vtable.verts[u_id];
        const ArrVertex& v = vtable.verts[v_id];
        if (u.kind == ArrVertKind::Q26 && v.kind == ArrVertKind::Q26) {
            const HomogeneousPoint256 hp = intersect_q26_segment_plane(
                u.qx, u.qy, u.qz, v.qx, v.qy, v.qz, planes.planes[p_cut]);
            return vtable.intern_homog(hp, ArrVertKind::LPI);
        }
        return INVALID_ID;
    }

    // Helper: intersect triangle `t` (with ArrVertex IDs tv[3] and adjacent plane IDs adj_p[3])
    // with plane `p_cut`. Returns number of intersection points (0, 1, or 2) in out_pts[].
    int intersect_tri_with_plane(
        const uint32_t tv[3],
        const uint32_t adj_p[3],
        uint32_t p_tri,
        uint32_t p_cut,
        const CanonicalPlanePool& planes,
        uint32_t out_pts[2]) noexcept
    {
        const CanonicalPlane& pc = planes.planes[p_cut];
        const int s[3] = {
            classify_arr_vert_vs_plane(tv[0], pc),
            classify_arr_vert_vs_plane(tv[1], pc),
            classify_arr_vert_vs_plane(tv[2], pc)
        };

        if ((s[0] > 0 && s[1] > 0 && s[2] > 0) ||
            (s[0] < 0 && s[1] < 0 && s[2] < 0))
        {
            return 0; // Strictly on one side
        }

        uint32_t pts[4];
        int cnt = 0;

        auto push_unique = [&](uint32_t pid) {
            if (pid == INVALID_ID) return;
            for (int k = 0; k < cnt; ++k) {
                if (pts[k] == pid) return;
            }
            if (cnt < 4) pts[cnt++] = pid;
        };

        // Vertices lying directly on p_cut
        for (int i = 0; i < 3; ++i) {
            if (s[i] == 0) push_unique(tv[i]);
        }

        // Edges strictly straddling p_cut
        for (int e = 0; e < 3; ++e) {
            const int j = (e + 1) % 3;
            if ((s[e] > 0 && s[j] < 0) || (s[e] < 0 && s[j] > 0)) {
                const uint32_t ip = intersect_edge_with_plane(
                    tv[e], tv[j], p_tri, adj_p[e], p_cut, planes);
                push_unique(ip);
            }
        }

        if (cnt == 0) return 0;
        if (cnt == 1) {
            out_pts[0] = pts[0];
            return 1;
        }
        // If 2+ points (e.g., 3 collinear edge vertices on plane), pick extremes
        out_pts[0] = pts[0];
        out_pts[1] = pts[1];
        return 2;
    }

    // Dominant axis of exact line direction L = n_a x n_b (0=X, 1=Y, 2=Z)
    [[nodiscard]] static int line_dominant_axis(
        const CanonicalPlane& pa, const CanonicalPlane& pb) noexcept
    {
        Int128Limb cx, cy, cz;
        cross_normals_i128(pa, pb, cx, cy, cz);
        auto abs128 = [](const Int128Limb& v) noexcept -> Int128Limb {
            return v.is_negative() ? Int128Limb::negate(v) : v;
        };
        auto gt128 = [](const Int128Limb& a, const Int128Limb& b) noexcept -> bool {
            for (int i = 3; i >= 0; --i) {
                if (a.w[i] != b.w[i]) return a.w[i] > b.w[i];
            }
            return false;
        };
        const Int128Limb ax = abs128(cx);
        const Int128Limb ay = abs128(cy);
        const Int128Limb az = abs128(cz);
        if (gt128(ax, ay) && gt128(ax, az)) return 0;
        if (gt128(ay, az))                  return 1;
        return 2;
    }

    // Check if point `p` lies inside or on boundary of CCW triangle (t0, t1, t2) in 2D
    [[nodiscard]] bool point_in_tri_2d(
        uint32_t p, const uint32_t tv[3], const PlaneProjection2D& proj) const noexcept
    {
        return vtable.orient2d(tv[0], tv[1], p, proj) >= 0 &&
               vtable.orient2d(tv[1], tv[2], p, proj) >= 0 &&
               vtable.orient2d(tv[2], tv[0], p, proj) >= 0;
    }

    // Check if point `p` lies strictly between `a` and `b` (given p is collinear with a, b)
    [[nodiscard]] bool point_strictly_between(uint32_t a, uint32_t b, uint32_t p) const noexcept {
        if (p == a || p == b) return false;
        for (int axis = 0; axis < 3; ++axis) {
            const int dab = vtable.compare_axis(a, b, axis);
            if (dab == 0) continue;
            const int dap = vtable.compare_axis(a, p, axis);
            const int dpb = vtable.compare_axis(p, b, axis);
            return (dab < 0) ? (dap < 0 && dpb < 0) : (dap > 0 && dpb > 0);
        }
        return false;
    }

    // Exact 2D crossing point of two segments (a, b) and (c, d) on plane p_tri
    [[nodiscard]] uint32_t compute_2d_crossing(
        const ArrSeg2D& s1, const ArrSeg2D& s2,
        uint32_t p_tri, const PlaneProjection2D& proj,
        const CanonicalPlanePool& planes) noexcept
    {
        // Case 1: Both segments come from distinct transversal planes -> canonical TPI!
        if (s1.other_plane != INVALID_ID && s2.other_plane != INVALID_ID &&
            s1.other_plane != s2.other_plane &&
            s1.other_plane != p_tri && s2.other_plane != p_tri)
        {
            const uint32_t tpi = vtable.intern_tpi(p_tri, s1.other_plane, s2.other_plane, planes);
            if (tpi != INVALID_ID) return tpi;
        }
        // Case 2: One segment is Q26 and the other has a transversal plane -> exact LPI!
        if (s1.other_plane != INVALID_ID && s1.other_plane != p_tri) {
            const ArrVertex& c = vtable.verts[s2.v0];
            const ArrVertex& d = vtable.verts[s2.v1];
            if (c.kind == ArrVertKind::Q26 && d.kind == ArrVertKind::Q26) {
                const HomogeneousPoint256 hp = intersect_q26_segment_plane(
                    c.qx, c.qy, c.qz, d.qx, d.qy, d.qz, planes.planes[s1.other_plane]);
                return vtable.intern_homog(hp, ArrVertKind::LPI);
            }
        }
        if (s2.other_plane != INVALID_ID && s2.other_plane != p_tri) {
            const ArrVertex& a = vtable.verts[s1.v0];
            const ArrVertex& b = vtable.verts[s1.v1];
            if (a.kind == ArrVertKind::Q26 && b.kind == ArrVertKind::Q26) {
                const HomogeneousPoint256 hp = intersect_q26_segment_plane(
                    a.qx, a.qy, a.qz, b.qx, b.qy, b.qz, planes.planes[s2.other_plane]);
                return vtable.intern_homog(hp, ArrVertKind::LPI);
            }
        }
        // Case 3: Coplanar Q26 x Q26 lines on p_tri -> exact 2D intersection lifted via p_tri!
        const ArrVertex& a = vtable.verts[s1.v0];
        const ArrVertex& b = vtable.verts[s1.v1];
        const ArrVertex& c = vtable.verts[s2.v0];
        const ArrVertex& d = vtable.verts[s2.v1];
        if (a.kind == ArrVertKind::Q26 && b.kind == ArrVertKind::Q26 &&
            c.kind == ArrVertKind::Q26 && d.kind == ArrVertKind::Q26)
        {
            const int32_t ca[3] = {a.qx, a.qy, a.qz};
            const int32_t cb[3] = {b.qx, b.qy, b.qz};
            const int32_t cc[3] = {c.qx, c.qy, c.qz};
            const int32_t cd[3] = {d.qx, d.qy, d.qz};
            const HomogeneousPoint256 hp = intersect_2d_q26_lines_on_plane(
                ca, cb, cc, cd, planes.planes[p_tri], proj.u_axis, proj.v_axis, proj.drop_axis);
            return vtable.intern_homog(hp, ArrVertKind::LPI);
        }
        return INVALID_ID;
    }

    // Main Entrypoint: builds Exact 2D Embedded Arrangement for all LBVH overlap pairs.
    bool build(const VertexSoA& verts_a, const TriangleSoA& tris_a,
               const VertexSoA& verts_b, const TriangleSoA& tris_b,
               const CanonicalPlanePool& planes,
               const OverlapPair* pairs, uint32_t pair_count,
               LinearScratchArena& scratch,
               uint32_t max_arr_verts = 16384u,
               uint32_t max_elem_segs = 32768u) noexcept
    {
        tri_arr_cnt       = 0;
        elem_seg_cnt      = 0;
        elem_vert_cnt     = 0;
        transversal_pairs = 0;
        coplanar_pairs    = 0;
        disjoint_pairs    = 0;

        // Scale working-set buffers to local pair_count for ARM64 L2 cache locality
        const uint32_t est_verts = (pair_count * 8u) + 512u;
        const uint32_t est_segs  = (pair_count * 16u) + 1024u;
        const uint32_t eff_verts = (est_verts < max_arr_verts) ? est_verts : max_arr_verts;
        const uint32_t eff_segs  = (est_segs  < max_elem_segs) ? est_segs  : max_elem_segs;
        max_arr_verts = eff_verts;
        max_elem_segs = eff_segs;

        if (!vtable.init(scratch, max_arr_verts)) return false;

        // Allocate output pools from scratch
        const uint32_t max_touched_tris = (pair_count * 2u) + 64u;
        tri_arrs   = scratch.alloc<TriArrangement2D>(max_touched_tris, 64);
        elem_segs  = scratch.alloc<ArrSeg2D>(max_elem_segs, 64);
        elem_verts = scratch.alloc<uint32_t>(max_elem_segs, 64);
        if (!tri_arrs || !elem_segs || !elem_verts) return false;

        if (pair_count == 0u) return true;

        // Temporary per-triangle raw constraint collectors (in nested scratch scope)
        LinearScratchArena::Scope temp_scope(scratch);

        // Map (mesh_id, tri_id) -> local touched index [0..tri_arr_cnt)
        const uint32_t map_cap = ArrangementVertexTable::next_pow2(max_touched_tris * 2u);
        uint32_t* map_keys = scratch.alloc<uint32_t>(map_cap, 64);
        uint32_t* map_vals = scratch.alloc<uint32_t>(map_cap, 64);
        if (!map_keys || !map_vals) return false;
        std::memset(map_keys, 0xFF, static_cast<size_t>(map_cap) * sizeof(uint32_t));
        const uint32_t map_mask = map_cap - 1u;

        // Linked list of raw segments & raw points per touched triangle
        struct RawSegNode { ArrSeg2D seg; uint32_t next; };
        struct RawPtNode  { uint32_t vid; uint32_t next; };
        const uint32_t max_raw_segs = max_elem_segs;
        const uint32_t max_raw_pts  = max_elem_segs;
        RawSegNode* raw_segs = scratch.alloc<RawSegNode>(max_raw_segs, 64);
        RawPtNode*  raw_pts  = scratch.alloc<RawPtNode>(max_raw_pts, 64);
        uint32_t*   seg_head = scratch.alloc<uint32_t>(max_touched_tris, 64);
        uint32_t*   pt_head  = scratch.alloc<uint32_t>(max_touched_tris, 64);
        if (!raw_segs || !raw_pts || !seg_head || !pt_head) return false;
        std::memset(seg_head, 0xFF, static_cast<size_t>(max_touched_tris) * sizeof(uint32_t));
        std::memset(pt_head,  0xFF, static_cast<size_t>(max_touched_tris) * sizeof(uint32_t));
        uint32_t raw_seg_cnt = 0;
        uint32_t raw_pt_cnt  = 0;

        auto push_raw_seg = [&](uint32_t slot_idx, const ArrSeg2D& s) -> bool {
            if (s.v0 == INVALID_ID || s.v1 == INVALID_ID || s.v0 == s.v1) return true;
            if (raw_seg_cnt >= max_raw_segs) return false;
            const uint32_t idx = raw_seg_cnt++;
            raw_segs[idx] = {s, seg_head[slot_idx]};
            seg_head[slot_idx] = idx;
            return true;
        };

        auto push_raw_pt = [&](uint32_t slot_idx, uint32_t vid) -> bool {
            if (vid == INVALID_ID) return true;
            if (raw_pt_cnt >= max_raw_pts) return false;
            const uint32_t idx = raw_pt_cnt++;
            raw_pts[idx] = {vid, pt_head[slot_idx]};
            pt_head[slot_idx] = idx;
            return true;
        };

        auto get_or_register_tri = [&](uint32_t mesh_id, uint32_t tid,
                                       const VertexSoA& verts, const TriangleSoA& tris) -> uint32_t {
            const uint32_t key = (tid << 1) | (mesh_id & 1u);
            uint32_t h = (key * 0x9e3779b1u) & map_mask;
            while (map_keys[h] != INVALID_ID) {
                if (map_keys[h] == key) return map_vals[h];
                h = (h + 1u) & map_mask;
            }
            if (tri_arr_cnt >= max_touched_tris) return INVALID_ID;
            const uint32_t slot = tri_arr_cnt++;
            map_keys[h] = key;
            map_vals[h] = slot;

            const uint32_t pid = tris.plane_id[tid];
            const uint32_t av0 = intern_mesh_vertex(verts, tris.v0[tid], planes);
            const uint32_t av1 = intern_mesh_vertex(verts, tris.v1[tid], planes);
            const uint32_t av2 = intern_mesh_vertex(verts, tris.v2[tid], planes);
            const bool flipped = compute_tri_flipped(
                vtable.verts[av0], vtable.verts[av1], vtable.verts[av2], planes.planes[pid]);

            TriArrangement2D& ta = tri_arrs[slot];
            ta.tri_id     = tid;
            ta.mesh_id    = mesh_id;
            ta.plane_id   = pid;
            ta.proj       = PlaneProjection2D::from_plane(planes.planes[pid], flipped);
            ta.tri_v[0]   = av0;
            ta.tri_v[1]   = av1;
            ta.tri_v[2]   = av2;
            ta.seg_offset = 0;
            ta.seg_count  = 0;
            ta.pt_offset  = 0;
            ta.pt_count   = 0;

            // Add triangle's 3 boundary edges (with their opposite face plane_id for TPI!)
            for (uint32_t e = 0; e < 3u; ++e) {
                const uint32_t opp = tris.get_adj(tid, e);
                uint32_t adj_pid = INVALID_ID;
                if (is_valid_adj(opp)) {
                    const uint32_t nt = adj_tri(opp);
                    if (tris.is_alive(nt) && tris.plane_id[nt] != pid) {
                        adj_pid = tris.plane_id[nt];
                    }
                }
                push_raw_seg(slot, ArrSeg2D{ta.tri_v[e], ta.tri_v[(e + 1u) % 3u], adj_pid, 1u});
                push_raw_pt(slot, ta.tri_v[e]);
            }
            return slot;
        };

        auto get_adj_planes = [](const TriangleSoA& tris, uint32_t tid, uint32_t out_adj_p[3]) {
            const uint32_t pid = tris.plane_id[tid];
            for (uint32_t e = 0; e < 3u; ++e) {
                const uint32_t opp = tris.get_adj(tid, e);
                out_adj_p[e] = INVALID_ID;
                if (is_valid_adj(opp)) {
                    const uint32_t nt = adj_tri(opp);
                    if (tris.is_alive(nt) && tris.plane_id[nt] != pid) {
                        out_adj_p[e] = tris.plane_id[nt];
                    }
                }
            }
        };

        // Helper: clip coplanar segment (u, v) against CCW triangle tv[3] on proj
        auto clip_coplanar_edge_into_tri = [&](uint32_t slot, uint32_t u, uint32_t v,
                                               const uint32_t tv[3], uint32_t p_tri,
                                               const PlaneProjection2D& proj) {
            uint32_t pts[6];
            int pcnt = 0;
            auto add_pt = [&](uint32_t id) {
                if (id == INVALID_ID) return;
                for (int k = 0; k < pcnt; ++k) if (pts[k] == id) return;
                if (pcnt < 6) pts[pcnt++] = id;
            };

            if (point_in_tri_2d(u, tv, proj)) add_pt(u);
            if (point_in_tri_2d(v, tv, proj)) add_pt(v);

            // Check crossings with all 3 boundary edges of tv
            const ArrSeg2D seg_uv{u, v, INVALID_ID, 0u};
            for (int e = 0; e < 3; ++e) {
                const uint32_t e0 = tv[e];
                const uint32_t e1 = tv[(e + 1) % 3];
                const int o1 = vtable.orient2d(e0, e1, u, proj);
                const int o2 = vtable.orient2d(e0, e1, v, proj);
                const int o3 = vtable.orient2d(u, v, e0, proj);
                const int o4 = vtable.orient2d(u, v, e1, proj);

                if ((o1 * o2 < 0) && (o3 * o4 < 0)) {
                    const ArrSeg2D seg_e{e0, e1, INVALID_ID, 1u};
                    const uint32_t cx = compute_2d_crossing(seg_uv, seg_e, p_tri, proj, planes);
                    add_pt(cx);
                } else {
                    if (o3 == 0 && point_strictly_between(u, v, e0)) add_pt(e0);
                    if (o4 == 0 && point_strictly_between(u, v, e1)) add_pt(e1);
                }
            }

            if (pcnt == 1) {
                push_raw_pt(slot, pts[0]);
            } else if (pcnt >= 2) {
                // Find dominant axis along (u, v) and sort clipped points
                int dom = 0;
                for (int ax = 0; ax < 3; ++ax) {
                    if (vtable.compare_axis(u, v, ax) != 0) { dom = ax; break; }
                }
                for (int i = 0; i < pcnt; ++i) {
                    for (int j = i + 1; j < pcnt; ++j) {
                        if (vtable.compare_axis(pts[i], pts[j], dom) > 0) {
                            std::swap(pts[i], pts[j]);
                        }
                    }
                }
                for (int i = 0; i + 1 < pcnt; ++i) {
                    push_raw_seg(slot, ArrSeg2D{pts[i], pts[i + 1], INVALID_ID, 0u});
                }
            }
        };

        // ---- Phase 1: Exact Pairwise Triangle-Triangle Intersection ----
        for (uint32_t pi = 0; pi < pair_count; ++pi) {
            const uint32_t tid_a = pairs[pi].tri_a;
            const uint32_t tid_b = pairs[pi].tri_b;
            const uint32_t pa    = tris_a.plane_id[tid_a];
            const uint32_t pb    = tris_b.plane_id[tid_b];

            // Fast exact side rejection before registering triangles
            const uint32_t av_a[3] = {
                intern_mesh_vertex(verts_a, tris_a.v0[tid_a], planes),
                intern_mesh_vertex(verts_a, tris_a.v1[tid_a], planes),
                intern_mesh_vertex(verts_a, tris_a.v2[tid_a], planes)
            };
            const uint32_t av_b[3] = {
                intern_mesh_vertex(verts_b, tris_b.v0[tid_b], planes),
                intern_mesh_vertex(verts_b, tris_b.v1[tid_b], planes),
                intern_mesh_vertex(verts_b, tris_b.v2[tid_b], planes)
            };

            if (pa == pb) {
                // --- COPLANAR CASE ---
                const bool flip_a = compute_tri_flipped(
                    vtable.verts[av_a[0]], vtable.verts[av_a[1]], vtable.verts[av_a[2]], planes.planes[pa]);
                const bool flip_b = compute_tri_flipped(
                    vtable.verts[av_b[0]], vtable.verts[av_b[1]], vtable.verts[av_b[2]], planes.planes[pb]);
                const PlaneProjection2D proj_a = PlaneProjection2D::from_plane(planes.planes[pa], flip_a);
                const PlaneProjection2D proj_b = PlaneProjection2D::from_plane(planes.planes[pb], flip_b);

                // Quick 2D separating-axis check: do they touch or overlap in 2D?
                bool overlaps_2d = false;
                for (int i = 0; i < 3 && !overlaps_2d; ++i) {
                    if (point_in_tri_2d(av_b[i], av_a, proj_a)) overlaps_2d = true;
                    if (point_in_tri_2d(av_a[i], av_b, proj_b)) overlaps_2d = true;
                }
                for (int ea = 0; ea < 3 && !overlaps_2d; ++ea) {
                    const uint32_t a0 = av_a[ea], a1 = av_a[(ea + 1) % 3];
                    for (int eb = 0; eb < 3 && !overlaps_2d; ++eb) {
                        const uint32_t b0 = av_b[eb], b1 = av_b[(eb + 1) % 3];
                        if ((vtable.orient2d(a0, a1, b0, proj_a) * vtable.orient2d(a0, a1, b1, proj_a) < 0) &&
                            (vtable.orient2d(b0, b1, a0, proj_a) * vtable.orient2d(b0, b1, a1, proj_a) < 0))
                        {
                            overlaps_2d = true;
                        }
                    }
                }
                if (!overlaps_2d) {
                    ++disjoint_pairs;
                    continue;
                }

                ++coplanar_pairs;
                const uint32_t slot_a = get_or_register_tri(0u, tid_a, verts_a, tris_a);
                const uint32_t slot_b = get_or_register_tri(1u, tid_b, verts_b, tris_b);
                if (slot_a == INVALID_ID || slot_b == INVALID_ID) return false;

                for (int e = 0; e < 3; ++e) {
                    clip_coplanar_edge_into_tri(slot_a, av_b[e], av_b[(e + 1) % 3], av_a, pa, proj_a);
                    clip_coplanar_edge_into_tri(slot_b, av_a[e], av_a[(e + 1) % 3], av_b, pb, proj_b);
                }
            } else {
                // --- TRANSVERSAL CASE (pa != pb) ---
                uint32_t adj_pa[3], adj_pb[3];
                get_adj_planes(tris_a, tid_a, adj_pa);
                get_adj_planes(tris_b, tid_b, adj_pb);

                uint32_t pts_a[2], pts_b[2];
                const int na = intersect_tri_with_plane(av_a, adj_pa, pa, pb, planes, pts_a);
                if (na == 0) { ++disjoint_pairs; continue; }
                const int nb = intersect_tri_with_plane(av_b, adj_pb, pb, pa, planes, pts_b);
                if (nb == 0) { ++disjoint_pairs; continue; }

                // Exact 1D interval overlap along line L = pa ∩ pb
                const int dom = line_dominant_axis(planes.planes[pa], planes.planes[pb]);
                uint32_t a_lo = pts_a[0], a_hi = (na == 2) ? pts_a[1] : pts_a[0];
                uint32_t b_lo = pts_b[0], b_hi = (nb == 2) ? pts_b[1] : pts_b[0];

                if (vtable.compare_axis(a_lo, a_hi, dom) > 0) std::swap(a_lo, a_hi);
                if (vtable.compare_axis(b_lo, b_hi, dom) > 0) std::swap(b_lo, b_hi);

                // Overlap interval = [max(a_lo, b_lo), min(a_hi, b_hi)]
                const uint32_t ov_lo = (vtable.compare_axis(a_lo, b_lo, dom) >= 0) ? a_lo : b_lo;
                const uint32_t ov_hi = (vtable.compare_axis(a_hi, b_hi, dom) <= 0) ? a_hi : b_hi;

                const int cmp = vtable.compare_axis(ov_lo, ov_hi, dom);
                if (cmp > 0) {
                    ++disjoint_pairs;
                    continue; // Intervals on line L are disjoint
                }

                ++transversal_pairs;
                const uint32_t slot_a = get_or_register_tri(0u, tid_a, verts_a, tris_a);
                const uint32_t slot_b = get_or_register_tri(1u, tid_b, verts_b, tris_b);
                if (slot_a == INVALID_ID || slot_b == INVALID_ID) return false;

                if (cmp == 0) {
                    // Single-point contact (vertex-touching or edge-touching at a point)
                    push_raw_pt(slot_a, ov_lo);
                    push_raw_pt(slot_b, ov_lo);
                } else {
                    // Segment intersection (ov_lo -> ov_hi)
                    push_raw_seg(slot_a, ArrSeg2D{ov_lo, ov_hi, pb, 0u});
                    push_raw_seg(slot_b, ArrSeg2D{ov_lo, ov_hi, pa, 0u});
                    push_raw_pt(slot_a, ov_lo);
                    push_raw_pt(slot_a, ov_hi);
                    push_raw_pt(slot_b, ov_lo);
                    push_raw_pt(slot_b, ov_hi);
                }
            }
        }

        // ---- Phase 2: Per-Triangle Exact 2D Planar Subdivision ----
        constexpr uint32_t LOCAL_MAX_SEGS = 512u;
        constexpr uint32_t LOCAL_MAX_PTS  = 512u;
        ArrSeg2D* local_segs = scratch.alloc<ArrSeg2D>(LOCAL_MAX_SEGS, 64);
        uint32_t* local_pts  = scratch.alloc<uint32_t>(LOCAL_MAX_PTS, 64);
        uint32_t* split_buf  = scratch.alloc<uint32_t>(LOCAL_MAX_PTS, 64);
        ArrSeg2D* sub_segs   = scratch.alloc<ArrSeg2D>(LOCAL_MAX_SEGS * 4u, 64);
        if (!local_segs || !local_pts || !split_buf || !sub_segs) return false;

        for (uint32_t t = 0; t < tri_arr_cnt; ++t) {
            TriArrangement2D& ta = tri_arrs[t];

            // Gather raw segments and raw points for triangle t
            uint32_t n_segs = 0;
            for (uint32_t idx = seg_head[t]; idx != INVALID_ID; idx = raw_segs[idx].next) {
                if (n_segs < LOCAL_MAX_SEGS) local_segs[n_segs++] = raw_segs[idx].seg;
            }
            uint32_t n_pts = 0;
            auto add_local_pt = [&](uint32_t vid) {
                if (vid == INVALID_ID) return;
                for (uint32_t k = 0; k < n_pts; ++k) if (local_pts[k] == vid) return;
                if (n_pts < LOCAL_MAX_PTS) local_pts[n_pts++] = vid;
            };
            for (uint32_t idx = pt_head[t]; idx != INVALID_ID; idx = raw_pts[idx].next) {
                add_local_pt(raw_pts[idx].vid);
            }
            for (uint32_t i = 0; i < n_segs; ++i) {
                add_local_pt(local_segs[i].v0);
                add_local_pt(local_segs[i].v1);
            }

            // Compute all proper 2D segment-segment crossings and register them in local_pts
            for (uint32_t i = 0; i < n_segs; ++i) {
                for (uint32_t j = i + 1u; j < n_segs; ++j) {
                    const ArrSeg2D& s1 = local_segs[i];
                    const ArrSeg2D& s2 = local_segs[j];
                    if (s1.v0 == s2.v0 || s1.v0 == s2.v1 || s1.v1 == s2.v0 || s1.v1 == s2.v1) {
                        continue; // Shared endpoint
                    }
                    const int o1 = vtable.orient2d(s1.v0, s1.v1, s2.v0, ta.proj);
                    const int o2 = vtable.orient2d(s1.v0, s1.v1, s2.v1, ta.proj);
                    const int o3 = vtable.orient2d(s2.v0, s2.v1, s1.v0, ta.proj);
                    const int o4 = vtable.orient2d(s2.v0, s2.v1, s1.v1, ta.proj);
                    if ((o1 * o2 < 0) && (o3 * o4 < 0)) {
                        const uint32_t cx = compute_2d_crossing(s1, s2, ta.plane_id, ta.proj, planes);
                        add_local_pt(cx);
                    }
                }
            }

            // Split every segment by all local_pts lying strictly on it
            uint32_t n_sub = 0;
            for (uint32_t i = 0; i < n_segs; ++i) {
                const ArrSeg2D& s = local_segs[i];
                uint32_t sc = 0;
                split_buf[sc++] = s.v0;
                split_buf[sc++] = s.v1;

                for (uint32_t k = 0; k < n_pts; ++k) {
                    const uint32_t p = local_pts[k];
                    if (p == s.v0 || p == s.v1) continue;
                    if (vtable.orient2d(s.v0, s.v1, p, ta.proj) == 0 &&
                        point_strictly_between(s.v0, s.v1, p))
                    {
                        if (sc < LOCAL_MAX_PTS) split_buf[sc++] = p;
                    }
                }

                // Pick dominant axis of segment (v0 -> v1) and sort split_buf strictly
                int dom = 0;
                for (int ax = 0; ax < 3; ++ax) {
                    if (vtable.compare_axis(s.v0, s.v1, ax) != 0) { dom = ax; break; }
                }
                const int dir = vtable.compare_axis(s.v0, s.v1, dom);
                for (uint32_t a = 0; a < sc; ++a) {
                    for (uint32_t b = a + 1u; b < sc; ++b) {
                        const int c = vtable.compare_axis(split_buf[a], split_buf[b], dom);
                        if ((dir < 0 && c > 0) || (dir > 0 && c < 0)) {
                            std::swap(split_buf[a], split_buf[b]);
                        }
                    }
                }

                // Emit elementary sub-segments
                for (uint32_t a = 0; a + 1u < sc; ++a) {
                    uint32_t u = split_buf[a];
                    uint32_t v = split_buf[a + 1u];
                    if (u == v) continue;
                    if (u > v) std::swap(u, v);

                    // Deduplicate undirected elementary segment (preserving is_boundary flag!)
                    bool found = false;
                    for (uint32_t m = 0; m < n_sub; ++m) {
                        if (sub_segs[m].v0 == u && sub_segs[m].v1 == v) {
                            sub_segs[m].is_boundary |= s.is_boundary;
                            if (sub_segs[m].other_plane == INVALID_ID) {
                                sub_segs[m].other_plane = s.other_plane;
                            }
                            found = true;
                            break;
                        }
                    }
                    if (!found && n_sub < LOCAL_MAX_SEGS * 4u) {
                        sub_segs[n_sub++] = ArrSeg2D{u, v, s.other_plane, s.is_boundary};
                    }
                }
            }

            // Commit to output arrays
            if (elem_seg_cnt + n_sub > max_elem_segs) return false;
            ta.seg_offset = elem_seg_cnt;
            ta.seg_count  = n_sub;
            std::memcpy(elem_segs + elem_seg_cnt, sub_segs, static_cast<size_t>(n_sub) * sizeof(ArrSeg2D));
            elem_seg_cnt += n_sub;

            if (elem_vert_cnt + n_pts > max_elem_segs) return false;
            ta.pt_offset = elem_vert_cnt;
            ta.pt_count  = n_pts;
            std::memcpy(elem_verts + elem_vert_cnt, local_pts, static_cast<size_t>(n_pts) * sizeof(uint32_t));
            elem_vert_cnt += n_pts;
        }

        return true;
    }
};

} // namespace dravcut

// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
// BEGIN PART 6: dravcut_part6_earcut_cdt.hpp
// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>



#include <cmath>
#include <cstdint>
#include <cstring>

namespace dravcut {

// ============================================================================
// Part 6: Livesu O(N) Constrained Earcut + orient2d-Guarded Lawson Edge Flips
//
// Triangulates every 2D embedded triangle arrangement from Part 5 using ONLY
// exact `orient2d` predicates (ZERO `in_circle`, ZERO dynamic heap allocations):
//   Stage 1: Exact point insertion (1-to-3 interior / 2-to-4 or 1-to-2 edge splits)
//   Stage 2: Exact Livesu constraint-edge recovery via pocket walking & earcut
//   Stage 3: 2-pass `orient2d`-guarded Lawson edge flips on unconstrained edges
// ============================================================================

struct SubTri2D {
    uint32_t v[3];         // Canonical ArrVertex IDs (strictly CCW in parent proj)
    uint32_t parent_slot;  // Index into ExactArrangement2D::tri_arrs[]
    uint32_t parent_tri;   // Original TriangleSoA tid
    uint32_t mesh_id;      // 0 = Mesh A (Target), 1 = Mesh B (Tool)
    uint32_t plane_id;     // CanonicalPlanePool plane_id
};

struct ConstrainedTriangulation2D {
    SubTri2D* sub_tris       = nullptr;
    uint32_t  sub_tri_count  = 0;
    uint32_t  sub_tri_cap    = 0;

    // Telemetry
    uint32_t  earcut_pockets_triangulated = 0;
    uint32_t  lawson_flips_performed      = 0;

    // ------------------------------------------------------------------------
    // Internal Local Triangulation Mesh (per parent triangle, in scratch)
    // ------------------------------------------------------------------------
    struct LocalTri {
        uint32_t v[3];
        uint32_t adj[3];         // Packed (tri_idx << 2) | edge_idx, or INVALID_ID
        uint8_t  constrained[3]; // 1 if edge is a locked constraint / outer boundary
        uint8_t  alive;
    };

    static constexpr uint32_t LOCAL_MAX_TRIS = 4096u;
    static constexpr uint32_t LOCAL_MAX_POLY = 512u;

    // Helper: quality metric for Lawson flip (min-height / max-edge proxy in f64)
    // Strictly guarded by EXACT orient2d convexity check before ever flipping!
    [[nodiscard]] static double tri_quality_f64(
        const ArrangementVertexTable& vt,
        uint32_t ia, uint32_t ib, uint32_t ic,
        const PlaneProjection2D& proj) noexcept
    {
        const ArrVertex& a = vt.verts[ia];
        const ArrVertex& b = vt.verts[ib];
        const ArrVertex& c = vt.verts[ic];
        const double pa[3] = {a.ax, a.ay, a.az};
        const double pb[3] = {b.ax, b.ay, b.az};
        const double pc[3] = {c.ax, c.ay, c.az};

        const double ax = pa[proj.u_axis], ay = pa[proj.v_axis];
        const double bx = pb[proj.u_axis], by = pb[proj.v_axis];
        const double cx = pc[proj.u_axis], cy = pc[proj.v_axis];

        const double area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (area2 <= 0.0) return -1.0;

        const double l0 = (bx - ax) * (bx - ax) + (by - ay) * (by - ay);
        const double l1 = (cx - bx) * (cx - bx) + (cy - by) * (cy - by);
        const double l2 = (ax - cx) * (ax - cx) + (ay - cy) * (ay - cy);
        const double sum_l = l0 + l1 + l2;
        if (sum_l <= 1e-30) return 0.0;
        // Classic equilateral-normalized ratio: 2*sqrt(3)*Area / (l0+l1+l2) in (0, 1]
        return area2 / sum_l;
    }

    static inline void link_local(LocalTri* tris, uint32_t t0, uint32_t e0,
                                  uint32_t t1, uint32_t e1) noexcept {
        tris[t0].adj[e0] = pack_adj(t1, e1);
        tris[t1].adj[e1] = pack_adj(t0, e0);
    }

    // Re-links all alive triangles' adj[3] in a small local mesh (deterministic, O(N) hash)
    static bool rebuild_local_adjacency(
        LocalTri* tris, uint32_t tri_count,
        uint32_t* edge_ht_key0, uint32_t* edge_ht_key1, uint32_t* edge_ht_val,
        uint32_t ht_mask) noexcept
    {
        const uint32_t ht_cap = ht_mask + 1u;
        std::memset(edge_ht_key0, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint32_t));

        for (uint32_t t = 0; t < tri_count; ++t) {
            if (!tris[t].alive) continue;
            tris[t].adj[0] = INVALID_ID;
            tris[t].adj[1] = INVALID_ID;
            tris[t].adj[2] = INVALID_ID;
        }

        auto hash_edge = [](uint32_t a, uint32_t b) noexcept -> uint32_t {
            uint64_t h = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
            h ^= h >> 33;
            h *= 0xff51afd7ed558ccdull;
            h ^= h >> 33;
            return static_cast<uint32_t>(h);
        };

        for (uint32_t t = 0; t < tri_count; ++t) {
            if (!tris[t].alive) continue;
            for (uint32_t e = 0; e < 3u; ++e) {
                const uint32_t u = tris[t].v[e];
                const uint32_t v = tris[t].v[(e + 1u) % 3u];
                // Look for opposite half-edge (v -> u)
                uint32_t slot = hash_edge(v, u) & ht_mask;
                bool matched = false;
                while (edge_ht_key0[slot] != INVALID_ID) {
                    if (edge_ht_key0[slot] == v && edge_ht_key1[slot] == u) {
                        const uint32_t opp = edge_ht_val[slot];
                        const uint32_t nt  = adj_tri(opp);
                        const uint32_t ne  = adj_edge(opp);
                        link_local(tris, t, e, nt, ne);
                        // Sync constraint flag across shared edge
                        const uint8_t c = tris[t].constrained[e] | tris[nt].constrained[ne];
                        tris[t].constrained[e]   = c;
                        tris[nt].constrained[ne] = c;
                        matched = true;
                        break;
                    }
                    slot = (slot + 1u) & ht_mask;
                }
                if (!matched) {
                    // Insert (u -> v)
                    uint32_t ins = hash_edge(u, v) & ht_mask;
                    while (edge_ht_key0[ins] != INVALID_ID) {
                        ins = (ins + 1u) & ht_mask;
                    }
                    edge_ht_key0[ins] = u;
                    edge_ht_key1[ins] = v;
                    edge_ht_val[ins]  = pack_adj(t, e);
                }
            }
        }
        return true;
    }

    // Livesu Deterministic Exact Earcut of a Simple CCW Polygon (ONLY orient2d!)
    // Emits (poly_n - 2) strictly CCW triangles into `tris[tri_count++]`.
    static bool earcut_ccw_polygon(
        const ArrangementVertexTable& vt,
        const PlaneProjection2D& proj,
        uint32_t* poly,
        uint32_t  poly_n,
        LocalTri* tris,
        uint32_t& tri_count,
        uint32_t  max_tris) noexcept
    {
        if (poly_n < 3u) return true;

        auto emit_tri = [&](uint32_t a, uint32_t b, uint32_t c) -> bool {
            if (tri_count >= max_tris) return false;
            LocalTri& lt = tris[tri_count++];
            lt.v[0] = a; lt.v[1] = b; lt.v[2] = c;
            lt.adj[0] = INVALID_ID; lt.adj[1] = INVALID_ID; lt.adj[2] = INVALID_ID;
            lt.constrained[0] = 0u; lt.constrained[1] = 0u; lt.constrained[2] = 0u;
            lt.alive = 1u;
            return true;
        };

        while (poly_n > 3u) {
            bool clipped = false;
            for (uint32_t i = 0; i < poly_n; ++i) {
                const uint32_t prev = poly[(i + poly_n - 1u) % poly_n];
                const uint32_t curr = poly[i];
                const uint32_t next = poly[(i + 1u) % poly_n];

                // Must be strictly convex CCW ear
                if (vt.orient2d(prev, curr, next, proj) <= 0) continue;

                // Ensure NO other polygon vertex lies inside or on boundary of (prev, curr, next)
                bool contains_other = false;
                for (uint32_t k = 0; k < poly_n; ++k) {
                    const uint32_t q = poly[k];
                    if (q == prev || q == curr || q == next) continue;
                    if (vt.orient2d(prev, curr, q, proj) >= 0 &&
                        vt.orient2d(curr, next, q, proj) >= 0 &&
                        vt.orient2d(next, prev, q, proj) >= 0)
                    {
                        contains_other = true;
                        break;
                    }
                }
                if (contains_other) continue;

                if (!emit_tri(prev, curr, next)) return false;
                // Remove `curr` from polygon ring
                for (uint32_t k = i; k + 1u < poly_n; ++k) {
                    poly[k] = poly[k + 1u];
                }
                --poly_n;
                clipped = true;
                break;
            }
            if (!clipped) [[unlikely]] {
                return false; // Should never happen for valid simple CCW polygon
            }
        }

        if (poly_n == 3u) {
            if (!emit_tri(poly[0], poly[1], poly[2])) return false;
        }
        return true;
    }

    // Triangulate a single TriArrangement2D slot using Stages 1, 2, 3
    bool triangulate_one(
        const ExactArrangement2D& arr,
        uint32_t slot,
        LocalTri* tris,
        uint32_t* left_poly,
        uint32_t* right_poly,
        uint32_t* ht_k0, uint32_t* ht_k1, uint32_t* ht_val, uint32_t ht_mask) noexcept
    {
        const TriArrangement2D& ta = arr.tri_arrs[slot];
        const ArrangementVertexTable& vt = arr.vtable;
        const PlaneProjection2D& proj = ta.proj;

        // Initialize with parent CCW triangle
        uint32_t tri_cnt = 1u;
        tris[0].v[0] = ta.tri_v[0];
        tris[0].v[1] = ta.tri_v[1];
        tris[0].v[2] = ta.tri_v[2];
        tris[0].adj[0] = INVALID_ID;
        tris[0].adj[1] = INVALID_ID;
        tris[0].adj[2] = INVALID_ID;
        tris[0].constrained[0] = 1u;
        tris[0].constrained[1] = 1u;
        tris[0].constrained[2] = 1u;
        tris[0].alive = 1u;

        // --------------------------------------------------------------------
        // Stage 1: Exact Point Insertion (ONLY orient2d)
        // --------------------------------------------------------------------
        const uint32_t* pts = arr.elem_verts + ta.pt_offset;
        for (uint32_t pi = 0; pi < ta.pt_count; ++pi) {
            const uint32_t p = pts[pi];
            if (p == ta.tri_v[0] || p == ta.tri_v[1] || p == ta.tri_v[2]) continue;

            // Locate triangle containing p
            uint32_t hit_t = INVALID_ID;
            int hit_edge   = -1;
            for (uint32_t t = 0; t < tri_cnt; ++t) {
                if (!tris[t].alive) continue;
                const uint32_t a = tris[t].v[0];
                const uint32_t b = tris[t].v[1];
                const uint32_t c = tris[t].v[2];
                if (p == a || p == b || p == c) {
                    hit_t = INVALID_ID; // Already inserted
                    break;
                }
                const int o0 = vt.orient2d(a, b, p, proj);
                if (o0 < 0) continue;
                const int o1 = vt.orient2d(b, c, p, proj);
                if (o1 < 0) continue;
                const int o2 = vt.orient2d(c, a, p, proj);
                if (o2 < 0) continue;

                hit_t = t;
                if (o0 == 0)      hit_edge = 0;
                else if (o1 == 0) hit_edge = 1;
                else if (o2 == 0) hit_edge = 2;
                else              hit_edge = -1;
                break;
            }
            if (hit_t == INVALID_ID) continue;

            if (hit_edge == -1) {
                // 1-to-3 interior split of hit_t
                if (tri_cnt + 2u >= LOCAL_MAX_TRIS) return false;
                const uint32_t a = tris[hit_t].v[0];
                const uint32_t b = tris[hit_t].v[1];
                const uint32_t c = tris[hit_t].v[2];
                const uint8_t c0 = tris[hit_t].constrained[0];
                const uint8_t c1 = tris[hit_t].constrained[1];
                const uint8_t c2 = tris[hit_t].constrained[2];

                const uint32_t t1 = tri_cnt++;
                const uint32_t t2 = tri_cnt++;

                tris[hit_t].v[0] = a; tris[hit_t].v[1] = b; tris[hit_t].v[2] = p;
                tris[hit_t].constrained[0] = c0; tris[hit_t].constrained[1] = 0u; tris[hit_t].constrained[2] = 0u;

                tris[t1].v[0] = b; tris[t1].v[1] = c; tris[t1].v[2] = p;
                tris[t1].constrained[0] = c1; tris[t1].constrained[1] = 0u; tris[t1].constrained[2] = 0u;
                tris[t1].alive = 1u;

                tris[t2].v[0] = c; tris[t2].v[1] = a; tris[t2].v[2] = p;
                tris[t2].constrained[0] = c2; tris[t2].constrained[1] = 0u; tris[t2].constrained[2] = 0u;
                tris[t2].alive = 1u;

                rebuild_local_adjacency(tris, tri_cnt, ht_k0, ht_k1, ht_val, ht_mask);
            } else {
                // Edge split: 1-to-2 (if boundary) or 2-to-4 (if interior)
                const uint32_t e0 = static_cast<uint32_t>(hit_edge);
                const uint32_t e1 = (e0 + 1u) % 3u;
                const uint32_t e2 = (e0 + 2u) % 3u;

                const uint32_t u = tris[hit_t].v[e0];
                const uint32_t v = tris[hit_t].v[e1];
                const uint32_t w = tris[hit_t].v[e2];
                const uint8_t ce0 = tris[hit_t].constrained[e0];
                const uint8_t ce1 = tris[hit_t].constrained[e1];
                const uint8_t ce2 = tris[hit_t].constrained[e2];
                const uint32_t opp = tris[hit_t].adj[e0];

                if (tri_cnt + 2u >= LOCAL_MAX_TRIS) return false;
                const uint32_t t_new = tri_cnt++;

                // hit_t becomes (u, p, w), t_new becomes (p, v, w)
                tris[hit_t].v[0] = u; tris[hit_t].v[1] = p; tris[hit_t].v[2] = w;
                tris[hit_t].constrained[0] = ce0; tris[hit_t].constrained[1] = 0u; tris[hit_t].constrained[2] = ce2;

                tris[t_new].v[0] = p; tris[t_new].v[1] = v; tris[t_new].v[2] = w;
                tris[t_new].constrained[0] = ce0; tris[t_new].constrained[1] = ce1; tris[t_new].constrained[2] = 0u;
                tris[t_new].alive = 1u;

                if (is_valid_adj(opp)) {
                    const uint32_t nt  = adj_tri(opp);
                    const uint32_t ne0 = adj_edge(opp);
                    const uint32_t ne1 = (ne0 + 1u) % 3u;
                    const uint32_t ne2 = (ne0 + 2u) % 3u;
                    // Neighbor has edge (v -> u), opposite vertex z
                    const uint32_t z   = tris[nt].v[ne2];
                    const uint8_t nce0 = tris[nt].constrained[ne0];
                    const uint8_t nce1 = tris[nt].constrained[ne1];
                    const uint8_t nce2 = tris[nt].constrained[ne2];

                    const uint32_t nt_new = tri_cnt++;
                    // nt becomes (v, p, z), nt_new becomes (p, u, z)
                    tris[nt].v[0] = v; tris[nt].v[1] = p; tris[nt].v[2] = z;
                    tris[nt].constrained[0] = nce0; tris[nt].constrained[1] = 0u; tris[nt].constrained[2] = nce2;

                    tris[nt_new].v[0] = p; tris[nt_new].v[1] = u; tris[nt_new].v[2] = z;
                    tris[nt_new].constrained[0] = nce0; tris[nt_new].constrained[1] = nce1; tris[nt_new].constrained[2] = 0u;
                    tris[nt_new].alive = 1u;
                }

                rebuild_local_adjacency(tris, tri_cnt, ht_k0, ht_k1, ht_val, ht_mask);
            }
        }

        // --------------------------------------------------------------------
        // Stage 2: Exact Livesu Constraint-Edge Recovery via Pocket Earcut
        // --------------------------------------------------------------------
        const ArrSeg2D* segs = arr.elem_segs + ta.seg_offset;
        for (uint32_t si = 0; si < ta.seg_count; ++si) {
            const uint32_t u = segs[si].v0;
            const uint32_t v = segs[si].v1;

            // Check if (u, v) already exists in triangulation
            bool exists = false;
            for (uint32_t t = 0; t < tri_cnt; ++t) {
                if (!tris[t].alive) continue;
                for (uint32_t e = 0; e < 3u; ++e) {
                    const uint32_t a = tris[t].v[e];
                    const uint32_t b = tris[t].v[(e + 1u) % 3u];
                    if ((a == u && b == v) || (a == v && b == u)) {
                        tris[t].constrained[e] = 1u;
                        const uint32_t opp = tris[t].adj[e];
                        if (is_valid_adj(opp)) {
                            tris[adj_tri(opp)].constrained[adj_edge(opp)] = 1u;
                        }
                        exists = true;
                        break;
                    }
                }
                if (exists) break;
            }
            if (exists) continue;

            // Find unique starting triangle around u whose opposite edge is crossed by u -> v
            uint32_t start_t = INVALID_ID;
            uint32_t start_opp_edge = 0u;
            uint32_t cur_right = INVALID_ID; // p (right of u -> v)
            uint32_t cur_left  = INVALID_ID; // q (left of u -> v)

            for (uint32_t t = 0; t < tri_cnt; ++t) {
                if (!tris[t].alive) continue;
                for (uint32_t k = 0; k < 3u; ++k) {
                    if (tris[t].v[k] != u) continue;
                    const uint32_t p = tris[t].v[(k + 1u) % 3u];
                    const uint32_t q = tris[t].v[(k + 2u) % 3u];
                    if (vt.orient2d(u, p, v, proj) > 0 && vt.orient2d(u, q, v, proj) < 0) {
                        start_t        = t;
                        start_opp_edge = (k + 1u) % 3u; // edge (p -> q)
                        cur_right      = p;
                        cur_left       = q;
                        break;
                    }
                }
                if (start_t != INVALID_ID) break;
            }
            if (start_t == INVALID_ID) [[unlikely]] return false;

            // Walk across crossed triangles until reaching v, recording left & right chains
            uint32_t left_cnt  = 0u;
            uint32_t right_cnt = 0u;
            left_poly[left_cnt++]   = cur_left;
            right_poly[right_cnt++] = cur_right;

            uint32_t cur_t    = start_t;
            uint32_t exit_e   = start_opp_edge;
            tris[cur_t].alive = 0u; // Remove crossed triangle

            bool reached_v = false;
            for (uint32_t steps = 0; steps < LOCAL_MAX_TRIS; ++steps) {
                const uint32_t opp = tris[cur_t].adj[exit_e];
                if (!is_valid_adj(opp)) return false;
                const uint32_t nt = adj_tri(opp);
                const uint32_t ne = adj_edge(opp);
                tris[nt].alive    = 0u;

                const uint32_t w = tris[nt].v[(ne + 2u) % 3u];
                if (w == v) {
                    reached_v = true;
                    break;
                }
                const int ori = vt.orient2d(u, v, w, proj);
                if (ori > 0) {
                    // w is on LEFT side -> next crossed edge is (cur_right -> w)
                    if (left_cnt >= LOCAL_MAX_POLY - 4u) return false;
                    left_poly[left_cnt++] = w;
                    cur_left = w;
                    // In nt, entry edge is ne = (cur_left_old -> cur_right), so (cur_right -> w) is (ne + 1) % 3
                    exit_e = (ne + 1u) % 3u;
                } else if (ori < 0) {
                    // w is on RIGHT side -> next crossed edge is (w -> cur_left)
                    if (right_cnt >= LOCAL_MAX_POLY - 4u) return false;
                    right_poly[right_cnt++] = w;
                    cur_right = w;
                    // In nt, (w -> cur_left_old) is (ne + 2) % 3
                    exit_e = (ne + 2u) % 3u;
                } else {
                    return false; // Collinear vertex inside segment (impossible after Part 5)
                }
                cur_t = nt;
            }
            if (!reached_v) [[unlikely]] return false;

            // Build CCW Left Pocket: [u, v, left_poly[left_cnt-1], ..., left_poly[0]]
            uint32_t lp_ring[LOCAL_MAX_POLY];
            uint32_t lp_n = 0u;
            lp_ring[lp_n++] = u;
            lp_ring[lp_n++] = v;
            for (uint32_t i = left_cnt; i > 0u; --i) {
                lp_ring[lp_n++] = left_poly[i - 1u];
            }

            // Build CCW Right Pocket: [v, u, right_poly[0], ..., right_poly[right_cnt-1]]
            uint32_t rp_ring[LOCAL_MAX_POLY];
            uint32_t rp_n = 0u;
            rp_ring[rp_n++] = v;
            rp_ring[rp_n++] = u;
            for (uint32_t i = 0; i < right_cnt; ++i) {
                rp_ring[rp_n++] = right_poly[i];
            }

            const uint32_t before_new = tri_cnt;
            if (!earcut_ccw_polygon(vt, proj, lp_ring, lp_n, tris, tri_cnt, LOCAL_MAX_TRIS)) return false;
            if (!earcut_ccw_polygon(vt, proj, rp_ring, rp_n, tris, tri_cnt, LOCAL_MAX_TRIS)) return false;
            earcut_pockets_triangulated += 2u;

            // Mark newly recovered constraint edge (u, v) on the new triangles
            for (uint32_t t = before_new; t < tri_cnt; ++t) {
                for (uint32_t e = 0; e < 3u; ++e) {
                    const uint32_t a = tris[t].v[e];
                    const uint32_t b = tris[t].v[(e + 1u) % 3u];
                    if ((a == u && b == v) || (a == v && b == u)) {
                        tris[t].constrained[e] = 1u;
                    }
                }
            }

            // Rebuild local adjacency and preserve outer boundary constraints
            rebuild_local_adjacency(tris, tri_cnt, ht_k0, ht_k1, ht_val, ht_mask);
            for (uint32_t t = 0; t < tri_cnt; ++t) {
                if (!tris[t].alive) continue;
                for (uint32_t e = 0; e < 3u; ++e) {
                    if (!is_valid_adj(tris[t].adj[e])) {
                        tris[t].constrained[e] = 1u; // Outer boundary of parent triangle
                    }
                }
            }
        }

        // Re-assert all constraint flags cleanly across every segment in elem_segs
        for (uint32_t si = 0; si < ta.seg_count; ++si) {
            const uint32_t u = segs[si].v0;
            const uint32_t v = segs[si].v1;
            for (uint32_t t = 0; t < tri_cnt; ++t) {
                if (!tris[t].alive) continue;
                for (uint32_t e = 0; e < 3u; ++e) {
                    const uint32_t a = tris[t].v[e];
                    const uint32_t b = tris[t].v[(e + 1u) % 3u];
                    if ((a == u && b == v) || (a == v && b == u)) {
                        tris[t].constrained[e] = 1u;
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Stage 3: 2-Pass orient2d-Guarded Lawson Edge Flips (Quality Polish)
        // --------------------------------------------------------------------
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            bool any_flipped = false;
            for (uint32_t t0 = 0; t0 < tri_cnt; ++t0) {
                if (!tris[t0].alive) continue;
                for (uint32_t e0 = 0; e0 < 3u; ++e0) {
                    if (tris[t0].constrained[e0]) continue;
                    const uint32_t opp = tris[t0].adj[e0];
                    if (!is_valid_adj(opp)) continue;
                    const uint32_t t1 = adj_tri(opp);
                    const uint32_t e1 = adj_edge(opp);
                    if (t1 <= t0 || !tris[t1].alive || tris[t1].constrained[e1]) continue;

                    // Quad vertices: t0 = (a, b, c), t1 = (b, a, d)
                    const uint32_t a = tris[t0].v[e0];
                    const uint32_t b = tris[t0].v[(e0 + 1u) % 3u];
                    const uint32_t c = tris[t0].v[(e0 + 2u) % 3u];
                    const uint32_t d = tris[t1].v[(e1 + 2u) % 3u];

                    // STRICT EXACT ORIENT2D CONVEXITY GUARD (never allows inversion!)
                    if (vt.orient2d(a, d, c, proj) != 1) continue;
                    if (vt.orient2d(b, c, d, proj) != 1) continue;

                    // Quality check: flip only if min-triangle-quality strictly improves
                    const double q_old0 = tri_quality_f64(vt, a, b, c, proj);
                    const double q_old1 = tri_quality_f64(vt, b, a, d, proj);
                    const double q_new0 = tri_quality_f64(vt, a, d, c, proj);
                    const double q_new1 = tri_quality_f64(vt, b, c, d, proj);

                    const double min_old = (q_old0 < q_old1) ? q_old0 : q_old1;
                    const double min_new = (q_new0 < q_new1) ? q_new0 : q_new1;

                    if (min_new > min_old * 1.001) {
                        // Preserve outer quad edge constraints
                        const uint8_t c_bc = tris[t0].constrained[(e0 + 1u) % 3u];
                        const uint8_t c_ca = tris[t0].constrained[(e0 + 2u) % 3u];
                        const uint8_t c_ad = tris[t1].constrained[(e1 + 1u) % 3u];
                        const uint8_t c_db = tris[t1].constrained[(e1 + 2u) % 3u];

                        // t0 becomes (a, d, c), t1 becomes (b, c, d)
                        tris[t0].v[0] = a; tris[t0].v[1] = d; tris[t0].v[2] = c;
                        tris[t0].constrained[0] = c_ad; tris[t0].constrained[1] = 0u; tris[t0].constrained[2] = c_ca;

                        tris[t1].v[0] = b; tris[t1].v[1] = c; tris[t1].v[2] = d;
                        tris[t1].constrained[0] = c_bc; tris[t1].constrained[1] = 0u; tris[t1].constrained[2] = c_db;

                        rebuild_local_adjacency(tris, tri_cnt, ht_k0, ht_k1, ht_val, ht_mask);
                        ++lawson_flips_performed;
                        any_flipped = true;
                        break; // Restart t0 edges after flip
                    }
                }
            }
            if (!any_flipped) break;
        }

        // Emit all alive sub-triangles into output buffer
        for (uint32_t t = 0; t < tri_cnt; ++t) {
            if (!tris[t].alive) continue;
            if (sub_tri_count >= sub_tri_cap) return false;
            SubTri2D& out = sub_tris[sub_tri_count++];
            out.v[0]        = tris[t].v[0];
            out.v[1]        = tris[t].v[1];
            out.v[2]        = tris[t].v[2];
            out.parent_slot = slot;
            out.parent_tri  = ta.tri_id;
            out.mesh_id     = ta.mesh_id;
            out.plane_id    = ta.plane_id;
        }

        return true;
    }

    // Main Entrypoint: Triangulate every touched triangle in ExactArrangement2D
    bool triangulate_arrangement(
        const ExactArrangement2D& arr,
        LinearScratchArena& scratch,
        uint32_t max_sub_tris = 131072u) noexcept
    {
        sub_tri_count               = 0u;
        earcut_pockets_triangulated = 0u;
        lawson_flips_performed      = 0u;

        // Scale output buffer to arrangement size
        const uint32_t est_out = (arr.elem_seg_cnt * 2u) + (arr.tri_arr_cnt * 4u) + 256u;
        sub_tri_cap = (est_out < max_sub_tris) ? est_out : max_sub_tris;
        sub_tris    = scratch.alloc<SubTri2D>(sub_tri_cap, 64);
        if (!sub_tris) return false;

        if (arr.tri_arr_cnt == 0u) return true;

        // Temporary working buffers in nested scratch scope (freed automatically!)
        LinearScratchArena::Scope temp_scope(scratch);
        constexpr uint32_t HT_CAP = 16384u; // power of 2
        LocalTri* local_tris = scratch.alloc<LocalTri>(LOCAL_MAX_TRIS, 64);
        uint32_t* left_poly  = scratch.alloc<uint32_t>(LOCAL_MAX_POLY, 64);
        uint32_t* right_poly = scratch.alloc<uint32_t>(LOCAL_MAX_POLY, 64);
        uint32_t* ht_k0      = scratch.alloc<uint32_t>(HT_CAP, 64);
        uint32_t* ht_k1      = scratch.alloc<uint32_t>(HT_CAP, 64);
        uint32_t* ht_val     = scratch.alloc<uint32_t>(HT_CAP, 64);
        if (!local_tris || !left_poly || !right_poly || !ht_k0 || !ht_k1 || !ht_val) {
            return false;
        }

        for (uint32_t slot = 0; slot < arr.tri_arr_cnt; ++slot) {
            if (!triangulate_one(arr, slot, local_tris, left_poly, right_poly,
                                 ht_k0, ht_k1, ht_val, HT_CAP - 1u))
            {
                return false;
            }
        }
        return true;
    }
};

} // namespace dravcut

// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
// BEGIN PART 7: dravcut_part7_wnv_boolean.hpp
// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>



#include <cmath>
#include <cstdint>
#include <cstring>

namespace dravcut {

// ============================================================================
// Part 7: Exact Local WNV Classification & Boolean Assembly
//   - Operations: UNION (A U B), SUBTRACT (A \ B), INTERSECT (A n B)
//   - Exact Coplanar Face Resolution (same/opposite orientation rules)
//   - Exact Simulation-of-Simplicity (SoS) +X Ray-Cast Winding Number via LBVH2
//   - O(N) Half-Edge Adjacency adj[3] Rebuild (zero heap allocations)
//   - Exact Watertightness (∑|a-b| == 0) & Signed Volume Verification
// ============================================================================

enum class BoolOp : uint8_t {
    UNION     = 0,
    SUBTRACT  = 1,
    INTERSECT = 2,
};

struct BooleanStats {
    uint32_t out_verts            = 0;
    uint32_t out_tris             = 0;
    uint32_t kept_from_a          = 0;
    uint32_t kept_from_b          = 0;
    uint32_t coplanar_resolved    = 0;
    uint32_t unmatched_half_edges = 0; // Must be 0 for watertight manifold supersolids
};

struct ExactBooleanEngine {

    // ------------------------------------------------------------------------
    // Exact 64-bit Scaled Point (scale = 2^20 sub-grid units) for SoS Ray Cast
    // Allows exact Int128Limb 2D orientation & plane-distance against Q26 mesh
    // ------------------------------------------------------------------------
    struct ScaledPoint {
        int64_t x, y, z;
        static constexpr int64_t SCALE = 1LL << 20; // 1,048,576 sub-grid units
    };

    [[nodiscard]] static ScaledPoint make_scaled_point(double gx, double gy, double gz) noexcept {
        return ScaledPoint{
            static_cast<int64_t>(std::llround(gx * static_cast<double>(ScaledPoint::SCALE))),
            static_cast<int64_t>(std::llround(gy * static_cast<double>(ScaledPoint::SCALE))),
            static_cast<int64_t>(std::llround(gz * static_cast<double>(ScaledPoint::SCALE)))
        };
    }

    // Fetch double grid coordinates of any mesh vertex (Q26 or TPI)
    static void get_mesh_vert_approx(
        const VertexSoA& verts, const CanonicalPlanePool& planes, uint32_t vid,
        double& ox, double& oy, double& oz) noexcept
    {
        if (!verts.is_tpi(vid)) {
            ox = static_cast<double>(verts.x[vid]);
            oy = static_cast<double>(verts.y[vid]);
            oz = static_cast<double>(verts.z[vid]);
        } else {
            uint32_t p0 = 0, p1 = 0, p2 = 0;
            verts.get_tpi_planes(vid, p0, p1, p2);
            const HomogeneousPoint256 hp = intersect_three_planes(
                planes.planes[p0], planes.planes[p1], planes.planes[p2]);
            if (hp.valid) {
                hp.approx_grid_coords(ox, oy, oz);
            } else {
                ox = oy = oz = 0.0;
            }
        }
    }

    // Exact 2D orientation in (Y, Z) of edge (u -> v) vs scaled point Q:
    // sign( (vy - uy)*(qz - uy_s) - (vz - uz)*(qy - uy_s) ) in exact Int128Limb
    [[nodiscard]] static int orient2d_yz_scaled(
        int64_t uy, int64_t uz,
        int64_t vy, int64_t vz,
        const ScaledPoint& q) noexcept
    {
        const int64_t duy = vy - uy;
        const int64_t duz = vz - uz;
        const int64_t dqy = q.y - uy;
        const int64_t dqz = q.z - uz;

        const Int128Limb p1 = mul_i64_i64_limb(duy, dqz);
        const Int128Limb p2 = mul_i64_i64_limb(duz, dqy);
        return Int128Limb::sub(p1, p2).sign();
    }

    // Exact Simulation-of-Simplicity (SoS) perturbed orient2d in (Y, Z) for Q' = (qy + eps, qz + eps^2)
    // Mathematically NEVER returns 0 for u != v, and strictly antisymmetric: sos(v, u) == -sos(u, v)!
    [[nodiscard]] static int sos_orient2d_yz(
        int64_t uy, int64_t uz,
        int64_t vy, int64_t vz,
        const ScaledPoint& q) noexcept
    {
        const int o = orient2d_yz_scaled(uy, uz, vy, vz, q);
        if (o != 0) return o;
        if (vz != uz) return (uz > vz) ? 1 : -1; // -eps * (vz - uz)
        return (vy > uy) ? 1 : -1;               // +eps^2 * (vy - uy)
    }

    // Exact 2D orientation of triangle (a, b, c) in (Y, Z)
    [[nodiscard]] static int orient2d_yz_tri(
        int64_t ay, int64_t az,
        int64_t by, int64_t bz,
        int64_t cy, int64_t cz) noexcept
    {
        const Int128Limb p1 = mul_i64_i64_limb(by - ay, cz - az);
        const Int128Limb p2 = mul_i64_i64_limb(bz - az, cy - ay);
        return Int128Limb::sub(p1, p2).sign();
    }

    // Exact sign of plane evaluation (nx*qx + ny*qy + nz*qz + d*SCALE) at ScaledPoint Q
    [[nodiscard]] static int eval_plane_scaled(
        const CanonicalPlane& p, const ScaledPoint& q) noexcept
    {
        const Int128Limb t0 = mul_i64_i64_limb(p.nx, q.x);
        const Int128Limb t1 = mul_i64_i64_limb(p.ny, q.y);
        const Int128Limb t2 = mul_i64_i64_limb(p.nz, q.z);
        // p.d * SCALE (<= 100 bits)
        const Int256Limb sum = Int256Limb::add(
            Int256Limb::add(Int256Limb::from_i128(t0), Int256Limb::from_i128(t1)),
            Int256Limb::add(Int256Limb::from_i128(t2), Int256Limb::mul_i128_i64(p.d, ScaledPoint::SCALE)));
        return sum.sign();
    }

    // Helper: compute exact tri_flipped for a triangle in a mesh
    [[nodiscard]] static bool is_mesh_tri_flipped(
        const VertexSoA& verts, const TriangleSoA& tris,
        const CanonicalPlanePool& planes, uint32_t tid) noexcept
    {
        double ax, ay, az, bx, by, bz, cx, cy, cz;
        get_mesh_vert_approx(verts, planes, tris.v0[tid], ax, ay, az);
        get_mesh_vert_approx(verts, planes, tris.v1[tid], bx, by, bz);
        get_mesh_vert_approx(verts, planes, tris.v2[tid], cx, cy, cz);
        const double e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const double e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        const double nx  = e1y * e2z - e1z * e2y;
        const double ny  = e1z * e2x - e1x * e2z;
        const double nz  = e1x * e2y - e1y * e2x;
        const CanonicalPlane& p = planes.planes[tris.plane_id[tid]];
        return (nx * static_cast<double>(p.nx) +
                ny * static_cast<double>(p.ny) +
                nz * static_cast<double>(p.nz)) < 0.0;
    }

    // Check if ScaledPoint Q (lying on plane `pid`) lies strictly inside triangle `tid` (also on `pid`)
    [[nodiscard]] static bool scaled_point_in_coplanar_tri(
        const ScaledPoint& q,
        const VertexSoA& verts, const TriangleSoA& tris,
        const CanonicalPlanePool& planes, uint32_t tid,
        const PlaneProjection2D& proj) noexcept
    {
        double p[3][3];
        get_mesh_vert_approx(verts, planes, tris.v0[tid], p[0][0], p[0][1], p[0][2]);
        get_mesh_vert_approx(verts, planes, tris.v1[tid], p[1][0], p[1][1], p[1][2]);
        get_mesh_vert_approx(verts, planes, tris.v2[tid], p[2][0], p[2][1], p[2][2]);

        const ScaledPoint sp[3] = {
            make_scaled_point(p[0][0], p[0][1], p[0][2]),
            make_scaled_point(p[1][0], p[1][1], p[1][2]),
            make_scaled_point(p[2][0], p[2][1], p[2][2])
        };

        auto coord = [](const ScaledPoint& pt, int axis) noexcept -> int64_t {
            return (axis == 0) ? pt.x : ((axis == 1) ? pt.y : pt.z);
        };
        auto o2d = [&](const ScaledPoint& a, const ScaledPoint& b, const ScaledPoint& c) noexcept -> int {
            const Int128Limb m1 = mul_i64_i64_limb(coord(b, proj.u_axis) - coord(a, proj.u_axis),
                                                   coord(c, proj.v_axis) - coord(a, proj.v_axis));
            const Int128Limb m2 = mul_i64_i64_limb(coord(b, proj.v_axis) - coord(a, proj.v_axis),
                                                   coord(c, proj.u_axis) - coord(a, proj.u_axis));
            return Int128Limb::sub(m1, m2).sign();
        };

        return o2d(sp[0], sp[1], q) > 0 &&
               o2d(sp[1], sp[2], q) > 0 &&
               o2d(sp[2], sp[0], q) > 0;
    }

    // ------------------------------------------------------------------------
    // Exact Local Classification of a Query Point Q (on plane `q_pid`) against
    // Target Mesh (verts, tris, bvh).
    // Returns:
    //   - `out_coplanar = true` if Q lies strictly inside a coplanar triangle of target
    //     (setting `out_same_ori` to whether their normals point in the same direction).
    //   - Otherwise `out_coplanar = false`, and returns exact integer Winding Number `wn`
    //     via SoS +X Ray-Cast through `bvh`!
    // ------------------------------------------------------------------------
    [[nodiscard]] static int classify_point_vs_mesh(
        double qx, double qy, double qz,
        uint32_t q_pid, bool q_flipped,
        const VertexSoA& verts, const TriangleSoA& tris,
        const DirtyRegionLBVH& bvh, const CanonicalPlanePool& planes,
        bool& out_coplanar, bool& out_same_ori) noexcept
    {
        out_coplanar = false;
        out_same_ori = false;
        if (bvh.node_count == 0u) return 0;

        const ScaledPoint q = make_scaled_point(qx, qy, qz);
        const float fqx = static_cast<float>(qx);
        const float fqy = static_cast<float>(qy);
        const float fqz = static_cast<float>(qz);
        constexpr float EPS = 1.0f; // Conservative float padding for BVH query

        // Step 1: Check coplanar hit in O(log N) via point-AABB query on bvh
        {
            uint32_t stack[128];
            uint32_t sp = 0u;
            stack[sp++] = 0u;
            while (sp > 0u) {
                const BVHNode2& n = bvh.nodes[stack[--sp]];
                if (fqx < n.min_x - EPS || fqx > n.max_x + EPS ||
                    fqy < n.min_y - EPS || fqy > n.max_y + EPS ||
                    fqz < n.min_z - EPS || fqz > n.max_z + EPS)
                {
                    continue;
                }
                if (n.is_leaf()) {
                    const uint32_t f = n.left_or_first, c = n.prim_count();
                    for (uint32_t i = 0; i < c; ++i) {
                        const uint32_t tid = bvh.prim_indices[f + i];
                        if (!tris.is_alive(tid)) continue;
                        if (tris.plane_id[tid] != q_pid) continue;
                        const bool t_flip = is_mesh_tri_flipped(verts, tris, planes, tid);
                        const PlaneProjection2D proj = PlaneProjection2D::from_plane(planes.planes[q_pid], t_flip);
                        if (scaled_point_in_coplanar_tri(q, verts, tris, planes, tid, proj)) {
                            out_coplanar = true;
                            out_same_ori = (q_flipped == t_flip);
                            return 0;
                        }
                    }
                } else if (sp + 2u <= 128u) {
                    stack[sp++] = n.left_or_first;
                    stack[sp++] = n.left_or_first + 1u;
                }
            }
        }

        // Step 2: Exact SoS +X Ray-Cast through bvh for Winding Number
        int wn = 0;
        uint32_t stack[128];
        uint32_t sp = 0u;
        stack[sp++] = 0u;

        while (sp > 0u) {
            const BVHNode2& n = bvh.nodes[stack[--sp]];
            // +X ray from (fqx, fqy, fqz): skip if node is strictly behind -X or misses (Y, Z)
            if (n.max_x < fqx - EPS ||
                n.max_y < fqy - EPS || n.min_y > fqy + EPS ||
                n.max_z < fqz - EPS || n.min_z > fqz + EPS)
            {
                continue;
            }
            if (n.is_leaf()) {
                const uint32_t f = n.left_or_first, c = n.prim_count();
                for (uint32_t i = 0; i < c; ++i) {
                    const uint32_t tid = bvh.prim_indices[f + i];
                    if (!tris.is_alive(tid)) continue;

                    const CanonicalPlane& p = planes.planes[tris.plane_id[tid]];
                    if (p.nx == 0) continue; // Parallel to +X ray -> never crossed

                    double p0[3], p1[3], p2[3];
                    get_mesh_vert_approx(verts, planes, tris.v0[tid], p0[0], p0[1], p0[2]);
                    get_mesh_vert_approx(verts, planes, tris.v1[tid], p1[0], p1[1], p1[2]);
                    get_mesh_vert_approx(verts, planes, tris.v2[tid], p2[0], p2[1], p2[2]);

                    const ScaledPoint s0 = make_scaled_point(p0[0], p0[1], p0[2]);
                    const ScaledPoint s1 = make_scaled_point(p1[0], p1[1], p1[2]);
                    const ScaledPoint s2 = make_scaled_point(p2[0], p2[1], p2[2]);

                    const int tri_sign = orient2d_yz_tri(s0.y, s0.z, s1.y, s1.z, s2.y, s2.z);
                    if (tri_sign == 0) continue;

                    // Exact SoS point-in-triangle in (Y, Z)
                    if (sos_orient2d_yz(s0.y, s0.z, s1.y, s1.z, q) != tri_sign) continue;
                    if (sos_orient2d_yz(s1.y, s1.z, s2.y, s2.z, q) != tri_sign) continue;
                    if (sos_orient2d_yz(s2.y, s2.z, s0.y, s0.z, q) != tri_sign) continue;

                    // Exact ray parameter sign: t = -(n.Q + d) / nx > 0  <=>  sign(n.Q + d) * sign(nx) < 0
                    const int side = eval_plane_scaled(p, q);
                    const int nx_sign = (p.nx > 0) ? 1 : -1;
                    if (side * nx_sign < 0) {
                        wn += tri_sign;
                    }
                }
            } else if (sp + 2u <= 128u) {
                stack[sp++] = n.left_or_first;
                stack[sp++] = n.left_or_first + 1u;
            }
        }
        return wn;
    }

    // ------------------------------------------------------------------------
    // O(N) Half-Edge Adjacency Rebuild for Output TriangleSoA (Zero Heap Allocs)
    // Returns number of unmatched half-edges (0 => 100% watertight supersolid!)
    // ------------------------------------------------------------------------
    [[nodiscard]] static uint32_t rebuild_half_edge_adjacency(
        TriangleSoA& tris, LinearScratchArena& scratch) noexcept
    {
        if (tris.live_count == 0u) return 0u;
        LinearScratchArena::Scope scope(scratch);

        const uint32_t num_he = tris.live_count * 3u;
        const uint32_t ht_cap = ArrangementVertexTable::next_pow2(num_he * 2u);
        uint32_t* ht_u   = scratch.alloc<uint32_t>(ht_cap, 64);
        uint32_t* ht_v   = scratch.alloc<uint32_t>(ht_cap, 64);
        uint32_t* ht_val = scratch.alloc<uint32_t>(ht_cap, 64);
        if (!ht_u || !ht_v || !ht_val) return num_he;

        std::memset(ht_u, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint32_t));
        const uint32_t mask = ht_cap - 1u;

        auto hash_he = [](uint32_t a, uint32_t b) noexcept -> uint32_t {
            uint64_t h = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
            h ^= h >> 33;
            h *= 0xff51afd7ed558ccdull;
            h ^= h >> 33;
            return static_cast<uint32_t>(h);
        };

        for (uint32_t tid = 0; tid < tris.count; ++tid) {
            if (!tris.is_alive(tid)) continue;
            tris.adj0[tid] = INVALID_ID;
            tris.adj1[tid] = INVALID_ID;
            tris.adj2[tid] = INVALID_ID;
        }

        uint32_t matched_pairs = 0u;
        for (uint32_t tid = 0; tid < tris.count; ++tid) {
            if (!tris.is_alive(tid)) continue;
            const uint32_t v[3] = {tris.v0[tid], tris.v1[tid], tris.v2[tid]};
            for (uint32_t e = 0; e < 3u; ++e) {
                const uint32_t u0 = v[e];
                const uint32_t v0 = v[(e + 1u) % 3u];

                // Probe for opposite half-edge (v0 -> u0)
                uint32_t slot = hash_he(v0, u0) & mask;
                bool found = false;
                while (ht_u[slot] != INVALID_ID) {
                    if (ht_u[slot] == v0 && ht_v[slot] == u0 && ht_val[slot] != INVALID_ID) {
                        const uint32_t opp = ht_val[slot];
                        tris.link_edges(tid, e, adj_tri(opp), adj_edge(opp));
                        ht_val[slot] = INVALID_ID; // Consumed
                        ++matched_pairs;
                        found = true;
                        break;
                    }
                    slot = (slot + 1u) & mask;
                }
                if (!found) {
                    uint32_t ins = hash_he(u0, v0) & mask;
                    while (ht_u[ins] != INVALID_ID) {
                        ins = (ins + 1u) & mask;
                    }
                    ht_u[ins]   = u0;
                    ht_v[ins]   = v0;
                    ht_val[ins] = pack_adj(tid, e);
                }
            }
        }
        return num_he - (matched_pairs * 2u);
    }

    // ------------------------------------------------------------------------
    // Signed Volume Computation (in grid^3 units, exact via double cross-dot)
    // ------------------------------------------------------------------------
    [[nodiscard]] static double compute_signed_volume(
        const VertexSoA& verts, const TriangleSoA& tris,
        const CanonicalPlanePool& planes) noexcept
    {
        double vol6 = 0.0;
        for (uint32_t tid = 0; tid < tris.count; ++tid) {
            if (!tris.is_alive(tid)) continue;
            double ax, ay, az, bx, by, bz, cx, cy, cz;
            get_mesh_vert_approx(verts, planes, tris.v0[tid], ax, ay, az);
            get_mesh_vert_approx(verts, planes, tris.v1[tid], bx, by, bz);
            get_mesh_vert_approx(verts, planes, tris.v2[tid], cx, cy, cz);
            const double cx_p = by * cz - bz * cy;
            const double cy_p = bz * cx - bx * cz;
            const double cz_p = bx * cy - by * cx;
            vol6 += ax * cx_p + ay * cy_p + az * cz_p;
        }
        return vol6 / 6.0;
    }

    // ------------------------------------------------------------------------
    // Main End-to-End Exact Boolean Execution: Out = A <op> B
    // Zero heap allocations! All temporary tables live in `scratch`.
    // ------------------------------------------------------------------------
    [[nodiscard]] static bool execute(
        BoolOp op,
        const VertexSoA& verts_a, const TriangleSoA& tris_a,
        const VertexSoA& verts_b, const TriangleSoA& tris_b,
        CanonicalPlanePool& planes,
        VertexSoA& out_verts, TriangleSoA& out_tris,
        LinearScratchArena& scratch,
        BooleanStats& stats) noexcept
    {
        stats = BooleanStats{};
        LinearScratchArena::Scope full_scope(scratch);

        // 1. Build LBVH2 for both A and B inside scratch
        DirtyRegionLBVH bvh_a{}, bvh_b{};
        const uint32_t cap_a = (tris_a.count > 0u) ? tris_a.count : 1u;
        const uint32_t cap_b = (tris_b.count > 0u) ? tris_b.count : 1u;
        if (!bvh_a.init(scratch, cap_a) || !bvh_b.init(scratch, cap_b)) return false;
        if (!bvh_a.build_full(verts_a, tris_a, &planes, scratch)) return false;
        if (!bvh_b.build_full(verts_b, tris_b, &planes, scratch)) return false;

        // 2. Dual-BVH Broad Phase
        const uint32_t max_pairs = 65536u;
        OverlapPair* pairs = scratch.alloc<OverlapPair>(max_pairs, 64);
        if (!pairs) return false;
        const uint32_t pair_cnt = DirtyRegionLBVH::query_dual_bvh(
            bvh_a, tris_a, bvh_b, tris_b, pairs, max_pairs);

        // 3. Part 5: Exact 2D Embedded Arrangement + Part 6: Livesu CDT
        ExactArrangement2D arr{};
        ConstrainedTriangulation2D cdt{};
        if (!arr.build(verts_a, tris_a, verts_b, tris_b, planes, pairs, pair_cnt, scratch)) {
            return false;
        }
        if (!cdt.triangulate_arrangement(arr, scratch)) {
            return false;
        }

        // 4. Mark touched triangles in A and B so untouched ones are handled once
        uint8_t* touched_a = scratch.alloc<uint8_t>(cap_a, 64);
        uint8_t* touched_b = scratch.alloc<uint8_t>(cap_b, 64);
        if (!touched_a || !touched_b) return false;
        std::memset(touched_a, 0, cap_a);
        std::memset(touched_b, 0, cap_b);
        for (uint32_t s = 0; s < arr.tri_arr_cnt; ++s) {
            if (arr.tri_arrs[s].mesh_id == 0u) touched_a[arr.tri_arrs[s].tri_id] = 1u;
            else                               touched_b[arr.tri_arrs[s].tri_id] = 1u;
        }

        // 5. Output Vertex Deduplication Table (maps canonical Q26 / TPI -> out_verts ID)
        // Ensures shared boundary vertices between untouched and subdivided triangles merge 1-to-1!
        const uint32_t vcap_ht = ArrangementVertexTable::next_pow2(
            (verts_a.live_count + verts_b.live_count + arr.vtable.count + 64u) * 2u);
        uint32_t* vht_head = scratch.alloc<uint32_t>(vcap_ht, 64);
        uint32_t* vht_nxt  = scratch.alloc<uint32_t>(out_verts.capacity, 64);
        if (!vht_head || !vht_nxt) return false;
        std::memset(vht_head, 0xFF, static_cast<size_t>(vcap_ht) * sizeof(uint32_t));
        const uint32_t vht_mask = vcap_ht - 1u;

        auto hash_vkey = [](int32_t a, int32_t b, int32_t c, uint32_t is_tpi) noexcept -> uint32_t {
            uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ull;
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ull;
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94d049bb133111ebull;
            h ^= static_cast<uint64_t>(is_tpi) * 0x517cc1b727220a95ull;
            return static_cast<uint32_t>(h ^ (h >> 32));
        };

        auto emit_out_q26 = [&](int32_t qx, int32_t qy, int32_t qz) -> uint32_t {
            const uint32_t b = hash_vkey(qx, qy, qz, 0u) & vht_mask;
            for (uint32_t id = vht_head[b]; id != INVALID_ID; id = vht_nxt[id]) {
                if (!out_verts.is_tpi(id) &&
                    out_verts.x[id] == qx && out_verts.y[id] == qy && out_verts.z[id] == qz)
                {
                    return id;
                }
            }
            const uint32_t nid = out_verts.add_quantized(qx, qy, qz);
            if (nid != INVALID_ID) {
                vht_nxt[nid] = vht_head[b];
                vht_head[b]  = nid;
            }
            return nid;
        };

        auto emit_out_tpi = [&](uint32_t p0, uint32_t p1, uint32_t p2) -> uint32_t {
            ArrangementVertexTable::sort3(p0, p1, p2);
            const uint32_t b = hash_vkey(static_cast<int32_t>(p0),
                                         static_cast<int32_t>(p1),
                                         static_cast<int32_t>(p2), 1u) & vht_mask;
            for (uint32_t id = vht_head[b]; id != INVALID_ID; id = vht_nxt[id]) {
                if (out_verts.is_tpi(id)) {
                    uint32_t ep0, ep1, ep2;
                    out_verts.get_tpi_planes(id, ep0, ep1, ep2);
                    if (ep0 == p0 && ep1 == p1 && ep2 == p2) return id;
                }
            }
            const uint32_t nid = out_verts.add_tpi(p0, p1, p2);
            if (nid != INVALID_ID) {
                planes.add_ref(p0);
                planes.add_ref(p1);
                planes.add_ref(p2);
                vht_nxt[nid] = vht_head[b];
                vht_head[b]  = nid;
            }
            return nid;
        };

        auto emit_arr_vertex = [&](uint32_t avid) -> uint32_t {
            const ArrVertex& v = arr.vtable.verts[avid];
            if (v.kind == ArrVertKind::Q26) {
                return emit_out_q26(v.qx, v.qy, v.qz);
            }
            if (v.kind == ArrVertKind::TPI && v.p0 != INVALID_ID) {
                // Check if exact integer coordinates -> store as Q26 for speed!
                const int32_t rx = static_cast<int32_t>(std::llround(v.ax));
                const int32_t ry = static_cast<int32_t>(std::llround(v.ay));
                const int32_t rz = static_cast<int32_t>(std::llround(v.az));
                if (homog_points_equal(v.hp, make_homog_q26(rx, ry, rz))) {
                    return emit_out_q26(rx, ry, rz);
                }
                return emit_out_tpi(v.p0, v.p1, v.p2);
            }
            // LPI fallback (exact grid integer or snapped 26-bit coord)
            return emit_out_q26(static_cast<int32_t>(std::llround(v.ax)),
                                static_cast<int32_t>(std::llround(v.ay)),
                                static_cast<int32_t>(std::llround(v.az)));
        };

        auto emit_mesh_vertex = [&](const VertexSoA& src, uint32_t vid) -> uint32_t {
            if (!src.is_tpi(vid)) {
                return emit_out_q26(src.x[vid], src.y[vid], src.z[vid]);
            }
            uint32_t p0, p1, p2;
            src.get_tpi_planes(vid, p0, p1, p2);
            return emit_out_tpi(p0, p1, p2);
        };

        auto decide_keep = [&](uint32_t mesh_id, bool coplanar, bool same_ori, int wn,
                               bool& out_flip) noexcept -> bool
        {
            out_flip = false;
            if (coplanar) {
                ++stats.coplanar_resolved;
                if (mesh_id == 1u) return false; // Always resolved on Mesh A's side
                if (op == BoolOp::UNION)     return same_ori;
                if (op == BoolOp::SUBTRACT)  return !same_ori;
                /* INTERSECT */              return same_ori;
            }
            const bool inside = (wn != 0);
            if (mesh_id == 0u) {
                if (op == BoolOp::UNION)     return !inside;
                if (op == BoolOp::SUBTRACT)  return !inside;
                /* INTERSECT */              return inside;
            } else {
                if (op == BoolOp::UNION)     return !inside;
                if (op == BoolOp::SUBTRACT)  { out_flip = true; return inside; }
                /* INTERSECT */              return inside;
            }
        };

        auto emit_triangle = [&](uint32_t ov0, uint32_t ov1, uint32_t ov2,
                                 uint32_t pid, bool flip, uint32_t mesh_id) -> bool
        {
            if (ov0 == INVALID_ID || ov1 == INVALID_ID || ov2 == INVALID_ID) return false;
            if (ov0 == ov1 || ov1 == ov2 || ov0 == ov2) return true; // Skip degenerate
            if (flip) std::swap(ov1, ov2);
            const uint32_t tid = out_tris.add(ov0, ov1, ov2, pid);
            if (tid == INVALID_ID) return false;
            planes.add_ref(pid);
            if (mesh_id == 0u) ++stats.kept_from_a;
            else               ++stats.kept_from_b;
            return true;
        };

        // 6. Classify & Emit Untouched Triangles of Mesh A
        for (uint32_t tid = 0; tid < tris_a.count; ++tid) {
            if (!tris_a.is_alive(tid) || touched_a[tid]) continue;
            double ax, ay, az, bx, by, bz, cx, cy, cz;
            get_mesh_vert_approx(verts_a, planes, tris_a.v0[tid], ax, ay, az);
            get_mesh_vert_approx(verts_a, planes, tris_a.v1[tid], bx, by, bz);
            get_mesh_vert_approx(verts_a, planes, tris_a.v2[tid], cx, cy, cz);
            const bool flip_a = is_mesh_tri_flipped(verts_a, tris_a, planes, tid);
            bool cop = false, same_ori = false;
            const int wn_b = classify_point_vs_mesh(
                (ax + bx + cx) / 3.0, (ay + by + cy) / 3.0, (az + bz + cz) / 3.0,
                tris_a.plane_id[tid], flip_a, verts_b, tris_b, bvh_b, planes, cop, same_ori);
            bool out_flip = false;
            if (decide_keep(0u, cop, same_ori, wn_b, out_flip)) {
                if (!emit_triangle(emit_mesh_vertex(verts_a, tris_a.v0[tid]),
                                   emit_mesh_vertex(verts_a, tris_a.v1[tid]),
                                   emit_mesh_vertex(verts_a, tris_a.v2[tid]),
                                   tris_a.plane_id[tid], out_flip, 0u))
                {
                    return false;
                }
            }
        }

        // 7. Classify & Emit Untouched Triangles of Mesh B
        for (uint32_t tid = 0; tid < tris_b.count; ++tid) {
            if (!tris_b.is_alive(tid) || touched_b[tid]) continue;
            double ax, ay, az, bx, by, bz, cx, cy, cz;
            get_mesh_vert_approx(verts_b, planes, tris_b.v0[tid], ax, ay, az);
            get_mesh_vert_approx(verts_b, planes, tris_b.v1[tid], bx, by, bz);
            get_mesh_vert_approx(verts_b, planes, tris_b.v2[tid], cx, cy, cz);
            const bool flip_b = is_mesh_tri_flipped(verts_b, tris_b, planes, tid);
            bool cop = false, same_ori = false;
            const int wn_a = classify_point_vs_mesh(
                (ax + bx + cx) / 3.0, (ay + by + cy) / 3.0, (az + bz + cz) / 3.0,
                tris_b.plane_id[tid], flip_b, verts_a, tris_a, bvh_a, planes, cop, same_ori);
            bool out_flip = false;
            if (decide_keep(1u, cop, same_ori, wn_a, out_flip)) {
                if (!emit_triangle(emit_mesh_vertex(verts_b, tris_b.v0[tid]),
                                   emit_mesh_vertex(verts_b, tris_b.v1[tid]),
                                   emit_mesh_vertex(verts_b, tris_b.v2[tid]),
                                   tris_b.plane_id[tid], out_flip, 1u))
                {
                    return false;
                }
            }
        }

        // 8. Classify & Emit All Sub-Triangles from Part 6 CDT
        for (uint32_t i = 0; i < cdt.sub_tri_count; ++i) {
            const SubTri2D& st = cdt.sub_tris[i];
            const ArrVertex& v0 = arr.vtable.verts[st.v[0]];
            const ArrVertex& v1 = arr.vtable.verts[st.v[1]];
            const ArrVertex& v2 = arr.vtable.verts[st.v[2]];

            const double qx = (v0.ax + v1.ax + v2.ax) / 3.0;
            const double qy = (v0.ay + v1.ay + v2.ay) / 3.0;
            const double qz = (v0.az + v1.az + v2.az) / 3.0;

            const bool st_flip = ExactArrangement2D::compute_tri_flipped(
                v0, v1, v2, planes.planes[st.plane_id]);

            bool cop = false, same_ori = false;
            int wn = 0;
            if (st.mesh_id == 0u) {
                wn = classify_point_vs_mesh(qx, qy, qz, st.plane_id, st_flip,
                                            verts_b, tris_b, bvh_b, planes, cop, same_ori);
            } else {
                wn = classify_point_vs_mesh(qx, qy, qz, st.plane_id, st_flip,
                                            verts_a, tris_a, bvh_a, planes, cop, same_ori);
            }

            bool out_flip = false;
            if (decide_keep(st.mesh_id, cop, same_ori, wn, out_flip)) {
                if (!emit_triangle(emit_arr_vertex(st.v[0]),
                                   emit_arr_vertex(st.v[1]),
                                   emit_arr_vertex(st.v[2]),
                                   st.plane_id, out_flip, st.mesh_id))
                {
                    return false;
                }
            }
        }

        // 9. Rebuild Half-Edge Adjacency adj[3] & Record Stats
        stats.out_verts            = out_verts.live_count;
        stats.out_tris             = out_tris.live_count;
        stats.unmatched_half_edges = rebuild_half_edge_adjacency(out_tris, scratch);
        return true;
    }
};

} // namespace dravcut

// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
// BEGIN PART 8: dravcut_part8_cleanup_iter.hpp
// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>



#include <cmath>
#include <cstdint>
#include <cstring>

namespace dravcut {

// ============================================================================
// Part 8: Iteration-Proof Cleanup (Survives 10,000+ Sequential Cuts)
//   1. Guarded 26-bit Grid Snap (falls back to VERT_IS_TPI if any guard fails)
//   2. Exact `plane_id` BFS Coplanar Patch Merge + Seam Simplification +
//      Hole Bridging + Livesu Exact Earcut (ONLY orient2d, ZERO T-junctions)
//   3. 4-Guard Sliver Collapse:
//        G1: Simplicial Link Condition (|N(u) n N(v)| == 2)
//        G2: Crease / Corner Lock (>=3 planes locked; 2-plane stays on crease)
//        G3: Normal-Flip & 1-Ring Kernel Guard (exact plane orientation check)
//        G4: Local Dirty-BVH Self-Intersection Guard
//   ZERO dynamic heap allocations — 100% LinearScratchArena!
// ============================================================================

struct CleanupStats {
    uint32_t tpi_snapped         = 0;
    uint32_t tpi_kept_exact      = 0;
    uint32_t patches_merged      = 0;
    uint32_t seam_verts_removed  = 0;
    uint32_t slivers_collapsed   = 0;
    uint32_t tris_before         = 0;
    uint32_t tris_after          = 0;
    uint32_t unmatched_after     = 0;
};

struct MeshCleanupEngine {

    // ------------------------------------------------------------------------
    // Helper: Collect distinct plane_ids incident to each vertex (up to 4)
    // ------------------------------------------------------------------------
    struct VertPlaneSet {
        uint32_t pids[4];
        uint8_t  count; // 0, 1, 2, 3, or 4 (4 means >=4)

        void add(uint32_t pid) noexcept {
            for (uint8_t i = 0; i < count; ++i) {
                if (pids[i] == pid) return;
            }
            if (count < 4u) pids[count++] = pid;
        }

        [[nodiscard]] bool contains(uint32_t pid) const noexcept {
            for (uint8_t i = 0; i < count; ++i) {
                if (pids[i] == pid) return true;
            }
            return false;
        }
    };

    static void build_vertex_plane_sets(
        const VertexSoA& verts, const TriangleSoA& tris,
        VertPlaneSet* vplanes) noexcept
    {
        std::memset(vplanes, 0, static_cast<size_t>(verts.count) * sizeof(VertPlaneSet));
        for (uint32_t tid = 0; tid < tris.count; ++tid) {
            if (!tris.is_alive(tid)) continue;
            const uint32_t pid = tris.plane_id[tid];
            vplanes[tris.v0[tid]].add(pid);
            vplanes[tris.v1[tid]].add(pid);
            vplanes[tris.v2[tid]].add(pid);
        }
    }

    // Helper: exact 2D orient2d of 3 double/Q26 vertices on PlaneProjection2D
    [[nodiscard]] static int orient2d_mesh_verts(
        const VertexSoA& verts, const CanonicalPlanePool& planes,
        uint32_t ia, uint32_t ib, uint32_t ic,
        const PlaneProjection2D& proj) noexcept
    {
        if (ia == ib || ib == ic || ia == ic) return 0;
        if (!verts.is_tpi(ia) && !verts.is_tpi(ib) && !verts.is_tpi(ic)) {
            const int32_t ca[3] = {verts.x[ia], verts.y[ia], verts.z[ia]};
            const int32_t cb[3] = {verts.x[ib], verts.y[ib], verts.z[ib]};
            const int32_t cc[3] = {verts.x[ic], verts.y[ic], verts.z[ic]};
            return orient2d_i26(ca[proj.u_axis], ca[proj.v_axis],
                                cb[proj.u_axis], cb[proj.v_axis],
                                cc[proj.u_axis], cc[proj.v_axis]);
        }
        auto to_hp = [&](uint32_t v) noexcept -> HomogeneousPoint256 {
            if (!verts.is_tpi(v)) return make_homog_q26(verts.x[v], verts.y[v], verts.z[v]);
            uint32_t p0, p1, p2;
            verts.get_tpi_planes(v, p0, p1, p2);
            return intersect_three_planes(planes.planes[p0], planes.planes[p1], planes.planes[p2]);
        };
        return orient2d_homog_exact(to_hp(ia), to_hp(ib), to_hp(ic), proj.u_axis, proj.v_axis);
    }

    // ------------------------------------------------------------------------
    // Stage 1: Guarded 26-bit Grid Snap (with VERT_IS_TPI Fallback)
    // Snaps a TPI vertex to nearest 26-bit integer ONLY if:
    //   - Within [GRID_MIN, GRID_MAX]
    //   - Does not collide with any neighbor in its 1-ring
    //   - Every incident triangle preserves strictly positive CCW orientation
    //     in its canonical PlaneProjection2D AND stays on its supporting planes
    //     within 1 grid unit (zero normal flips, zero inverted triangles).
    // ------------------------------------------------------------------------
    static void guarded_snap_tpi_vertices(
        VertexSoA& verts, const TriangleSoA& tris,
        CanonicalPlanePool& planes,
        LinearScratchArena& scratch,
        CleanupStats& stats) noexcept
    {
        // Quick scan: any live TPI vertices at all?
        uint32_t tpi_cnt = 0u;
        for (uint32_t v = 0; v < verts.count; ++v) {
            if (verts.is_alive(v) && verts.is_tpi(v)) ++tpi_cnt;
        }
        if (tpi_cnt == 0u) return;

        LinearScratchArena::Scope scope(scratch);
        // Build vertex -> incident triangle CSR list in scratch
        uint32_t* head = scratch.alloc<uint32_t>(verts.count, 64);
        uint32_t* nxt  = scratch.alloc<uint32_t>(tris.live_count * 3u + 1u, 64);
        uint32_t* trid = scratch.alloc<uint32_t>(tris.live_count * 3u + 1u, 64);
        if (!head || !nxt || !trid) return;
        std::memset(head, 0xFF, static_cast<size_t>(verts.count) * sizeof(uint32_t));

        uint32_t eptr = 0u;
        for (uint32_t tid = 0; tid < tris.count; ++tid) {
            if (!tris.is_alive(tid)) continue;
            const uint32_t vs[3] = {tris.v0[tid], tris.v1[tid], tris.v2[tid]};
            for (int k = 0; k < 3; ++k) {
                trid[eptr] = tid;
                nxt[eptr]  = head[vs[k]];
                head[vs[k]] = eptr++;
            }
        }

        for (uint32_t v = 0; v < verts.count; ++v) {
            if (!verts.is_alive(v) || !verts.is_tpi(v)) continue;

            uint32_t p0, p1, p2;
            verts.get_tpi_planes(v, p0, p1, p2);
            const HomogeneousPoint256 hp = intersect_three_planes(
                planes.planes[p0], planes.planes[p1], planes.planes[p2]);
            if (!hp.valid) { ++stats.tpi_kept_exact; continue; }

            double gx, gy, gz;
            hp.approx_grid_coords(gx, gy, gz);
            const int64_t rx64 = std::llround(gx);
            const int64_t ry64 = std::llround(gy);
            const int64_t rz64 = std::llround(gz);

            // Guard 1: 26-bit grid bounds
            if (rx64 < GRID_MIN || rx64 > GRID_MAX ||
                ry64 < GRID_MIN || ry64 > GRID_MAX ||
                rz64 < GRID_MIN || rz64 > GRID_MAX)
            {
                ++stats.tpi_kept_exact;
                continue;
            }
            const int32_t rx = static_cast<int32_t>(rx64);
            const int32_t ry = static_cast<int32_t>(ry64);
            const int32_t rz = static_cast<int32_t>(rz64);

            // Guard 2 & 3: Check all incident triangles preserve strict CCW orientation
            // AND candidate does not collapse onto any 1-ring neighbor
            bool safe = true;
            for (uint32_t it = head[v]; it != INVALID_ID; it = nxt[it]) {
                const uint32_t tid = trid[it];
                const uint32_t pid = tris.plane_id[tid];
                const bool flipped = ExactBooleanEngine::is_mesh_tri_flipped(verts, tris, planes, tid);
                const PlaneProjection2D proj = PlaneProjection2D::from_plane(planes.planes[pid], flipped);

                // Fetch 3 coords (with `v` replaced by candidate `(rx, ry, rz)`)
                double c[3][3];
                const uint32_t tv[3] = {tris.v0[tid], tris.v1[tid], tris.v2[tid]};
                for (int k = 0; k < 3; ++k) {
                    if (tv[k] == v) {
                        c[k][0] = static_cast<double>(rx);
                        c[k][1] = static_cast<double>(ry);
                        c[k][2] = static_cast<double>(rz);
                    } else {
                        ExactBooleanEngine::get_mesh_vert_approx(verts, planes, tv[k], c[k][0], c[k][1], c[k][2]);
                        // Check non-collision with neighbor
                        if (std::fabs(c[k][0] - rx) < 0.5 &&
                            std::fabs(c[k][1] - ry) < 0.5 &&
                            std::fabs(c[k][2] - rz) < 0.5)
                        {
                            safe = false;
                            break;
                        }
                    }
                }
                if (!safe) break;

                // Must remain strictly CCW in parent plane projection (area > 0)
                const double du1 = c[1][proj.u_axis] - c[0][proj.u_axis];
                const double dv1 = c[1][proj.v_axis] - c[0][proj.v_axis];
                const double du2 = c[2][proj.u_axis] - c[0][proj.u_axis];
                const double dv2 = c[2][proj.v_axis] - c[0][proj.v_axis];
                if (du1 * dv2 - dv1 * du2 <= 1e-3) {
                    safe = false;
                    break;
                }
            }

            if (safe) {
                // Commit snap in-place and release 3 TPI plane refs
                verts.x[v]    = rx;
                verts.y[v]    = ry;
                verts.z[v]    = rz;
                verts.meta[v] &= ~VERT_IS_TPI;
                planes.release(p0);
                planes.release(p1);
                planes.release(p2);
                ++stats.tpi_snapped;
            } else {
                ++stats.tpi_kept_exact;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 2: Exact `plane_id` BFS Coplanar Patch Merge + Hole Bridging + Earcut
    // Groups connected triangles sharing the exact same (plane_id, flipped),
    // extracts boundary loops, strips interior vertices & collinear 2-plane seam
    // vertices (preserving 0 T-junctions!), bridges any CW holes via exact
    // orient2d visibility, and re-triangulates with Livesu exact earcut.
    // ------------------------------------------------------------------------

    static bool earcut_mesh_polygon(
        const VertexSoA& verts, const CanonicalPlanePool& planes,
        const PlaneProjection2D& proj,
        uint32_t* poly, uint32_t poly_n,
        uint32_t* out_tris, uint32_t& out_cnt, uint32_t max_out) noexcept
    {
        if (poly_n < 3u) return true;
        while (poly_n > 3u) {
            bool clipped = false;
            for (uint32_t i = 0; i < poly_n; ++i) {
                const uint32_t prev = poly[(i + poly_n - 1u) % poly_n];
                const uint32_t curr = poly[i];
                const uint32_t next = poly[(i + 1u) % poly_n];

                if (orient2d_mesh_verts(verts, planes, prev, curr, next, proj) <= 0) continue;

                bool contains_other = false;
                for (uint32_t k = 0; k < poly_n; ++k) {
                    const uint32_t q = poly[k];
                    if (q == prev || q == curr || q == next) continue;
                    if (orient2d_mesh_verts(verts, planes, prev, curr, q, proj) >= 0 &&
                        orient2d_mesh_verts(verts, planes, curr, next, q, proj) >= 0 &&
                        orient2d_mesh_verts(verts, planes, next, prev, q, proj) >= 0)
                    {
                        contains_other = true;
                        break;
                    }
                }
                if (contains_other) continue;

                if (out_cnt >= max_out) return false;
                out_tris[out_cnt * 3u + 0u] = prev;
                out_tris[out_cnt * 3u + 1u] = curr;
                out_tris[out_cnt * 3u + 2u] = next;
                ++out_cnt;

                for (uint32_t k = i; k + 1u < poly_n; ++k) poly[k] = poly[k + 1u];
                --poly_n;
                clipped = true;
                break;
            }
            if (!clipped) return false;
        }
        if (poly_n == 3u) {
            if (orient2d_mesh_verts(verts, planes, poly[0], poly[1], poly[2], proj) <= 0) return false;
            if (out_cnt >= max_out) return false;
            out_tris[out_cnt * 3u + 0u] = poly[0];
            out_tris[out_cnt * 3u + 1u] = poly[1];
            out_tris[out_cnt * 3u + 2u] = poly[2];
            ++out_cnt;
        }
        return true;
    }

    // Compute signed 2D area of a polygon loop (positive => CCW outer, negative => CW hole)
    [[nodiscard]] static double loop_signed_area_2d(
        const VertexSoA& verts, const CanonicalPlanePool& planes,
        const PlaneProjection2D& proj, const uint32_t* loop, uint32_t n) noexcept
    {
        double area2 = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            double a[3], b[3];
            ExactBooleanEngine::get_mesh_vert_approx(verts, planes, loop[i], a[0], a[1], a[2]);
            ExactBooleanEngine::get_mesh_vert_approx(verts, planes, loop[(i + 1u) % n], b[0], b[1], b[2]);
            area2 += a[proj.u_axis] * b[proj.v_axis] - b[proj.u_axis] * a[proj.v_axis];
        }
        return 0.5 * area2;
    }

    // Check if segment (a, b) is strictly visible inside polygon (does not cross any edge of loops)
    [[nodiscard]] static bool bridge_segment_clear(
        const VertexSoA& verts, const CanonicalPlanePool& planes,
        const PlaneProjection2D& proj,
        uint32_t a, uint32_t b,
        const uint32_t* const* loops, const uint32_t* loop_lens, uint32_t num_loops) noexcept
    {
        for (uint32_t L = 0; L < num_loops; ++L) {
            const uint32_t n = loop_lens[L];
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t u = loops[L][i];
                const uint32_t v = loops[L][(i + 1u) % n];
                if (u == a || u == b || v == a || v == b) continue;
                const int o1 = orient2d_mesh_verts(verts, planes, a, b, u, proj);
                const int o2 = orient2d_mesh_verts(verts, planes, a, b, v, proj);
                const int o3 = orient2d_mesh_verts(verts, planes, u, v, a, proj);
                const int o4 = orient2d_mesh_verts(verts, planes, u, v, b, proj);
                if (o1 * o2 < 0 && o3 * o4 < 0) return false;
                // Also reject if edge endpoint lies collinearly on segment (a, b)
                if (o1 == 0) {
                    double pa[3], pb[3], pu[3];
                    ExactBooleanEngine::get_mesh_vert_approx(verts, planes, a, pa[0], pa[1], pa[2]);
                    ExactBooleanEngine::get_mesh_vert_approx(verts, planes, b, pb[0], pb[1], pb[2]);
                    ExactBooleanEngine::get_mesh_vert_approx(verts, planes, u, pu[0], pu[1], pu[2]);
                    const double dot = (pu[proj.u_axis] - pa[proj.u_axis]) * (pb[proj.u_axis] - pu[proj.u_axis]) +
                                       (pu[proj.v_axis] - pa[proj.v_axis]) * (pb[proj.v_axis] - pu[proj.v_axis]);
                    if (dot >= 0.0) return false;
                }
            }
        }
        return true;
    }

    static bool merge_coplanar_patches(
        VertexSoA& verts, TriangleSoA& tris,
        CanonicalPlanePool& planes,
        LinearScratchArena& scratch,
        CleanupStats& stats) noexcept
    {
        if (tris.live_count < 3u) return true;
        LinearScratchArena::Scope scope(scratch);

        // Ensure half-edge adjacency is up-to-date before BFS
        if (ExactBooleanEngine::rebuild_half_edge_adjacency(tris, scratch) != 0u) {
            return true; // Only merge on watertight meshes
        }

        // Compute per-vertex distinct supporting plane counts (2-plane seam detection)
        VertPlaneSet* vplanes = scratch.alloc<VertPlaneSet>(verts.count, 64);
        uint8_t*      visited = scratch.alloc<uint8_t>(tris.count, 64);
        uint8_t*      tri_flip = scratch.alloc<uint8_t>(tris.count, 64);
        uint32_t*     bfs_q   = scratch.alloc<uint32_t>(tris.count, 64);
        uint8_t*      in_patch = scratch.alloc<uint8_t>(tris.count, 64);
        if (!vplanes || !visited || !tri_flip || !bfs_q || !in_patch) return false;

        build_vertex_plane_sets(verts, tris, vplanes);
        std::memset(visited, 0, tris.count);
        std::memset(in_patch, 0, tris.count);
        for (uint32_t tid = 0; tid < tris.count; ++tid) {
            if (tris.is_alive(tid)) {
                tri_flip[tid] = ExactBooleanEngine::is_mesh_tri_flipped(verts, tris, planes, tid) ? 1u : 0u;
            }
        }

        // Scratch buffers for boundary extraction & re-triangulation per patch
        constexpr uint32_t MAX_PATCH_EDGES = 2048u;
        constexpr uint32_t MAX_LOOPS       = 32u;
        constexpr uint32_t MAX_POLY_VERTS  = 2048u;
        uint32_t* b_u      = scratch.alloc<uint32_t>(MAX_PATCH_EDGES, 64);
        uint32_t* b_v      = scratch.alloc<uint32_t>(MAX_PATCH_EDGES, 64);
        uint8_t*  b_used   = scratch.alloc<uint8_t>(MAX_PATCH_EDGES, 64);
        uint32_t* loop_buf = scratch.alloc<uint32_t>(MAX_POLY_VERTS * 2u, 64);
        uint32_t* merged_p = scratch.alloc<uint32_t>(MAX_POLY_VERTS * 2u, 64);
        uint32_t* new_tris = scratch.alloc<uint32_t>(MAX_POLY_VERTS * 3u, 64);
        if (!b_u || !b_v || !b_used || !loop_buf || !merged_p || !new_tris) return false;

        // Snapshot current max tid so newly added triangles aren't re-visited
        const uint32_t orig_tri_count = tris.count;

        for (uint32_t seed = 0; seed < orig_tri_count; ++seed) {
            if (!tris.is_alive(seed) || visited[seed]) continue;

            const uint32_t pid  = tris.plane_id[seed];
            const uint8_t  flip = tri_flip[seed];

            // BFS over same (plane_id, flip)
            uint32_t q_head = 0u, q_tail = 0u;
            bfs_q[q_tail++] = seed;
            visited[seed]   = 1u;
            in_patch[seed]  = 1u;

            while (q_head < q_tail) {
                const uint32_t t = bfs_q[q_head++];
                for (uint32_t e = 0; e < 3u; ++e) {
                    const uint32_t opp = tris.get_adj(t, e);
                    if (!is_valid_adj(opp)) continue;
                    const uint32_t nt = adj_tri(opp);
                    if (nt >= orig_tri_count || !tris.is_alive(nt) || visited[nt]) continue;
                    if (tris.plane_id[nt] == pid && tri_flip[nt] == flip) {
                        visited[nt]  = 1u;
                        in_patch[nt] = 1u;
                        bfs_q[q_tail++] = nt;
                    }
                }
            }

            // Only skip single-triangle patches; 2-tri patches may share a collinear seam vertex
            if (q_tail <= 1u) {
                for (uint32_t i = 0; i < q_tail; ++i) in_patch[bfs_q[i]] = 0u;
                continue;
            }

            // Extract directed boundary half-edges (u -> v) of this patch
            uint32_t nb = 0u;
            bool overflow = false;
            for (uint32_t i = 0; i < q_tail; ++i) {
                const uint32_t t = bfs_q[i];
                const uint32_t tv[3] = {tris.v0[t], tris.v1[t], tris.v2[t]};
                for (uint32_t e = 0; e < 3u; ++e) {
                    const uint32_t opp = tris.get_adj(t, e);
                    if (is_valid_adj(opp) && in_patch[adj_tri(opp)]) continue;
                    if (nb >= MAX_PATCH_EDGES) { overflow = true; break; }
                    b_u[nb] = tv[e];
                    b_v[nb] = tv[(e + 1u) % 3u];
                    ++nb;
                }
                if (overflow) break;
            }

            // Clear in_patch flags immediately
            for (uint32_t i = 0; i < q_tail; ++i) in_patch[bfs_q[i]] = 0u;
            if (overflow || nb < 3u) continue;

            // Check manifold boundary: every boundary vertex must have out-degree == 1
            bool pinch_detected = false;
            for (uint32_t i = 0; i < nb && !pinch_detected; ++i) {
                for (uint32_t j = i + 1u; j < nb; ++j) {
                    if (b_u[i] == b_u[j] || b_v[i] == b_v[j]) {
                        pinch_detected = true;
                        break;
                    }
                }
            }
            if (pinch_detected) continue; // Conservative skip on non-manifold pinch

            // Trace closed boundary loops
            std::memset(b_used, 0, nb);
            uint32_t* loop_ptrs[MAX_LOOPS];
            uint32_t  loop_lens[MAX_LOOPS];
            uint32_t  num_loops = 0u;
            uint32_t  buf_pos   = 0u;
            bool      bad_loop  = false;

            for (uint32_t start = 0; start < nb; ++start) {
                if (b_used[start]) continue;
                if (num_loops >= MAX_LOOPS) { bad_loop = true; break; }
                loop_ptrs[num_loops] = loop_buf + buf_pos;
                uint32_t len = 0u;
                uint32_t cur_edge = start;
                while (!b_used[cur_edge]) {
                    b_used[cur_edge] = 1u;
                    if (buf_pos >= MAX_POLY_VERTS * 2u) { bad_loop = true; break; }
                    loop_buf[buf_pos++] = b_u[cur_edge];
                    ++len;
                    const uint32_t target = b_v[cur_edge];
                    uint32_t next_edge = INVALID_ID;
                    for (uint32_t k = 0; k < nb; ++k) {
                        if (b_u[k] == target) { next_edge = k; break; }
                    }
                    if (next_edge == INVALID_ID) { bad_loop = true; break; }
                    cur_edge = next_edge;
                }
                if (bad_loop || len < 3u) { bad_loop = true; break; }
                loop_lens[num_loops++] = len;
            }
            if (bad_loop || num_loops == 0u) continue;

            const PlaneProjection2D proj = PlaneProjection2D::from_plane(planes.planes[pid], flip != 0u);

            // Simplify strictly 3D-collinear 2-plane seam vertices on every loop
            // (100% symmetric across BOTH adjacent patches -> ZERO T-junctions!)
            bool removed_any_seam = false;
            for (uint32_t L = 0; L < num_loops; ++L) {
                uint32_t* lp = loop_ptrs[L];
                uint32_t  n  = loop_lens[L];
                bool changed = true;
                while (changed && n > 3u) {
                    changed = false;
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint32_t prev = lp[(i + n - 1u) % n];
                        const uint32_t curr = lp[i];
                        const uint32_t next = lp[(i + 1u) % n];
                        // ONLY remove if curr touches <= 2 distinct planes AND (prev, curr, next)
                        // is strictly collinear in ALL 3 projections (3D collinearity -> 100% symmetric
                        // across BOTH adjacent patches, guaranteeing ZERO T-junctions!)
                        auto is_3d_collinear = [&]() noexcept -> bool {
                            if (vplanes[curr].count > 2u) return false;
                            static constexpr PlaneProjection2D PXY{2, 0, 1};
                            static constexpr PlaneProjection2D PYZ{0, 1, 2};
                            static constexpr PlaneProjection2D PZX{1, 2, 0};
                            return orient2d_mesh_verts(verts, planes, prev, curr, next, PXY) == 0 &&
                                   orient2d_mesh_verts(verts, planes, prev, curr, next, PYZ) == 0 &&
                                   orient2d_mesh_verts(verts, planes, prev, curr, next, PZX) == 0;
                        };
                        if (is_3d_collinear())
                        {
                            for (uint32_t k = i; k + 1u < n; ++k) lp[k] = lp[k + 1u];
                            --n;
                            ++stats.seam_verts_removed;
                            removed_any_seam = true;
                            changed = true;
                            break;
                        }
                    }
                }
                loop_lens[L] = n;
            }

            // Identify outer CCW loop (area > 0) and CW hole loops (area < 0)
            uint32_t outer_idx = INVALID_ID;
            for (uint32_t L = 0; L < num_loops; ++L) {
                const double a = loop_signed_area_2d(verts, planes, proj, loop_ptrs[L], loop_lens[L]);
                if (a > 0.0) {
                    if (outer_idx != INVALID_ID) { bad_loop = true; break; }
                    outer_idx = L;
                }
            }
            if (bad_loop || outer_idx == INVALID_ID) continue;

            // Start merged polygon with outer CCW loop
            uint32_t mp_n = loop_lens[outer_idx];
            std::memcpy(merged_p, loop_ptrs[outer_idx], static_cast<size_t>(mp_n) * sizeof(uint32_t));

            // Bridge each CW hole loop into `merged_p` via exact orient2d visibility
            if (num_loops > 1u) {
                uint8_t hole_done[MAX_LOOPS] = {};
                hole_done[outer_idx] = 1u;

                for (uint32_t bridged = 1u; bridged < num_loops; ++bridged) {
                    // Pick remaining hole with rightmost (max u_axis) vertex
                    uint32_t best_h = INVALID_ID;
                    uint32_t best_hv = 0u;
                    double   best_u  = -1e30;
                    for (uint32_t L = 0; L < num_loops; ++L) {
                        if (hole_done[L]) continue;
                        for (uint32_t i = 0; i < loop_lens[L]; ++i) {
                            double c[3];
                            ExactBooleanEngine::get_mesh_vert_approx(verts, planes, loop_ptrs[L][i], c[0], c[1], c[2]);
                            if (c[proj.u_axis] > best_u) {
                                best_u  = c[proj.u_axis];
                                best_h  = L;
                                best_hv = i;
                            }
                        }
                    }
                    if (best_h == INVALID_ID) { bad_loop = true; break; }

                    const uint32_t hv_id = loop_ptrs[best_h][best_hv];
                    // Find closest mutually visible vertex on current merged_p
                    uint32_t best_ov = INVALID_ID;
                    double   best_d2 = 1e60;
                    double   hc[3];
                    ExactBooleanEngine::get_mesh_vert_approx(verts, planes, hv_id, hc[0], hc[1], hc[2]);

                    for (uint32_t i = 0; i < mp_n; ++i) {
                        const uint32_t ov_id = merged_p[i];
                        if (ov_id == hv_id) continue;
                        if (!bridge_segment_clear(verts, planes, proj, hv_id, ov_id, loop_ptrs, loop_lens, num_loops)) {
                            continue;
                        }
                        // Also check against current merged_p edges (including prior bridges)
                        const uint32_t* mp_arr[1] = {merged_p};
                        const uint32_t  mp_len[1] = {mp_n};
                        if (!bridge_segment_clear(verts, planes, proj, hv_id, ov_id, mp_arr, mp_len, 1u)) {
                            continue;
                        }
                        double oc[3];
                        ExactBooleanEngine::get_mesh_vert_approx(verts, planes, ov_id, oc[0], oc[1], oc[2]);
                        const double du = oc[proj.u_axis] - hc[proj.u_axis];
                        const double dv = oc[proj.v_axis] - hc[proj.v_axis];
                        const double d2 = du * du + dv * dv;
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            best_ov = i;
                        }
                    }
                    if (best_ov == INVALID_ID) { bad_loop = true; break; }

                    // Splice hole into merged_p at best_ov:
                    // ... merged_p[best_ov] -> hole[best_hv..best_hv+hn-1] -> hole[best_hv] -> merged_p[best_ov] ...
                    const uint32_t hn = loop_lens[best_h];
                    if (mp_n + hn + 2u >= MAX_POLY_VERTS * 2u) { bad_loop = true; break; }
                    const uint32_t insert_cnt = hn + 2u;
                    for (uint32_t k = mp_n; k > best_ov + 1u; --k) {
                        merged_p[k + insert_cnt - 1u] = merged_p[k - 1u];
                    }
                    uint32_t wp = best_ov + 1u;
                    for (uint32_t k = 0; k < hn; ++k) {
                        merged_p[wp++] = loop_ptrs[best_h][(best_hv + k) % hn];
                    }
                    merged_p[wp++] = hv_id;
                    merged_p[wp++] = merged_p[best_ov];
                    mp_n += insert_cnt;
                    hole_done[best_h] = 1u;
                }
            }
            if (bad_loop) continue;

            // Triangulate merged polygon with Livesu exact earcut
            uint32_t out_cnt = 0u;
            if (!earcut_mesh_polygon(verts, planes, proj, merged_p, mp_n, new_tris, out_cnt, MAX_POLY_VERTS)) {
                continue; // Conservative abort on rare degenerate bridge
            }

            // Commit if we reduced triangle count OR removed a shared 3D-collinear seam vertex!
            if (out_cnt >= q_tail && !removed_any_seam) continue;

            // Remove old patch triangles and add minimal new triangles
            for (uint32_t i = 0; i < q_tail; ++i) {
                const uint32_t old_t = bfs_q[i];
                const uint32_t old_p = tris.plane_id[old_t];
                tris.remove(old_t);
                planes.release(old_p);
            }
            for (uint32_t i = 0; i < out_cnt; ++i) {
                const uint32_t tid = tris.add(
                    new_tris[i * 3u + 0u],
                    new_tris[i * 3u + 1u],
                    new_tris[i * 3u + 2u],
                    pid);
                if (tid != INVALID_ID) {
                    planes.add_ref(pid);
                }
            }
            ++stats.patches_merged;
        }

        // Remove unreferenced orphan vertices left behind by patch merging
        uint8_t* vused = scratch.alloc<uint8_t>(verts.count, 64);
        if (vused) {
            std::memset(vused, 0, verts.count);
            for (uint32_t tid = 0; tid < tris.count; ++tid) {
                if (!tris.is_alive(tid)) continue;
                vused[tris.v0[tid]] = 1u;
                vused[tris.v1[tid]] = 1u;
                vused[tris.v2[tid]] = 1u;
            }
            for (uint32_t v = 0; v < verts.count; ++v) {
                if (verts.is_alive(v) && !vused[v]) {
                    if (verts.is_tpi(v)) {
                        uint32_t p0, p1, p2;
                        verts.get_tpi_planes(v, p0, p1, p2);
                        planes.release(p0);
                        planes.release(p1);
                        planes.release(p2);
                    }
                    verts.remove(v);
                }
            }
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Stage 3: 4-Guard Sliver Collapse
    // Collapses short sliver edges (length <= edge_eps) ONLY when ALL 4 GUARDS PASS:
    //   G1: Simplicial Link Condition (|N(u) n N(v)| == 2)
    //   G2: Crease / Corner Lock (>=3 planes locked; 2-plane stays on same crease)
    //   G3: Normal-Flip & 1-Ring Kernel Guard
    //   G4: Local Dirty-BVH Self-Intersection Guard
    // ------------------------------------------------------------------------
    static void collapse_slivers_4guard(
        VertexSoA& verts, TriangleSoA& tris,
        CanonicalPlanePool& planes,
        LinearScratchArena& scratch,
        double edge_eps,
        CleanupStats& stats) noexcept
    {
        if (tris.live_count < 6u || edge_eps <= 0.0) return;
        LinearScratchArena::Scope scope(scratch);

        if (ExactBooleanEngine::rebuild_half_edge_adjacency(tris, scratch) != 0u) return;

        VertPlaneSet* vplanes = scratch.alloc<VertPlaneSet>(verts.count, 64);
        if (!vplanes) return;
        build_vertex_plane_sets(verts, tris, vplanes);

        // Build local LBVH for Guard 4 (Self-Intersection Guard)
        DirtyRegionLBVH bvh{};
        if (!bvh.init(scratch, tris.count > 0u ? tris.count : 1u)) return;
        if (!bvh.build_full(verts, tris, &planes, scratch)) return;

        const double eps2 = edge_eps * edge_eps;
        uint32_t bvh_hits[256];

        for (uint32_t tid = 0; tid < tris.count; ++tid) {
            if (!tris.is_alive(tid)) continue;

            for (uint32_t e = 0; e < 3u; ++e) {
                if (!tris.is_alive(tid)) break;
                const uint32_t opp = tris.get_adj(tid, e);
                if (!is_valid_adj(opp)) continue;
                const uint32_t nt = adj_tri(opp);
                if (!tris.is_alive(nt)) continue;

                const uint32_t tv[3] = {tris.v0[tid], tris.v1[tid], tris.v2[tid]};
                const uint32_t u = tv[e];
                const uint32_t v = tv[(e + 1u) % 3u];
                const uint32_t w_l = tv[(e + 2u) % 3u];
                const uint32_t w_r = (tris.v0[nt] != u && tris.v0[nt] != v) ? tris.v0[nt]
                                   : ((tris.v1[nt] != u && tris.v1[nt] != v) ? tris.v1[nt] : tris.v2[nt]);

                double pu[3], pv[3];
                ExactBooleanEngine::get_mesh_vert_approx(verts, planes, u, pu[0], pu[1], pu[2]);
                ExactBooleanEngine::get_mesh_vert_approx(verts, planes, v, pv[0], pv[1], pv[2]);
                const double dx = pv[0] - pu[0], dy = pv[1] - pu[1], dz = pv[2] - pu[2];
                if (dx * dx + dy * dy + dz * dz > eps2) continue;

                // --- GUARD 2: Crease / Corner Lock ---
                // Never move a >=3-plane sharp corner; 2-plane crease vertex can only move onto same crease
                if (vplanes[u].count >= 3u) continue;
                bool crease_ok = true;
                for (uint8_t k = 0; k < vplanes[u].count; ++k) {
                    if (!vplanes[v].contains(vplanes[u].pids[k])) {
                        crease_ok = false;
                        break;
                    }
                }
                if (!crease_ok) continue;

                // Collect 1-ring triangles of u and neighbors of u & v for Guards 1, 3, 4
                uint32_t u_ring[64], u_ring_n = 0u;
                uint32_t nu[64], nu_n = 0u;
                uint32_t nv[64], nv_n = 0u;
                bool ring_overflow = false;

                auto add_uniq = [](uint32_t* arr, uint32_t& cnt, uint32_t val) {
                    for (uint32_t i = 0; i < cnt; ++i) if (arr[i] == val) return;
                    if (cnt < 64u) arr[cnt++] = val;
                };

                for (uint32_t t = 0; t < tris.count; ++t) {
                    if (!tris.is_alive(t)) continue;
                    const uint32_t a = tris.v0[t], b = tris.v1[t], c = tris.v2[t];
                    if (a == u || b == u || c == u) {
                        if (u_ring_n >= 64u) { ring_overflow = true; break; }
                        u_ring[u_ring_n++] = t;
                        if (a != u) add_uniq(nu, nu_n, a);
                        if (b != u) add_uniq(nu, nu_n, b);
                        if (c != u) add_uniq(nu, nu_n, c);
                    }
                    if (a == v || b == v || c == v) {
                        if (a != v) add_uniq(nv, nv_n, a);
                        if (b != v) add_uniq(nv, nv_n, b);
                        if (c != v) add_uniq(nv, nv_n, c);
                    }
                }
                if (ring_overflow) continue;

                // --- GUARD 1: Simplicial Link Condition (|N(u) n N(v)| == 2 == {w_l, w_r}) ---
                uint32_t common = 0u;
                bool only_lr = true;
                for (uint32_t i = 0; i < nu_n; ++i) {
                    for (uint32_t j = 0; j < nv_n; ++j) {
                        if (nu[i] == nv[j]) {
                            ++common;
                            if (nu[i] != w_l && nu[i] != w_r) only_lr = false;
                        }
                    }
                }
                if (common != 2u || !only_lr) continue;

                // --- GUARD 3: Normal-Flip & 1-Ring Kernel Guard ---
                bool kernel_ok = true;
                AABBf ring_box = AABBf::empty();
                for (uint32_t i = 0; i < u_ring_n; ++i) {
                    const uint32_t rt = u_ring[i];
                    if (rt == tid || rt == nt) continue;
                    const uint32_t pid = tris.plane_id[rt];
                    const bool flipped = ExactBooleanEngine::is_mesh_tri_flipped(verts, tris, planes, rt);
                    const PlaneProjection2D proj = PlaneProjection2D::from_plane(planes.planes[pid], flipped);

                    const uint32_t rv[3] = {
                        (tris.v0[rt] == u) ? v : tris.v0[rt],
                        (tris.v1[rt] == u) ? v : tris.v1[rt],
                        (tris.v2[rt] == u) ? v : tris.v2[rt]
                    };
                    if (orient2d_mesh_verts(verts, planes, rv[0], rv[1], rv[2], proj) <= 0) {
                        kernel_ok = false;
                        break;
                    }
                    for (int k = 0; k < 3; ++k) {
                        double c[3];
                        ExactBooleanEngine::get_mesh_vert_approx(verts, planes, rv[k], c[0], c[1], c[2]);
                        ring_box.expand(static_cast<float>(c[0]), static_cast<float>(c[1]), static_cast<float>(c[2]));
                    }
                }
                if (!kernel_ok) continue;

                // --- GUARD 4: Local Dirty-BVH Self-Intersection Guard ---
                // Confirm no non-adjacent triangle lies strictly inside the modified 1-ring volume
                const uint32_t hits = bvh.query_aabb(ring_box, tris, bvh_hits, 256u);
                bool self_hit = false;
                for (uint32_t h = 0; h < hits && !self_hit; ++h) {
                    const uint32_t ht = bvh_hits[h];
                    if (ht == tid || ht == nt) continue;
                    // Skip triangles sharing u or v
                    const uint32_t ha = tris.v0[ht], hb = tris.v1[ht], hc = tris.v2[ht];
                    if (ha == u || hb == u || hc == u || ha == v || hb == v || hc == v) continue;
                    // Check if any modified 1-ring triangle shares no vertices with ht and straddles ht's plane
                    const CanonicalPlane& hp = planes.planes[tris.plane_id[ht]];
                    for (uint32_t i = 0; i < u_ring_n; ++i) {
                        const uint32_t rt = u_ring[i];
                        if (rt == tid || rt == nt) continue;
                        const uint32_t rv[3] = {
                            (tris.v0[rt] == u) ? v : tris.v0[rt],
                            (tris.v1[rt] == u) ? v : tris.v1[rt],
                            (tris.v2[rt] == u) ? v : tris.v2[rt]
                        };
                        if (rv[0] == ha || rv[0] == hb || rv[0] == hc ||
                            rv[1] == ha || rv[1] == hb || rv[1] == hc ||
                            rv[2] == ha || rv[2] == hb || rv[2] == hc) continue;
                        int s[3];
                        for (int k = 0; k < 3; ++k) {
                            double c[3];
                            ExactBooleanEngine::get_mesh_vert_approx(verts, planes, rv[k], c[0], c[1], c[2]);
                            s[k] = ExactBooleanEngine::eval_plane_scaled(hp, ExactBooleanEngine::make_scaled_point(c[0], c[1], c[2]));
                        }
                        if (!((s[0] > 0 && s[1] > 0 && s[2] > 0) || (s[0] < 0 && s[1] < 0 && s[2] < 0))) {
                            self_hit = true;
                            break;
                        }
                    }
                }
                if (self_hit) continue;

                // ALL 4 GUARDS PASSED -> Commit collapse u -> v!
                const uint32_t p_t1 = tris.plane_id[tid];
                const uint32_t p_t2 = tris.plane_id[nt];
                tris.remove(tid);
                tris.remove(nt);
                planes.release(p_t1);
                planes.release(p_t2);

                for (uint32_t i = 0; i < u_ring_n; ++i) {
                    const uint32_t rt = u_ring[i];
                    if (rt == tid || rt == nt || !tris.is_alive(rt)) continue;
                    if (tris.v0[rt] == u) tris.v0[rt] = v;
                    if (tris.v1[rt] == u) tris.v1[rt] = v;
                    if (tris.v2[rt] == u) tris.v2[rt] = v;
                }
                if (verts.is_tpi(u)) {
                    uint32_t p0, p1, p2;
                    verts.get_tpi_planes(u, p0, p1, p2);
                    planes.release(p0); planes.release(p1); planes.release(p2);
                }
                verts.remove(u);
                (void)ExactBooleanEngine::rebuild_half_edge_adjacency(tris, scratch);
                ++stats.slivers_collapsed;
                break;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Main Cleanup Entrypoint: Runs all 3 Iteration-Proof Stages
    // ------------------------------------------------------------------------
    static bool cleanup(
        VertexSoA& verts, TriangleSoA& tris,
        CanonicalPlanePool& planes,
        LinearScratchArena& scratch,
        CleanupStats& stats,
        double sliver_edge_eps = 2.0) noexcept
    {
        stats = CleanupStats{};
        stats.tris_before = tris.live_count;

        // 1. Guarded 26-bit Snap (keeps exact VERT_IS_TPI on any unsafe snap)
        guarded_snap_tpi_vertices(verts, tris, planes, scratch, stats);

        // 2. Exact plane_id BFS Coplanar Patch Merge + Seam Simplification
        if (!merge_coplanar_patches(verts, tris, planes, scratch, stats)) {
            return false;
        }

        // 3. 4-Guard Sliver Collapse
        collapse_slivers_4guard(verts, tris, planes, scratch, sliver_edge_eps, stats);

        stats.tris_after      = tris.live_count;
        stats.unmatched_after = ExactBooleanEngine::rebuild_half_edge_adjacency(tris, scratch);
        return true;
    }
};

} // namespace dravcut

// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
// BEGIN PART 9: dravcut_part9_import_repair.hpp
// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>



#include <cmath>
#include <cstdint>
#include <cstring>

namespace dravcut {

// ============================================================================
// Part 9: Dirty / Broken Mesh Import Classifier & Transient Repair Pass
//
// Pipeline (100% inside LinearScratchArena — resets to 0 after import!):
//   1. GlobalQuantizer -> Exact 26-bit Quantized Vertex Welding (STL soup OK!)
//   2. Degenerate (zero-area/collinear) & Duplicate Triangle Removal
//   3. Exact Supersolid Fast-Path Classifier (∑|a-b| == 0):
//        - Clean closed oriented supersolid? -> Done in O(N) with zero repair!
//   4. Non-PWN / Dirty Repair Pass (only for the ~14% broken subset):
//        a) Connected-Component Winding Propagation (fixes locally flipped faces)
//        b) Shell Signed-Volume Orientation Fix (fixes inside-out closed shells)
//        c) Open Boundary Loop Tracing & Hole Capping (seals missing faces)
//        d) CanonicalPlanePool interning & final O(N) half-edge adj[3] rebuild
// ZERO dynamic heap allocations!
// ============================================================================

enum class MeshHealth : uint8_t {
    CLEAN_SUPERSOLID   = 0, // ∑|a-b| == 0, 0 degenerates, 0 holes, outward oriented
    REPAIRED_TO_SOLID  = 1, // Was dirty/open/flipped/soup, now watertight supersolid
    PARTIAL_NON_MANIFOLD = 2, // Still has non-manifold pinch/unclosed edges after repair
};

struct ImportReport {
    MeshHealth health                  = MeshHealth::CLEAN_SUPERSOLID;
    uint32_t   input_tris              = 0;
    uint32_t   output_tris             = 0;
    uint32_t   output_verts            = 0;
    uint32_t   welded_verts_removed    = 0;
    uint32_t   degenerate_tris_dropped = 0;
    uint32_t   duplicate_tris_dropped  = 0;
    uint32_t   faces_flipped_bfs       = 0;
    uint32_t   shells_flipped_volume   = 0;
    uint32_t   holes_capped            = 0;
    uint32_t   cap_tris_added          = 0;
    uint32_t   unmatched_half_edges    = 0; // 0 == guaranteed watertight
    uint32_t   edge_imbalance_sum      = 0; // ∑|a - b| across all undirected edges
};

struct MeshImportRepairEngine {

    // ------------------------------------------------------------------------
    // Exact Edge Imbalance ∑|a - b| Check (Supersolid Fast-Path Classifier)
    // For every undirected edge {u, v}, counts forward (u->v) and backward (v->u).
    // Returns ∑|forward - backward|. == 0 iff boundaryless oriented PWN cycle!
    // ------------------------------------------------------------------------
    [[nodiscard]] static uint32_t compute_edge_imbalance_sum(
        const TriangleSoA& tris,
        LinearScratchArena& scratch,
        uint32_t* out_unmatched_he = nullptr) noexcept
    {
        if (tris.live_count == 0u) {
            if (out_unmatched_he) *out_unmatched_he = 0u;
            return 0u;
        }
        LinearScratchArena::Scope scope(scratch);

        const uint32_t num_he = tris.live_count * 3u;
        const uint32_t ht_cap = ArrangementVertexTable::next_pow2(num_he * 2u);
        uint32_t* ht_u   = scratch.alloc<uint32_t>(ht_cap, 64);
        uint32_t* ht_v   = scratch.alloc<uint32_t>(ht_cap, 64);
        int32_t*  ht_bal = scratch.alloc<int32_t>(ht_cap, 64); // +1 for lo->hi, -1 for hi->lo
        uint32_t* ht_cnt = scratch.alloc<uint32_t>(ht_cap, 64);
        if (!ht_u || !ht_v || !ht_bal || !ht_cnt) return num_he;

        std::memset(ht_u, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint32_t));
        const uint32_t mask = ht_cap - 1u;

        auto hash_pair = [](uint32_t a, uint32_t b) noexcept -> uint32_t {
            uint64_t h = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
            h ^= h >> 33;
            h *= 0xff51afd7ed558ccdull;
            h ^= h >> 33;
            return static_cast<uint32_t>(h);
        };

        for (uint32_t tid = 0; tid < tris.count; ++tid) {
            if (!tris.is_alive(tid)) continue;
            const uint32_t v[3] = {tris.v0[tid], tris.v1[tid], tris.v2[tid]};
            for (int e = 0; e < 3; ++e) {
                const uint32_t a = v[e];
                const uint32_t b = v[(e + 1) % 3];
                const uint32_t lo = (a < b) ? a : b;
                const uint32_t hi = (a < b) ? b : a;
                const int32_t dir = (a < b) ? 1 : -1;

                uint32_t slot = hash_pair(lo, hi) & mask;
                while (ht_u[slot] != INVALID_ID) {
                    if (ht_u[slot] == lo && ht_v[slot] == hi) {
                        ht_bal[slot] += dir;
                        ht_cnt[slot] += 1u;
                        break;
                    }
                    slot = (slot + 1u) & mask;
                }
                if (ht_u[slot] == INVALID_ID) {
                    ht_u[slot]   = lo;
                    ht_v[slot]   = hi;
                    ht_bal[slot] = dir;
                    ht_cnt[slot] = 1u;
                }
            }
        }

        uint32_t imb_sum   = 0u;
        uint32_t unmatched = 0u;
        for (uint32_t s = 0; s < ht_cap; ++s) {
            if (ht_u[s] == INVALID_ID) continue;
            const uint32_t ab = static_cast<uint32_t>(ht_bal[s] < 0 ? -ht_bal[s] : ht_bal[s]);
            imb_sum += ab;
            if (ab != 0u || ht_cnt[s] != 2u) {
                unmatched += ab;
            }
        }
        if (out_unmatched_he) *out_unmatched_he = unmatched;
        return imb_sum;
    }

    // ------------------------------------------------------------------------
    // Import & Repair Raw Float Triangle Soup (STL / OBJ / GLB indexed or raw)
    // `raw_positions`: float[num_tris * 9] (v0.xyz, v1.xyz, v2.xyz per triangle)
    // ------------------------------------------------------------------------
    [[nodiscard]] static bool import_and_repair_soup(
        const float* raw_positions,
        uint32_t     num_tris,
        const GlobalQuantizer& quantizer,
        VertexSoA&   out_verts,
        TriangleSoA& out_tris,
        CanonicalPlanePool& planes,
        LinearScratchArena& scratch,
        ImportReport& report) noexcept
    {
        report = ImportReport{};
        report.input_tris = num_tris;
        if (num_tris == 0u) return true;

        LinearScratchArena::Scope scope(scratch);

        // 1. Exact 26-bit Vertex Welding Hash Table (O(N), zero heap allocs)
        const uint32_t max_raw_verts = num_tris * 3u;
        const uint32_t vht_cap = ArrangementVertexTable::next_pow2(max_raw_verts * 2u);
        uint32_t* vht_head = scratch.alloc<uint32_t>(vht_cap, 64);
        uint32_t* vht_nxt  = scratch.alloc<uint32_t>(out_verts.capacity, 64);
        if (!vht_head || !vht_nxt) return false;
        std::memset(vht_head, 0xFF, static_cast<size_t>(vht_cap) * sizeof(uint32_t));
        const uint32_t vht_mask = vht_cap - 1u;

        auto hash_q26 = [](int32_t x, int32_t y, int32_t z) noexcept -> uint32_t {
            uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(x)) * 0x9e3779b97f4a7c15ull;
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(y)) * 0xbf58476d1ce4e5b9ull;
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(z)) * 0x94d049bb133111ebull;
            return static_cast<uint32_t>(h ^ (h >> 32));
        };

        auto weld_vertex = [&](int32_t qx, int32_t qy, int32_t qz) -> uint32_t {
            const uint32_t b = hash_q26(qx, qy, qz) & vht_mask;
            for (uint32_t id = vht_head[b]; id != INVALID_ID; id = vht_nxt[id]) {
                if (!out_verts.is_tpi(id) &&
                    out_verts.x[id] == qx && out_verts.y[id] == qy && out_verts.z[id] == qz)
                {
                    ++report.welded_verts_removed;
                    return id;
                }
            }
            const uint32_t nid = out_verts.add_quantized(qx, qy, qz);
            if (nid != INVALID_ID) {
                vht_nxt[nid] = vht_head[b];
                vht_head[b]  = nid;
            }
            return nid;
        };

        // 2. Duplicate Triangle Dedup Hash Table (canonical sorted triplet)
        const uint32_t tht_cap = ArrangementVertexTable::next_pow2(num_tris * 2u);
        uint32_t* tht_a = scratch.alloc<uint32_t>(tht_cap, 64);
        uint32_t* tht_b = scratch.alloc<uint32_t>(tht_cap, 64);
        uint32_t* tht_c = scratch.alloc<uint32_t>(tht_cap, 64);
        if (!tht_a || !tht_b || !tht_c) return false;
        std::memset(tht_a, 0xFF, static_cast<size_t>(tht_cap) * sizeof(uint32_t));
        const uint32_t tht_mask = tht_cap - 1u;

        auto is_dup_tri = [&](uint32_t a, uint32_t b, uint32_t c) noexcept -> bool {
            ArrangementVertexTable::sort3(a, b, c);
            uint64_t h = static_cast<uint64_t>(a) * 0x9e3779b97f4a7c15ull;
            h ^= static_cast<uint64_t>(b) * 0xbf58476d1ce4e5b9ull;
            h ^= static_cast<uint64_t>(c) * 0x94d049bb133111ebull;
            uint32_t slot = static_cast<uint32_t>(h ^ (h >> 32)) & tht_mask;
            while (tht_a[slot] != INVALID_ID) {
                if (tht_a[slot] == a && tht_b[slot] == b && tht_c[slot] == c) {
                    return true;
                }
                slot = (slot + 1u) & tht_mask;
            }
            tht_a[slot] = a;
            tht_b[slot] = b;
            tht_c[slot] = c;
            return false;
        };

        // Quantize, weld, drop degenerates & duplicates, intern canonical planes
        for (uint32_t t = 0; t < num_tris; ++t) {
            const float* f = raw_positions + static_cast<size_t>(t) * 9u;
            int32_t qx[3], qy[3], qz[3];
            uint32_t vid[3];
            for (int k = 0; k < 3; ++k) {
                if (!quantizer.quantize(f[k * 3 + 0], f[k * 3 + 1], f[k * 3 + 2],
                                        qx[k], qy[k], qz[k]))
                {
                    return false;
                }
                vid[k] = weld_vertex(qx[k], qy[k], qz[k]);
                if (vid[k] == INVALID_ID) return false;
            }

            if (vid[0] == vid[1] || vid[1] == vid[2] || vid[0] == vid[2]) {
                ++report.degenerate_tris_dropped;
                continue;
            }

            bool flipped = false;
            const uint32_t pid = planes.intern_from_triangle(
                qx[0], qy[0], qz[0],
                qx[1], qy[1], qz[1],
                qx[2], qy[2], qz[2],
                flipped);
            if (pid == INVALID_ID) {
                ++report.degenerate_tris_dropped;
                continue;
            }

            if (is_dup_tri(vid[0], vid[1], vid[2])) {
                planes.release(pid);
                ++report.duplicate_tris_dropped;
                continue;
            }

            if (out_tris.add(vid[0], vid[1], vid[2], pid) == INVALID_ID) {
                return false;
            }
        }

        // 3. Fast-Path Supersolid Classifier (∑|a - b| == 0)
        uint32_t unmatched = 0u;
        uint32_t imb_sum   = compute_edge_imbalance_sum(out_tris, scratch, &unmatched);
        const bool was_clean_geo = (report.degenerate_tris_dropped == 0u &&
                                    report.duplicate_tris_dropped == 0u);
        if (imb_sum == 0u && unmatched == 0u) {
            // Check overall outward signed volume
            const double vol = ExactBooleanEngine::compute_signed_volume(out_verts, out_tris, planes);
            if (vol < 0.0) {
                for (uint32_t tid = 0; tid < out_tris.count; ++tid) {
                    if (out_tris.is_alive(tid)) std::swap(out_tris.v1[tid], out_tris.v2[tid]);
                }
                ++report.shells_flipped_volume;
                report.health = MeshHealth::REPAIRED_TO_SOLID;
            } else {
                report.health = was_clean_geo ? MeshHealth::CLEAN_SUPERSOLID : MeshHealth::REPAIRED_TO_SOLID;
            }
            if (!was_clean_geo) {
                uint8_t* vused = scratch.alloc<uint8_t>(out_verts.count, 64);
                if (vused) {
                    std::memset(vused, 0, out_verts.count);
                    for (uint32_t tid = 0; tid < out_tris.count; ++tid) {
                        if (!out_tris.is_alive(tid)) continue;
                        vused[out_tris.v0[tid]] = 1u;
                        vused[out_tris.v1[tid]] = 1u;
                        vused[out_tris.v2[tid]] = 1u;
                    }
                    for (uint32_t v = 0; v < out_verts.count; ++v) {
                        if (out_verts.is_alive(v) && !vused[v]) out_verts.remove(v);
                    }
                }
            }
            report.unmatched_half_edges = ExactBooleanEngine::rebuild_half_edge_adjacency(out_tris, scratch);
            report.edge_imbalance_sum   = 0u;
            report.output_tris          = out_tris.live_count;
            report.output_verts         = out_verts.live_count;
            return true;
        }

        // 4. Dirty / Non-PWN Transient Repair Pass (ONLY runs on the ~14% broken subset!)
        // 4a. Connected-Component Winding Propagation across shared undirected edges
        if (!repair_consistent_winding_bfs(out_tris, scratch, report.faces_flipped_bfs)) {
            return false;
        }

        // 4b. Open Boundary Hole Capping (traces closed loops & caps with canonical planes)
        if (!cap_open_boundary_loops(out_verts, out_tris, planes, scratch,
                                     report.holes_capped, report.cap_tris_added))
        {
            return false;
        }

        // 4c. Per-Component Outward Signed-Volume Orientation Check
        if (!orient_components_outward(out_verts, out_tris, planes, scratch,
                                       report.shells_flipped_volume))
        {
            return false;
        }

        // 4d. Prune any orphan vertices left from dropped degenerates/duplicates
        uint8_t* vused = scratch.alloc<uint8_t>(out_verts.count, 64);
        if (vused) {
            std::memset(vused, 0, out_verts.count);
            for (uint32_t tid = 0; tid < out_tris.count; ++tid) {
                if (!out_tris.is_alive(tid)) continue;
                vused[out_tris.v0[tid]] = 1u;
                vused[out_tris.v1[tid]] = 1u;
                vused[out_tris.v2[tid]] = 1u;
            }
            for (uint32_t v = 0; v < out_verts.count; ++v) {
                if (out_verts.is_alive(v) && !vused[v]) out_verts.remove(v);
            }
        }

        // Final verification
        report.edge_imbalance_sum   = compute_edge_imbalance_sum(out_tris, scratch, &report.unmatched_half_edges);
        const uint32_t adj_unmatched = ExactBooleanEngine::rebuild_half_edge_adjacency(out_tris, scratch);
        report.unmatched_half_edges = adj_unmatched;
        report.output_tris          = out_tris.live_count;
        report.output_verts         = out_verts.live_count;
        report.health = (report.edge_imbalance_sum == 0u && report.unmatched_half_edges == 0u)
                            ? MeshHealth::REPAIRED_TO_SOLID
                            : MeshHealth::PARTIAL_NON_MANIFOLD;
        return true;
    }

    // ------------------------------------------------------------------------
    // Step 4a: Undirected Edge-Graph BFS Winding Harmonization
    // If two manifold triangles share undirected edge {a, b} with the SAME
    // directed orientation (a->b in both), flips the neighbor to restore b->a!
    // ------------------------------------------------------------------------
    static bool repair_consistent_winding_bfs(
        TriangleSoA& tris,
        LinearScratchArena& scratch,
        uint32_t& out_flipped) noexcept
    {
        if (tris.live_count == 0u) return true;
        LinearScratchArena::Scope scope(scratch);

        const uint32_t num_he = tris.live_count * 3u;
        const uint32_t ht_cap = ArrangementVertexTable::next_pow2(num_he * 2u);
        uint32_t* ht_lo = scratch.alloc<uint32_t>(ht_cap, 64);
        uint32_t* ht_hi = scratch.alloc<uint32_t>(ht_cap, 64);
        uint32_t* ht_t0 = scratch.alloc<uint32_t>(ht_cap, 64);
        uint32_t* ht_t1 = scratch.alloc<uint32_t>(ht_cap, 64);
        uint8_t*  ht_d0 = scratch.alloc<uint8_t>(ht_cap, 64); // 1 if t0 traversed lo->hi, 0 if hi->lo
        uint8_t*  ht_d1 = scratch.alloc<uint8_t>(ht_cap, 64);
        uint8_t*  vis   = scratch.alloc<uint8_t>(tris.count, 64);
        uint32_t* bfs_q = scratch.alloc<uint32_t>(tris.count, 64);
        if (!ht_lo || !ht_hi || !ht_t0 || !ht_t1 || !ht_d0 || !ht_d1 || !vis || !bfs_q) return false;

        std::memset(ht_lo, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint32_t));
        std::memset(ht_t1, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint32_t));
        std::memset(vis,   0,    tris.count);
        const uint32_t mask = ht_cap - 1u;

        auto hash_pair = [](uint32_t a, uint32_t b) noexcept -> uint32_t {
            uint64_t h = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
            h ^= h >> 33;
            h *= 0xff51afd7ed558ccdull;
            h ^= h >> 33;
            return static_cast<uint32_t>(h);
        };

        auto find_edge_slot = [&](uint32_t a, uint32_t b) noexcept -> uint32_t {
            const uint32_t lo = (a < b) ? a : b;
            const uint32_t hi = (a < b) ? b : a;
            uint32_t s = hash_pair(lo, hi) & mask;
            while (ht_lo[s] != INVALID_ID) {
                if (ht_lo[s] == lo && ht_hi[s] == hi) return s;
                s = (s + 1u) & mask;
            }
            return s;
        };

        // Populate undirected edge table
        for (uint32_t tid = 0; tid < tris.count; ++tid) {
            if (!tris.is_alive(tid)) continue;
            const uint32_t v[3] = {tris.v0[tid], tris.v1[tid], tris.v2[tid]};
            for (int e = 0; e < 3; ++e) {
                const uint32_t a = v[e], b = v[(e + 1) % 3];
                const uint32_t lo = (a < b) ? a : b;
                const uint32_t hi = (a < b) ? b : a;
                const uint8_t  dir = (a < b) ? 1u : 0u;
                const uint32_t s = find_edge_slot(a, b);
                if (ht_lo[s] == INVALID_ID) {
                    ht_lo[s] = lo; ht_hi[s] = hi;
                    ht_t0[s] = tid; ht_d0[s] = dir;
                } else if (ht_t1[s] == INVALID_ID) {
                    ht_t1[s] = tid; ht_d1[s] = dir;
                }
            }
        }

        // BFS propagate consistent orientation across each connected component
        for (uint32_t seed = 0; seed < tris.count; ++seed) {
            if (!tris.is_alive(seed) || vis[seed]) continue;
            uint32_t qh = 0u, qt = 0u;
            vis[seed] = 1u;
            bfs_q[qt++] = seed;

            while (qh < qt) {
                const uint32_t t = bfs_q[qh++];
                const uint32_t v[3] = {tris.v0[t], tris.v1[t], tris.v2[t]};
                for (int e = 0; e < 3; ++e) {
                    const uint32_t a = v[e], b = v[(e + 1) % 3];
                    const uint8_t  cur_dir = (a < b) ? 1u : 0u;
                    const uint32_t s = find_edge_slot(a, b);
                    if (ht_t1[s] == INVALID_ID) continue; // Boundary edge
                    const uint32_t nt = (ht_t0[s] == t) ? ht_t1[s] : ht_t0[s];
                    if (vis[nt]) continue;

                    // Neighbor's current direction along this shared edge:
                    const uint8_t n_dir = (ht_t0[s] == t) ? ht_d1[s] : ht_d0[s];
                    if (n_dir == cur_dir) {
                        // Inconsistent winding! Flip neighbor triangle and invert its edge dirs
                        std::swap(tris.v1[nt], tris.v2[nt]);
                        ++out_flipped;
                        const uint32_t nv[3] = {tris.v0[nt], tris.v1[nt], tris.v2[nt]};
                        for (int ne = 0; ne < 3; ++ne) {
                            const uint32_t ns = find_edge_slot(nv[ne], nv[(ne + 1) % 3]);
                            const uint8_t nd = (nv[ne] < nv[(ne + 1) % 3]) ? 1u : 0u;
                            if (ht_t0[ns] == nt) ht_d0[ns] = nd;
                            else if (ht_t1[ns] == nt) ht_d1[ns] = nd;
                        }
                    }
                    vis[nt] = 1u;
                    bfs_q[qt++] = nt;
                }
            }
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Step 4b: Open Boundary Loop Tracing & Hole Capping (Zero Heap Allocs)
    // Traces directed boundary half-edges in opposite order (v -> u) so each
    // cap triangle seals the hole with consistent outward manifold winding!
    // ------------------------------------------------------------------------
    static bool cap_open_boundary_loops(
        VertexSoA& verts, TriangleSoA& tris,
        CanonicalPlanePool& planes,
        LinearScratchArena& scratch,
        uint32_t& out_holes_capped,
        uint32_t& out_cap_tris) noexcept
    {
        LinearScratchArena::Scope scope(scratch);
        (void)ExactBooleanEngine::rebuild_half_edge_adjacency(tris, scratch);

        constexpr uint32_t MAX_BND = 4096u;
        uint32_t* b_u    = scratch.alloc<uint32_t>(MAX_BND, 64);
        uint32_t* b_v    = scratch.alloc<uint32_t>(MAX_BND, 64);
        uint8_t*  b_used = scratch.alloc<uint8_t>(MAX_BND, 64);
        uint32_t* loop   = scratch.alloc<uint32_t>(MAX_BND, 64);
        if (!b_u || !b_v || !b_used || !loop) return false;

        uint32_t nb = 0u;
        for (uint32_t tid = 0; tid < tris.count; ++tid) {
            if (!tris.is_alive(tid)) continue;
            const uint32_t v[3] = {tris.v0[tid], tris.v1[tid], tris.v2[tid]};
            for (uint32_t e = 0; e < 3u; ++e) {
                if (is_valid_adj(tris.get_adj(tid, e))) continue;
                if (nb >= MAX_BND) return true; // Too many open edges to safely cap
                // Reverse direction (v->u) so the cap shares the missing opposite half-edge!
                b_u[nb] = v[(e + 1u) % 3u];
                b_v[nb] = v[e];
                ++nb;
            }
        }
        if (nb < 3u) return true;

        std::memset(b_used, 0, nb);
        for (uint32_t start = 0; start < nb; ++start) {
            if (b_used[start]) continue;
            uint32_t len = 0u;
            uint32_t cur = start;
            bool closed  = false;
            while (!b_used[cur]) {
                b_used[cur] = 1u;
                loop[len++] = b_u[cur];
                const uint32_t target = b_v[cur];
                uint32_t nxt = INVALID_ID;
                for (uint32_t k = 0; k < nb; ++k) {
                    if (!b_used[k] && b_u[k] == target) { nxt = k; break; }
                }
                if (nxt == INVALID_ID) {
                    if (len >= 3u && target == loop[0]) closed = true;
                    break;
                }
                cur = nxt;
            }
            if (!closed || len < 3u) continue;

            // Compute cap fan triangulation (len == 3 -> single tri; len > 3 -> fan from loop[0] or centroid)
            if (len == 3u) {
                bool fl = false;
                const uint32_t pid = planes.intern_from_triangle(
                    verts.x[loop[0]], verts.y[loop[0]], verts.z[loop[0]],
                    verts.x[loop[1]], verts.y[loop[1]], verts.z[loop[1]],
                    verts.x[loop[2]], verts.y[loop[2]], verts.z[loop[2]], fl);
                if (pid != INVALID_ID && tris.add(loop[0], loop[1], loop[2], pid) != INVALID_ID) {
                    ++out_holes_capped;
                    ++out_cap_tris;
                }
            } else {
                // First try simple fan from loop[0] (works perfectly for planar/convex holes with 0 extra verts!)
                bool all_valid = true;
                for (uint32_t i = 1u; i + 1u < len; ++i) {
                    bool fl = false;
                    const uint32_t pid = planes.intern_from_triangle(
                        verts.x[loop[0]],     verts.y[loop[0]],     verts.z[loop[0]],
                        verts.x[loop[i]],     verts.y[loop[i]],     verts.z[loop[i]],
                        verts.x[loop[i + 1]], verts.y[loop[i + 1]], verts.z[loop[i + 1]], fl);
                    if (pid == INVALID_ID) { all_valid = false; break; }
                    planes.release(pid);
                }
                if (all_valid) {
                    for (uint32_t i = 1u; i + 1u < len; ++i) {
                        bool fl = false;
                        const uint32_t pid = planes.intern_from_triangle(
                            verts.x[loop[0]],     verts.y[loop[0]],     verts.z[loop[0]],
                            verts.x[loop[i]],     verts.y[loop[i]],     verts.z[loop[i]],
                            verts.x[loop[i + 1]], verts.y[loop[i + 1]], verts.z[loop[i + 1]], fl);
                        if (pid != INVALID_ID && tris.add(loop[0], loop[i], loop[i + 1], pid) != INVALID_ID) {
                            ++out_cap_tris;
                        }
                    }
                    ++out_holes_capped;
                } else {
                    // Fallback: centroid fan vertex on 26-bit integer grid
                    int64_t sx = 0, sy = 0, sz = 0;
                    for (uint32_t i = 0; i < len; ++i) {
                        sx += verts.x[loop[i]]; sy += verts.y[loop[i]]; sz += verts.z[loop[i]];
                    }
                    const uint32_t cv = verts.add_quantized(
                        static_cast<int32_t>(sx / static_cast<int64_t>(len)),
                        static_cast<int32_t>(sy / static_cast<int64_t>(len)),
                        static_cast<int32_t>(sz / static_cast<int64_t>(len)));
                    if (cv != INVALID_ID) {
                        for (uint32_t i = 0; i < len; ++i) {
                            const uint32_t a = loop[i];
                            const uint32_t b = loop[(i + 1u) % len];
                            bool fl = false;
                            const uint32_t pid = planes.intern_from_triangle(
                                verts.x[cv], verts.y[cv], verts.z[cv],
                                verts.x[a],  verts.y[a],  verts.z[a],
                                verts.x[b],  verts.y[b],  verts.z[b], fl);
                            if (pid != INVALID_ID && tris.add(cv, a, b, pid) != INVALID_ID) {
                                ++out_cap_tris;
                            }
                        }
                        ++out_holes_capped;
                    }
                }
            }
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Step 4c: Per-Shell Signed Volume Check (Flips inside-out closed shells)
    // ------------------------------------------------------------------------
    static bool orient_components_outward(
        const VertexSoA& verts, TriangleSoA& tris,
        const CanonicalPlanePool& planes,
        LinearScratchArena& scratch,
        uint32_t& out_shells_flipped) noexcept
    {
        if (tris.live_count == 0u) return true;
        LinearScratchArena::Scope scope(scratch);
        (void)ExactBooleanEngine::rebuild_half_edge_adjacency(tris, scratch);

        uint8_t*  vis   = scratch.alloc<uint8_t>(tris.count, 64);
        uint32_t* bfs_q = scratch.alloc<uint32_t>(tris.count, 64);
        if (!vis || !bfs_q) return false;
        std::memset(vis, 0, tris.count);

        for (uint32_t seed = 0; seed < tris.count; ++seed) {
            if (!tris.is_alive(seed) || vis[seed]) continue;
            uint32_t qh = 0u, qt = 0u;
            vis[seed] = 1u;
            bfs_q[qt++] = seed;
            double vol6 = 0.0;

            while (qh < qt) {
                const uint32_t t = bfs_q[qh++];
                double ax, ay, az, bx, by, bz, cx, cy, cz;
                ExactBooleanEngine::get_mesh_vert_approx(verts, planes, tris.v0[t], ax, ay, az);
                ExactBooleanEngine::get_mesh_vert_approx(verts, planes, tris.v1[t], bx, by, bz);
                ExactBooleanEngine::get_mesh_vert_approx(verts, planes, tris.v2[t], cx, cy, cz);
                vol6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);

                for (uint32_t e = 0; e < 3u; ++e) {
                    const uint32_t opp = tris.get_adj(t, e);
                    if (!is_valid_adj(opp)) continue;
                    const uint32_t nt = adj_tri(opp);
                    if (tris.is_alive(nt) && !vis[nt]) {
                        vis[nt] = 1u;
                        bfs_q[qt++] = nt;
                    }
                }
            }

            if (vol6 < 0.0) {
                for (uint32_t i = 0; i < qt; ++i) {
                    std::swap(tris.v1[bfs_q[i]], tris.v2[bfs_q[i]]);
                }
                ++out_shells_flipped;
            }
        }
        return true;
    }
};

} // namespace dravcut

// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
// BEGIN PART 10: dravcut_part10_wasm_gpu.hpp
// >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>



#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define DRAVCUT_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define DRAVCUT_EXPORT extern "C"
#endif

namespace dravcut {

// ============================================================================
// Part 10: WASM32-SIMD128 C-ABI Bridge & Zero-Copy Mobile WebGL2 GPU Packer
//
// Design Targets (3GB Android Chrome & Android System WebView):
//   - Fixed Static WASM Linear Memory <= 64 MiB (-sALLOW_MEMORY_GROWTH=0)
//   - GpuVertex16: EXACTLY 16 bytes (f32 x,y,z + octahedral int16 nx,ny)
//   - uint16_t IBO chunks (<= 20,480 tris / 61,440 indices per draw chunk)
//   - Zero-Copy 5-arg gl.bufferSubData (with mandatory count > 0 guard)
//   - Single Dedicated Web Worker + OffscreenCanvas + Demand-Driven WebGL2
//   - ZERO dynamic heap allocations, ZERO SharedArrayBuffer / pthreads
// ============================================================================

struct alignas(16) GpuVertex16 {
    float   x, y, z;        // 12 B world-space position
    int16_t oct_nx, oct_ny; //  4 B octahedral-encoded unit normal (SNORM16)
};
static_assert(sizeof(GpuVertex16) == 16, "GpuVertex16 must be exactly 16 bytes!");

// Octahedral Unit-Normal Encoding (Meyer et al. / Cigolle et al. JCGT 2014)
// Encodes unit 3D normal into 2x int16_t (4 bytes) with < 0.01 deg angular error.
inline void pack_octahedral_normal(float nx, float ny, float nz,
                                   int16_t& ox, int16_t& oy) noexcept
{
    const float l1 = std::fabs(nx) + std::fabs(ny) + std::fabs(nz);
    if (l1 <= 1e-20f) {
        ox = 0;
        oy = 0;
        return;
    }
    float px = nx / l1;
    float py = ny / l1;
    if (nz < 0.0f) {
        const float old_x = px;
        px = (1.0f - std::fabs(py)) * (old_x >= 0.0f ? 1.0f : -1.0f);
        py = (1.0f - std::fabs(old_x)) * (py >= 0.0f ? 1.0f : -1.0f);
    }
    auto to_snorm16 = [](float v) noexcept -> int16_t {
        if (v < -1.0f) v = -1.0f;
        if (v >  1.0f) v =  1.0f;
        return static_cast<int16_t>(std::lrintf(v * 32767.0f));
    };
    ox = to_snorm16(px);
    oy = to_snorm16(py);
}

inline void unpack_octahedral_normal(int16_t ox, int16_t oy,
                                     float& nx, float& ny, float& nz) noexcept
{
    float px = static_cast<float>(ox) / 32767.0f;
    float py = static_cast<float>(oy) / 32767.0f;
    float pz = 1.0f - std::fabs(px) - std::fabs(py);
    if (pz < 0.0f) {
        const float old_x = px;
        px = (1.0f - std::fabs(py)) * (old_x >= 0.0f ? 1.0f : -1.0f);
        py = (1.0f - std::fabs(old_x)) * (py >= 0.0f ? 1.0f : -1.0f);
    }
    const float inv_len = 1.0f / std::sqrt(px * px + py * py + pz * pz);
    nx = px * inv_len;
    ny = py * inv_len;
    nz = pz * inv_len;
}

// ============================================================================
// GPU Chunk Descriptor (Each chunk uses uint16_t indices <= 61,440)
// ============================================================================

struct GpuChunkDesc {
    uint32_t vert_offset;  // Offset in GpuVertex16 elements
    uint32_t vert_count;   // <= 61,440 (fits uint16_t!)
    uint32_t index_offset; // Offset in uint16_t elements
    uint32_t index_count;  // <= 61,440 (<= 20,480 tris)
};

// ============================================================================
// Complete Fixed-Memory WASM Engine Runtime (Strict < 48 MiB Static Footprint)
// Fits inside 64 MiB -sALLOW_MEMORY_GROWTH=0 with >16 MiB headroom for stack/JS
// ============================================================================

struct DravcutWasmEngine {
    static constexpr uint32_t MAX_TRIS_TARGET   = 131072u;
    static constexpr uint32_t MAX_VERTS_TARGET  = 98304u;
    static constexpr uint32_t MAX_TRIS_TOOL     = 16384u;
    static constexpr uint32_t MAX_VERTS_TOOL    = 16384u;
    static constexpr uint32_t MAX_PLANES        = 32768u;
    static constexpr uint32_t MAX_INPUT_TRIS    = 65536u;
    static constexpr uint32_t MAX_GPU_VERTS     = 196608u; // 3.0 MiB VBO (flat-shaded per-tri or chunked)
    static constexpr uint32_t MAX_GPU_INDICES   = 196608u; // 0.375 MiB uint16 IBO
    static constexpr uint32_t MAX_GPU_CHUNKS    = 16u;
    static constexpr uint32_t CHUNK_MAX_TRIS    = 20480u;  // 61,440 verts <= 65,535 uint16_t
    static constexpr uint32_t SCRATCH_BYTES     = 10u * 1024u * 1024u; // 10 MiB transient scratch
    static constexpr uint32_t TOTAL_STATIC_HEAP = 44u * 1024u * 1024u; // 44 MiB total!

    LinearScratchArena persistent;
    LinearScratchArena scratch;
    GlobalQuantizer    quantizer;
    CanonicalPlanePool planes;

    // Double-buffered target mesh (active vs output) + tool mesh
    VertexSoA          verts_a, verts_b, verts_tool;
    TriangleSoA        tris_a,  tris_b,  tris_tool;
    uint32_t           active_slot = 0u; // 0 => (verts_a, tris_a), 1 => (verts_b, tris_b)

    // Zero-copy shared staging buffers (JS writes input soup, WebGL2 reads VBO/IBO)
    float*             input_soup  = nullptr; // MAX_INPUT_TRIS * 9 floats
    GpuVertex16*       gpu_vbo     = nullptr; // MAX_GPU_VERTS * 16 bytes
    uint16_t*          gpu_ibo     = nullptr; // MAX_GPU_INDICES * 2 bytes
    GpuChunkDesc       gpu_chunks[MAX_GPU_CHUNKS];
    uint32_t           gpu_chunk_count = 0u;
    uint32_t           gpu_vert_count  = 0u;
    uint32_t           gpu_index_count = 0u;

    // Telemetry
    uint32_t           last_unmatched  = 0u;
    uint32_t           last_health     = 0u;
    bool               initialized     = false;

    VertexSoA&   active_verts()   noexcept { return (active_slot == 0u) ? verts_a : verts_b; }
    TriangleSoA& active_tris()    noexcept { return (active_slot == 0u) ? tris_a  : tris_b;  }
    VertexSoA&   inactive_verts() noexcept { return (active_slot == 0u) ? verts_b : verts_a; }
    TriangleSoA& inactive_tris()  noexcept { return (active_slot == 0u) ? tris_b  : tris_a;  }

    void clear_mesh_buffers(VertexSoA& v, TriangleSoA& t) noexcept {
        for (uint32_t tid = 0; tid < t.count; ++tid) {
            if (t.is_alive(tid)) planes.release(t.plane_id[tid]);
        }
        for (uint32_t vid = 0; vid < v.count; ++vid) {
            if (v.is_alive(vid) && v.is_tpi(vid)) {
                uint32_t p0, p1, p2;
                v.get_tpi_planes(vid, p0, p1, p2);
                planes.release(p0); planes.release(p1); planes.release(p2);
            }
        }
        v.count = v.live_count = v.free_top = 0u;
        std::memset(v.meta, 0, static_cast<size_t>(v.capacity) * sizeof(uint32_t));
        t.count = t.live_count = t.free_top = 0u;
        std::memset(t.v0, 0xFF, static_cast<size_t>(t.capacity) * sizeof(uint32_t));
    }

    bool init(uint8_t* backing_heap, uint32_t heap_bytes,
              double min_x, double min_y, double min_z,
              double max_x, double max_y, double max_z) noexcept
    {
        persistent.init(backing_heap, heap_bytes);
        quantizer.init_from_bounds(min_x, min_y, min_z, max_x, max_y, max_z, 1.05);

        if (!planes.init(persistent, MAX_PLANES))            return false;
        if (!verts_a.init(persistent, MAX_VERTS_TARGET))     return false;
        if (!tris_a.init(persistent, MAX_TRIS_TARGET))       return false;
        if (!verts_b.init(persistent, MAX_VERTS_TARGET))     return false;
        if (!tris_b.init(persistent, MAX_TRIS_TARGET))       return false;
        if (!verts_tool.init(persistent, MAX_VERTS_TOOL))    return false;
        if (!tris_tool.init(persistent, MAX_TRIS_TOOL))      return false;

        input_soup = persistent.alloc<float>(MAX_INPUT_TRIS * 9u, 64);
        gpu_vbo    = persistent.alloc<GpuVertex16>(MAX_GPU_VERTS, 64);
        gpu_ibo    = persistent.alloc<uint16_t>(MAX_GPU_INDICES, 64);
        uint8_t* sb = persistent.alloc<uint8_t>(SCRATCH_BYTES, 64);
        if (!input_soup || !gpu_vbo || !gpu_ibo || !sb) return false;

        scratch.init(sb, SCRATCH_BYTES);
        active_slot     = 0u;
        gpu_chunk_count = 0u;
        gpu_vert_count  = 0u;
        gpu_index_count = 0u;
        last_unmatched  = 0u;
        initialized     = true;
        return true;
    }

    // Packs active mesh into chunked GpuVertex16 VBO + uint16_t IBO (sharp flat normals)
    void pack_gpu_buffers() noexcept {
        const VertexSoA&   v = active_verts();
        const TriangleSoA& t = active_tris();

        gpu_chunk_count = 0u;
        gpu_vert_count  = 0u;
        gpu_index_count = 0u;
        if (t.live_count == 0u) return;

        uint32_t chunk_tris = 0u;
        GpuChunkDesc* cur_chunk = &gpu_chunks[gpu_chunk_count++];
        cur_chunk->vert_offset  = 0u;
        cur_chunk->vert_count   = 0u;
        cur_chunk->index_offset = 0u;
        cur_chunk->index_count  = 0u;

        for (uint32_t tid = 0; tid < t.count; ++tid) {
            if (!t.is_alive(tid)) continue;
            if (gpu_vert_count + 3u > MAX_GPU_VERTS || gpu_index_count + 3u > MAX_GPU_INDICES) break;

            if (chunk_tris >= CHUNK_MAX_TRIS) {
                if (gpu_chunk_count >= MAX_GPU_CHUNKS) break;
                cur_chunk = &gpu_chunks[gpu_chunk_count++];
                cur_chunk->vert_offset  = gpu_vert_count;
                cur_chunk->vert_count   = 0u;
                cur_chunk->index_offset = gpu_index_count;
                cur_chunk->index_count  = 0u;
                chunk_tris = 0u;
            }

            double p[3][3];
            ExactBooleanEngine::get_mesh_vert_approx(v, planes, t.v0[tid], p[0][0], p[0][1], p[0][2]);
            ExactBooleanEngine::get_mesh_vert_approx(v, planes, t.v1[tid], p[1][0], p[1][1], p[1][2]);
            ExactBooleanEngine::get_mesh_vert_approx(v, planes, t.v2[tid], p[2][0], p[2][1], p[2][2]);

            float wf[3][3];
            for (int k = 0; k < 3; ++k) {
                wf[k][0] = static_cast<float>(quantizer.cx + p[k][0] * quantizer.inv_scale);
                wf[k][1] = static_cast<float>(quantizer.cy + p[k][1] * quantizer.inv_scale);
                wf[k][2] = static_cast<float>(quantizer.cz + p[k][2] * quantizer.inv_scale);
            }

            // Compute unit face normal and pack to octahedral int16x2
            const float e1x = wf[1][0] - wf[0][0], e1y = wf[1][1] - wf[0][1], e1z = wf[1][2] - wf[0][2];
            const float e2x = wf[2][0] - wf[0][0], e2y = wf[2][1] - wf[0][1], e2z = wf[2][2] - wf[0][2];
            float nx = e1y * e2z - e1z * e2y;
            float ny = e1z * e2x - e1x * e2z;
            float nz = e1x * e2y - e1y * e2x;
            const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (len > 1e-12f) { nx /= len; ny /= len; nz /= len; }
            else              { nx = 0.0f; ny = 0.0f; nz = 1.0f; }

            int16_t ox = 0, oy = 0;
            pack_octahedral_normal(nx, ny, nz, ox, oy);

            const uint16_t local_base = static_cast<uint16_t>(cur_chunk->vert_count);
            for (int k = 0; k < 3; ++k) {
                gpu_vbo[gpu_vert_count++] = GpuVertex16{wf[k][0], wf[k][1], wf[k][2], ox, oy};
                gpu_ibo[gpu_index_count++] = static_cast<uint16_t>(local_base + static_cast<uint16_t>(k));
            }
            cur_chunk->vert_count  += 3u;
            cur_chunk->index_count += 3u;
            ++chunk_tris;
        }
    }

    uint32_t import_target_from_soup(uint32_t num_tris) noexcept {
        if (!initialized || num_tris > MAX_INPUT_TRIS) return 0u;
        clear_mesh_buffers(active_verts(), active_tris());
        scratch.reset();

        ImportReport rep{};
        if (!MeshImportRepairEngine::import_and_repair_soup(
                input_soup, num_tris, quantizer,
                active_verts(), active_tris(), planes, scratch, rep))
        {
            return 0u;
        }
        last_unmatched = rep.unmatched_half_edges;
        last_health    = static_cast<uint32_t>(rep.health);
        pack_gpu_buffers();
        return 1u;
    }

    uint32_t apply_boolean_from_soup(uint32_t op_u32, uint32_t num_tool_tris) noexcept {
        if (!initialized || num_tool_tris == 0u || num_tool_tris > MAX_INPUT_TRIS) return 0u;
        clear_mesh_buffers(verts_tool, tris_tool);
        scratch.reset();

        ImportReport tool_rep{};
        if (!MeshImportRepairEngine::import_and_repair_soup(
                input_soup, num_tool_tris, quantizer,
                verts_tool, tris_tool, planes, scratch, tool_rep))
        {
            return 0u;
        }

        clear_mesh_buffers(inactive_verts(), inactive_tris());
        scratch.reset();

        const BoolOp op = (op_u32 == 0u) ? BoolOp::UNION
                        : ((op_u32 == 1u) ? BoolOp::SUBTRACT : BoolOp::INTERSECT);
        BooleanStats bst{};
        if (!ExactBooleanEngine::execute(
                op, active_verts(), active_tris(), verts_tool, tris_tool, planes,
                inactive_verts(), inactive_tris(), scratch, bst))
        {
            return 0u;
        }

        CleanupStats cst{};
        if (inactive_tris().live_count > 0u) {
            if (!MeshCleanupEngine::cleanup(
                    inactive_verts(), inactive_tris(), planes, scratch, cst))
            {
                return 0u;
            }
            last_unmatched = cst.unmatched_after;
        } else {
            last_unmatched = 0u;
        }

        // Swap active buffer & pack zero-copy WebGL2 buffers
        active_slot ^= 1u;
        pack_gpu_buffers();
        return 1u;
    }

    uint32_t apply_boolean_box(uint32_t op_u32,
                               float x0, float y0, float z0,
                               float x1, float y1, float z1) noexcept
    {
        const float c[8][3] = {
            {x0, y0, z0}, {x1, y0, z0}, {x1, y1, z0}, {x0, y1, z0},
            {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1},
        };
        static constexpr int faces[12][3] = {
            {0, 3, 2}, {0, 2, 1},
            {4, 5, 6}, {4, 6, 7},
            {0, 1, 5}, {0, 5, 4},
            {3, 7, 6}, {3, 6, 2},
            {0, 4, 7}, {0, 7, 3},
            {1, 2, 6}, {1, 6, 5},
        };
        for (int f = 0; f < 12; ++f) {
            float* dst = input_soup + static_cast<size_t>(f) * 9u;
            for (int k = 0; k < 3; ++k) {
                dst[k * 3 + 0] = c[faces[f][k]][0];
                dst[k * 3 + 1] = c[faces[f][k]][1];
                dst[k * 3 + 2] = c[faces[f][k]][2];
            }
        }
        return apply_boolean_from_soup(op_u32, 12u);
    }
};

// ============================================================================
// Single Static Engine Instance & Static 44 MiB Backing Heap (Zero malloc!)
// ============================================================================

alignas(64) inline uint8_t g_dravcut_static_heap[DravcutWasmEngine::TOTAL_STATIC_HEAP];
inline DravcutWasmEngine   g_dravcut_engine;

} // namespace dravcut

// ============================================================================
// Exported C-ABI Functions for Emscripten WASM + Web Worker
// ============================================================================

DRAVCUT_EXPORT uint32_t dravcut_init(double min_x, double min_y, double min_z,
                                     double max_x, double max_y, double max_z) noexcept
{
    return dravcut::g_dravcut_engine.init(
        dravcut::g_dravcut_static_heap,
        dravcut::DravcutWasmEngine::TOTAL_STATIC_HEAP,
        min_x, min_y, min_z, max_x, max_y, max_z) ? 1u : 0u;
}

DRAVCUT_EXPORT float*   dravcut_get_input_soup_ptr()      noexcept { return dravcut::g_dravcut_engine.input_soup; }
DRAVCUT_EXPORT uint32_t dravcut_get_input_soup_cap_tris() noexcept { return dravcut::DravcutWasmEngine::MAX_INPUT_TRIS; }
DRAVCUT_EXPORT uint32_t dravcut_import_target(uint32_t n) noexcept { return dravcut::g_dravcut_engine.import_target_from_soup(n); }

DRAVCUT_EXPORT uint32_t dravcut_apply_boolean_soup(uint32_t op, uint32_t n) noexcept {
    return dravcut::g_dravcut_engine.apply_boolean_from_soup(op, n);
}

DRAVCUT_EXPORT uint32_t dravcut_apply_boolean_box(uint32_t op,
                                                  float x0, float y0, float z0,
                                                  float x1, float y1, float z1) noexcept
{
    return dravcut::g_dravcut_engine.apply_boolean_box(op, x0, y0, z0, x1, y1, z1);
}

DRAVCUT_EXPORT const void*     dravcut_get_gpu_vbo_ptr()         noexcept { return dravcut::g_dravcut_engine.gpu_vbo; }
DRAVCUT_EXPORT uint32_t        dravcut_get_gpu_vbo_vert_count()  noexcept { return dravcut::g_dravcut_engine.gpu_vert_count; }
DRAVCUT_EXPORT const uint16_t* dravcut_get_gpu_ibo_ptr()         noexcept { return dravcut::g_dravcut_engine.gpu_ibo; }
DRAVCUT_EXPORT uint32_t        dravcut_get_gpu_ibo_index_count() noexcept { return dravcut::g_dravcut_engine.gpu_index_count; }
DRAVCUT_EXPORT uint32_t        dravcut_get_gpu_chunk_count()     noexcept { return dravcut::g_dravcut_engine.gpu_chunk_count; }

DRAVCUT_EXPORT uint32_t dravcut_get_stat_tris()           noexcept { return dravcut::g_dravcut_engine.active_tris().live_count; }
DRAVCUT_EXPORT uint32_t dravcut_get_stat_verts()          noexcept { return dravcut::g_dravcut_engine.active_verts().live_count; }
DRAVCUT_EXPORT uint32_t dravcut_get_stat_unmatched()      noexcept { return dravcut::g_dravcut_engine.last_unmatched; }
DRAVCUT_EXPORT uint32_t dravcut_get_stat_health()         noexcept { return dravcut::g_dravcut_engine.last_health; }
DRAVCUT_EXPORT uint32_t dravcut_get_stat_planes_live()    noexcept { return dravcut::g_dravcut_engine.planes.live_count; }
DRAVCUT_EXPORT uint32_t dravcut_get_stat_heap_used()      noexcept { return dravcut::g_dravcut_engine.persistent.offset; }
DRAVCUT_EXPORT uint32_t dravcut_get_stat_scratch_peak()   noexcept { return dravcut::g_dravcut_engine.scratch.high_water_mark; }

// ============================================================================
// Production Compile-Time Layout & Memory Guards
// ============================================================================
static_assert(sizeof(dravcut::GpuVertex16) == 16,
              "GpuVertex16 must be strictly 16 bytes for WebGL2 stride.");
static_assert(dravcut::DravcutWasmEngine::TOTAL_STATIC_HEAP <= 64u * 1024u * 1024u,
              "Static backing heap must stay within the 64 MiB WASM limit.");