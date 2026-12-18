// Order of lattice positions along a Hilbert curve (used by shufflesnap.exact).
//
// The auction goes back and forth between a point and its candidate cells, which are lattice
// neighbours of its starting cell.  With the points stored in the order in which a Hilbert
// curve visits their starting cells, points that compete for the same cells are also
// neighbours in memory, and so are the cells that one thread works on.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "_parallel.hpp"

namespace shufflesnap {

// Position of (x, y) along the Hilbert curve that fills a 2^bits x 2^bits square.
inline uint64_t hilbert_index(uint32_t x, uint32_t y, int bits) {
    uint64_t d = 0;
    for (int b = bits - 1; b >= 0; --b) {
        const uint32_t s = uint32_t(1) << b;
        const uint32_t rx = (x & s) ? 1 : 0, ry = (y & s) ? 1 : 0;
        d += (uint64_t(s) * s) * ((3 * rx) ^ ry);
        if (ry == 0) {  // rotate the quadrant; only the bits below s matter from here on
            if (rx == 1) {
                x ^= s - 1;
                y ^= s - 1;
            }
            std::swap(x, y);
        }
    }
    return d;
}

// order[r] = the r-th of the n positions xy[2 i], xy[2 i + 1] (non-negative) along the curve;
// ties keep their order.
inline std::vector<int32_t> hilbert_order(const int32_t* xy, int64_t n, int nthreads) {
    std::vector<int32_t> order(n);
    if (n == 0) return order;
    std::vector<int32_t> top(nthreads, 0);
    {
        Chunks chunks(n, 1 << 16);
        run_team(nthreads, [&](int t) {
            int32_t m = 0;
            for (int64_t i, end; chunks.take(i, end);)
                for (; i < end; ++i) m = std::max(m, std::max(xy[2 * i], xy[2 * i + 1]));
            top[t] = m;
        });
    }
    int bits = 1;
    while (bits < 31 && (int64_t(1) << bits) <= *std::max_element(top.begin(), top.end())) ++bits;
    if (2 * bits > 32) {  // a lattice wider than 65536: keys of more than 32 bits, sorted by comparison
        std::vector<std::pair<uint64_t, int32_t>> keyed(n);
        Chunks chunks(n, 1 << 14);
        run_team(nthreads, [&](int) {
            for (int64_t i, end; chunks.take(i, end);)
                for (; i < end; ++i) keyed[i] = {hilbert_index((uint32_t)xy[2 * i], (uint32_t)xy[2 * i + 1], bits), (int32_t)i};
        });
        std::sort(keyed.begin(), keyed.end());
        for (int64_t i = 0; i < n; ++i) order[i] = keyed[i].second;
        return order;
    }
    // key in the high half, index in the low half; a radix sort on the key bits
    std::vector<uint64_t> a(n), b(n);
    {
        Chunks chunks(n, 1 << 14);
        run_team(nthreads, [&](int) {
            for (int64_t i, end; chunks.take(i, end);)
                for (; i < end; ++i)
                    a[i] = (hilbert_index((uint32_t)xy[2 * i], (uint32_t)xy[2 * i + 1], bits) << 32) | (uint64_t)(uint32_t)i;
        });
    }
    const int RADIX = 11;
    for (int shift = 32; shift < 32 + 2 * bits; shift += RADIX) {
        int64_t count[(1 << RADIX) + 1] = {0};
        for (int64_t i = 0; i < n; ++i) ++count[((a[i] >> shift) & ((1 << RADIX) - 1)) + 1];
        for (int k = 0; k < (1 << RADIX); ++k) count[k + 1] += count[k];
        for (int64_t i = 0; i < n; ++i) b[count[(a[i] >> shift) & ((1 << RADIX) - 1)]++] = a[i];
        a.swap(b);
    }
    for (int64_t i = 0; i < n; ++i) order[i] = (int32_t)(uint32_t)a[i];
    return order;
}

}  // namespace shufflesnap
