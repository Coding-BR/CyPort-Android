// GoogleTest of the indexed draw split (runtime/graphics/metal/indexed_draw_split.hpp, Mesa issue 17166): every chunk
// plan must produce exactly the primitives of the whole draw, in the same order and with the same winding.
//
//     python tests/test_draw_split/run_draw_split_test.py

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "../../runtime/graphics/metal/indexed_draw_split.hpp"

namespace ds = cyport::gfx::metal::draw_split;

namespace {

using Prim = std::array<uint32_t, 3>;  // index positions of a primitive; unused corners are UINT32_MAX

// Primitives a draw of `count` indices starting at `first` assembles (no restart), as Vulkan defines them. A triangle
// strip's odd triangles are stored in their drawn order (i+1, i, i+2), so the winding is part of the comparison.
std::vector<Prim> assemble(ds::Topology t, uint32_t first, uint32_t count) {
    std::vector<Prim> out;
    constexpr uint32_t X = UINT32_MAX;
    switch (t) {
        case ds::Topology::PointList:
            for (uint32_t i = 0; i < count; ++i) out.push_back({first + i, X, X});
            break;
        case ds::Topology::LineList:
            for (uint32_t i = 0; i + 1 < count; i += 2) out.push_back({first + i, first + i + 1, X});
            break;
        case ds::Topology::TriangleList:
            for (uint32_t i = 0; i + 2 < count; i += 3) out.push_back({first + i, first + i + 1, first + i + 2});
            break;
        case ds::Topology::LineStrip:
            for (uint32_t i = 0; i + 1 < count; ++i) out.push_back({first + i, first + i + 1, X});
            break;
        case ds::Topology::TriangleStrip:
            for (uint32_t i = 0; i + 2 < count; ++i) {
                // Winding by the triangle's position in ITS draw (that is what a chunk changes if it starts badly).
                if (i % 2 == 0) {
                    out.push_back({first + i, first + i + 1, first + i + 2});
                } else {
                    out.push_back({first + i + 1, first + i, first + i + 2});
                }
            }
            break;
        default: break;
    }
    return out;
}

std::vector<Prim> assemble_split(ds::Topology t, uint32_t count, uint32_t threshold, uint32_t* chunks_seen,
                                 uint32_t* max_chunk) {
    const ds::Plan p = ds::plan(t, false, count, threshold);
    std::vector<Prim> out;
    *chunks_seen = 0;
    *max_chunk = 0;
    ds::for_each_chunk(p, count, [&](uint32_t start, uint32_t n) {
        ++*chunks_seen;
        if (n > *max_chunk) *max_chunk = n;
        const auto part = assemble(t, start, n);
        out.insert(out.end(), part.begin(), part.end());
    });
    return out;
}

constexpr ds::Topology kSplittable[] = {ds::Topology::PointList, ds::Topology::LineList, ds::Topology::TriangleList,
                                        ds::Topology::LineStrip, ds::Topology::TriangleStrip};

}  // namespace

TEST(DrawSplit, SmallDrawsStayWhole) {
    for (ds::Topology t : kSplittable) {
        EXPECT_EQ(ds::plan(t, false, 6144, 6144).kind, ds::Kind::Whole);
        EXPECT_EQ(ds::plan(t, false, 100, 6144).kind, ds::Kind::Whole);
        EXPECT_EQ(ds::plan(t, false, 1000000, 0).kind, ds::Kind::Whole);  // threshold 0 = off
    }
}

TEST(DrawSplit, ChunkSizes) {
    EXPECT_EQ(ds::plan(ds::Topology::TriangleList, false, 6145, 6144).step, 6144u);
    EXPECT_EQ(ds::plan(ds::Topology::TriangleList, false, 10000, 6000).step, 6000u);
    EXPECT_EQ(ds::plan(ds::Topology::TriangleList, false, 10000, 6001).step, 6000u);
    EXPECT_EQ(ds::plan(ds::Topology::LineList, false, 10000, 6001).step, 6000u);
    EXPECT_EQ(ds::plan(ds::Topology::PointList, false, 10000, 6001).step, 6001u);
    const ds::Plan ts = ds::plan(ds::Topology::TriangleStrip, false, 10000, 6001);
    EXPECT_EQ(ts.step, 6000u);
    EXPECT_EQ(ts.overlap, 2u);
    EXPECT_EQ((ts.step - ts.overlap) % 2, 0u);
    const ds::Plan ls = ds::plan(ds::Topology::LineStrip, false, 10000, 6001);
    EXPECT_EQ(ls.step, 6001u);
    EXPECT_EQ(ls.overlap, 1u);
    // A tiny marker threshold is raised to the minimum.
    EXPECT_EQ(ds::plan(ds::Topology::TriangleList, false, 1000, 1).step, ds::kMinThreshold - ds::kMinThreshold % 3);
}

TEST(DrawSplit, RestartAndUnknownTopologyStayWhole) {
    EXPECT_EQ(ds::plan(ds::Topology::TriangleStrip, true, 100000, 6144).kind, ds::Kind::KeptRestart);
    EXPECT_EQ(ds::plan(ds::Topology::TriangleList, true, 100000, 6144).kind, ds::Kind::KeptRestart);
    EXPECT_EQ(ds::plan(ds::Topology::Other, false, 100000, 6144).kind, ds::Kind::KeptTopology);
    // A kept draw is still one call over every index.
    uint32_t calls = 0, total = 0;
    ds::for_each_chunk(ds::plan(ds::Topology::TriangleStrip, true, 100000, 6144), 100000, [&](uint32_t s, uint32_t n) {
        EXPECT_EQ(s, 0u);
        ++calls;
        total += n;
    });
    EXPECT_EQ(calls, 1u);
    EXPECT_EQ(total, 100000u);
}

// Exhaustive over small sizes and a few thresholds: the same primitives, same order, same winding; no chunk above the
// threshold; the plan's chunk count is the number of calls.
TEST(DrawSplit, SamePrimitivesAsWholeDraw) {
    for (ds::Topology t : kSplittable) {
        for (uint32_t threshold : {16u, 17u, 18u, 31u, 64u, 99u}) {
            for (uint32_t count = 1; count <= 700; ++count) {
                uint32_t chunks = 0, max_chunk = 0;
                const auto split = assemble_split(t, count, threshold, &chunks, &max_chunk);
                const auto whole = assemble(t, 0, count);
                ASSERT_EQ(split, whole) << "topology " << static_cast<int>(t) << " count " << count << " threshold "
                                        << threshold;
                EXPECT_LE(max_chunk, std::max(threshold, ds::kMinThreshold));
                EXPECT_EQ(chunks, ds::plan(t, false, count, threshold).chunks);
            }
        }
    }
}

TEST(DrawSplit, LargeCounts) {
    for (ds::Topology t : kSplittable) {
        for (uint32_t count : {6145u, 12288u, 12289u, 1000000u, 3000003u}) {
            uint32_t chunks = 0, max_chunk = 0;
            const auto split = assemble_split(t, count, ds::kDefaultThreshold, &chunks, &max_chunk);
            ASSERT_EQ(split, assemble(t, 0, count)) << static_cast<int>(t) << " " << count;
            EXPECT_LE(max_chunk, ds::kDefaultThreshold);
            EXPECT_GE(chunks, 2u);
        }
    }
}

TEST(DrawSplit, Decision) {
    using ds::Marker;
    using ds::Mode;
    constexpr uint32_t v25 = (25u << 22) | (3u << 12);  // Mesa 25.3.0 as Turnip packs it
    // Automatic: only Turnip on Adreno 830.
    EXPECT_EQ(ds::decide(Marker::Absent, false, true, 0x830, v25).mode, Mode::SplitWait);
    EXPECT_EQ(ds::decide(Marker::Absent, false, true, 0x825, v25).mode, Mode::Off);
    EXPECT_EQ(ds::decide(Marker::Absent, false, true, 0x840, v25).mode, Mode::Off);
    EXPECT_EQ(ds::decide(Marker::Absent, false, false, 0x830, v25).mode, Mode::Off);  // Qualcomm's driver
    // Version gate: below the fixed version on, from it off.
    EXPECT_EQ(ds::decide(Marker::Absent, false, true, 0x830, v25, v25 + 1).mode, Mode::SplitWait);
    EXPECT_EQ(ds::decide(Marker::Absent, false, true, 0x830, v25, v25).mode, Mode::Off);
    EXPECT_EQ(ds::decide(Marker::Absent, false, true, 0x830, UINT32_MAX - 1).mode, Mode::SplitWait);  // every version
    // Marker: forces on anywhere, "nowait" drops the barrier, "off" wins.
    EXPECT_EQ(ds::decide(Marker::On, false, false, 0x825, v25).mode, Mode::SplitWait);
    EXPECT_EQ(ds::decide(Marker::On, true, true, 0x830, v25).mode, Mode::Split);
    EXPECT_EQ(ds::decide(Marker::Off, false, true, 0x830, v25).mode, Mode::Off);
}
