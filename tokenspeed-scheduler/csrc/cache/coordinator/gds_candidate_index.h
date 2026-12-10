// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <map>
#include <set>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "cache/core/cache_candidate_source.h"
#include "cache/coordinator/gds_coverage.h"

namespace tokenspeed {
class CacheStore;
using GdsCandidateId = std::size_t;
inline constexpr GdsCandidateId kNoGdsCandidate = std::numeric_limits<std::size_t>::max();
using GdsCandidateOrder = std::tuple<std::uint64_t, std::int32_t, std::uint64_t, std::uint8_t, std::int64_t,
                                     std::uint32_t, std::int32_t, std::int32_t>;
struct GdsCandidateInfo {
    const CacheKey* key;
    const CacheBlockRef* block;
    CacheBlockLocation location;
    std::optional<std::size_t> position;
    GdsCandidateOrder order;
    std::uint64_t sequence;
    bool offered;
    bool demoted;
};
struct GdsCandidateSummary {
    double blocks{};
    std::int64_t ordinary{};
    std::int64_t eligible{};
    GdsCandidateId first{kNoGdsCandidate};
    GdsCandidateId unplaced{kNoGdsCandidate};
};

// Persistent sparse binary ranges. Root growth attaches a parent to the old
// root without renumbering nodes or rebuilding the already indexed leaves.
class GdsCandidateRanges {
public:
    using Less = bool (*)(const void*, GdsCandidateId, GdsCandidateId);
    GdsCandidateRanges(const void* context, Less less) : context_{context}, less_{less} { nodes_.emplace_back(); }
    struct Node {
        std::array<std::size_t, 2> child{};
        std::size_t parent{};
        GdsCandidateSummary value;
        std::uint64_t epoch{};
        std::uint8_t height{};
    };
    std::size_t Prepare(std::size_t position);
    void Set(std::size_t leaf, GdsCandidateSummary value);
    void SetLeaf(std::size_t leaf, GdsCandidateSummary value);
    void Flush();
    void Clear();
    GdsCandidateSummary Merge(GdsCandidateSummary a, GdsCandidateSummary b) const;
    const Node& At(std::size_t node) const { return nodes_[node]; }
    std::size_t Root() const { return root_; }
    std::uint64_t Width() const { return width_; }
    static std::uint64_t Key(std::uint64_t first, std::uint64_t width) {
        return (std::uint64_t{1} << 63) / width + first / width;
    }

private:
    void Dirty(std::size_t node);
    const void* context_;
    Less less_;
    // Segmented storage avoids copying the whole tree when a leaf grows it.
    std::deque<Node> nodes_;
    std::size_t root_{};
    std::uint64_t width_{1};
    std::uint64_t epoch_{1};
    std::array<std::vector<std::size_t>, 64> changed_;
};

// A plan changes only its touched paths. Missing base branches stay implicit,
// including extra reclaim candidates beyond the captured catalogue slots.
class GdsCandidateRangeView {
public:
    GdsCandidateRangeView(const GdsCandidateRanges& base, const void* context, GdsCandidateRanges::Less less)
        : base_{base}, context_{context}, less_{less}, width_{base.Width()} {}
    void Set(std::size_t position, GdsCandidateSummary value);
    GdsCandidateSummary Query(std::size_t first, std::size_t end) const;
    GdsCandidateSummary Total() const { return Query(0, width_); }

private:
    GdsCandidateSummary Merge(GdsCandidateSummary a, GdsCandidateSummary b) const;
    std::size_t BaseNode(std::size_t node, std::uint64_t first, std::uint64_t width) const;
    GdsCandidateSummary Value(std::size_t node, std::uint64_t first, std::uint64_t width) const;
    GdsCandidateSummary Set(std::size_t node, std::uint64_t first, std::uint64_t width, std::size_t position,
                            GdsCandidateSummary value);
    GdsCandidateSummary Query(std::size_t node, std::uint64_t first, std::uint64_t width, std::size_t begin,
                              std::size_t end) const;
    const GdsCandidateRanges& base_;
    const void* context_;
    GdsCandidateRanges::Less less_;
    std::uint64_t width_;
    std::unordered_map<std::uint64_t, GdsCandidateSummary> overrides_;
};

// One minimum per unused coverage interval, not one node per free copy.
class GdsCandidateFrontier {
    struct Choice {
        std::size_t first, end, candidate;
    };
    struct Compare {
        const void* context;
        GdsCandidateRanges::Less less;
        bool operator()(const Choice& a, const Choice& b) const {
            if (a.candidate != b.candidate) return less(context, a.candidate, b.candidate);
            return a.first < b.first;
        }
    };

public:
    GdsCandidateFrontier(GdsCandidateRangeView& positions, GdsCandidateRangeView& slots, const void* context,
                         GdsCandidateRanges::Less less)
        : positions_{positions}, slots_{slots}, context_{context}, less_{less}, order_{Compare{context, less}} {}
    void Add(std::size_t first, std::size_t end);
    void Remove(std::size_t first, std::size_t end);
    void Refresh(std::size_t position);
    std::optional<std::size_t> First() const;

private:
    void Insert(std::size_t first, std::size_t end);
    void Erase(std::map<std::size_t, Choice>::iterator it);
    GdsCandidateRangeView& positions_;
    GdsCandidateRangeView& slots_;
    const void* context_;
    GdsCandidateRanges::Less less_;
    std::map<std::size_t, Choice> intervals_;
    std::set<Choice, Compare> order_;
};

class GdsCandidateCatalogue {
public:
    GdsCandidateCatalogue(const CacheStore& store, CacheTier tier);
    ~GdsCandidateCatalogue();
    GdsCandidateCatalogue(const GdsCandidateCatalogue&) = delete;
    GdsCandidateCatalogue& operator=(const GdsCandidateCatalogue&) = delete;
    void Add(const CacheCandidateSource& source);
    void Erase(const CacheKey& key);
    void Bind(std::shared_ptr<const RecoveryLayout> layout);
    void Map(const CacheKey& key, std::optional<std::size_t> position, std::size_t layout_size,
             const RecoveryLayout* layout);
    void Flush();
    std::size_t Slots() const;
    std::size_t Size() const;
    const GdsCandidateInfo* Find(GdsCandidateId id) const;
    std::optional<GdsCandidateId> Find(const CacheKey& key) const;
    std::optional<GdsCandidateId> Find(CacheBlockLocation location) const;
    GdsCandidateId AtPosition(std::size_t position) const;
    bool Before(GdsCandidateId a, GdsCandidateId b) const;
    const GdsCandidateRanges& BySlot() const;
    const GdsCandidateRanges& ByPosition() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace tokenspeed
