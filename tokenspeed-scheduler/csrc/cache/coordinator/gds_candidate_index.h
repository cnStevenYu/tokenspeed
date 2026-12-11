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
#include <memory_resource>
#include <map>
#include <set>
#include <optional>
#include <queue>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "cache/core/cache_candidate_source.h"
#include "cache/coordinator/gds_coverage.h"
#include "cache/coordinator/gds_capacity_units.h"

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
    std::int64_t units{};
    std::uint64_t revision{};
};

struct GdsCapacitySummary {
    std::int64_t units{}, ordinary{}, eligible{};
    std::uint64_t revision{};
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
    std::uint64_t Revision(std::size_t first, std::size_t end) const;
    void Clear();
    GdsCandidateSummary Merge(GdsCandidateSummary a, GdsCandidateSummary b) const;
    const Node& At(std::size_t node) const { return nodes_[node]; }
    std::size_t Root() const { return root_; }
    std::uint64_t Width() const { return width_; }
    static std::uint64_t Key(std::uint64_t first, std::uint64_t width) {
        return (std::uint64_t{1} << 63) / width + first / width;
    }

private:
    std::uint64_t Revision(std::size_t node, std::uint64_t first, std::uint64_t width, std::size_t begin,
                           std::size_t end) const;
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
    // Walk the initial eligible set without rekeying every ancestor after
    // each removal. Callers may remove returned candidates while walking.
    class Cursor {
    public:
        Cursor(const GdsCandidateRangeView& view, std::span<const RecoveryInterval> ranges, bool unplaced,
               bool coordinate_order);
        std::optional<GdsCandidateId> Next();

    private:
        struct Branch {
            std::size_t node;
            std::uint64_t first, width;
            GdsCandidateId candidate;
        };
        struct Compare {
            const GdsCandidateRangeView* view;
            bool coordinate_order;
            bool operator()(const Branch& a, const Branch& b) const;
        };
        void Add(std::size_t node, std::uint64_t first, std::uint64_t width, RecoveryInterval range);
        void Add(std::size_t node, std::uint64_t first, std::uint64_t width);
        const GdsCandidateRangeView& view_;
        bool unplaced_;
        std::priority_queue<Branch, std::vector<Branch>, Compare> queue_;
    };
    GdsCandidateRangeView(const GdsCandidateRanges& base, const void* context, GdsCandidateRanges::Less less)
        : base_{base},
          context_{context},
          less_{less},
          width_{base.Width()},
          eligible_{base.At(base.Root()).value.eligible} {}
    void Set(std::size_t position, GdsCandidateSummary value);
    void SetLeaf(std::size_t leaf, GdsCandidateSummary value);
    void Clear();
    GdsCandidateId FirstPosition(std::size_t first, std::size_t end) const;
    GdsCandidateSummary Query(std::size_t first, std::size_t end) const;
    GdsCapacitySummary Capacity(std::size_t first, std::size_t end) const;
    GdsCandidateSummary Total() const { return Query(0, width_); }
    bool Modified() const { return modified_; }
    std::uint64_t Revision(std::size_t first, std::size_t end) const;
    std::int64_t EligibleCount() const { return eligible_; }

private:
    bool modified_{false};
    GdsCapacitySummary Capacity(std::size_t node, std::uint64_t first, std::uint64_t width, std::size_t begin,
                                std::size_t end) const;
    std::uint64_t Revision(std::size_t node, std::uint64_t first, std::uint64_t width, std::size_t begin,
                           std::size_t end) const;
    class Summaries {
    public:
        Summaries() = default;
        Summaries(const Summaries& other);
        const GdsCandidateSummary* Find(std::size_t node) const;
        void Set(std::size_t node, GdsCandidateSummary value);
        bool MarkDirty(std::size_t node);
        void ClearDirty(std::size_t node);
        void Clear();

    private:
        struct Page;
        Page& Acquire(std::size_t node);
        std::pmr::monotonic_buffer_resource storage_;
        std::deque<Page*> pages_;
    };
    struct Update {
        std::size_t position;
        GdsCandidateSummary value;
    };
    void Flush() const;
    void Dirty(std::size_t node) const;
    void FlushDirty() const;
    GdsCandidateSummary Merge(GdsCandidateSummary a, GdsCandidateSummary b) const;
    std::size_t BaseNode(std::size_t node, std::uint64_t first, std::uint64_t width) const;
    GdsCandidateSummary Value(std::size_t node, std::uint64_t first, std::uint64_t width) const;
    GdsCandidateSummary Set(std::size_t node, std::uint64_t first, std::uint64_t width,
                            std::span<const Update> updates) const;
    GdsCandidateSummary Query(std::size_t node, std::uint64_t first, std::uint64_t width, std::size_t begin,
                              std::size_t end) const;
    GdsCandidateId FirstPosition(std::size_t node, std::uint64_t first, std::uint64_t width, std::size_t begin,
                                 std::size_t end) const;
    bool empty_base_{false};
    const GdsCandidateRanges& base_;
    const void* context_;
    GdsCandidateRanges::Less less_;
    std::uint64_t width_;
    std::int64_t eligible_;
    // Existing base nodes have stable IDs; only absent branches need coordinate keys.
    mutable Summaries by_node_;
    mutable std::unordered_map<std::uint64_t, GdsCandidateSummary> overrides_;
    mutable std::vector<Update> pending_;
    mutable std::array<std::vector<std::size_t>, 64> changed_;
    mutable bool native_dirty_{false};
};

// One minimum per unused coverage interval, not one node per free copy.
class GdsCandidateFrontier {
    struct Choice {
        std::size_t first, end, candidate;
        bool dirty{false};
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
    class Cursor {
    public:
        explicit Cursor(const GdsCandidateFrontier& frontier);
        std::optional<GdsCandidateId> Next();

    private:
        static std::vector<RecoveryInterval> Ranges(const GdsCandidateFrontier& frontier);
        const GdsCandidateFrontier& frontier_;
        GdsCandidateRangeView::Cursor positions_, unplaced_;
        std::optional<GdsCandidateId> position_, unplaced_candidate_;
    };
    GdsCandidateFrontier(GdsCandidateRangeView& positions, GdsCandidateRangeView& slots, const void* context,
                         GdsCandidateRanges::Less less, bool coordinate_order)
        : positions_{positions},
          slots_{slots},
          context_{context},
          less_{less},
          coordinate_order_{coordinate_order},
          order_{Compare{context, less}} {}
    void Add(std::size_t first, std::size_t end);
    void Remove(std::size_t first, std::size_t end);
    void Refresh(std::size_t position);
    std::optional<std::size_t> First() const;

private:
    void Flush() const;
    void Insert(std::size_t first, std::size_t end) const;
    void Erase(std::map<std::size_t, Choice>::iterator it) const;
    GdsCandidateRangeView& positions_;
    GdsCandidateRangeView& slots_;
    const void* context_;
    GdsCandidateRanges::Less less_;
    bool coordinate_order_;
    mutable std::map<std::size_t, Choice> intervals_;
    mutable std::set<Choice, Compare> order_;
    mutable std::vector<std::size_t> pending_;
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
    std::uint64_t NextRevision();
    std::size_t Slots() const;
    std::size_t Size() const;
    bool CoordinateOrderEligible() const;
    const GdsCandidateInfo* Find(GdsCandidateId id) const;
    std::optional<GdsCandidateId> Find(const CacheKey& key) const;
    std::optional<GdsCandidateId> Find(CacheBlockLocation location) const;
    GdsCandidateId AtPosition(std::size_t position) const;
    bool Before(GdsCandidateId a, GdsCandidateId b) const;
    std::size_t SlotLeaf(GdsCandidateId id) const;
    std::size_t PositionLeaf(GdsCandidateId id) const;
    std::optional<std::array<std::int64_t, 16>> JointSources(RecoveryInterval range, std::size_t mode,
                                                             std::uint64_t source_revision,
                                                             std::uint64_t qualification_revision);
    void RememberJointSources(RecoveryInterval range, std::size_t mode, std::uint64_t source_revision,
                              std::uint64_t qualification_revision, const std::array<std::int64_t, 16>& counts);
    GdsCapacitySummary CapacityInRange(std::size_t first, std::size_t end);
    const GdsCandidateRanges& BySlot() const;
    const GdsCandidateRanges& ByPosition() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace tokenspeed
