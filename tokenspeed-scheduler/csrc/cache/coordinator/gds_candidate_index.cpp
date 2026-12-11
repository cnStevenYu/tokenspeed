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

#include "cache/coordinator/gds_candidate_index.h"

#include <bit>
#include <unordered_map>

#include "cache/coordinator/cache_store.h"
#include "cache/coordinator/eviction_candidates.h"
#include "cache/core/session_cache_tag.h"
#include "cache/prefix/flat_pointer_index.h"
#include "core/profile_span.h"
#include "utils.h"

namespace tokenspeed {
GdsCandidateSummary GdsCandidateRanges::Merge(GdsCandidateSummary a, GdsCandidateSummary b) const {
    a.blocks += b.blocks;
    a.units += b.units;
    a.revision = std::max(a.revision, b.revision);
    a.ordinary += b.ordinary;
    a.eligible += b.eligible;
    if (b.first != kNoGdsCandidate && (a.first == kNoGdsCandidate || less_(context_, b.first, a.first)))
        a.first = b.first;
    if (b.unplaced != kNoGdsCandidate && (a.unplaced == kNoGdsCandidate || less_(context_, b.unplaced, a.unplaced)))
        a.unplaced = b.unplaced;
    return a;
}
std::size_t GdsCandidateRanges::Prepare(std::size_t position) {
    FatalCheck(position < (std::uint64_t{1} << 63), "candidate coordinates fit the range index");
    while (position >= width_) {
        const auto old = root_;
        root_ = nodes_.size();
        nodes_.push_back(Node{.child = {old, 0},
                              .value = nodes_[old].value,
                              .height = static_cast<std::uint8_t>(std::countr_zero(width_) + 1)});
        if (old) nodes_[old].parent = root_;
        width_ *= 2;
    }
    if (!root_) {
        root_ = nodes_.size();
        nodes_.push_back(Node{.height = static_cast<std::uint8_t>(std::countr_zero(width_))});
    }
    auto node = root_;
    auto first = std::uint64_t{0};
    auto width = width_;
    while (width > 1) {
        const auto half = width / 2;
        const auto side = static_cast<std::size_t>(position >= first + half);
        if (!nodes_[node].child[side]) {
            const auto child = nodes_.size();
            nodes_.push_back(Node{.parent = node, .height = static_cast<std::uint8_t>(std::countr_zero(half))});
            nodes_[node].child[side] = child;
        }
        node = nodes_[node].child[side];
        first += side * half;
        width = half;
    }
    return node;
}
void GdsCandidateRanges::Dirty(std::size_t node) {
    if (!node || nodes_[node].epoch == epoch_) return;
    nodes_[node].epoch = epoch_;
    changed_[nodes_[node].height].push_back(node);
}
void GdsCandidateRanges::SetLeaf(std::size_t leaf, GdsCandidateSummary value) {
    nodes_[leaf].value = value;
    Dirty(nodes_[leaf].parent);
}
void GdsCandidateRanges::Set(std::size_t leaf, GdsCandidateSummary value) {
    nodes_[leaf].value = value;
    for (auto node = nodes_[leaf].parent; node; node = nodes_[node].parent)
        nodes_[node].value = Merge(nodes_[nodes_[node].child[0]].value, nodes_[nodes_[node].child[1]].value);
}
void GdsCandidateRanges::Flush() {
    for (auto& level : changed_) {
        for (auto node : level) {
            nodes_[node].value = Merge(nodes_[nodes_[node].child[0]].value, nodes_[nodes_[node].child[1]].value);
            Dirty(nodes_[node].parent);
        }
        level.clear();
    }
    ++epoch_;
}
std::uint64_t GdsCandidateRanges::Revision(std::size_t begin, std::size_t end) const {
    return begin < end ? Revision(root_, 0, width_, begin, end) : 0;
}
std::uint64_t GdsCandidateRanges::Revision(std::size_t node, std::uint64_t first, std::uint64_t width,
                                           std::size_t begin, std::size_t end) const {
    if (!node || end <= first || first + width <= begin) return 0;
    if (begin <= first && first + width <= end) return nodes_[node].value.revision;
    const auto half = width / 2;
    return std::max(Revision(nodes_[node].child[0], first, half, begin, end),
                    Revision(nodes_[node].child[1], first + half, half, begin, end));
}
void GdsCandidateRanges::Clear() {
    nodes_.clear();
    nodes_.emplace_back();
    root_ = 0;
    width_ = 1;
    for (auto& level : changed_) level.clear();
    ++epoch_;
}
// Summary pages contain only scalar values; their owning arena releases them together.
struct GdsCandidateRangeView::Summaries::Page {
    std::uint64_t present{}, dirty{};
    std::array<GdsCandidateSummary, 64> values{};
};
GdsCandidateRangeView::Summaries::Summaries(const Summaries& other) {
    pages_.resize(other.pages_.size());
    for (std::size_t i = 0; i < pages_.size(); ++i) {
        if (!other.pages_[i]) continue;
        pages_[i] = static_cast<Page*>(storage_.allocate(sizeof(Page), alignof(Page)));
        std::construct_at(pages_[i], *other.pages_[i]);
    }
}
const GdsCandidateSummary* GdsCandidateRangeView::Summaries::Find(std::size_t node) const {
    const auto page = node / 64, offset = node % 64;
    if (page >= pages_.size() || !pages_[page] || !(pages_[page]->present & (std::uint64_t{1} << offset)))
        return nullptr;
    return &pages_[page]->values[offset];
}
GdsCandidateRangeView::Summaries::Page& GdsCandidateRangeView::Summaries::Acquire(std::size_t node) {
    const auto page = node / 64;
    if (page >= pages_.size()) pages_.resize(page + 1);
    if (!pages_[page]) {
        pages_[page] = static_cast<Page*>(storage_.allocate(sizeof(Page), alignof(Page)));
        std::construct_at(pages_[page]);
    }
    return *pages_[page];
}
void GdsCandidateRangeView::Summaries::Set(std::size_t node, GdsCandidateSummary value) {
    auto& page = Acquire(node);
    page.values[node % 64] = value;
    page.present |= std::uint64_t{1} << (node % 64);
}
bool GdsCandidateRangeView::Summaries::MarkDirty(std::size_t node) {
    auto& page = Acquire(node);
    const auto bit = std::uint64_t{1} << (node % 64);
    if (page.dirty & bit) return false;
    page.dirty |= bit;
    return true;
}
void GdsCandidateRangeView::Summaries::ClearDirty(std::size_t node) {
    pages_[node / 64]->dirty &= ~(std::uint64_t{1} << (node % 64));
}
void GdsCandidateRangeView::Summaries::Clear() {
    pages_.clear();
    storage_.release();
}
GdsCandidateSummary GdsCandidateRangeView::Merge(GdsCandidateSummary a, GdsCandidateSummary b) const {
    a.blocks += b.blocks;
    a.units += b.units;
    a.revision = std::max(a.revision, b.revision);
    a.ordinary += b.ordinary;
    a.eligible += b.eligible;
    if (b.first != kNoGdsCandidate && (a.first == kNoGdsCandidate || less_(context_, b.first, a.first)))
        a.first = b.first;
    if (b.unplaced != kNoGdsCandidate && (a.unplaced == kNoGdsCandidate || less_(context_, b.unplaced, a.unplaced)))
        a.unplaced = b.unplaced;
    return a;
}
std::size_t GdsCandidateRangeView::BaseNode(std::size_t node, std::uint64_t first, std::uint64_t width) const {
    return !node && first == 0 && width == base_.Width() ? base_.Root() : node;
}
GdsCandidateSummary GdsCandidateRangeView::Value(std::size_t node, std::uint64_t first, std::uint64_t width) const {
    node = BaseNode(node, first, width);
    if (node) {
        if (const auto* value = by_node_.Find(node)) return *value;
    } else if (const auto found = overrides_.find(GdsCandidateRanges::Key(first, width)); found != overrides_.end()) {
        return found->second;
    }
    return empty_base_ ? GdsCandidateSummary{} : base_.At(node).value;
}
void GdsCandidateRangeView::Clear() {
    modified_ = true;
    empty_base_ = true;
    by_node_.Clear();
    overrides_.clear();
    pending_.clear();
    for (auto& level : changed_) level.clear();
    native_dirty_ = false;
    eligible_ = 0;
}
GdsCandidateId GdsCandidateRangeView::FirstPosition(std::size_t first, std::size_t end) const {
    Flush();
    return FirstPosition(0, 0, width_, first, end);
}
GdsCandidateId GdsCandidateRangeView::FirstPosition(std::size_t node, std::uint64_t first, std::uint64_t width,
                                                    std::size_t begin, std::size_t end) const {
    if (end <= first || first + width <= begin || Value(node, first, width).eligible == 0) return kNoGdsCandidate;
    if (width == 1) return Value(node, first, width).first;
    node = BaseNode(node, first, width);
    const auto half = width / 2;
    const auto left = FirstPosition(base_.At(node).child[0], first, half, begin, end);
    return left != kNoGdsCandidate ? left : FirstPosition(base_.At(node).child[1], first + half, half, begin, end);
}
void GdsCandidateRangeView::Set(std::size_t position, GdsCandidateSummary value) {
    modified_ = true;
    // Existing topology is reusable even when Clear hides its values. Native
    // callers pass the leaf handle directly; coordinate-only callers find it.
    if (position < base_.Width()) {
        auto node = base_.Root();
        std::uint64_t first = 0, width = base_.Width();
        while (node && width > 1) {
            const auto half = width / 2;
            const auto side = static_cast<std::size_t>(position >= first + half);
            node = base_.At(node).child[side];
            first += side * half;
            width = half;
        }
        if (node) {
            SetLeaf(node, value);
            return;
        }
    }
    if (position >= width_) Flush();
    while (position >= width_) {
        const auto old = Value(0, 0, width_);
        width_ *= 2;
        overrides_[GdsCandidateRanges::Key(0, width_)] = old;
    }
    const auto before = Value(0, position, 1);
    eligible_ += value.eligible - before.eligible;
    overrides_[GdsCandidateRanges::Key(position, 1)] = value;
    pending_.push_back({position, value});
}
void GdsCandidateRangeView::Dirty(std::size_t node) const {
    if (node && by_node_.MarkDirty(node)) changed_[base_.At(node).height].push_back(node);
}
void GdsCandidateRangeView::SetLeaf(std::size_t leaf, GdsCandidateSummary value) {
    modified_ = true;
    FatalCheck(leaf != 0 && base_.At(leaf).height == 0, "a candidate leaf belongs to the captured base");
    const auto* previous = by_node_.Find(leaf);
    const auto before = previous ? previous->eligible : (empty_base_ ? 0 : base_.At(leaf).value.eligible);
    eligible_ += value.eligible - before;
    by_node_.Set(leaf, value);
    native_dirty_ = true;
    Dirty(base_.At(leaf).parent);
}
void GdsCandidateRangeView::FlushDirty() const {
    if (!native_dirty_) return;
    for (auto& level : changed_) {
        for (auto node : level) {
            const auto& branch = base_.At(node);
            // Child IDs are sufficient for native nodes; their coordinates
            // are needed only for implicit branches beyond the base root.
            const auto child_value = [&](std::size_t side) {
                const auto child = branch.child[side];
                if (child) {
                    if (const auto* value = by_node_.Find(child)) return *value;
                    return empty_base_ ? GdsCandidateSummary{} : base_.At(child).value;
                }
                if (overrides_.empty()) return GdsCandidateSummary{};
                std::uint64_t first = 0;
                for (auto current = node; base_.At(current).parent; current = base_.At(current).parent)
                    if (base_.At(base_.At(current).parent).child[1] == current)
                        first += std::uint64_t{1} << base_.At(current).height;
                const auto width = std::uint64_t{1} << (branch.height - 1);
                return Value(0, first + side * width, width);
            };
            by_node_.Set(node, Merge(child_value(0), child_value(1)));
            by_node_.ClearDirty(node);
            Dirty(branch.parent);
        }
        level.clear();
    }
    auto value = Value(base_.Root(), 0, base_.Width());
    for (auto width = base_.Width(); width < width_; width *= 2) {
        value = Merge(value, Value(0, width, width));
        overrides_[GdsCandidateRanges::Key(0, width * 2)] = value;
    }
    native_dirty_ = false;
}
void GdsCandidateRangeView::Flush() const {
    FlushDirty();
    if (pending_.empty()) return;
    std::stable_sort(pending_.begin(), pending_.end(),
                     [](const auto& a, const auto& b) { return a.position < b.position; });
    std::size_t out = 0;
    for (const auto& update : pending_) {
        if (out && pending_[out - 1].position == update.position)
            pending_[out - 1] = update;
        else
            pending_[out++] = update;
    }
    pending_.resize(out);
    Set(0, 0, width_, pending_);
    pending_.clear();
}
GdsCandidateSummary GdsCandidateRangeView::Set(std::size_t node, std::uint64_t first, std::uint64_t width,
                                               std::span<const Update> updates) const {
    if (updates.empty()) return Value(node, first, width);
    node = BaseNode(node, first, width);
    auto value = updates.front().value;
    if (width > 1) {
        const auto half = width / 2;
        const auto split = std::ranges::lower_bound(updates, first + half, {}, &Update::position) - updates.begin();
        value = Merge(Set(base_.At(node).child[0], first, half, updates.first(split)),
                      Set(base_.At(node).child[1], first + half, half, updates.subspan(split)));
    }
    if (node)
        by_node_.Set(node, value);
    else
        overrides_[GdsCandidateRanges::Key(first, width)] = value;
    return value;
}
GdsCandidateSummary GdsCandidateRangeView::Query(std::size_t first, std::size_t end) const {
    if (first >= end) return {};
    Flush();
    return Query(0, 0, width_, first, end);
}
GdsCandidateSummary GdsCandidateRangeView::Query(std::size_t node, std::uint64_t first, std::uint64_t width,
                                                 std::size_t begin, std::size_t end) const {
    if (end <= first || begin >= first + width) return {};
    if (begin <= first && first + width <= end) return Value(node, first, width);
    node = BaseNode(node, first, width);
    const auto half = width / 2;
    return Merge(Query(base_.At(node).child[0], first, half, begin, end),
                 Query(base_.At(node).child[1], first + half, half, begin, end));
}

GdsCapacitySummary GdsCandidateRangeView::Capacity(std::size_t first, std::size_t end) const {
    if (first >= end) return {};
    Flush();
    return Capacity(0, 0, width_, first, end);
}
GdsCapacitySummary GdsCandidateRangeView::Capacity(std::size_t node, std::uint64_t first, std::uint64_t width,
                                                   std::size_t begin, std::size_t end) const {
    if (end <= first || begin >= first + width) return {};
    if (begin <= first && first + width <= end) {
        const auto value = Value(node, first, width);
        return {value.units, value.ordinary, value.eligible, value.revision};
    }
    node = BaseNode(node, first, width);
    const auto half = width / 2;
    auto value = Capacity(base_.At(node).child[0], first, half, begin, end);
    const auto right = Capacity(base_.At(node).child[1], first + half, half, begin, end);
    value.units += right.units;
    value.ordinary += right.ordinary;
    value.eligible += right.eligible;
    value.revision = std::max(value.revision, right.revision);
    return value;
}

std::uint64_t GdsCandidateRangeView::Revision(std::size_t begin, std::size_t end) const {
    if (begin >= end) return 0;
    Flush();
    return Revision(0, 0, width_, begin, end);
}
std::uint64_t GdsCandidateRangeView::Revision(std::size_t node, std::uint64_t first, std::uint64_t width,
                                              std::size_t begin, std::size_t end) const {
    if (end <= first || first + width <= begin) return 0;
    if (begin <= first && first + width <= end) return Value(node, first, width).revision;
    node = BaseNode(node, first, width);
    const auto half = width / 2;
    return std::max(Revision(base_.At(node).child[0], first, half, begin, end),
                    Revision(base_.At(node).child[1], first + half, half, begin, end));
}
bool GdsCandidateRangeView::Cursor::Compare::operator()(const Branch& a, const Branch& b) const {
    if (coordinate_order) return a.first > b.first;
    return view->less_(view->context_, b.candidate, a.candidate);
}
GdsCandidateRangeView::Cursor::Cursor(const GdsCandidateRangeView& view, std::span<const RecoveryInterval> ranges,
                                      bool unplaced, bool coordinate_order)
    : view_{view}, unplaced_{unplaced}, queue_{Compare{&view, coordinate_order}} {
    view_.Flush();
    for (auto range : ranges) Add(0, 0, view_.width_, range);
}
void GdsCandidateRangeView::Cursor::Add(std::size_t node, std::uint64_t first, std::uint64_t width) {
    const auto value = view_.Value(node, first, width);
    const auto candidate = unplaced_ ? value.unplaced : value.first;
    if (candidate != kNoGdsCandidate) queue_.push({node, first, width, candidate});
}
void GdsCandidateRangeView::Cursor::Add(std::size_t node, std::uint64_t first, std::uint64_t width,
                                        RecoveryInterval range) {
    if (range.past_end <= first || first + width <= range.first) return;
    if (range.first <= first && first + width <= range.past_end) {
        Add(node, first, width);
        return;
    }
    node = view_.BaseNode(node, first, width);
    const auto half = width / 2;
    Add(view_.base_.At(node).child[0], first, half, range);
    Add(view_.base_.At(node).child[1], first + half, half, range);
}
std::optional<GdsCandidateId> GdsCandidateRangeView::Cursor::Next() {
    while (!queue_.empty()) {
        const auto branch = queue_.top();
        queue_.pop();
        if (branch.width == 1) return branch.candidate;
        const auto node = view_.BaseNode(branch.node, branch.first, branch.width);
        const auto half = branch.width / 2;
        Add(view_.base_.At(node).child[0], branch.first, half);
        Add(view_.base_.At(node).child[1], branch.first + half, half);
    }
    return std::nullopt;
}
std::vector<RecoveryInterval> GdsCandidateFrontier::Cursor::Ranges(const GdsCandidateFrontier& frontier) {
    frontier.Flush();
    std::vector<RecoveryInterval> ranges;
    ranges.reserve(frontier.intervals_.size());
    for (const auto& [first, choice] : frontier.intervals_) ranges.push_back({first, choice.end});
    return ranges;
}
GdsCandidateFrontier::Cursor::Cursor(const GdsCandidateFrontier& frontier)
    : frontier_{frontier},
      positions_{frontier.positions_, Ranges(frontier), false, frontier.coordinate_order_},
      unplaced_{frontier.slots_, std::array{RecoveryInterval{0, std::numeric_limits<std::size_t>::max()}}, true, false},
      position_{positions_.Next()},
      unplaced_candidate_{unplaced_.Next()} {}
std::optional<GdsCandidateId> GdsCandidateFrontier::Cursor::Next() {
    if (position_ && (!unplaced_candidate_ || frontier_.less_(frontier_.context_, *position_, *unplaced_candidate_))) {
        const auto result = position_;
        position_ = positions_.Next();
        return result;
    }
    const auto result = unplaced_candidate_;
    unplaced_candidate_ = unplaced_.Next();
    return result;
}

void GdsCandidateFrontier::Insert(std::size_t first, std::size_t end) const {
    if (first >= end) return;
    const Choice choice{first, end,
                        coordinate_order_ ? positions_.FirstPosition(first, end) : positions_.Query(first, end).first};
    intervals_.emplace(first, choice);
    if (choice.candidate != kNoGdsCandidate) order_.insert(choice);
}
void GdsCandidateFrontier::Erase(std::map<std::size_t, Choice>::iterator it) const {
    if (it->second.candidate != kNoGdsCandidate) order_.erase(it->second);
    intervals_.erase(it);
}
void GdsCandidateFrontier::Add(std::size_t first, std::size_t end) {
    if (first >= end) return;
    auto it = intervals_.lower_bound(first);
    if (it != intervals_.begin() && std::prev(it)->second.end >= first) --it;
    while (it != intervals_.end() && it->first <= end) {
        first = std::min(first, it->first);
        end = std::max(end, it->second.end);
        auto current = it++;
        Erase(current);
    }
    Insert(first, end);
}
void GdsCandidateFrontier::Remove(std::size_t first, std::size_t end) {
    auto it = intervals_.lower_bound(first);
    if (it != intervals_.begin() && std::prev(it)->second.end > first) --it;
    while (it != intervals_.end() && it->first < end) {
        const auto old = it->second;
        auto current = it++;
        Erase(current);
        if (old.first < first) Insert(old.first, first);
        if (old.end > end) {
            Insert(end, old.end);
            break;
        }
    }
}
void GdsCandidateFrontier::Refresh(std::size_t position) {
    auto it = intervals_.upper_bound(position);
    if (it == intervals_.begin()) return;
    --it;
    if (position >= it->second.end || it->second.dirty) return;
    it->second.dirty = true;
    pending_.push_back(it->first);
}
void GdsCandidateFrontier::Flush() const {
    for (auto first : pending_) {
        const auto it = intervals_.find(first);
        if (it == intervals_.end() || !it->second.dirty) continue;
        const auto old = it->second;
        Erase(it);
        Insert(old.first, old.end);
    }
    pending_.clear();
}
std::optional<std::size_t> GdsCandidateFrontier::First() const {
    Flush();
    auto first = slots_.Total().unplaced;
    if (!order_.empty() && (first == kNoGdsCandidate || less_(context_, order_.begin()->candidate, first)))
        first = order_.begin()->candidate;
    return first == kNoGdsCandidate ? std::nullopt : std::optional{first};
}

struct GdsCandidateCatalogue::Impl {
    struct Entry {
        Impl& owner;
        std::size_t id;
        const CacheCandidateSource& source;
        GdsCandidateInfo info;
        bool own_demoted{};
        bool ordered{};
        std::weak_ptr<SessionCacheTag> session;
        CacheChangeObserver lifetime, ownership, demotion;
        Entry* previous_dirty{};
        Entry* next_dirty{};
        bool dirty{};
        std::size_t slot_leaf{}, position_leaf{};
        Entry(Impl& owner, std::size_t id, const CacheCandidateSource& source, const CacheCandidateSnapshot& snapshot)
            : owner{owner},
              id{id},
              source{source},
              info{snapshot.key, snapshot.block, (*snapshot.block)->Location(), std::nullopt, {}, owner.sequence++,
                   false,        false} {}
    };
    struct KeyOf {
        const CacheKey& operator()(const Entry* entry) const { return *entry->info.key; }
    };
    const CacheStore& store;
    CacheTier tier;
    std::optional<GdsCapacityUnits> capacity_units;
    struct CapacityRecord {
        std::size_t end{};
        std::uint64_t root_revision{};
        GdsCapacitySummary value;
        bool valid{};
    };
    std::unordered_map<std::size_t, CapacityRecord> capacity;
    struct JointRecord {
        std::uint64_t source{}, qualification{};
        std::array<std::int64_t, 16> counts{};
        bool valid{};
    };
    std::unordered_map<std::uint64_t, std::array<JointRecord, 12>> joint;
    static std::uint64_t JointKey(RecoveryInterval range, std::size_t mode) {
        const auto width = range.past_end - range.first;
        FatalCheck(mode < 12 && std::has_single_bit(width) && range.first % width == 0,
                   "joint source summaries use aligned nodes");
        return GdsCandidateRanges::Key(range.first, width);
    }
    std::uint64_t revision{};
    std::uint64_t NextRevision() {
        FatalCheck(revision != std::numeric_limits<std::uint64_t>::max(), "candidate revisions cannot overflow");
        return ++revision;
    }
    FlatPointerIndex<Entry*, CacheKey, KeyOf, CacheKeyHash> by_key{nullptr};
    std::unordered_map<CacheBlockLocation, std::size_t, CacheBlockLocationHash> by_location;
    std::vector<std::unique_ptr<Entry>> entries;
    std::vector<std::size_t> free_ids;
    std::size_t live{}, unplaced_live{}, demoted_live{};
    std::uint64_t sequence{};
    Entry* dirty_head{};
    bool summaries_dirty{false};
    GdsCandidateRanges slots, positions;
    struct PositionPages {
        static constexpr std::size_t page_size = 1024;
        using Page = std::array<GdsCandidateId, page_size>;
        // The directory grows in segments; candidate pages remain sparse.
        // Repeated lookups in a reference batch do not hash every position.
        std::deque<std::unique_ptr<Page>> pages;
        std::size_t limit{};
        void Reset(std::size_t size) {
            pages.clear();
            limit = size;
        }
        void Extend(std::size_t size) { limit = std::max(limit, size); }
        GdsCandidateId Get(std::size_t position) const {
            FatalCheck(position < limit, "a candidate position is inside its bound layout");
            const auto page_index = position / page_size;
            if (page_index >= pages.size() || !pages[page_index]) return kNoGdsCandidate;
            return (*pages[page_index])[position % page_size];
        }
        void Set(std::size_t position, GdsCandidateId id) {
            FatalCheck(position < limit, "a candidate position is inside its bound layout");
            const auto page_index = position / page_size;
            if (page_index >= pages.size()) {
                if (id == kNoGdsCandidate) return;
                pages.resize(page_index + 1);
            }
            auto& page = pages[page_index];
            if (!page) {
                if (id == kNoGdsCandidate) return;
                page = std::make_unique<Page>();
                page->fill(kNoGdsCandidate);
            }
            (*page)[position % page_size] = id;
        }
    } at_position;
    std::weak_ptr<const RecoveryLayout> layout;
    Impl(const CacheStore& store, CacheTier tier)
        : store{store}, tier{tier}, slots{this, Less}, positions{this, Less} {}
    bool Before(std::size_t a, std::size_t b) const {
        const auto& left = entries[a]->info;
        const auto& right = entries[b]->info;
        if (tier == CacheTier::kDevice)
            return std::tuple{left.key->group_id, left.sequence} < std::tuple{right.key->group_id, right.sequence};
        return left.order < right.order;
    }
    static bool Less(const void* context, std::size_t a, std::size_t b) {
        return static_cast<const Impl*>(context)->Before(a, b);
    }
    GdsCandidateSummary Summary(const Entry& entry) const {
        if (!entry.info.offered) return {};
        const auto* pool = tier == CacheTier::kDevice ? &store.DevicePool() : store.HostPool();
        return {1.0 / pool->Packing(entry.info.key->group_id),
                !entry.info.demoted,
                1,
                entry.id,
                entry.info.position ? kNoGdsCandidate : entry.id,
                capacity_units->Weight(entry.info.key->group_id)};
    }
    void Dirty(Entry& entry) noexcept {
        if (entry.dirty) return;
        entry.dirty = true;
        entry.next_dirty = dirty_head;
        if (dirty_head) dirty_head->previous_dirty = &entry;
        dirty_head = &entry;
    }
    void Unlink(Entry& entry) noexcept {
        if (!entry.dirty) return;
        if (entry.previous_dirty)
            entry.previous_dirty->next_dirty = entry.next_dirty;
        else
            dirty_head = entry.next_dirty;
        if (entry.next_dirty) entry.next_dirty->previous_dirty = entry.previous_dirty;
        entry.next_dirty = entry.previous_dirty = nullptr;
        entry.dirty = false;
    }
    void Eligibility(Entry& entry) noexcept {
        entry.info.offered = entry.ordered && entry.info.block->unique_and_ready();
        const auto session = entry.session.lock();
        const bool demoted = entry.own_demoted || (session && session->demoted);
        if (demoted != entry.info.demoted) {
            if (demoted)
                ++demoted_live;
            else
                --demoted_live;
            entry.info.demoted = demoted;
        }
        Dirty(entry);
    }
    static void Ownership(void* context, CacheChange change) noexcept {
        auto& entry = *static_cast<Entry*>(context);
        if (change == CacheChange::kRetired) {
            entry.info.offered = false;
            entry.owner.Dirty(entry);
        } else
            entry.owner.Eligibility(entry);
    }
    static void Demotion(void* context, CacheChange) noexcept {
        auto& entry = *static_cast<Entry*>(context);
        entry.owner.Eligibility(entry);
    }
    static void Source(void* context, CacheChange change) noexcept {
        auto& entry = *static_cast<Entry*>(context);
        if (change == CacheChange::kRetired)
            entry.owner.Remove(entry.id);
        else
            entry.owner.Update(entry);
    }
    void Update(Entry& entry) noexcept {
        const auto snapshot = entry.source.Snapshot();
        entry.ownership.Reset();
        snapshot.block->ObserveOwnership(entry.ownership, Ownership, &entry);
        entry.info.block = snapshot.block;
        entry.own_demoted = snapshot.demoted;
        entry.ordered = snapshot.ordered;
        if (entry.session.lock() != snapshot.session.lock()) {
            entry.demotion.Reset();
            entry.session = snapshot.session;
            if (const auto session = entry.session.lock()) session->demoted.Observe(entry.demotion, Demotion, &entry);
        }
        if (*snapshot.block) {
            const auto location = (*snapshot.block)->Location();
            if (location != entry.info.location) {
                auto node = by_location.extract(entry.info.location);
                node.key() = location;
                by_location.insert(std::move(node));
                entry.info.location = location;
            }
        }
        const PrefixCacheIndex::EvictionMetadata metadata{snapshot.last_access_epoch, snapshot.logical_block_index,
                                                          snapshot.boundary_kind, snapshot.was_acquired,
                                                          snapshot.demoted};
        const auto candidate = CacheEvictionCandidates::MakeCandidate(
            store.Groups()[snapshot.key->group_id], PrefixCacheIndex::EvictionCandidate{entry.info.location, metadata});
        entry.info.order = {candidate.rank_epoch,
                            -candidate.aged_distance,
                            candidate.last_access_epoch,
                            static_cast<std::uint8_t>(candidate.boundary_tier),
                            candidate.position_rank,
                            candidate.group_id,
                            candidate.location.lcm_block_id,
                            candidate.location.slot_index};
        Eligibility(entry);
    }
    void Remove(std::size_t id) noexcept {
        auto& entry = *entries[id];
        entry.lifetime.Reset();
        entry.ownership.Reset();
        entry.demotion.Reset();
        Unlink(entry);
        summaries_dirty = true;
        const GdsCandidateSummary removed{.revision = NextRevision()};
        slots.SetLeaf(entry.slot_leaf, removed);
        if (entry.position_leaf) {
            positions.SetLeaf(entry.position_leaf, removed);
            at_position.Set(*entry.info.position, kNoGdsCandidate);
        }
        if (!entry.info.position) --unplaced_live;
        demoted_live -= entry.info.demoted;
        by_location.erase(entry.info.location);
        by_key.ExtractObject(*entry.info.key, entry);
        entries[id].reset();
        free_ids.push_back(id);
        --live;
    }
    void Map(Entry& entry, std::optional<std::size_t> position) {
        if (entry.position_leaf) {
            summaries_dirty = true;
            positions.SetLeaf(entry.position_leaf, {.revision = NextRevision()});
            at_position.Set(*entry.info.position, kNoGdsCandidate);
            entry.position_leaf = 0;
        }
        if (!entry.info.position && position)
            --unplaced_live;
        else if (entry.info.position && !position)
            ++unplaced_live;
        entry.info.position = position;
        if (position) {
            entry.position_leaf = positions.Prepare(*position);
            at_position.Set(*position, entry.id);
        }
        Dirty(entry);
    }
};
GdsCandidateCatalogue::GdsCandidateCatalogue(const CacheStore& store, CacheTier tier)
    : impl_{std::make_unique<Impl>(store, tier)} {}
GdsCandidateCatalogue::~GdsCandidateCatalogue() = default;
std::uint64_t GdsCandidateCatalogue::NextRevision() {
    return impl_->NextRevision();
}

void GdsCandidateCatalogue::Add(const CacheCandidateSource& source) {
    auto& impl = *impl_;
    // CacheStore constructs the recovery index before its groups. Geometry
    // becomes available when a real source is first registered.
    if (!impl.capacity_units)
        impl.capacity_units.emplace(impl.tier == CacheTier::kDevice ? impl.store.DevicePool() : *impl.store.HostPool(),
                                    impl.store.Groups().size());
    const auto snapshot = source.Snapshot();
    if (impl.by_key.Find(*snapshot.key)) return;
    const auto id = impl.free_ids.empty() ? impl.entries.size() : impl.free_ids.back();
    if (impl.free_ids.empty()) {
        if (impl.free_ids.capacity() < id + 1) impl.free_ids.reserve(std::max(id + 1, 2 * impl.free_ids.capacity()));
        impl.entries.emplace_back();
    } else
        impl.free_ids.pop_back();
    auto& entry = *(impl.entries[id] = std::make_unique<Impl::Entry>(impl, id, source, snapshot));
    entry.slot_leaf = impl.slots.Prepare(id);
    impl.by_key.FindOrInsert(*snapshot.key, [&] { return &entry; });
    impl.by_location.emplace(entry.info.location, id);
    ++impl.live;
    ++impl.unplaced_live;
    source.Observe(entry.lifetime, Impl::Source, &entry);
    impl.Update(entry);
    if (const auto layout = impl.layout.lock()) impl.Map(entry, layout->Position(*snapshot.key));
}
void GdsCandidateCatalogue::Erase(const CacheKey& key) {
    if (auto* entry = impl_->by_key.Find(key)) impl_->Remove(entry->id);
}
void GdsCandidateCatalogue::Flush() {
    auto& impl = *impl_;
    if (!impl.dirty_head && !impl.summaries_dirty) return;
    ProfileSpan profile_span{"GdsCandidateCatalogue::Update"};
    while (impl.dirty_head) {
        auto& entry = *impl.dirty_head;
        impl.Unlink(entry);
        auto value = impl.Summary(entry);
        const auto same_capacity = [](const auto& a, const auto& b) {
            return a.units == b.units && a.ordinary == b.ordinary && a.eligible == b.eligible;
        };
        const auto& previous = impl.slots.At(entry.slot_leaf).value;
        const auto changed =
            !same_capacity(value, previous) ||
            (entry.position_leaf && !same_capacity(value, impl.positions.At(entry.position_leaf).value));
        // Order-only metadata changes still rebuild minima, without invalidating capacity.
        value.revision = changed ? impl.NextRevision() : previous.revision;
        impl.slots.SetLeaf(entry.slot_leaf, value);
        if (entry.position_leaf) impl.positions.SetLeaf(entry.position_leaf, value);
    }
    impl.slots.Flush();
    impl.positions.Flush();
    impl.summaries_dirty = false;
}
void GdsCandidateCatalogue::Bind(std::shared_ptr<const RecoveryLayout> layout) {
    auto& impl = *impl_;
    if (impl.layout.lock() == layout) {
        Flush();
        return;
    }
    ProfileSpan profile_span{"GdsCandidateCatalogue::Rebase"};
    Flush();
    impl.positions.Clear();
    impl.capacity.clear();
    impl.joint.clear();
    impl.at_position.Reset(layout->Size());
    impl.unplaced_live = impl.live;
    for (auto& owned : impl.entries)
        if (owned) {
            owned->position_leaf = 0;
            owned->info.position.reset();
            impl.Map(*owned, layout->Position(*owned->info.key));
        }
    impl.layout = layout;
    Flush();
}
void GdsCandidateCatalogue::Map(const CacheKey& key, std::optional<std::size_t> position, std::size_t layout_size,
                                const RecoveryLayout* layout) {
    auto& impl = *impl_;
    if (impl.layout.lock().get() != layout) return;
    impl.at_position.Extend(layout_size);
    if (auto* entry = impl.by_key.Find(key)) impl.Map(*entry, position);
}
std::optional<std::array<std::int64_t, 16>> GdsCandidateCatalogue::JointSources(RecoveryInterval range,
                                                                                std::size_t mode,
                                                                                std::uint64_t source_revision,
                                                                                std::uint64_t qualification_revision) {
    const auto found = impl_->joint.find(Impl::JointKey(range, mode));
    if (found == impl_->joint.end()) return std::nullopt;
    const auto& value = found->second[mode];
    if (!value.valid || value.source != source_revision || value.qualification != qualification_revision)
        return std::nullopt;
    return value.counts;
}
void GdsCandidateCatalogue::RememberJointSources(RecoveryInterval range, std::size_t mode,
                                                 std::uint64_t source_revision, std::uint64_t qualification_revision,
                                                 const std::array<std::int64_t, 16>& counts) {
    impl_->joint[Impl::JointKey(range, mode)][mode] = {source_revision, qualification_revision, counts, true};
}
GdsCapacitySummary GdsCandidateCatalogue::CapacityInRange(std::size_t first, std::size_t end) {
    Flush();
    auto& impl = *impl_;
    const auto revision = impl.positions.At(impl.positions.Root()).value.revision;
    auto& cached = impl.capacity[first];
    if (cached.valid && cached.end == end) {
        if (cached.root_revision == revision) return cached.value;
        if (cached.value.revision == impl.positions.Revision(first, end)) {
            cached.root_revision = revision;
            return cached.value;
        }
    }
    GdsCandidateRangeView view{impl.positions, &impl, Impl::Less};
    const auto value = view.Capacity(first, end);
    cached = {end, revision, value, true};
    return cached.value;
}
std::size_t GdsCandidateCatalogue::Slots() const {
    return impl_->entries.size();
}
std::size_t GdsCandidateCatalogue::Size() const {
    return impl_->live;
}
bool GdsCandidateCatalogue::CoordinateOrderEligible() const {
    return impl_->unplaced_live == 0 && impl_->demoted_live == 0;
}
const GdsCandidateInfo* GdsCandidateCatalogue::Find(std::size_t id) const {
    return id < impl_->entries.size() && impl_->entries[id] ? &impl_->entries[id]->info : nullptr;
}
std::optional<GdsCandidateId> GdsCandidateCatalogue::Find(const CacheKey& key) const {
    auto* entry = impl_->by_key.Find(key);
    return entry ? std::optional{entry->id} : std::nullopt;
}
std::optional<GdsCandidateId> GdsCandidateCatalogue::Find(CacheBlockLocation location) const {
    const auto found = impl_->by_location.find(location);
    return found == impl_->by_location.end() ? std::nullopt : std::optional{found->second};
}
GdsCandidateId GdsCandidateCatalogue::AtPosition(std::size_t position) const {
    return impl_->at_position.Get(position);
}
bool GdsCandidateCatalogue::Before(std::size_t a, std::size_t b) const {
    return impl_->Before(a, b);
}
std::size_t GdsCandidateCatalogue::SlotLeaf(GdsCandidateId id) const {
    return impl_->entries[id]->slot_leaf;
}
std::size_t GdsCandidateCatalogue::PositionLeaf(GdsCandidateId id) const {
    return impl_->entries[id]->position_leaf;
}
const GdsCandidateRanges& GdsCandidateCatalogue::BySlot() const {
    return impl_->slots;
}
const GdsCandidateRanges& GdsCandidateCatalogue::ByPosition() const {
    return impl_->positions;
}
}  // namespace tokenspeed
