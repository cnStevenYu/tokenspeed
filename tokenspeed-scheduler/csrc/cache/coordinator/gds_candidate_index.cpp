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
void GdsCandidateRanges::Clear() {
    nodes_.clear();
    nodes_.emplace_back();
    root_ = 0;
    width_ = 1;
    for (auto& level : changed_) level.clear();
    ++epoch_;
}
GdsCandidateSummary GdsCandidateRangeView::Merge(GdsCandidateSummary a, GdsCandidateSummary b) const {
    a.blocks += b.blocks;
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
    const auto found = overrides_.find(GdsCandidateRanges::Key(first, width));
    return found == overrides_.end() ? base_.At(BaseNode(node, first, width)).value : found->second;
}
void GdsCandidateRangeView::Set(std::size_t position, GdsCandidateSummary value) {
    while (position >= width_) {
        const auto old = Value(0, 0, width_);
        width_ *= 2;
        overrides_[GdsCandidateRanges::Key(0, width_)] = old;
    }
    Set(0, 0, width_, position, value);
}
GdsCandidateSummary GdsCandidateRangeView::Set(std::size_t node, std::uint64_t first, std::uint64_t width,
                                               std::size_t position, GdsCandidateSummary value) {
    node = BaseNode(node, first, width);
    if (width > 1) {
        const auto half = width / 2;
        const auto left = base_.At(node).child[0], right = base_.At(node).child[1];
        value = position < first + half
                    ? Merge(Set(left, first, half, position, value), Value(right, first + half, half))
                    : Merge(Value(left, first, half), Set(right, first + half, half, position, value));
    }
    overrides_[GdsCandidateRanges::Key(first, width)] = value;
    return value;
}
GdsCandidateSummary GdsCandidateRangeView::Query(std::size_t first, std::size_t end) const {
    if (first >= end) return {};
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

void GdsCandidateFrontier::Insert(std::size_t first, std::size_t end) {
    if (first >= end) return;
    const Choice choice{first, end, positions_.Query(first, end).first};
    intervals_.emplace(first, choice);
    if (choice.candidate != kNoGdsCandidate) order_.insert(choice);
}
void GdsCandidateFrontier::Erase(std::map<std::size_t, Choice>::iterator it) {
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
    if (position >= it->second.end) return;
    const auto old = it->second;
    Erase(it);
    Insert(old.first, old.end);
}
std::optional<std::size_t> GdsCandidateFrontier::First() const {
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
    FlatPointerIndex<Entry*, CacheKey, KeyOf, CacheKeyHash> by_key{nullptr};
    std::unordered_map<CacheBlockLocation, std::size_t, CacheBlockLocationHash> by_location;
    std::vector<std::unique_ptr<Entry>> entries;
    std::vector<std::size_t> free_ids;
    std::size_t live{};
    std::uint64_t sequence{};
    Entry* dirty_head{};
    GdsCandidateRanges slots, positions;
    std::vector<GdsCandidateId> at_position;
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
        return {1.0 / pool->Packing(entry.info.key->group_id), !entry.info.demoted, 1, entry.id,
                entry.info.position ? kNoGdsCandidate : entry.id};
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
        entry.info.demoted = entry.own_demoted || (session && session->demoted);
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
        slots.Set(entry.slot_leaf, {});
        if (entry.position_leaf) {
            positions.Set(entry.position_leaf, {});
            at_position[*entry.info.position] = kNoGdsCandidate;
        }
        by_location.erase(entry.info.location);
        by_key.ExtractObject(*entry.info.key, entry);
        entries[id].reset();
        free_ids.push_back(id);
        --live;
    }
    void Map(Entry& entry, std::optional<std::size_t> position) {
        if (entry.position_leaf) {
            positions.Set(entry.position_leaf, {});
            at_position[*entry.info.position] = kNoGdsCandidate;
            entry.position_leaf = 0;
        }
        entry.info.position = position;
        if (position) {
            entry.position_leaf = positions.Prepare(*position);
            at_position[*position] = entry.id;
        }
        Dirty(entry);
    }
};
GdsCandidateCatalogue::GdsCandidateCatalogue(const CacheStore& store, CacheTier tier)
    : impl_{std::make_unique<Impl>(store, tier)} {}
GdsCandidateCatalogue::~GdsCandidateCatalogue() = default;
void GdsCandidateCatalogue::Add(const CacheCandidateSource& source) {
    auto& impl = *impl_;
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
    source.Observe(entry.lifetime, Impl::Source, &entry);
    impl.Update(entry);
    if (const auto layout = impl.layout.lock()) impl.Map(entry, layout->Position(*snapshot.key));
}
void GdsCandidateCatalogue::Erase(const CacheKey& key) {
    if (auto* entry = impl_->by_key.Find(key)) impl_->Remove(entry->id);
}
void GdsCandidateCatalogue::Flush() {
    auto& impl = *impl_;
    if (!impl.dirty_head) return;
    ProfileSpan profile_span{"GdsCandidateCatalogue::Update"};
    while (impl.dirty_head) {
        auto& entry = *impl.dirty_head;
        impl.Unlink(entry);
        const auto value = impl.Summary(entry);
        impl.slots.SetLeaf(entry.slot_leaf, value);
        if (entry.position_leaf) impl.positions.SetLeaf(entry.position_leaf, value);
    }
    impl.slots.Flush();
    impl.positions.Flush();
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
    impl.at_position.assign(layout->Size(), kNoGdsCandidate);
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
    impl.at_position.resize(layout_size, kNoGdsCandidate);
    if (auto* entry = impl.by_key.Find(key)) impl.Map(*entry, position);
}
std::size_t GdsCandidateCatalogue::Slots() const {
    return impl_->entries.size();
}
std::size_t GdsCandidateCatalogue::Size() const {
    return impl_->live;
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
    return impl_->at_position[position];
}
bool GdsCandidateCatalogue::Before(std::size_t a, std::size_t b) const {
    return impl_->Before(a, b);
}
const GdsCandidateRanges& GdsCandidateCatalogue::BySlot() const {
    return impl_->slots;
}
const GdsCandidateRanges& GdsCandidateCatalogue::ByPosition() const {
    return impl_->positions;
}
}  // namespace tokenspeed
