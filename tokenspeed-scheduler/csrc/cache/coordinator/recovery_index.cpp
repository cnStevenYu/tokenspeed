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

#include "cache/coordinator/recovery_index.h"

#include "cache/coordinator/gds_coverage.h"
#include "cache/coordinator/gds_candidate_index.h"

#include "cache/prefix/flat_pointer_index.h"

#include "core/profile_span.h"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <list>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <utility>

#include "cache/coordinator/cache_store.h"
#include "cache/coordinator/recovery_route.h"

namespace tokenspeed {
namespace {
enum Column : std::size_t {
    kDevice,
    kHost,
    kHostPending,
    kDisk,
    kHostDisk,
    kHostDiskPending,
    kWithoutDevice,
    kMemoryOrPromise,
    kColumns
};
using Counts = std::array<std::int32_t, kColumns>;
std::size_t PhysicalColumn(CacheTier tier) {
    switch (tier) {
        case CacheTier::kDevice:
            return kDevice;
        case CacheTier::kHost:
            return kHost;
        case CacheTier::kDisk:
            return kDisk;
    }
    FatalCheck(false, "unknown recovery tier");
    return kDevice;
}
void UpdateUnions(Counts& values, bool pending) {
    values[kWithoutDevice] = !values[kDevice];
    values[kMemoryOrPromise] = values[kDevice] || values[kHost] || pending;
    values[kHostPending] = values[kHost] || pending;
    values[kHostDisk] = values[kHost] || values[kDisk];
    values[kHostDiskPending] = values[kHostPending] || values[kDisk];
}
}  // namespace
struct RecoveryIndex::Impl {
    struct RangeKey {
        CacheKey last;
        unsigned level;
        bool operator==(const RangeKey&) const = default;
    };
    struct RangeHash {
        std::size_t operator()(const RangeKey& key) const {
            return CacheKeyHash{}(key.last) ^ (std::size_t{key.level} * 0x9e3779b9U);
        }
    };
    struct Record;
    struct Node : std::enable_shared_from_this<Node> {
        Impl& owner;
        std::size_t slot;
        RangeKey key;
        std::int32_t first;
        std::int32_t past_end;
        std::shared_ptr<Node> left;
        std::shared_ptr<Node> right;
        std::optional<CacheKey> previous;
        Counts counts{};
        bool pending{false};
        std::vector<Node*> parents;
        std::vector<Record*> watchers;
        std::list<Node*>::iterator leaf_position{};
        bool listed{false};
        std::int32_t mirror_depth{-1};
        std::uint64_t visited{0};
        Node(Impl& owner, RangeKey key, std::int32_t first, std::int32_t end)
            : owner{owner}, slot{owner.AcquireNodeSlot()}, key{key}, first{first}, past_end{end} {}
        ~Node() {
            if (left) {
                std::erase(left->parents, this);
                if (right) std::erase(right->parents, this);
            } else if (listed) {
                owner.RemoveMirror(*this);
                owner.RetireLayoutLeaf(key.last);
                owner.leaves.erase(leaf_position);
            }
            owner.ranges.ExtractObject(key, *this);
            owner.ReleaseNodeSlot(slot);
        }
    };
    struct Record {
        ContentHash hash;
        std::int32_t tokens;
        std::vector<std::vector<std::shared_ptr<Node>>> roots;
        Entry entry;
        std::int64_t required_blocks{0};
        bool counted{false};
        bool queued{false};
        std::uint64_t visited{0};
        Record(ContentHash hash, std::int32_t tokens, std::size_t groups) : hash{hash}, tokens{tokens}, roots(groups) {}
        ~Record() {
            for (const auto& group : roots)
                for (const auto& root : group) std::erase(root->watchers, this);
        }
    };

    const CacheStore& store;
    std::array<std::unique_ptr<GdsCandidateCatalogue>, 2> candidate_catalogues;
    std::array<bool, 2> candidate_bootstrapped{};
    // Declared before records: registration roots are destroyed while both
    // node registries still exist. Parents are non-owning; children own ranges.
    struct NodeKey {
        const RangeKey& operator()(const Node* node) const { return node->key; }
    };
    FlatPointerIndex<Node*, RangeKey, NodeKey, RangeHash> ranges{nullptr};
    std::list<Node*> leaves;
    struct MirrorBefore {
        bool operator()(const Node* lhs, const Node* rhs) const {
            const auto rank = [](const Node* n) {
                const auto& key = n->key.last;
                return std::tuple{-n->mirror_depth, key.group_id, key.content_hash.Hash(), key.page_offset};
            };
            if (rank(lhs) != rank(rhs)) return rank(lhs) < rank(rhs);
            const auto& a = lhs->key.last.content_hash;
            const auto& b = rhs->key.last.content_hash;
            return a != b && a.ToString() < b.ToString();
        }
    };
    std::set<const Node*, MirrorBefore> mirrors;
    void RemoveMirror(Node& leaf) {
        if (leaf.mirror_depth >= 0) {
            mirrors.erase(&leaf);
            leaf.mirror_depth = -1;
        }
    }
    void UpdateMirror(Node& leaf) {
        if (!leaf.counts[kHost] || !leaf.counts[kDevice]) {
            RemoveMirror(leaf);
        } else if (leaf.mirror_depth < 0) {
            const auto* boundary = store.Boundaries().Find(leaf.key.last.content_hash);
            leaf.mirror_depth = boundary ? boundary->boundary_tokens : 0;
            mirrors.insert(&leaf);
        }
    }
    // Append/retire in place between plans. A retained reader gets an immutable
    // snapshot; changing its topology starts a new layout instead.
    std::shared_ptr<RecoveryLayout> layout;
    std::weak_ptr<const RecoveryLayout> device_layout;
    std::size_t unplaced_device_pages{0};
    std::vector<const CacheBlockRef*> device_pages;
    std::vector<std::uint32_t> device_groups;
    using DeviceSessionCounts =
        std::map<std::weak_ptr<SessionCacheTag>, std::size_t, std::owner_less<std::weak_ptr<SessionCacheTag>>>;
    // Each residency owns its session membership, including keys that have not
    // acquired recovery coordinates yet. No cache block is retained here.
    class DeviceSessionUse {
    public:
        DeviceSessionUse() = default;
        DeviceSessionUse(DeviceSessionCounts& counts, const std::weak_ptr<SessionCacheTag>& session) {
            if (session.expired()) return;
            const auto entry = counts.try_emplace(session, 0).first;
            ++entry->second;
            counts_ = &counts;
            entry_ = entry;
        }
        ~DeviceSessionUse() { Reset(); }
        DeviceSessionUse(const DeviceSessionUse&) = delete;
        DeviceSessionUse& operator=(const DeviceSessionUse&) = delete;
        DeviceSessionUse(DeviceSessionUse&& other) noexcept
            : counts_{std::exchange(other.counts_, nullptr)}, entry_{other.entry_} {}
        DeviceSessionUse& operator=(DeviceSessionUse&& other) noexcept {
            if (this != &other) {
                Reset();
                counts_ = std::exchange(other.counts_, nullptr);
                entry_ = other.entry_;
            }
            return *this;
        }

    private:
        void Reset() noexcept {
            if (counts_ == nullptr) return;
            _assert(entry_->second > 0, "a Device position owns its session membership");
            if (--entry_->second == 0) counts_->erase(entry_);
            counts_ = nullptr;
        }
        DeviceSessionCounts* counts_{nullptr};
        DeviceSessionCounts::iterator entry_{};
    };
    // The census outlives the owning memberships in the residency registry.
    DeviceSessionCounts device_session_counts;
    struct DeviceEntry {
        const CacheBlockRef* block;
        DeviceSessionUse session;
    };
    std::unordered_map<CacheKey, DeviceEntry, CacheKeyHash> device_entries;
    bool device_registry_initialized{false};
    void AppendLayoutLeaf(const Leaf& leaf) {
        if (!layout) return;
        if (layout.use_count() != 1) {
            layout.reset();
            return;
        }
        const auto pos = layout->Append(leaf);
        for (auto& catalogue : candidate_catalogues) catalogue->Map(leaf.key, pos, layout->Size(), layout.get());
        if (device_layout.lock() != layout) return;
        device_pages.resize(layout->Size());
        device_groups.resize(layout->Size());
        if (const auto entry = device_entries.find(leaf.key); entry != device_entries.end()) {
            device_pages[pos] = entry->second.block;
            device_groups[pos] = leaf.key.group_id;
            _assert(unplaced_device_pages > 0, "a newly indexed resident key was previously unplaced");
            --unplaced_device_pages;
        }
    }
    void RetireLayoutLeaf(const CacheKey& key) {
        if (!layout) return;
        if (layout.use_count() != 1) {
            layout.reset();
            return;
        }
        const auto pos = layout->Retire(key);
        for (auto& catalogue : candidate_catalogues) catalogue->Map(key, std::nullopt, layout->Size(), layout.get());
        if (device_layout.lock() != layout) return;
        if (device_entries.contains(key)) ++unplaced_device_pages;
        device_pages[pos] = nullptr;
    }
    // Records own the range DAG. An index slot stays with each live range;
    // a retired slot links to the next one without allocating at destruction.
    static constexpr auto kNoSlot = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> next_free_slot;
    std::size_t first_free_slot{kNoSlot};
    std::size_t AcquireNodeSlot() {
        if (first_free_slot == kNoSlot) {
            next_free_slot.push_back(kNoSlot);
            return next_free_slot.size() - 1;
        }
        const auto slot = first_free_slot;
        first_free_slot = next_free_slot[slot];
        return slot;
    }
    void ReleaseNodeSlot(std::size_t slot) {
        next_free_slot[slot] = first_free_slot;
        first_free_slot = slot;
    }
    std::unordered_map<ContentHash, std::unique_ptr<Record>> records;
    std::size_t batch_depth{0};
    std::vector<Record*> queued;
    std::uint64_t epoch{0};
    std::uint64_t route_updates{0};
    std::uint64_t range_visits{0};
    std::uint64_t disk_route_losses{0};
    std::size_t ready{0}, device_ready{0}, pending{0}, disk_recoverable{0}, broken{0};
    explicit Impl(const CacheStore& store)
        : store{store},
          candidate_catalogues{std::make_unique<GdsCandidateCatalogue>(store, CacheTier::kDevice),
                               std::make_unique<GdsCandidateCatalogue>(store, CacheTier::kHost)} {}

    CacheKey KeyAt(const Record& record, std::size_t group, std::int32_t block) const {
        if (store.GroupIsState(group))
            return CacheKey{.group_id = static_cast<std::uint32_t>(group), .content_hash = record.hash};
        const auto per_page = store.BlocksPerBoundary(static_cast<std::int32_t>(group));
        const auto page = block / per_page;
        return CacheKey{.group_id = static_cast<std::uint32_t>(group),
                        .content_hash = page < record.tokens / store.PrefixGranularity()
                                            ? store.Checkpoints().PrefixHashAt(record.hash, page)
                                            : record.hash,
                        .page_offset = block % per_page};
    }

    std::shared_ptr<Node> Intern(const Record& record, std::size_t group, std::int32_t first, unsigned level) {
        const auto count = std::int32_t{1} << level;
        const auto end = first + count;  // bounded by the validated interval's exclusive end
        const RangeKey key{KeyAt(record, group, end - 1), level};
        if (auto* node = ranges.Find(key)) {
            FatalCheck(node->first == first, "one recovery range has one logical interval");
            return node->shared_from_this();
        }
        auto node = std::make_shared<Node>(*this, key, first, end);
        if (level > 0) {
            node->left = Intern(record, group, first, level - 1);
            node->right = Intern(record, group, first + count / 2, level - 1);
            node->left->parents.push_back(node.get());
            node->right->parents.push_back(node.get());
            for (std::size_t i = 0; i < node->counts.size(); ++i)
                node->counts[i] = node->left->counts[i] + node->right->counts[i];
        } else {
            if (!store.GroupIsState(group) && first > 0) node->previous = KeyAt(record, group, first - 1);
            node->counts[0] = store.Groups()[group].Index().Contains(store.DevicePool(), key.last);
            node->counts[1] = store.HostPool() && store.Groups()[group].Index().Contains(*store.HostPool(), key.last);
            node->pending = store.HasReservedHostKey(key.last);
            node->counts[kDisk] =
                store.DiskPool() && store.Groups()[group].Index().Contains(*store.DiskPool(), key.last);
            UpdateUnions(node->counts, node->pending);
            node->leaf_position = leaves.insert(leaves.end(), node.get());
            AppendLayoutLeaf({node->key.last, node->previous});
            node->listed = true;
            UpdateMirror(*node);
        }
        ranges.FindOrInsert(key, [&] { return node.get(); });
        return node;
    }

    void AddRange(Record& record, std::size_t group, std::int32_t first, std::int32_t end) {
        while (first < end) {
            auto count = std::bit_floor(static_cast<std::uint32_t>(end - first));
            while (static_cast<std::uint32_t>(first) % count != 0) count >>= 1;
            if (record.required_blocks > std::numeric_limits<std::int64_t>::max() - count)
                throw std::length_error("GDS required block count overflow");
            record.required_blocks += count;
            record.roots[group].push_back(Intern(record, group, first, std::countr_zero(count)));
            first += static_cast<std::int32_t>(count);
        }
    }

    std::int32_t Missing(const Node& node, std::int32_t first, std::int32_t end, std::size_t tier) {
        ++range_visits;
        if (node.past_end <= first || node.first >= end || node.counts[tier] == node.past_end - node.first) return end;
        if (!node.left) return node.first;
        const auto at = Missing(*node.left, first, end, tier);
        return at != end ? at : Missing(*node.right, first, end, tier);
    }

    double HostReadCost(const Record& record) const {
        if (!store.HostPool() || record.required_blocks == 0) return 0;
        return store.EvictionConfig().prefill_cost->Between(0, record.tokens) /
               *store.EvictionConfig().host_cost_divisor / static_cast<double>(record.required_blocks);
    }

    template <typename ReadCounts>
    std::optional<double> ReadCost(const Record& record, const ReadCounts& counts) const {
        const auto& config = store.EvictionConfig();
        const auto price = [&](auto&& self, const Node& node, std::size_t group) -> std::optional<double> {
            const auto values = counts(node);
            const auto length = node.past_end - node.first;
            const auto device = values[kDevice];
            if (device == length) return 0;
            if (!store.HostPool()) return std::nullopt;
            const double host = HostReadCost(record);
            const double disk =
                store.DiskPool() ? config.disk_block_costs.at(group) : std::numeric_limits<double>::infinity();
            const auto missing = length - device;
            if (values[kHostPending] == length && (host <= disk || values[kDisk] == 0)) return missing * host;
            if (values[kDisk] == length && (disk <= host || values[kHostPending] == 0)) return missing * disk;
            if (static_cast<std::int64_t>(device) + values[kHostPending] + values[kDisk] < length) return std::nullopt;
            if (!node.left) {
                if (values[kHostPending] && values[kDisk]) return std::min(host, disk);
                if (values[kHostPending]) return host;
                if (values[kDisk]) return disk;
                return std::nullopt;
            }
            const auto left = self(self, *node.left, group);
            if (!left) return std::nullopt;
            const auto right = self(self, *node.right, group);
            if (!right) return std::nullopt;
            return *left + *right;
        };
        double total = 0;
        for (std::size_t group = 0; group < record.roots.size(); ++group)
            for (const auto& root : record.roots[group]) {
                const auto value = price(price, *root, group);
                if (!value) return std::nullopt;
                total += *value;
            }
        return total;
    }

    template <typename MissingRange, typename ReadCounts>
    Entry Resolve(const Record& record, bool allow_copy, const MissingRange& missing, const ReadCounts& counts,
                  Record* resident = nullptr) const {
        // At a page boundary the registered roots exactly cover every required
        // interval. One missing logical block proves that no memory route exists.
        if (!allow_copy && !store.DiskPool() && record.tokens % store.PrefixGranularity() == 0) {
            for (const auto& group : record.roots)
                for (const auto& root : group)
                    if (counts(*root)[kMemoryOrPromise] < root->past_end - root->first) return {};
        }
        const auto resolve = [&](std::size_t host_column, bool copy) {
            return ResolveRecoveryRanges(
                store, record.tokens, store.HostPool() != nullptr, true,
                [&](std::size_t group, std::int32_t first, std::int32_t end, RecoveryScan scan) {
                    const auto column = scan == RecoveryScan::kDevice          ? kDevice
                                        : scan == RecoveryScan::kWithoutDevice ? kWithoutDevice
                                                                               : host_column;
                    for (const auto& root : record.roots[group]) {
                        const auto at = missing(*root, first, end, column, copy && scan == RecoveryScan::kHost);
                        if (at != end) return at;
                    }
                    return end;
                });
        };
        Entry result;
        if (resident) {
            result.device_paths.swap(resident->entry.device_paths);
            result.host_paths.swap(resident->entry.host_paths);
            result.disk_paths.swap(resident->entry.disk_paths);
            result.device_paths.clear();
            result.host_paths.clear();
            result.disk_paths.clear();
        }
        auto route = resolve(kHost, false);
        result.ready = route.has_value();
        result.device_ready = route && route->device_only;
        bool include_pending = false;
        if (!route) {
            route = resolve(kHostPending, false);
            include_pending = route.has_value();
        }
        if (!route && store.DiskPool()) route = resolve(kHostDisk, false);
        if (!route && store.DiskPool()) {
            route = resolve(kHostDiskPending, false);
            include_pending = route.has_value();
        }
        if (!route && allow_copy) {
            route = resolve(store.DiskPool() ? kHostDiskPending : kHostPending, true);
            include_pending = route.has_value();
        }
        result.pending = !result.ready && include_pending;
        if (!route) return result;
        const auto add = [&](std::size_t group, std::int32_t first, std::int32_t end, CacheTier tier) {
            if (first >= end) return;
            auto& paths = tier == CacheTier::kDevice ? result.device_paths
                          : tier == CacheTier::kHost ? result.host_paths
                                                     : result.disk_paths;
            paths.push_back({KeyAt(record, group, first), KeyAt(record, group, end - 1)});
            if (tier == CacheTier::kDisk) {
                result.disk_recoverable = true;
                if (store.UsesGds())
                    result.disk_read_cost +=
                        static_cast<double>(end - first) * store.EvictionConfig().disk_block_costs.at(group);
            }
            if (tier == CacheTier::kHost && store.UsesGds())
                result.host_read_cost += static_cast<double>(end - first) * HostReadCost(record);
        };
        // Split only at residency changes in shared ranges, not once per
        // history key. Disk is a source for the logical Host suffix.
        const auto host_paths = [&](auto&& self, const Node& node, std::size_t group, std::int32_t first,
                                    std::int32_t end) -> void {
            first = std::max(first, node.first);
            end = std::min(end, node.past_end);
            if (first >= end) return;
            const auto& values = counts(node);
            const auto host = values[include_pending ? kHostPending : kHost];
            const auto length = node.past_end - node.first;
            if (host == length || values[kDisk] == 0) {
                add(group, first, end, CacheTier::kHost);
            } else if (host == 0 && values[kDisk] == length) {
                add(group, first, end, CacheTier::kDisk);
            } else {
                self(self, *node.left, group, first, end);
                self(self, *node.right, group, first, end);
            }
        };
        for (const auto& range : route->dependencies) {
            if (range.tier == CacheTier::kDevice) {
                add(range.group, range.first, range.past_end, range.tier);
            } else if (!store.DiskPool()) {
                add(range.group, range.first, range.past_end, CacheTier::kHost);
            } else {
                for (const auto& root : record.roots[range.group])
                    host_paths(host_paths, *root, range.group, range.first, range.past_end);
            }
        }
        if (store.UsesGds()) {
            if (const auto cost = ReadCost(record, counts)) result.load_read_cost = *cost;
        }
        return result;
    }

    void Count(const Entry& entry, bool adding) {
        const auto update = [&](std::size_t& total, bool value) {
            if (adding)
                total += value;
            else
                total -= value;
        };
        update(ready, entry.ready);
        update(device_ready, entry.device_ready);
        update(pending, entry.pending);
        update(disk_recoverable, entry.disk_recoverable);
        update(broken, !entry.Available());
    }

    void Refresh(Record& record) {
        ++route_updates;
        if (record.counted) Count(record.entry, false);
        record.entry = Resolve(
            record, false,
            [&](const Node& node, auto first, auto end, auto column, bool) {
                return Missing(node, first, end, column);
            },
            [](const Node& node) -> const Counts& { return node.counts; }, &record);
        Count(record.entry, true);
        record.counted = true;
    }

    void FlushRoutes() {
        for (Record* record : queued) {
            Refresh(*record);
            record->queued = false;
        }
        queued.clear();
    }

    void AdvanceEpoch() {
        ++epoch;
        FatalCheck(epoch != 0, "recovery mutation epoch overflow");
    }

    bool NeedsRefresh(const Record& record, const Node& leaf, std::size_t column, bool present) const {
        if (column == kDevice) return true;
        if (record.entry.device_ready || leaf.counts[kDevice]) return false;
        if (!record.entry.ready || store.DiskPool()) return true;
        return column == kHost && !present;
    }

    void Changed(Node& leaf, std::size_t column, bool present) {
        const bool disk_loss = column == kDisk && !present;
        // One event visits each shared ancestor and affected point once, in
        // increasing range height. No work depends on unrelated checkpoints.
        AdvanceEpoch();
        std::array<std::vector<Node*>, 32> levels;
        std::vector<Record*> dirty;
        levels[0].push_back(&leaf);
        leaf.visited = epoch;
        for (auto& level : levels) {
            for (Node* node : level) {
                if (node->left)
                    for (std::size_t i = 0; i < node->counts.size(); ++i)
                        node->counts[i] = node->left->counts[i] + node->right->counts[i];
                for (Record* record : node->watchers) {
                    if (record->visited == epoch || record->queued) continue;
                    record->visited = epoch;
                    if (!NeedsRefresh(*record, leaf, column, present)) continue;
                    if (batch_depth && !disk_loss) {
                        if (!record->queued) {
                            record->queued = true;
                            queued.push_back(record);
                        }
                    } else {
                        dirty.push_back(record);
                    }
                }
                for (Node* parent : node->parents) {
                    if (parent->visited == epoch) continue;
                    parent->visited = epoch;
                    levels[parent->key.level].push_back(parent);
                }
            }
        }
        for (Record* record : dirty) {
            const bool available = record->entry.Available();
            Refresh(*record);
            if (disk_loss && available && !record->entry.Available()) ++disk_route_losses;
        }
    }

    // Track every entry before recovery registration too. A later new leaf
    // places just this entry, rather than rediscovering the entire prefix index.
    void TrackDevicePage(const RecoveryResidencyEvent& event) {
        if (event.present) {
            const bool added =
                device_entries
                    .try_emplace(event.key,
                                 DeviceEntry{event.block, DeviceSessionUse{device_session_counts, event.session}})
                    .second;
            FatalCheck(added, "one Device residency per key");
        } else {
            device_entries.erase(event.key);
        }
        if (!layout || device_layout.lock() != layout) return;
        if (const auto position = layout->Position(event.key)) {
            device_pages[*position] = event.present ? event.block : nullptr;
            device_groups[*position] = event.key.group_id;
        } else if (event.present) {
            ++unplaced_device_pages;
        } else {
            _assert(unplaced_device_pages > 0, "a leaving unplaced entry belongs to the residency registry");
            --unplaced_device_pages;
        }
    }

    void Set(const CacheKey& key, std::size_t column, bool present) {
        auto* leaf = ranges.Find({key, 0});
        if (!leaf) return;
        // Attribute Disk loss against the immediately preceding resident state.
        if (column == kDisk && !present && !queued.empty()) FlushRoutes();
        const auto previous = leaf->counts;
        if (column == kHostPending)
            leaf->pending = present;
        else
            leaf->counts[column] = present;
        UpdateUnions(leaf->counts, leaf->pending);
        if (leaf->counts != previous) {
            UpdateMirror(*leaf);
            Changed(*leaf, column, present);
        }
    }
};

struct RecoveryIndex::PlacementProtection::State {
    const Impl& index;
    enum class Coverage : std::uint8_t { kUnknown, kUnused, kRequired };
    static constexpr std::size_t page_size = 256;
    std::unordered_map<std::size_t, std::array<Coverage, page_size>> coverage;
    Coverage& CoverageAt(std::size_t slot) { return coverage[slot / page_size][slot % page_size]; }

    std::vector<Path> paths;
    explicit State(const Impl& index) : index{index} {}
    void AddRoot(const Impl::Node& node) {
        if (CoverageAt(node.slot) == Coverage::kRequired) return;
        CoverageAt(node.slot) = Coverage::kRequired;
        const auto* first = &node;
        while (first->left) first = first->left.get();
        paths.push_back({first->key.last, node.key.last});
    }
    void Protect(const Impl::Node& node, std::int32_t first, std::int32_t end) {
        if (first >= node.past_end || end <= node.first) return;
        if (first <= node.first && node.past_end <= end) {
            AddRoot(node);
            return;
        }
        Protect(*node.left, first, end);
        Protect(*node.right, first, end);
    }
    bool IsRequired(const Impl::Node& node) {
        auto& value = CoverageAt(node.slot);
        if (value != Coverage::kUnknown) return value == Coverage::kRequired;
        const bool result = std::ranges::any_of(node.parents, [&](const auto* parent) { return IsRequired(*parent); });
        value = result ? Coverage::kRequired : Coverage::kUnused;
        return result;
    }
    // Every root covers only blocks required at this boundary (including
    // sink, window, exact tail and State). Entire mirrored subtrees can leave.
    template <typename ReadCounts>
    void ProtectDevice(const Impl::Record& record, std::size_t column, const ReadCounts& counts) {
        const auto visit = [&](auto&& self, const Impl::Node& node) -> void {
            if (CoverageAt(node.slot) == Coverage::kRequired) return;
            const auto backed = counts(node)[column];
            if (backed == node.past_end - node.first) return;
            if (!backed) {
                AddRoot(node);
                return;
            }
            self(self, *node.left);
            self(self, *node.right);
        };
        for (const auto& group : record.roots)
            for (const auto& root : group) visit(visit, *root);
    }
    void ProtectHost(const Impl::Record& record) {
        for (const auto& path : record.entry.host_paths) {
            const auto first = index.ranges.Find({path.first, 0})->first;
            const auto end = index.ranges.Find({path.last, 0})->past_end;
            for (const auto& root : record.roots[path.first.group_id]) Protect(*root, first, end);
        }
    }
};
RecoveryIndex::PlacementProtection::PlacementProtection(const RecoveryIndex& index, CacheTier tier)
    : state_{std::make_unique<State>(*index.impl_)} {
    index.impl_->FlushRoutes();
    _assert(!index.impl_->store.DiskPool() && (tier == CacheTier::kHost || tier == CacheTier::kDevice),
            "placement protection requires a diskless Device or Host pool");
    for (const auto& [hash, record] : index.impl_->records) {
        if (!record->entry.Available()) continue;
        if (tier == CacheTier::kHost)
            state_->ProtectHost(*record);
        else
            state_->ProtectDevice(*record, record->entry.ready ? kHost : kHostPending,
                                  [](const Impl::Node& node) -> const Counts& { return node.counts; });
    }
}
RecoveryIndex::PlacementProtection::~PlacementProtection() = default;
std::span<const RecoveryIndex::Path> RecoveryIndex::PlacementProtection::RequiredPaths() const {
    return state_->paths;
}
bool RecoveryIndex::PlacementProtection::Required(const CacheKey& key) {
    const auto* leaf = state_->index.ranges.Find({key, 0});
    return leaf && state_->IsRequired(*leaf);
}

struct RecoveryIndex::View::State {
    Impl* index;
    // Allocate overrides only for ranges affected by this plan. Node slots can
    // be large after cache growth; touching one key must not zero the whole DAG.
    std::unordered_map<std::size_t, tokenspeed::Counts> counts;
    std::unordered_map<ContentHash, Entry> routes;
    std::unordered_set<CacheKey, CacheKeyHash> required_device_keys;
    std::uint64_t rejection_epoch{0};
    struct CountUndo {
        const Impl::Node* node;
        std::optional<tokenspeed::Counts> previous;
    };
    struct RouteUndo {
        ContentHash hash;
        std::optional<Entry> previous;
    };
    std::vector<std::variant<CountUndo, RouteUndo>> undo;
    std::vector<std::size_t> transactions;

    explicit State(Impl& index) : index{&index} {}
    State(const State& other) : index{other.index}, counts{other.counts}, routes{other.routes} {}

    tokenspeed::Counts& AcquireCounts(const Impl::Node& node, const tokenspeed::Counts& default_value) {
        return counts.try_emplace(node.slot, default_value).first->second;
    }
    void RefreshRejections() {
        index->FlushRoutes();
        if (rejection_epoch == index->epoch) return;
        required_device_keys.clear();
        rejection_epoch = index->epoch;
    }
    const tokenspeed::Counts& Counts(const Impl::Node& node) const {
        const auto found = counts.find(node.slot);
        return found == counts.end() ? node.counts : found->second;
    }
    void SetCounts(const Impl::Node& node, const tokenspeed::Counts& value) {
        const auto found = counts.find(node.slot);
        const auto& current = found == counts.end() ? node.counts : found->second;
        if (current == value) return;
        if (!transactions.empty()) {
            undo.emplace_back(CountUndo{&node, found == counts.end() ? std::nullopt : std::optional{current}});
        }
        AcquireCounts(node, node.counts) = value;
    }
    void Reserve(std::size_t) { routes.reserve(routes.size() + 64); }
    void SetRoute(const ContentHash& hash, Entry value) {
        const auto previous = routes.find(hash);
        if (!transactions.empty()) {
            undo.emplace_back(
                RouteUndo{hash, previous == routes.end() ? std::nullopt : std::optional{previous->second}});
        }
        if (previous == routes.end())
            routes.emplace(hash, std::move(value));
        else
            previous->second = std::move(value);
    }
    void Rollback(std::size_t mark) {
        while (undo.size() > mark) {
            auto& change = undo.back();
            if (auto* count = std::get_if<CountUndo>(&change)) {
                if (count->previous)
                    AcquireCounts(*count->node, count->node->counts) = *count->previous;
                else
                    counts.erase(count->node->slot);
            } else {
                auto& route = std::get<RouteUndo>(change);
                if (route.previous)
                    routes.insert_or_assign(route.hash, std::move(*route.previous));
                else
                    routes.erase(route.hash);
            }
            undo.pop_back();
        }
    }
    std::int32_t Missing(const Impl::Node& node, std::int32_t first, std::int32_t end, std::size_t column,
                         bool allow_device_copy) const {
        if (node.past_end <= first || node.first >= end || Counts(node)[column] == node.past_end - node.first ||
            (column != 0 && allow_device_copy && node.counts[0] == node.past_end - node.first))
            return end;
        if (!node.left) return node.first;
        const auto at = Missing(*node.left, first, end, column, allow_device_copy);
        return at != end ? at : Missing(*node.right, first, end, column, allow_device_copy);
    }
};

RecoveryIndex::PlacementProtection::PlacementProtection(const View& view)
    : state_{std::make_unique<State>(*view.state_->index)} {
    for (const auto& [hash, record] : state_->index.records)
        if (view.At(hash).Available())
            state_->ProtectDevice(*record, kHostDiskPending,
                                  [&](const Impl::Node& node) -> const Counts& { return view.state_->Counts(node); });
}

RecoveryIndex::View::View(const RecoveryIndex& index) : state_{std::make_unique<State>(*index.impl_)} {
    index.impl_->FlushRoutes();
}
RecoveryIndex::View::~View() = default;
RecoveryIndex::View::View(const View& other) : state_{std::make_unique<State>(*other.state_)} {}
RecoveryIndex::View& RecoveryIndex::View::operator=(const View& other) {
    if (this != &other) state_ = std::make_unique<State>(*other.state_);
    return *this;
}
RecoveryIndex::View::View(View&&) noexcept = default;
RecoveryIndex::View& RecoveryIndex::View::operator=(View&&) noexcept = default;

RecoveryIndex::View::Transaction::Transaction(View& view)
    : state_{view.state_.get()}, mark_{state_->undo.size()}, depth_{state_->transactions.size()} {
    state_->transactions.push_back(mark_);
}
RecoveryIndex::View::Transaction::~Transaction() {
    _assert(state_->transactions.size() == depth_ + 1, "recovery trials retire in reverse order");
    if (!committed_) state_->Rollback(mark_);
    state_->required_device_keys.clear();
    state_->transactions.pop_back();
    if (state_->transactions.empty()) state_->undo.clear();
}
void RecoveryIndex::View::Transaction::Commit() {
    committed_ = true;
}

bool RecoveryIndex::View::Present(const CacheKey& key, CacheTier tier) const {
    const auto* node = state_->index->ranges.Find({key, 0});
    return node && state_->Counts(*node)[PhysicalColumn(tier)] != 0;
}

void RecoveryIndex::View::Apply(std::span<const Change> changes) {
    ApplyAndReport(changes);
}

std::vector<ContentHash> RecoveryIndex::View::ApplyAndReport(std::span<const Change> changes) {
    ProfileSpan profile_span{"RecoveryIndex::View::Apply"};
    state_->index->FlushRoutes();
    state_->required_device_keys.clear();
    std::array<std::unordered_set<const Impl::Node*>, 32> levels;
    std::unordered_set<const Impl::Record*> affected;
    state_->Reserve(changes.size());
    levels[0].reserve(changes.size());
    for (const auto& change : changes) {
        const auto* node = state_->index->ranges.Find({change.key, 0});
        if (!node) continue;
        auto values = state_->Counts(*node);
        if (values[PhysicalColumn(change.tier)] == change.present) continue;
        values[PhysicalColumn(change.tier)] = change.present;
        UpdateUnions(values, node->pending);
        state_->SetCounts(*node, values);
        levels[0].insert(node);
    }
    for (auto& level : levels) {
        for (const auto* node : level) {
            affected.insert(node->watchers.begin(), node->watchers.end());
            if (node->left) {
                const auto& left = state_->Counts(*node->left);
                const auto& right = state_->Counts(*node->right);
                tokenspeed::Counts values;
                for (std::size_t c = 0; c < values.size(); ++c) values[c] = left[c] + right[c];
                state_->SetCounts(*node, values);
            }
            for (const auto* parent : node->parents) levels[parent->key.level].insert(parent);
        }
    }
    std::vector<ContentHash> changed;
    for (const auto* record : affected) {
        auto route = state_->index->Resolve(
            *record, false,
            [&](const Impl::Node& node, auto first, auto end, auto column, bool copy) {
                return state_->Missing(node, first, end, column, copy);
            },
            [&](const Impl::Node& node) -> const tokenspeed::Counts& { return state_->Counts(node); });
        if (route == At(record->hash)) continue;
        state_->SetRoute(record->hash, std::move(route));
        changed.push_back(record->hash);
    }
    return changed;
}

bool RecoveryIndex::View::TryRemoveDeviceCopy(const CacheKey& key) {
    ProfileSpan profile_span{"RecoveryIndex::View::TryRemoveDeviceCopy"};
    state_->RefreshRejections();
    const auto* leaf = state_->index->ranges.Find({key, 0});
    if (!leaf) return true;
    const auto& counts = state_->Counts(*leaf);
    if (counts[kDevice] == 0) return true;
    if (state_->required_device_keys.contains(key)) return false;
    const bool backed = counts[kHostDiskPending] != 0;
    // Most pressure candidates have no backup. Follow a single parent chain
    // to the first live consumer without allocating a trial's working sets.
    if (!backed)
        for (const auto* node = leaf; node; node = node->parents.size() == 1 ? node->parents.front() : nullptr)
            for (const auto* record : node->watchers)
                if (At(record->hash).Available()) {
                    state_->required_device_keys.insert(key);
                    return false;
                }

    if (!backed) {
        std::vector<const Impl::Node*> nodes{leaf};
        std::unordered_set<const Impl::Node*> ancestors{leaf};
        for (std::size_t i = 0; i < nodes.size(); ++i)
            for (const auto* parent : nodes[i]->parents)
                if (ancestors.insert(parent).second) nodes.push_back(parent);

        for (const auto* node : nodes)
            for (const auto* record : node->watchers)
                if (At(record->hash).Available()) {
                    state_->required_device_keys.insert(key);
                    return false;
                }
    }
    const Change change{key, CacheTier::kDevice, false};
    Apply({&change, 1});
    return true;
}

const RecoveryIndex::Entry& RecoveryIndex::View::At(const ContentHash& hash) const {
    state_->index->FlushRoutes();
    const auto found = state_->routes.find(hash);
    return found == state_->routes.end() ? state_->index->records.at(hash)->entry : found->second;
}

RecoveryIndex::Entry RecoveryIndex::View::Resolve(const ContentHash& hash, bool allow_device_copy) const {
    if (!allow_device_copy) return At(hash);
    const auto& record = *state_->index->records.at(hash);
    return state_->index->Resolve(
        record, allow_device_copy,
        [&](const Impl::Node& node, auto first, auto end, auto column, bool copy) {
            return state_->Missing(node, first, end, column, copy);
        },
        [&](const Impl::Node& node) -> const tokenspeed::Counts& { return state_->Counts(node); });
}

bool RecoveryIndex::View::HasLowerCopy(const CacheKey& key) const {
    const auto& store = state_->index->store;
    if (!store.HostPool()) return false;
    if (const auto* leaf = state_->index->ranges.Find({key, 0})) return state_->Counts(*leaf)[kHostDiskPending] != 0;
    return (store.HostPool() && store.Groups()[key.group_id].Index().Contains(*store.HostPool(), key)) ||
           store.HasReservedHostKey(key) ||
           (store.DiskPool() && store.Groups()[key.group_id].Index().Contains(*store.DiskPool(), key));
}

std::optional<double> RecoveryIndex::View::LoadCost(const ContentHash& hash, std::span<const Change> removals) const {
    const auto& index = *state_->index;
    if (!index.store.UsesGds()) throw std::logic_error("GDS read costs require the GDS policy");
    const auto& record = *index.records.at(hash);
    // Coordinates belong to this record's required ranges. A different branch
    // can use the same block ordinal, so verify the key before masking it.
    std::vector<std::array<std::vector<std::int32_t>, 3>> removed(record.roots.size());
    for (const auto& change : removals) {
        if (change.present) throw std::invalid_argument("GDS source projections accept removals only");
        if (change.tier != CacheTier::kDevice && change.tier != CacheTier::kHost && change.tier != CacheTier::kDisk)
            throw std::invalid_argument("GDS source projection has an invalid cache tier");
        const auto group = change.key.group_id;
        const auto* leaf = index.ranges.Find({change.key, 0});
        if (!leaf || group >= record.roots.size()) continue;
        const bool required = std::ranges::any_of(record.roots[group], [&](const auto& root) {
            return leaf->first >= root->first && leaf->first < root->past_end;
        });
        if (!required || index.KeyAt(record, group, leaf->first) != change.key) continue;
        const auto& values = state_->Counts(*leaf);
        const auto tier = static_cast<std::size_t>(change.tier);
        if (values[Column(change.tier)] && (change.tier != CacheTier::kHost || !leaf->pending))
            removed[group][tier].push_back(leaf->first);
    }
    for (auto& group : removed)
        for (auto& positions : group) {
            std::ranges::sort(positions);
            positions.erase(std::unique(positions.begin(), positions.end()), positions.end());
        }
    return index.ReadCost(record, [&](const Impl::Node& node) {
        auto values = state_->Counts(node);
        const auto group = node.key.last.group_id;
        constexpr std::array columns{kDevice, kHostPending, kDisk};
        for (std::size_t tier = 0; tier < columns.size(); ++tier) {
            const auto& positions = removed[group][tier];
            const auto first = std::lower_bound(positions.begin(), positions.end(), node.first);
            const auto end = std::lower_bound(first, positions.end(), node.past_end);
            values[columns[tier]] -= static_cast<std::int32_t>(end - first);
        }
        return values;
    });
}

RecoveryIndex::RecoveryIndex(const CacheStore& store) : impl_{std::make_unique<Impl>(store)} {}
RecoveryIndex::~RecoveryIndex() = default;
RecoveryIndex::MutationBatch::MutationBatch(const RecoveryIndex& index) : index_{index} {
    ++index_.impl_->batch_depth;
}
RecoveryIndex::MutationBatch::~MutationBatch() {
    if (--index_.impl_->batch_depth == 0) index_.impl_->FlushRoutes();
}
RecoveryIndex::Residency::Residency(RecoveryIndex& index, const CacheKey& key, CacheTier tier,
                                    const CacheBlockRef* block, const std::weak_ptr<SessionCacheTag>& session,
                                    const CacheCandidateSource* candidate_source)
    : index_{&index}, key_{key}, tier_{tier} {
    index.Apply(RecoveryResidencyEvent{key, tier, true, block, session, candidate_source});
}
RecoveryIndex::Residency::Residency(Residency&& other) noexcept
    : index_{std::exchange(other.index_, nullptr)}, key_{other.key_}, tier_{other.tier_} {}
RecoveryIndex::Residency& RecoveryIndex::Residency::operator=(Residency&& other) noexcept {
    if (this != &other) {
        Reset();
        index_ = std::exchange(other.index_, nullptr);
        key_ = other.key_;
        tier_ = other.tier_;
    }
    return *this;
}
RecoveryIndex::Residency::~Residency() {
    Reset();
}
void RecoveryIndex::Residency::Reset() noexcept {
    if (index_) {
        index_->Apply(RecoveryResidencyEvent{key_, tier_, false});
        index_ = nullptr;
    }
}
RecoveryIndex::Registration::Registration(RecoveryIndex& index, const ContentHash& hash)
    : index_{&index}, hash_{hash} {}
RecoveryIndex::Registration::Registration(Registration&& other) noexcept
    : index_{std::exchange(other.index_, nullptr)}, hash_{other.hash_} {}
RecoveryIndex::Registration& RecoveryIndex::Registration::operator=(Registration&& other) noexcept {
    if (this != &other) {
        Reset();
        index_ = std::exchange(other.index_, nullptr);
        hash_ = other.hash_;
    }
    return *this;
}
RecoveryIndex::Registration::~Registration() {
    Reset();
}
void RecoveryIndex::Registration::Reset() noexcept {
    if (index_) {
        index_->Remove(hash_);
        index_ = nullptr;
    }
}
RecoveryIndex::Registration RecoveryIndex::Register(const ContentHash& hash, std::int32_t tokens) {
    ProfileSpan profile_span{"RecoveryIndex::Register"};
    auto& impl = *impl_;
    impl.FlushRoutes();
    auto record = std::make_unique<Impl::Record>(hash, tokens, impl.store.Groups().size());
    for (auto i : impl.store.MatchOrder()) {
        if (impl.store.GroupIsState(i)) {
            impl.AddRange(*record, i, 0, 1);
            continue;
        }
        const auto grain = impl.store.Geometry()[i].BlockGranularity();
        const auto window = impl.store.Groups()[i].Matcher().IsPrefixClosed()
                                ? CacheStore::BlockRange{0, tokens / grain + (tokens % grain != 0)}
                                : impl.store.SlidingWindowBlocks(static_cast<std::int32_t>(i), tokens);
        std::vector<CacheStore::BlockRange> required{impl.store.SinkBlocksBelow(static_cast<std::int32_t>(i), window),
                                                     window};
        const auto tail = tokens % impl.store.PrefixGranularity();
        if (tail > 0) {
            const auto base = (tokens - tail) / grain;
            required.push_back({base + impl.store.FirstTailBlockNeeded(static_cast<std::int32_t>(i), tail),
                                base + impl.store.TailBlocksFor(static_cast<std::int32_t>(i), tail)});
        }
        std::ranges::sort(required, {}, &CacheStore::BlockRange::first);
        std::int32_t first = 0, end = 0;
        for (auto range : required) {
            if (range.first >= range.past_end) continue;
            if (range.first > end) {
                impl.AddRange(*record, i, first, end);
                first = range.first;
            }
            end = std::max(end, range.past_end);
        }
        impl.AddRange(*record, i, first, end);
    }
    for (const auto& group : record->roots)
        for (const auto& root : group) root->watchers.push_back(record.get());
    impl.Refresh(*record);
    const auto [it, inserted] = impl.records.emplace(hash, std::move(record));
    FatalCheck(inserted, "one recovery registration per checkpoint");
    impl.AdvanceEpoch();
    return Registration{*this, hash};
}
void RecoveryIndex::Remove(const ContentHash& hash) noexcept {
    ProfileSpan profile_span{"RecoveryIndex::Remove"};
    impl_->FlushRoutes();
    const auto& entry = impl_->records.at(hash)->entry;
    impl_->Count(entry, false);
    impl_->records.erase(hash);
    impl_->AdvanceEpoch();
}
void RecoveryIndex::Apply(const RecoveryResidencyEvent& event) {
    ProfileSpan profile_span{"RecoveryIndex::Residency"};
    impl_->Set(event.key, PhysicalColumn(event.tier), event.present);
    if (event.tier == CacheTier::kDevice) impl_->TrackDevicePage(event);
    if (event.tier != CacheTier::kDisk) {
        auto& catalogue = *impl_->candidate_catalogues[static_cast<std::size_t>(event.tier)];
        if (event.present && event.candidate_source)
            catalogue.Add(*event.candidate_source);
        else if (!event.present)
            catalogue.Erase(event.key);
    }
}
void RecoveryIndex::Apply(const RecoveryPromiseEvent& event) {
    ProfileSpan profile_span{"RecoveryIndex::Promise"};
    impl_->Set(event.key, kHostPending, event.reserved);
}
const RecoveryIndex::Entry& RecoveryIndex::At(const ContentHash& hash) const {
    impl_->FlushRoutes();
    return impl_->records.at(hash)->entry;
}
bool RecoveryIndex::HasLeaf(const CacheKey& key) const {
    return impl_->ranges.Find({key, 0}) != nullptr;
}

std::vector<RecoveryIndex::Leaf> RecoveryIndex::Leaves() const {
    std::vector<Leaf> result;
    result.reserve(impl_->leaves.size());
    for (const auto* node : impl_->leaves) result.push_back({node->key.last, node->previous});
    return result;
}
std::shared_ptr<const RecoveryLayout> RecoveryIndex::Layout(std::span<const Leaf> publication_leaves) const {
    struct KeyOfLeaf {
        const CacheKey& operator()(const Leaf* leaf) const { return leaf->key; }
    };
    FlatPointerIndex<const Leaf*, CacheKey, KeyOfLeaf, CacheKeyHash> seen{nullptr};
    std::vector<Leaf> leaves;
    for (const auto& leaf : publication_leaves) {
        if (HasLeaf(leaf.key) || !seen.FindOrInsert(leaf.key, [&] { return &leaf; }).second) continue;
        if (leaves.empty()) {
            leaves.reserve(impl_->leaves.size() + publication_leaves.size());
            for (const auto* node : impl_->leaves) leaves.push_back({node->key.last, node->previous});
        }
        leaves.push_back(leaf);
    }
    if (leaves.empty()) {
        const auto& layout = impl_->layout;
        // Amortize compaction over retired keys. Empty registries release all
        // coordinates; retained snapshots continue to own their old layout.
        if (!layout || (layout->LiveSize() == 0 && layout->Size() != 0) ||
            (layout->Size() - layout->LiveSize() > std::max(std::size_t{1024}, layout->LiveSize())))
            impl_->layout = std::make_shared<RecoveryLayout>(Leaves());
        return impl_->layout;
    }
    // Preview-only leaves must never enter the cached layout.
    return std::make_shared<RecoveryLayout>(std::move(leaves));
}
GdsCandidateCatalogue& RecoveryIndex::CandidateCatalogue(CacheTier tier) const {
    if (tier == CacheTier::kDisk)
        throw std::invalid_argument("Disk is a recovery source, not a candidate pressure tier");
    const auto t = static_cast<std::size_t>(tier);
    auto& catalogue = *impl_->candidate_catalogues[t];
    if (!impl_->candidate_bootstrapped[t]) {
        const auto* pool = tier == CacheTier::kDevice ? &impl_->store.DevicePool() : impl_->store.HostPool();
        if (pool) {
            std::size_t entries = 0;
            for (const auto& group : impl_->store.Groups()) entries += group.Index().NumEntries(*pool);
            if (entries != catalogue.Size())
                for (const auto& group : impl_->store.Groups())
                    group.Index().VisitCandidateSources(*pool, [&](const auto& source) { catalogue.Add(source); });
        }
        impl_->candidate_bootstrapped[t] = true;
    }
    catalogue.Bind(Layout({}));
    return catalogue;
}

std::span<const CacheBlockRef* const> RecoveryIndex::IndexedDevicePages() const {
    auto& impl = *impl_;
    const auto& pool = impl.store.DevicePool();
    const auto& groups = impl.store.Groups();
    const auto layout = Layout({});
    for (const auto& group : groups)
        if (group.Index().HasDemotedEntries(pool)) return {};
    if (!impl.device_registry_initialized) {
        std::size_t entries = 0;
        for (const auto& group : groups) entries += group.Index().NumEntries(pool);
        // RecoveryIndex can also be constructed against an already populated
        // store. Seed those pre-existing residencies once, on the first read.
        if (impl.device_entries.size() != entries)
            for (const auto& group : groups)
                group.Index().VisitIndexedBlocks(
                    pool, [&](const CacheKey& key, const CacheBlockRef& ref, const SessionCacheOwner& session) {
                        if (!impl.device_entries.contains(key))
                            impl.TrackDevicePage({key, CacheTier::kDevice, true, &ref, session});
                    });
        impl.device_registry_initialized = true;
    }
    // Initial construction, snapshot replacement and amortized compaction
    // rebase coordinates once. Ordinary registration and residency changes
    // have already updated just their positions.
    if (impl.device_layout.lock() != layout) {
        ProfileSpan profile_span{"RecoveryIndex::DevicePageRebase"};
        impl.device_pages.assign(layout->Size(), nullptr);
        impl.device_groups.resize(layout->Size());
        impl.unplaced_device_pages = 0;
        for (const auto& [key, entry] : impl.device_entries) {
            if (const auto pos = layout->Position(key)) {
                impl.device_pages[*pos] = entry.block;
                impl.device_groups[*pos] = key.group_id;
            } else {
                ++impl.unplaced_device_pages;
            }
        }
        impl.device_layout = layout;
    }
    // An orphan remains in the persistent registry. Repeated reads do not
    // rescan the prefix index while waiting for its recovery registration.
    if (impl.unplaced_device_pages != 0) return {};
    // Sharing may clear a session tag. A stale demotion only forces the
    // general walk. New entries always advance the membership version.
    for (const auto& entry : impl.device_session_counts)
        if (const auto session = entry.first.lock(); session && session->demoted) return {};
    return impl.device_pages;
}

std::span<const std::uint32_t> RecoveryIndex::IndexedDeviceGroups() const {
    if (IndexedDevicePages().empty()) return {};
    return impl_->device_groups;
}

void RecoveryIndex::VisitDeviceMirrors(const std::function<bool(const CacheKey&)>& visit) const {
    for (const auto* leaf : impl_->mirrors)
        if (!visit(leaf->key.last)) break;
}

std::optional<std::vector<CacheKey>> RecoveryIndex::HostDependenciesForMigration(std::span<const CacheKey> keys) const {
    impl_->FlushRoutes();
    impl_->AdvanceEpoch();
    const auto epoch = impl_->epoch;
    // Stamp each shared ancestor and affected point once, in increasing range
    // height, exactly as Changed does: no visited set and no allocation.
    std::array<std::vector<Impl::Node*>, 32> levels;
    std::vector<Impl::Record*> affected;
    for (const auto& key : keys) {
        auto* leaf = impl_->ranges.Find({key, 0});
        if (!leaf) return std::nullopt;
        levels[0].push_back(leaf);
    }
    for (auto& level : levels) {
        for (auto* node : level) {
            for (auto* record : node->watchers) {
                if (record->visited == epoch) continue;
                record->visited = epoch;
                affected.push_back(record);
            }
            for (auto* parent : node->parents) {
                if (parent->visited == epoch) continue;
                parent->visited = epoch;
                levels[parent->key.level].push_back(parent);
            }
        }
    }
    impl_->AdvanceEpoch();
    const auto collect_epoch = impl_->epoch;
    std::vector<CacheKey> kept;
    const auto collect = [&](auto&& self, Impl::Node& node) -> void {
        if (node.counts[kDevice] == node.past_end - node.first || node.visited == collect_epoch) return;
        node.visited = collect_epoch;
        if (node.left) {
            self(self, *node.left);
            self(self, *node.right);
        } else {
            kept.push_back(node.key.last);
        }
    };
    for (const auto* point : affected) {
        if (!point->entry.Available()) continue;
        if (point->tokens % impl_->store.PrefixGranularity() != 0) return std::nullopt;
        for (const auto& group : point->roots)
            for (const auto& root : group) collect(collect, *root);
    }
    return kept;
}

RecoveryIndex::Stats RecoveryIndex::GetStats() const {
    impl_->FlushRoutes();
    return {impl_->records.size(),   impl_->ranges.size(),    impl_->leaves.size(),
            impl_->route_updates,    impl_->range_visits,     impl_->ready,
            impl_->device_ready,     impl_->pending,          impl_->broken,
            impl_->disk_recoverable, impl_->disk_route_losses};
}
}  // namespace tokenspeed
