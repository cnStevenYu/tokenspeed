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
#include "cache/coordinator/gds_source_index.h"
#include "cache/coordinator/gds_candidate_index.h"

#include "cache/prefix/flat_pointer_index.h"

#include "core/profile_span.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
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
#include "cache/coordinator/gds_source_index.h"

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
    struct CoverageContribution {
        GdsCoverageRecord value;
        std::uint64_t generation{};
        std::unique_ptr<CoverageContribution> next;
        explicit CoverageContribution(std::size_t owner) : value{owner, {}, false} {}
    };
    struct RetiredCoverage {
        std::unique_ptr<CoverageContribution> head;
        void Push(std::unique_ptr<CoverageContribution> value) noexcept {
            value->next = std::move(head);
            head = std::move(value);
        }
        std::unique_ptr<CoverageContribution> Pop() noexcept {
            auto value = std::move(head);
            if (value) head = std::move(value->next);
            return value;
        }
        ~RetiredCoverage() {
            while (Pop()) {
            }
        }
    };
    struct Record {
        Impl& owner;
        ContentHash hash;
        std::int32_t tokens;
        std::unique_ptr<CoverageContribution> coverage;
        std::vector<std::vector<std::shared_ptr<Node>>> roots;
        Entry entry;
        std::int64_t required_blocks{0};
        std::uint64_t load_revision{};
        bool load_dirty{};
        std::weak_ptr<const RecoveryLayout> source_layout;
        std::vector<std::vector<RecoveryInterval>> source_paths;
        struct CostMemo {
            std::vector<std::uint64_t> key;
            std::optional<double> cost;
            bool valid{};
        };
        std::array<CostMemo, 4> costs;
        struct RankMemo {
            std::optional<RankInput> input;
            RankValue value{};
        };
        std::array<RankMemo, 4> ranks;
        std::weak_ptr<const RecoveryLayout> relief_layout;
        std::vector<std::uint64_t> relief_key;
        std::optional<DeviceRelief> relief;
        bool counted{false};
        bool queued{false};
        std::uint64_t visited{0};
        Record(Impl& owner, ContentHash hash, std::int32_t tokens, std::size_t groups)
            : owner{owner},
              hash{hash},
              tokens{tokens},
              coverage{std::make_unique<CoverageContribution>(owner.AcquireCoverageOwner())},
              roots(groups) {}
        ~Record() {
            // An index that never borrowed coverage has no contribution to retire.
            // A coordinate rebase also discards contributions from older generations.
            if (coverage->generation != 0 && coverage->generation == owner.coverage_generation &&
                coverage->value.paths && (!(*coverage->value.paths)[0].empty() || !(*coverage->value.paths)[1].empty()))
                owner.retired_coverage.Push(std::move(coverage));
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
    struct CopyIntent {
        std::optional<std::list<CacheKey>::iterator> queued;
        bool submitted{};
        bool needs_copy{true};
    };
    std::list<CacheKey> pending_copies;
    std::unordered_map<CacheKey, CopyIntent, CacheKeyHash> copy_intents;
    void QueueCopy(const CacheKey& key, CopyIntent& intent) {
        if (intent.queued || intent.submitted) return;
        pending_copies.push_back(key);
        intent.queued = std::prev(pending_copies.end());
    }
    void CopyResidency(const RecoveryResidencyEvent& event) {
        const auto found = copy_intents.find(event.key);
        if (found == copy_intents.end()) return;
        auto& intent = found->second;
        if ((event.tier == CacheTier::kDevice && !event.present) || (event.tier == CacheTier::kHost && event.present)) {
            if (intent.queued) {
                pending_copies.erase(*intent.queued);
                intent.queued.reset();
            }
            if (event.tier == CacheTier::kDevice)
                copy_intents.erase(found);
            else {
                intent.submitted = false;
                intent.needs_copy = false;
            }
        } else if (event.tier == CacheTier::kHost && !event.present) {
            // Host pressure can evict another optional copy while making this
            // one. Record the debt, but retry only on renewed publication;
            // immediate requeue would keep an idle scheduler copying forever.
            intent.needs_copy = true;
        }
    }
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
    void AppendLayoutLeaf(const Leaf& leaf) {
        if (!layout) return;
        if (layout.use_count() != 1) {
            layout.reset();
            return;
        }
        const auto pos = layout->Append(leaf);
        if (CoverageCurrent()) coverage_updates.Extend(layout->Size());
        for (auto& catalogue : candidate_catalogues) catalogue->Map(leaf.key, pos, layout->Size(), layout.get());
    }
    void RetireLayoutLeaf(const CacheKey& key) {
        if (!layout) return;
        if (layout.use_count() != 1) {
            layout.reset();
            return;
        }
        layout->Retire(key);
        for (auto& catalogue : candidate_catalogues) catalogue->Map(key, std::nullopt, layout->Size(), layout.get());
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
    std::weak_ptr<const RecoveryLayout> source_layout;
    GdsSourceIndex source_index;
    std::uint64_t source_revision{};
    std::uint64_t NextSourceRevision() {
        FatalCheck(source_revision != std::numeric_limits<std::uint64_t>::max(), "source revisions cannot overflow");
        return ++source_revision;
    }
    std::vector<CacheKey> source_dirty;
    static std::uint8_t SourceMask(const Node& leaf, const Counts& values) {
        return static_cast<std::uint8_t>((values[kDevice] ? 1 : 0) | (values[kHost] ? 2 : 0) | (values[kDisk] ? 4 : 0) |
                                         (leaf.pending ? 8 : 0));
    }
    GdsSourceIndex Sources(const std::shared_ptr<const RecoveryLayout>& current) {
        std::vector<GdsSourceIndex::Update> changes;
        if (source_layout.lock() != current) {
            source_index = {};
            source_index.Extend(current->Size());
            changes.reserve(current->Size());
            for (std::size_t pos = 0; pos < current->Size(); ++pos) {
                const auto* leaf = ranges.Find({current->KeyAt(pos), 0});
                changes.push_back({pos, leaf ? SourceMask(*leaf, leaf->counts) : std::uint8_t{0}});
            }
            source_layout = current;
        } else {
            source_index.Extend(current->Size());
            changes.reserve(source_dirty.size());
            for (const auto& key : source_dirty)
                if (const auto pos = current->Position(key)) {
                    const auto* leaf = ranges.Find({key, 0});
                    changes.push_back({*pos, leaf ? SourceMask(*leaf, leaf->counts) : std::uint8_t{0}});
                }
        }
        source_dirty.clear();
        if (!changes.empty()) source_index.Set(std::move(changes), NextSourceRevision());
        return source_index;
    }
    const std::vector<std::vector<RecoveryInterval>>& SourcePaths(
        Record& record, const std::shared_ptr<const RecoveryLayout>& current) {
        if (record.source_layout.lock() == current) return record.source_paths;
        for (auto& memo : record.costs) memo.valid = false;
        record.source_paths.clear();
        record.source_paths.resize(record.roots.size());
        for (std::size_t group = 0; group < record.roots.size(); ++group) {
            std::vector<Path> paths;
            for (const auto& root : record.roots[group]) {
                const auto* first = root.get();
                while (first->left) first = first->left.get();
                paths.push_back({first->key.last, root->key.last});
            }
            record.source_paths[group] = current->Intervals(paths);
        }
        record.source_layout = current;
        return record.source_paths;
    }
    std::weak_ptr<const RecoveryLayout> coverage_layout;
    GdsCoverageUpdates coverage_updates;
    RetiredCoverage retired_coverage;
    std::size_t next_coverage_owner{1};
    std::uint64_t coverage_generation{};
    std::uint64_t coverage_rebases{};
    std::unordered_map<ContentHash, std::unique_ptr<Record>> records;
    std::size_t AcquireCoverageOwner() {
        FatalCheck(next_coverage_owner < std::numeric_limits<std::size_t>::max(), "coverage owner ids cannot overflow");
        return next_coverage_owner++;
    }
    bool CoverageCurrent() const { return layout && coverage_layout.lock() == layout; }
    template <typename Visit>
    static void CoverageDifference(std::span<const RecoveryInterval> before, std::span<const RecoveryInterval> after,
                                   Visit visit) {
        std::size_t next = 0;
        for (auto [first, end] : before) {
            while (next < after.size() && after[next].past_end <= first) ++next;
            for (auto i = next; i < after.size() && after[i].first < end; ++i) {
                if (first < after[i].first) visit(RecoveryInterval{first, after[i].first});
                first = std::max(first, after[i].past_end);
                if (first >= end) break;
            }
            if (first < end) visit(RecoveryInterval{first, end});
        }
    }
    void UpdateCoverage(Record& record) {
        if (!CoverageCurrent()) return;
        auto& contribution = *record.coverage;
        GdsCoveragePaths paths;
        const bool active = record.entry.Available();
        if (active) {
            paths[0] = layout->Intervals(record.entry.device_paths);
            paths[1] = layout->Intervals(record.entry.host_paths);
        }
        const GdsCoveragePaths empty;
        const auto& before = contribution.generation == coverage_generation && contribution.value.paths
                                 ? *contribution.value.paths
                                 : empty;
        if (before == paths && contribution.generation == coverage_generation) {
            contribution.value.active = active;
            return;
        }
        for (std::size_t t = 0; t < 2; ++t) {
            CoverageDifference(before[t], paths[t],
                               [&](auto range) { coverage_updates.Adjust(t, range, contribution.value.owner, -1); });
            CoverageDifference(paths[t], before[t],
                               [&](auto range) { coverage_updates.Adjust(t, range, contribution.value.owner, 1); });
        }
        contribution.value.paths = std::make_shared<const GdsCoveragePaths>(std::move(paths));
        contribution.value.active = active;
        contribution.generation = coverage_generation;
    }
    void PrepareCoverage(const std::shared_ptr<const RecoveryLayout>& current) {
        if (coverage_layout.lock() != current) {
            ++coverage_rebases;
            FatalCheck(++coverage_generation != 0, "coverage generation cannot overflow");
            coverage_updates.Reset(current->Size());
            while (retired_coverage.Pop()) {
            }
            coverage_layout = current;
            for (auto& [hash, record] : records) UpdateCoverage(*record);
            return;
        }
        while (auto retired = retired_coverage.Pop()) {
            if (retired->generation != coverage_generation || !retired->value.paths) continue;
            for (std::size_t t = 0; t < 2; ++t)
                for (auto range : (*retired->value.paths)[t])
                    coverage_updates.Adjust(t, range, retired->value.owner, -1);
        }
    }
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
            source_dirty.push_back(node->key.last);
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

    template <typename ReadCounts>
    static bool DeviceComplete(const Record& record, const ReadCounts& counts) {
        for (const auto& group : record.roots)
            for (const auto& root : group)
                if (counts(*root)[kDevice] != root->past_end - root->first) return false;
        return true;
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
        if (record.entry.device_ready &&
            DeviceComplete(record, [](const Node& node) -> const Counts& { return node.counts; })) {
            Count(record.entry, true);
            return;
        }
        record.entry = Resolve(
            record, false,
            [&](const Node& node, auto first, auto end, auto column, bool) {
                return Missing(node, first, end, column);
            },
            [](const Node& node) -> const Counts& { return node.counts; }, &record);
        Count(record.entry, true);
        record.counted = true;
        UpdateCoverage(record);
    }

    void FlushRoutes() {
        for (Record* record : queued) {
            Refresh(*record);
            record->queued = false;
        }
        queued.clear();
        coverage_updates.Publish();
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
        source_dirty.push_back(leaf.key.last);
        const bool disk_loss = column == kDisk && !present;
        // One event visits each shared ancestor and affected point once, in
        // increasing range height. No work depends on unrelated checkpoints.
        AdvanceEpoch();
        std::array<std::vector<Node*>, 32> levels;
        std::vector<Record*> dirty;
        levels[0].push_back(&leaf);
        leaf.visited = epoch;
        const auto load_revision = NextSourceRevision();
        for (auto& level : levels) {
            for (Node* node : level) {
                if (node->left)
                    for (std::size_t i = 0; i < node->counts.size(); ++i)
                        node->counts[i] = node->left->counts[i] + node->right->counts[i];
                for (Record* record : node->watchers) {
                    if (record->visited == epoch) continue;
                    record->visited = epoch;
                    // Coalesce committed source changes until the next memo read.
                    if (!record->load_dirty) {
                        record->load_dirty = true;
                        record->load_revision = load_revision;
                    }
                    if (record->queued) continue;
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

    void Set(const CacheKey& key, std::size_t column, bool present) {
        auto* leaf = ranges.Find({key, 0});
        if (!leaf) return;
        // Attribute Disk loss against the immediately preceding resident state.
        if (column == kDisk && !present && !queued.empty()) FlushRoutes();
        const auto previous = leaf->counts;
        const auto previous_pending = leaf->pending;
        if (column == kHostPending)
            leaf->pending = present;
        else
            leaf->counts[column] = present;
        UpdateUnions(leaf->counts, leaf->pending);
        if (leaf->pending != previous_pending) source_dirty.push_back(key);
        if (leaf->counts != previous || leaf->pending != previous_pending) {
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
    // Numeric override pages stay owned by this view, including cloned views.
    class CountSlots {
        static constexpr std::size_t page_size = 64;
        struct Page {
            std::uint64_t present{};
            std::array<tokenspeed::Counts, page_size> values{};
        };

    public:
        CountSlots() = default;
        CountSlots(const CountSlots& other) {
            pages_.resize(other.pages_.size());
            for (std::size_t i = 0; i < pages_.size(); ++i)
                if (other.pages_[i]) {
                    pages_[i] = static_cast<Page*>(storage_.allocate(sizeof(Page), alignof(Page)));
                    std::construct_at(pages_[i], *other.pages_[i]);
                }
        }
        const tokenspeed::Counts* Find(std::size_t slot) const {
            const auto page = slot / page_size, offset = slot % page_size;
            if (page >= pages_.size() || !pages_[page] || !(pages_[page]->present & (std::uint64_t{1} << offset)))
                return nullptr;
            return &pages_[page]->values[offset];
        }
        tokenspeed::Counts& Acquire(std::size_t slot, const tokenspeed::Counts& value) {
            const auto page = slot / page_size, offset = slot % page_size;
            if (page >= pages_.size()) pages_.resize(page + 1);
            if (!pages_[page]) {
                pages_[page] = static_cast<Page*>(storage_.allocate(sizeof(Page), alignof(Page)));
                std::construct_at(pages_[page]);
            }
            auto& data = *pages_[page];
            const auto bit = std::uint64_t{1} << offset;
            if (!(data.present & bit)) {
                data.values[offset] = value;
                data.present |= bit;
            }
            return data.values[offset];
        }
        void Erase(std::size_t slot) {
            const auto page = slot / page_size, offset = slot % page_size;
            if (page < pages_.size() && pages_[page]) pages_[page]->present &= ~(std::uint64_t{1} << offset);
        }

    private:
        std::pmr::monotonic_buffer_resource storage_;
        std::deque<Page*> pages_;
    };
    std::optional<GdsSourceIndex> sources;
    std::weak_ptr<const RecoveryLayout> source_layout;
    std::uint64_t source_base_revision{};
    std::vector<CacheKey> source_leaves;
    std::vector<CacheKey> source_dirty;
    CountSlots counts;
    std::unordered_map<ContentHash, Entry> routes;
    std::unordered_map<ContentHash, std::uint64_t> load_revisions;
    struct RouteDescriptor {
        std::weak_ptr<const RecoveryLayout> layout;
        std::shared_ptr<const GdsCoveragePaths> paths;
    };
    std::unordered_map<ContentHash, RouteDescriptor> descriptors;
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
    struct LoadUndo {
        ContentHash hash;
        std::optional<std::uint64_t> previous;
    };
    enum class UndoKind : std::uint8_t { kCount, kRoute, kLoad };
    std::vector<LoadUndo> load_undo;
    std::vector<UndoKind> undo;
    std::vector<CountUndo> count_undo;
    std::vector<RouteUndo> route_undo;
    std::vector<std::size_t> transactions;

    explicit State(Impl& index) : index{&index} {}
    State(const State& other)
        : index{other.index},
          counts{other.counts},
          sources{other.sources},
          source_layout{other.source_layout},
          source_base_revision{other.source_base_revision},
          source_leaves{other.source_leaves},
          source_dirty{other.source_dirty},
          routes{other.routes},
          load_revisions{other.load_revisions} {}

    tokenspeed::Counts& AcquireCounts(const Impl::Node& node, const tokenspeed::Counts& default_value) {
        return counts.Acquire(node.slot, default_value);
    }
    void RefreshRejections() {
        index->FlushRoutes();
        if (rejection_epoch == index->epoch) return;
        required_device_keys.clear();
        rejection_epoch = index->epoch;
    }
    const tokenspeed::Counts& Counts(const Impl::Node& node) const {
        const auto* found = counts.Find(node.slot);
        return found ? *found : node.counts;
    }
    void SetCounts(const Impl::Node& node, const tokenspeed::Counts& value) {
        const auto* found = counts.Find(node.slot);
        const auto& current = found ? *found : node.counts;
        if (current == value) return;
        if (!node.left) {
            source_leaves.push_back(node.key.last);
            source_dirty.push_back(node.key.last);
        }
        if (!transactions.empty()) {
            count_undo.push_back(CountUndo{&node, found ? std::optional{current} : std::nullopt});
            undo.push_back(UndoKind::kCount);
        }
        AcquireCounts(node, node.counts) = value;
    }
    void Reserve(std::size_t) { routes.reserve(routes.size() + 64); }
    void SetLoadRevision(const ContentHash& hash, std::uint64_t value) {
        const auto previous = load_revisions.find(hash);
        if (!transactions.empty()) {
            load_undo.push_back(
                {hash, previous == load_revisions.end() ? std::nullopt : std::optional{previous->second}});
            undo.push_back(UndoKind::kLoad);
        }
        load_revisions.insert_or_assign(hash, value);
    }
    std::uint64_t LoadRevision(const Impl::Record& record) const {
        const auto found = load_revisions.find(record.hash);
        return found == load_revisions.end() ? record.load_revision : std::max(record.load_revision, found->second);
    }
    void SetRoute(const ContentHash& hash, Entry value) {
        const auto previous = routes.find(hash);
        const auto& before = previous == routes.end() ? index->records.at(hash)->entry : previous->second;
        if (before.device_paths != value.device_paths || before.host_paths != value.host_paths) descriptors.erase(hash);
        if (!transactions.empty()) {
            route_undo.push_back(
                RouteUndo{hash, previous == routes.end() ? std::nullopt : std::optional{previous->second}});
            undo.push_back(UndoKind::kRoute);
        }
        if (previous == routes.end())
            routes.emplace(hash, std::move(value));
        else
            previous->second = std::move(value);
    }
    void ClearUndo() {
        undo.clear();
        count_undo.clear();
        route_undo.clear();
        load_undo.clear();
    }
    void Rollback(std::size_t mark) {
        while (undo.size() > mark) {
            const auto change = undo.back();
            if (change == UndoKind::kCount) {
                const auto& count = count_undo.back();
                if (count.previous)
                    AcquireCounts(*count.node, count.node->counts) = *count.previous;
                else
                    counts.Erase(count.node->slot);
                if (!count.node->left) source_dirty.push_back(count.node->key.last);
                count_undo.pop_back();
            } else if (change == UndoKind::kRoute) {
                auto& route = route_undo.back();
                descriptors.erase(route.hash);
                if (route.previous)
                    routes.insert_or_assign(route.hash, std::move(*route.previous));
                else
                    routes.erase(route.hash);
                route_undo.pop_back();
            } else {
                const auto& load = load_undo.back();
                if (load.previous)
                    load_revisions.insert_or_assign(load.hash, *load.previous);
                else
                    load_revisions.erase(load.hash);
                load_undo.pop_back();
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
    if (state_->transactions.empty()) state_->ClearUndo();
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
    state_->index->AdvanceEpoch();
    const auto epoch = state_->index->epoch;
    std::array<std::vector<Impl::Node*>, 32> levels;
    std::vector<const Impl::Record*> affected;
    state_->Reserve(changes.size());
    levels[0].reserve(changes.size());
    for (const auto& change : changes) {
        auto* node = state_->index->ranges.Find({change.key, 0});
        if (!node) continue;
        auto values = state_->Counts(*node);
        if (values[PhysicalColumn(change.tier)] == change.present) continue;
        values[PhysicalColumn(change.tier)] = change.present;
        UpdateUnions(values, node->pending);
        state_->SetCounts(*node, values);
        if (node->visited != epoch) {
            node->visited = epoch;
            levels[0].push_back(node);
        }
    }
    for (auto& level : levels) {
        for (auto* node : level) {
            for (auto* record : node->watchers)
                if (record->visited != epoch) {
                    record->visited = epoch;
                    affected.push_back(record);
                }
            if (node->left) {
                const auto& left = state_->Counts(*node->left);
                const auto& right = state_->Counts(*node->right);
                tokenspeed::Counts values;
                for (std::size_t c = 0; c < values.size(); ++c) values[c] = left[c] + right[c];
                state_->SetCounts(*node, values);
            }
            for (auto* parent : node->parents)
                if (parent->visited != epoch) {
                    parent->visited = epoch;
                    levels[parent->key.level].push_back(parent);
                }
        }
    }
    const auto load_revision = affected.empty() ? 0 : state_->index->NextSourceRevision();
    std::vector<ContentHash> changed;
    for (const auto* record : affected) {
        // Projection prices can change even when selected route segments stay the same.
        state_->SetLoadRevision(record->hash, load_revision);
        // Lower-copy updates cannot change an already complete Device route.
        // Reuse its selected segments instead of running source selection again.
        if (At(record->hash).device_ready &&
            Impl::DeviceComplete(
                *record, [&](const Impl::Node& node) -> const tokenspeed::Counts& { return state_->Counts(node); }))
            continue;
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

bool RecoveryIndex::View::HasRouteOverride(const ContentHash& hash) const {
    return state_->routes.contains(hash);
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

const std::vector<std::vector<RecoveryInterval>>& RecoveryIndex::View::RequiredRanges(
    const ContentHash& hash, const std::shared_ptr<const RecoveryLayout>& layout) const {
    return state_->index->SourcePaths(*state_->index->records.at(hash), layout);
}
std::uint64_t RecoveryIndex::View::SourceVersion(const ContentHash& hash) const {
    auto& record = *state_->index->records.at(hash);
    const auto revision = state_->LoadRevision(record);
    record.load_dirty = false;
    return revision;
}
GdsSourceIndex RecoveryIndex::View::Sources(const std::shared_ptr<const RecoveryLayout>& layout) const {
    auto& state = *state_;
    state.index->FlushRoutes();
    const auto base = state.index->Sources(layout);
    const auto revision = base.Revision();
    const bool rebind =
        !state.sources || state.source_layout.lock() != layout || state.source_base_revision != revision;
    const auto& keys = rebind ? state.source_leaves : state.source_dirty;
    if (rebind) {
        state.sources = base;
        state.source_layout = layout;
        state.source_base_revision = revision;
    }
    state.sources->Extend(layout->Size());
    std::vector<GdsSourceIndex::Update> changes;
    changes.reserve(keys.size());
    for (const auto& key : keys)
        if (const auto pos = layout->Position(key)) {
            const auto* leaf = state.index->ranges.Find({key, 0});
            if (leaf) changes.push_back({*pos, Impl::SourceMask(*leaf, state.Counts(*leaf))});
        }
    if (!changes.empty()) state.sources->Set(std::move(changes), state.index->NextSourceRevision());
    state.source_dirty.clear();
    return *state.sources;
}

RecoveryIndex::RankValue RecoveryIndex::View::RankScore(const ContentHash& hash, std::size_t slot,
                                                        const RankInput& input) const {
    FatalCheck(input.blocks > 0, "a GDS rank has positive relief");
    auto& memo = state_->index->records.at(hash)->ranks.at(slot);
    if (memo.input && *memo.input == input) return memo.value;
    memo.input = input;
    memo.value = {input.ordinary, input.stamp + input.cost / input.blocks, input.fresh, input.sequence};
    return memo.value;
}

RecoveryIndex::DeviceRelief RecoveryIndex::View::DeviceBatchRelief(const ContentHash& hash,
                                                                   const std::shared_ptr<const RecoveryLayout>& layout,
                                                                   std::span<const std::uint64_t> signature,
                                                                   const std::function<DeviceRelief()>& compute) const {
    auto& record = *state_->index->records.at(hash);
    if (record.relief && record.relief_layout.lock() == layout && record.relief_key.size() == signature.size() &&
        std::equal(signature.begin(), signature.end(), record.relief_key.begin()))
        return *record.relief;
    auto result = compute();
    record.relief_layout = layout;
    record.relief_key.assign(signature.begin(), signature.end());
    record.relief = result;
    return result;
}

std::optional<double> RecoveryIndex::View::LoadCost(const ContentHash& hash,
                                                    const std::shared_ptr<const RecoveryLayout>& layout,
                                                    const GdsSourceProjection& projection) const {
    return LoadCost(hash, layout, projection, {}, 4);
}
std::optional<double> RecoveryIndex::View::LoadCost(const ContentHash& hash,
                                                    const std::shared_ptr<const RecoveryLayout>& layout,
                                                    const GdsSourceProjection& projection,
                                                    std::span<const std::uint64_t> proposal, std::size_t slot) const {
    auto& index = *state_->index;
    if (!index.store.UsesGds()) throw std::logic_error("GDS read costs require the GDS policy");
    auto& record = *index.records.at(hash);
    const auto& paths = index.SourcePaths(record, layout);
    const auto price_bits = [](double price) {
        std::uint64_t bits;
        std::memcpy(&bits, &price, sizeof(bits));
        return bits;
    };
    std::vector<std::uint64_t> memo_key(proposal.begin(), proposal.end());
    if (slot < record.costs.size()) {
        memo_key.push_back(price_bits(index.HostReadCost(record)));
        memo_key.push_back(state_->LoadRevision(record));
        record.load_dirty = false;
        for (std::size_t group = 0; group < paths.size(); ++group) {
            if (index.store.DiskPool())
                memo_key.push_back(price_bits(index.store.EvictionConfig().disk_block_costs.at(group)));
        }
        const auto& memo = record.costs[slot];
        if (memo.valid && memo.key == memo_key) return memo.cost;
    }
    const auto remember = [&](std::optional<double> value) {
        if (slot < record.costs.size()) record.costs[slot] = {std::move(memo_key), value, true};
        return value;
    };
    const auto sources = Sources(layout);
    const auto host = index.HostReadCost(record);
    double result = 0;
    for (std::size_t group = 0; group < paths.size(); ++group) {
        GdsSourceSummary values;
        for (const auto range : paths[group]) values += sources.Query(range, &projection);
        const auto disk = index.store.DiskPool() ? index.store.EvictionConfig().disk_block_costs.at(group)
                                                 : std::numeric_limits<double>::infinity();
        for (std::uint8_t mask = 0; mask < 16; ++mask) {
            const auto count = values.counts[mask];
            if (!count || (mask & 1)) continue;
            const bool memory = (mask & 10) && index.store.HostPool();
            const bool stored = (mask & 4) && index.store.DiskPool();
            if (!memory && !stored) return remember(std::nullopt);
            const auto price = memory && stored ? std::min(host, disk) : memory ? host : disk;
            result += static_cast<double>(count) * price;
        }
    }
    return remember(result);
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
            if (leaf->first < root->first || leaf->first >= root->past_end) return false;
            // The registered DAG already owns the required leaf. Match that
            // identity instead of probing checkpoint ancestry and constructing
            // the expected key for every member of a large reference batch.
            const auto* required_leaf = root.get();
            while (required_leaf->left)
                required_leaf = leaf->first < required_leaf->left->past_end ? required_leaf->left.get()
                                                                            : required_leaf->right.get();
            return required_leaf == leaf;
        });
        if (!required) continue;
        const auto& values = state_->Counts(*leaf);
        const auto tier = static_cast<std::size_t>(change.tier);
        if (values[PhysicalColumn(change.tier)] && (change.tier != CacheTier::kHost || !leaf->pending))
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
    auto record = std::make_unique<Impl::Record>(impl, hash, tokens, impl.store.Groups().size());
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
    impl_->CopyResidency(event);
    impl_->Set(event.key, PhysicalColumn(event.tier), event.present);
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

GdsCoverageSnapshot RecoveryIndex::CoverageSnapshot() const {
    impl_->FlushRoutes();
    const auto layout = Layout({});
    impl_->PrepareCoverage(layout);
    return {layout, impl_->coverage_updates.Snapshot()};
}
std::optional<GdsCoverageRecord> RecoveryIndex::CoverageRecord(const ContentHash& hash) const {
    const auto found = impl_->records.find(hash);
    if (found == impl_->records.end()) return std::nullopt;
    FatalCheck(CoverageRebases() != 0, "coverage records require a prepared snapshot");
    return found->second->coverage->value;
}
std::uint64_t RecoveryIndex::CoverageRebases() const {
    return impl_->coverage_rebases;
}

void RecoveryIndex::RequestHostCopy(const CacheKey& key) const {
    if (!impl_->store.HostPool()) return;
    const auto& index = impl_->store.Groups()[key.group_id].Index();
    if (!index.Contains(impl_->store.DevicePool(), key)) return;
    auto [found, inserted] = impl_->copy_intents.try_emplace(key);
    if (!index.Contains(*impl_->store.HostPool(), key) && (inserted || found->second.needs_copy))
        impl_->QueueCopy(key, found->second);
}
void RecoveryIndex::DeferHostCopy(const CacheKey& key) const {
    const auto found = impl_->copy_intents.find(key);
    if (found == impl_->copy_intents.end()) return;
    found->second.submitted = false;
    found->second.needs_copy = true;
}
bool RecoveryIndex::HasPendingHostCopies() const {
    return !impl_->pending_copies.empty();
}
std::vector<CacheKey> RecoveryIndex::TakePendingHostCopies(std::size_t maximum) const {
    std::vector<CacheKey> result;
    result.reserve(std::min(maximum, impl_->pending_copies.size()));
    while (result.size() < maximum && !impl_->pending_copies.empty()) {
        const auto& key = impl_->pending_copies.front();
        auto& intent = impl_->copy_intents.at(key);
        intent.queued.reset();
        intent.submitted = true;
        result.push_back(key);
        impl_->pending_copies.pop_front();
    }
    return result;
}
std::size_t RecoveryIndex::DropPendingHostCopies() const {
    const auto count = impl_->pending_copies.size();
    impl_->pending_copies.clear();
    impl_->copy_intents.clear();
    return count;
}
std::shared_ptr<const GdsCoveragePaths> RecoveryIndex::View::CoveragePaths(
    const ContentHash& hash, const std::shared_ptr<const RecoveryLayout>& layout) const {
    auto& descriptor = state_->descriptors[hash];
    if (descriptor.layout.lock() == layout && descriptor.paths) return descriptor.paths;
    const auto& route = At(hash);
    descriptor = {layout, std::make_shared<const GdsCoveragePaths>(GdsCoveragePaths{
                              layout->Intervals(route.device_paths), layout->Intervals(route.host_paths)})};
    return descriptor.paths;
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
