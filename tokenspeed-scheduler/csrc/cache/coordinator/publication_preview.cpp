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

#include "cache/coordinator/publication_preview.h"

#include <algorithm>
#include <limits>
#include <tuple>
#include <unordered_map>

#include "cache/coordinator/gds_coordinate_order.h"
#include "cache/coordinator/recovery_route.h"
#include "cache/prefix/flat_pointer_index.h"
#include "cache/prefix/prefix_hasher.h"

namespace tokenspeed {
namespace {
struct KeyOf {
    const CacheKey& operator()(const CacheKey* key) const { return *key; }
};
using PreviewKeys = FlatPointerIndex<const CacheKey*, CacheKey, KeyOf, CacheKeyHash>;

void DeduplicateLocations(std::vector<std::pair<CacheTier, CacheBlockLocation>>& locations) {
    const auto order = [](const auto& entry) {
        const auto& [tier, slot] = entry;
        return std::tuple{tier, slot.lcm_block_id, slot.slot_index};
    };
    if (!std::ranges::is_sorted(locations, {}, order)) {
        SortGdsCoordinates(locations, [](const auto& entry) {
            const auto block = static_cast<std::uint32_t>(entry.second.lcm_block_id) ^ 0x80000000u;
            const auto slot = static_cast<std::uint32_t>(entry.second.slot_index) ^ 0x80000000u;
            return (std::uint64_t{block} << 32) | slot;
        });
        SortGdsCoordinates(locations, [](const auto& entry) { return static_cast<unsigned>(entry.first); });
    }
    locations.erase(std::unique(locations.begin(), locations.end()), locations.end());
}
}  // namespace

CacheKey PublicationPreview::KeyAt(std::size_t group, std::int32_t block, std::int32_t full_pages,
                                   const ContentHash& boundary) const {
    if (store_.GroupIsState(group)) return {.group_id = static_cast<std::uint32_t>(group), .content_hash = boundary};
    const auto per_page = store_.BlocksPerBoundary(static_cast<std::int32_t>(group));
    const auto p = block / per_page;
    return {.group_id = static_cast<std::uint32_t>(group),
            .content_hash = p < full_pages ? hashes_[p] : boundary,
            .page_offset = block % per_page};
}

PublicationPreview::PublicationPreview(const CacheStore& store, std::span<const GroupDemand> demands,
                                       const CheckpointPublication& publication)
    : store_{store} {
    hashes_.reserve(publication.prefix_hashes.size());
    for (const auto& hash : publication.prefix_hashes) hashes_.emplace_back(hash);
    const auto page = store.PrefixGranularity();
    if (publication.state_checkpoint_pages > 0)
        points_.push_back({hashes_[publication.state_checkpoint_pages - 1],
                           CheckedInt32(std::int64_t{publication.state_checkpoint_pages} * page)});
    if (publication.publish_state && (!hashes_.empty() || publication.tail))
        points_.push_back(
            {publication.tail ? publication.tail->hash : hashes_.back(), CheckedInt32(publication.tokens.size())});

    const auto add = [&](const CacheKey& key, const CacheBlockRef& block) {
        if (!block) return;
        publications_.push_back({key, CacheTier::kDevice, true});
        const auto source = block->Location();
        protected_.emplace_back(CacheTier::kDevice, source);
        const auto canonical = store.Groups()[key.group_id].Index().LocationOf(store.DevicePool(), key);
        if (canonical && *canonical != source) protected_.emplace_back(CacheTier::kDevice, *canonical);
    };
    const auto full_pages = CheckedInt32(hashes_.size());
    const ContentHash end_hash =
        publication.tail ? publication.tail->hash : (hashes_.empty() ? ContentHash{} : hashes_.back());
    // A populated KV run maps directly to the owner's prefix hashes. Use its
    // slot ordinal to prove a hit before constructing any content-key index.
    std::vector<CacheStore::BlockRange> produced_runs(demands.size(), {0, 0});
    std::vector<std::size_t> group_offsets;
    group_offsets.reserve(demands.size() + 1);
    for (std::size_t g = 0; g < demands.size(); ++g) {
        group_offsets.push_back(publications_.size());
        const auto slots = demands[g].table->Blocks();
        for (const auto& range : store.CompletedSlotRanges(g, publication)) {
            const auto end = std::min<std::size_t>(slots.size(), range.blocks.past_end);
            if (end <= static_cast<std::size_t>(range.blocks.first)) continue;
            const auto reserve_range = [&](auto& values) {
                const auto required = values.size() + end - range.blocks.first;
                if (required > values.capacity())
                    values.reserve(std::max(2 * values.capacity(), required + demands.size()));
            };
            reserve_range(publications_);
            reserve_range(protected_);
            const auto start_size = publications_.size();
            for (auto b = range.blocks.first; static_cast<std::size_t>(b) < end; ++b)
                if (slots[b]) add(KeyAt(g, b, full_pages, end_hash), slots[b]);
            if (publications_.size() - start_size == end - range.blocks.first && !store.GroupIsState(g))
                produced_runs[g] = {range.blocks.first, CheckedInt32(end)};
        }
        if (store.GroupIsState(g) && publication.state_checkpoint_pages > 0 &&
            g < publication.state_checkpoint_blocks.size())
            add({.group_id = static_cast<std::uint32_t>(g),
                 .content_hash = hashes_[publication.state_checkpoint_pages - 1]},
                publication.state_checkpoint_blocks[g]);
    }
    if (points_.empty()) {
        DeduplicateLocations(protected_);
        return;
    }

    // Handles point into the finished publication vector and live only for this preview.
    group_offsets.push_back(publications_.size());
    std::vector<PreviewKeys> produced(demands.size(), PreviewKeys{nullptr});
    const auto was_produced = [&](std::size_t group, std::int32_t block, const CacheKey& key) {
        if (group >= demands.size()) return false;
        const auto run = produced_runs[group];
        if (block >= run.first && block < run.past_end) return true;
        if (group_offsets[group] == group_offsets[group + 1]) return false;
        auto& index = produced[group];
        if (index.empty()) {
            for (auto i = group_offsets[group]; i < group_offsets[group + 1]; ++i) {
                const auto& id = publications_[i].key;
                index.FindOrInsert(id, [&] { return &id; });
            }
        }
        return index.contains(key);
    };

    for (const auto& point : points_) {
        if (routes_.contains(point.hash)) continue;
        const auto saved_protected = protected_.size();
        std::int64_t required_blocks = 0;
        VisitRecoveryWindows(store_, point.tokens, true, [&](auto, auto window, auto, bool) {
            required_blocks += static_cast<std::int64_t>(window.past_end) - window.first;
            return true;
        });
        const double host_read_cost = store_.UsesGds() && store_.HostPool() && required_blocks > 0
                                          ? store_.EvictionConfig().prefill_cost->Between(0, point.tokens) /
                                                *store_.EvictionConfig().host_cost_divisor / required_blocks
                                          : 0;
        RecoveryIndex::Entry entry{.ready = true, .device_ready = true};
        if (store_.UsesGds()) entry.load_read_cost = 0;
        const bool complete = VisitRecoveryWindows(store, point.tokens, true, [&](auto group, auto window, auto, bool) {
            const auto& index = store.Groups()[group].Index();
            std::optional<CacheTier> previous_tier;
            for (auto b = window.first; b < window.past_end; ++b) {
                const auto key = KeyAt(group, b, point.tokens / page, point.hash);
                auto tier = CacheTier::kDevice;
                // Producer slots and their canonical copies are already protected.
                if (!was_produced(group, b, key)) {
                    auto location = index.LocationOf(store.DevicePool(), key);
                    if (!location && store.HostPool()) {
                        location = index.LocationOf(*store.HostPool(), key);
                        tier = CacheTier::kHost;
                    }
                    if (!location) return false;
                    protected_.emplace_back(tier, *location);
                    if (tier == CacheTier::kHost) entry.device_ready = false;
                }
                if (tier == CacheTier::kHost && store_.UsesGds()) {
                    const auto host_cost = host_read_cost;
                    entry.host_read_cost += host_cost;
                    const bool disk = store_.DiskPool() && index.Contains(*store_.DiskPool(), key);
                    entry.load_read_cost +=
                        disk ? std::min(host_cost, store_.EvictionConfig().disk_block_costs.at(group)) : host_cost;
                }
                auto& paths = tier == CacheTier::kDevice ? entry.device_paths : entry.host_paths;
                if (previous_tier == tier)
                    paths.back().last = key;
                else
                    paths.push_back({key, key});
                previous_tier = tier;
            }
            return true;
        });
        if (complete) {
            routes_.emplace(point.hash, std::move(entry));
        } else {
            // A missing group invalidates the entire point, including earlier windows.
            protected_.resize(saved_protected);
        }
    }
    DeduplicateLocations(protected_);
    std::erase_if(points_, [&](const auto& point) { return !routes_.contains(point.hash); });
    if (points_.size() == 2 && points_.front().hash == points_.back().hash) points_.pop_back();
    if (!points_.empty()) tokens_.assign(publication.tokens.begin(), publication.tokens.end());
}

std::size_t PublicationPreview::NumProtectedHostLocations() const {
    const auto host =
        std::ranges::partition_point(protected_, [](const auto& entry) { return entry.first == CacheTier::kDevice; });
    return protected_.end() - host;
}

std::vector<RecoveryIndex::Leaf> PublicationPreview::Leaves() const {
    std::vector<RecoveryIndex::Leaf> leaves;
    for (const auto& point : points_) {
        const auto pages = point.tokens / store_.PrefixGranularity();
        VisitRecoveryWindows(store_, point.tokens, true, [&](auto group, auto window, auto, bool state) {
            for (auto b = window.first; b < window.past_end; ++b) {
                auto key = KeyAt(group, b, pages, point.hash);
                if (store_.RecoveryDependencies().HasLeaf(key)) continue;
                if (leaves.empty()) leaves.reserve(window.past_end - b + store_.Groups().size());
                leaves.push_back({std::move(key), !state && b > 0
                                                      ? std::optional{KeyAt(group, b - 1, pages, point.hash)}
                                                      : std::nullopt});
            }
            return true;
        });
    }
    if (routes_.size() > 1) {
        // The endpoint and intermediate checkpoint may introduce the same history.
        // Handles point into the compacted prefix, which never moves again.
        PreviewKeys seen{nullptr};
        std::size_t kept = 0;
        for (auto& leaf : leaves) {
            seen.FindOrInsert(leaf.key, [&] {
                auto& slot = leaves[kept++];
                if (&slot != &leaf) slot = std::move(leaf);
                return &slot.key;
            });
        }
        leaves.resize(kept);
    }
    return leaves;
}

std::vector<CheckpointTree::RecoveryPoint> PublicationPreview::Points(const CacheStore& store) const {
    auto result = store.Checkpoints().RecoveryPoints();
    if (points_.empty()) return result;
    const auto resident = result.size();
    std::unordered_map<ContentHash, std::int32_t> lengths;
    lengths.reserve(resident + points_.size());
    for (const auto& point : result) lengths.emplace(point.hash, point.tokens);
    auto sequence = result.empty() ? std::uint64_t{0} : result.back().sequence;
    const auto identity = [&](std::int32_t tokens) {
        const auto full = tokens / store.PrefixGranularity();
        const auto tail = tokens % store.PrefixGranularity();
        const auto prior = full > 0 ? hashes_[full - 1] : ContentHash{};
        return tail ? HashPrefixPage(std::span{tokens_}.subspan(tokens - tail, tail), prior) : prior;
    };
    for (const auto& preview : points_) {
        if (lengths.contains(preview.hash)) continue;
        FatalCheck(sequence < std::numeric_limits<std::uint64_t>::max(), "publication sequence overflow");
        CheckpointTree::RecoveryPoint added{preview.hash,
                                            std::nullopt,
                                            preview.tokens,
                                            store.Checkpoints().Watermark(),
                                            store.Checkpoints().HostWatermark(),
                                            true,
                                            ++sequence};
        std::int32_t parent_tokens = 0;
        for (const auto& point : result)
            if (point.tokens < added.tokens && point.tokens > parent_tokens && identity(point.tokens) == point.hash) {
                added.parent = point.hash;
                parent_tokens = point.tokens;
            }
        for (auto& point : std::span{result}.first(resident)) {
            if (point.tokens <= added.tokens ||
                store.Checkpoints().PrefixIdentityAt(point.hash, added.tokens) != added.hash)
                continue;
            const auto parent = point.parent ? lengths.find(*point.parent) : lengths.end();
            if (parent == lengths.end() || parent->second < added.tokens) point.parent = added.hash;
        }
        lengths.emplace(added.hash, added.tokens);
        result.push_back(std::move(added));
    }
    return result;
}

const RecoveryIndex::Entry& PublicationPreview::At(const ContentHash& hash, const RecoveryIndex::View& view) const {
    const auto found = routes_.find(hash);
    return found == routes_.end() ? view.At(hash) : found->second;
}

RecoveryIndex::Entry PublicationPreview::Resolve(const ContentHash& hash, const RecoveryIndex::View& view,
                                                 bool allow_device_copy) const {
    if (auto found = routes_.find(hash); found != routes_.end()) return found->second;
    return view.Resolve(hash, allow_device_copy);
}
}  // namespace tokenspeed
