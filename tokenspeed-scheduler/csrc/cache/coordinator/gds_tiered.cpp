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

#include "cache/coordinator/gds_tiered.h"

#include "core/profile_span.h"

#include <array>
#include <chrono>
#include <deque>
#include <numeric>
#include <limits>
#include <ranges>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <variant>

#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/eviction_plan.h"
#include "cache/coordinator/gds_coverage.h"
#include "cache/coordinator/gds_drop_index.h"
#include "cache/coordinator/tier_eviction_planner.h"

namespace tokenspeed {
namespace {

using KeySet = std::unordered_set<CacheKey, CacheKeyHash>;
// One eligible copy on one tier. A census of a whole pool holds hundreds of
// thousands of these, so the key is not stored twice: the layout already
// holds it at `position`, and only a component the layout does not cover
// keeps its own copy (Planner::component_keys_).
struct Component {
    static constexpr auto kLayoutKey = std::numeric_limits<std::uint32_t>::max();
    // A released table block the index does not publish: it frees capacity
    // but names no key.
    static constexpr auto kNoKey = kLayoutKey - 1;
    std::uint32_t group;
    // Index into Planner::component_keys_, or kLayoutKey, or kNoKey.
    std::uint32_t key_slot;
    CacheBlockLocation location;
    std::optional<std::size_t> position;
    bool request_reclaim;
    bool demoted;
};
struct Coverage;
struct Work {
    RecoveryIndex::View view;
    std::shared_ptr<Coverage> coverage;
    std::unordered_set<std::size_t> dirty_routes;
    std::array<std::unordered_set<std::size_t>, 2> removed;
    KeySet copies;
    std::unordered_set<std::size_t> dropped;
    GdsEvictionStats stats;
    GdsTrace trace;
    std::vector<ContentHash> fresh_rejections;
    explicit Work(const RecoveryIndex& index) : view{index} {}
    Work(const Work&) = delete;
    Work& operator=(const Work&) = delete;
};
struct CoverageCounts {
    std::array<std::vector<std::int64_t>, 2> users;
    std::array<std::vector<std::size_t>, 2> owners;
};
// The scalar facts a plan reads from a recovery route. A logical drop keeps
// each point's paths separately as layout intervals, so the plan copies these
// flags instead of every route's path vectors.
struct RouteState {
    bool available{};
    bool device_ready{};
    bool disk_recoverable{};
    double disk_read_cost{};
    bool operator==(const RouteState&) const = default;
    static RouteState Of(const RecoveryIndex::Entry& entry) {
        return {entry.Available(), entry.device_ready, entry.disk_recoverable, entry.disk_read_cost};
    }
};
struct Coverage {
    // Per point: its route's flags and layout intervals, so a route change is
    // applied as a difference between the old and new interval sets.
    std::vector<RouteState> routes;
    std::vector<std::array<std::vector<RecoveryInterval>, 2>> paths;
    std::vector<bool> active;
    CoverageCounts counts;
    struct FreeHostCandidates {
        // Only the positions a Host copy occupies, so this costs the Host
        // census rather than the whole recovery layout.
        std::unordered_map<std::size_t, std::size_t> at_position;
        std::set<std::size_t> available;
    };
    std::optional<FreeHostCandidates> free_host;
};

// Physical ordering proposes placements. Only Drop() authorizes logical loss.
// Both tiers use the same route overlay, ownership census and GDS decisions.
class Planner {
    struct RemovalUndo {
        std::size_t tier;
        std::size_t component;
    };
    struct CopyUndo {
        CacheKey key;
        std::size_t bucket;
        bool added;
    };
    struct DropUndo {
        std::size_t unit;
    };
    struct RouteUndo {
        std::size_t unit;
    };
    using Undo = std::variant<RemovalUndo, CopyUndo, DropUndo, RouteUndo>;
    class Trial {
    public:
        explicit Trial(Planner& planner)
            : planner_{planner},
              view_{planner.work_.view},
              mark_{planner.undo_.size()},
              depth_{planner.trials_.size()},
              stats_{planner.work_.stats},
              trace_size_{planner.work_.trace.size()},
              rejection_size_{planner.work_.fresh_rejections.size()} {
            planner_.trials_.push_back(mark_);
        }
        ~Trial() {
            _assert(planner_.trials_.size() == depth_ + 1, "placement trials retire in reverse order");
            if (!committed_) {
                planner_.Rollback(mark_);
                planner_.work_.stats = stats_;
                if (planner_.preview_) planner_.work_.coverage.reset();
                planner_.work_.trace.resize(trace_size_);
                planner_.work_.fresh_rejections.resize(rejection_size_);
            }
            planner_.trials_.pop_back();
            if (planner_.trials_.empty()) planner_.undo_.clear();
        }
        Trial(const Trial&) = delete;
        Trial& operator=(const Trial&) = delete;
        void Commit() {
            committed_ = true;
            view_.Commit();
        }

    private:
        Planner& planner_;
        RecoveryIndex::View::Transaction view_;
        std::size_t mark_;
        std::size_t depth_;
        GdsEvictionStats stats_;
        std::size_t trace_size_;
        std::size_t rejection_size_;
        bool committed_{false};
    };

public:
    // Immutable checkpoint facts can outlive a failed physical placement attempt.
    struct Checkpoints {
        std::vector<CheckpointTree::RecoveryPoint> points;
        std::unordered_map<ContentHash, std::size_t> by_hash;
        std::vector<bool> baseline;
        std::vector<bool> held;

        Checkpoints(const CacheStore& store, const PublicationPreview* preview, const RecoveryIndex::View& view)
            : points{preview ? preview->Points(store) : store.Checkpoints().RecoveryPoints()} {
            by_hash.reserve(points.size());
            baseline.reserve(points.size());
            held.reserve(points.size());
            for (std::size_t u = 0; u < points.size(); ++u) {
                const auto& hash = points[u].hash;
                by_hash.emplace(hash, u);
                const auto& route = preview ? preview->At(hash, view) : view.At(hash);
                baseline.push_back(route.Available());
                held.push_back(route.pending || (preview && preview->Holds(hash)));
            }
        }
    };

    Planner(const CacheStore& store, const AdmissionCandidateConstraints* constraints,
            std::optional<Checkpoints>& checkpoints, std::chrono::steady_clock::time_point started)
        : store_{store},
          started_{started},
          constraints_{constraints},
          preview_{constraints ? constraints->publication.get() : nullptr},
          layout_{preview_ ? nullptr : store.RecoveryDependencies().Layout({})},
          by_location_{FlatHashMap<CacheBlockLocation, std::size_t>{&scratch_},
                       FlatHashMap<CacheBlockLocation, std::size_t>{&scratch_}},
          work_{store.RecoveryDependencies()},
          checkpoints_{[&]() -> Checkpoints& {
              if (preview_) preview_->Apply(work_.view);
              return checkpoints ? *checkpoints : checkpoints.emplace(store, preview_, work_.view);
          }()},
          held_{checkpoints_.held},
          demand_{EmptyBlockDemands(store), EmptyBlockDemands(store)},
          copy_blocks_by_bucket_(store.Groups().size()) {
        for (std::size_t group = 0; group < copy_blocks_by_bucket_.size(); ++group)
            copy_blocks_by_bucket_[group].assign(store.Groups()[group].Allocator().ShardCount(), 0);
        work_.stats.watermark = store.Checkpoints().Watermark();
        work_.stats.host_watermark = store.Checkpoints().HostWatermark();
    }

    // Compaction releases one named Device copy and keeps every route
    // readable. It never removes a Host copy, so it needs no Host census, and
    // it names its victim, so it needs no Device census either: one indexed
    // lookup reaches the verdict an epoch traversal would. Admission calls
    // this per candidate slot, inside nested loops over a parent's children.
    bool ReleaseDeviceCopy(const CacheKey& key) {
        const auto location = store_.LocationOf(Pool(0), key.group_id, key);
        if (!location) return false;
        const auto& index = store_.Groups()[key.group_id].Index();
        const auto candidate = index.OrderedCandidateAt(Pool(0), *location);
        if (!candidate) return false;
        const bool reclaim = constraints_ && constraints_->request_reclaim_locations.contains(*location);
        if (constraints_ && !reclaim && constraints_->protected_locations.contains(*location)) return false;
        capacity_[0] = std::make_unique<CacheEvictionPlan>(Pool(0), store_.Groups());
        if (using_device_view_) {
            // The dense view names a copy by its position, which is the id
            // the rest of the plan already uses.
            const auto position = layout_ ? layout_->Position(key) : std::nullopt;
            if (!position) return false;
            Remove(0, *position);
            return Preserve(false);
        }
        const auto c = AddComponent(0, key.group_id, &key, *location, layout_ ? layout_->Position(key) : std::nullopt,
                                    reclaim, candidate->metadata.demoted);
        by_location_[0].TryEmplace(*location, c);
        Remove(0, c);
        return Preserve(false);
    }

public:
    // One score-ordered release loop. Candidate enumeration supplies location
    // and metadata only; the score index supplies the order. Each step takes
    // the lowest-scoring point and releases what it alone still occupies.
    bool FitDevice(std::span<const BlockPlacementDemand> demand, RecoveryIndex::PlacementProtection* protection) {
        ProfileSpan profile_span{"Planner::FitDevice"};
        host_exclusions_ = protection ? constraints_ : nullptr;
        protection_ = protection;
        if (!capacity_[0]) capacity_[0] = std::make_unique<CacheEvictionPlan>(Pool(0), store_.Groups());
        demand_[0].assign(demand.begin(), demand.end());
        if (Fits(0)) return true;
        GatherCandidates(0, constraints_);
        if (store_.HostPool()) GatherCandidates(1, constraints_);
        if (Fits(0)) return true;
        // Releasing every eligible Device copy has to be able to satisfy the
        // demand; otherwise no disposition can.
        if (!AllEligibleDeviceFits()) return false;
        ReleaseSafeDeviceCopies();
        while (!Fits(0))
            // The score order refuses devices a pinned State or a shared page
            // keeps alive. Physical capacity still cuts the demand out of the
            // eligible census and charges each resulting loss.
            if (!ReleaseDevicePressure()) return ReleaseDeviceByCapacity();
        return true;
    }

    bool AddHostRows(std::span<const std::uint32_t> groups, std::span<const std::int32_t> buckets, bool allow_loss) {
        if (!capacity_[1]) GatherCandidates(1, constraints_);
        auto old_demand = demand_[1];
        for (std::size_t i = 0; i < groups.size(); ++i) ++demand_[1][groups[i]].blocks_by_bucket[buckets[i]];
        if (Fits(1)) return true;
        // Coverage depends on residency and survivors, not placement demand.
        // Keep the unchanged coverage in the snapshot so rejection can reuse it.
        Cover();
        Trial trial{*this};
        if (FundHost(allow_loss)) {
            trial.Commit();
            return true;
        }
        demand_[1] = std::move(old_demand);
        return false;
    }

    std::shared_ptr<const TieredGdsPlan> Finish() {
        ProfileSpan profile_span{"Planner::Finish"};
        auto result = std::make_shared<TieredGdsPlan>();
        for (std::size_t tier = 0; tier < 2; ++tier) {
            auto& out = tier == 0 ? result->device_removals : result->host_removals;
            using Rank = std::tuple<std::int32_t, bool, std::uint32_t, std::int32_t, std::int32_t, std::size_t>;
            std::vector<Rank> ranked;
            ranked.reserve(work_.removed[tier].size());
            for (auto c : work_.removed[tier]) {
                const auto copy = CopyInfo(tier, c);
                ranked.emplace_back(-Depth(copy.key), !store_.GroupIsState(copy.group), copy.group,
                                    copy.location.lcm_block_id, copy.location.slot_index, c);
            }
            if (ranked.size() < 256) {
                std::ranges::sort(ranked);
            } else {
                // A tier has at most one eligible member at each physical location.
                SortGdsCoordinates(ranked, [](const Rank& r) {
                    return (std::uint64_t{static_cast<std::uint32_t>(std::get<3>(r))} << 32) |
                           static_cast<std::uint32_t>(std::get<4>(r));
                });
                SortGdsCoordinates(
                    ranked, [](const Rank& r) { return (std::uint64_t{std::get<1>(r)} << 32) | std::get<2>(r); });
                SortGdsCoordinates(
                    ranked, [](const Rank& r) { return static_cast<std::uint32_t>(std::get<0>(r)) ^ 0x80000000u; });
            }
            out.reserve(ranked.size());
            for (const auto& rank : ranked) out.push_back(MemberOf(CopyInfo(tier, std::get<5>(rank))));
        }
        struct RankedCopy {
            std::int32_t depth;
            bool kv;
            const CacheKey* key;
        };
        std::vector<RankedCopy> copies;
        copies.reserve(work_.copies.size());
        for (const auto& key : work_.copies) copies.push_back({-Depth(&key), !store_.GroupIsState(key.group_id), &key});
        std::ranges::sort(copies, [](const RankedCopy& a, const RankedCopy& b) {
            const auto left = std::tie(a.depth, a.kv, a.key->group_id);
            const auto right = std::tie(b.depth, b.kv, b.key->group_id);
            if (left != right) return left < right;
            const auto& lhs = a.key->content_hash;
            const auto& rhs = b.key->content_hash;
            if (lhs != rhs) {
                // Canonical lowercase hex sorts in the same order as the digest bytes.
                if (lhs.digest() && rhs.digest()) return *lhs.digest() < *rhs.digest();
                return lhs.ToString() < rhs.ToString();
            }
            return a.key->page_offset < b.key->page_offset;
        });
        result->host_copies.reserve(copies.size());
        for (const auto& copy : copies) result->host_copies.push_back(*copy.key);
        if (auto migrated_kept = work_.copies.empty()
                                     ? std::nullopt
                                     : store_.RecoveryDependencies().HostDependenciesForMigration(
                                           std::vector<CacheKey>(work_.copies.begin(), work_.copies.end()));
            migrated_kept) {
            // The migrated pages decide which Host inputs their consumers keep,
            // exactly as an explicit migration batch would. Only pages that are
            // actually resident on Host can be kept; a copy being reserved here
            // is not one of them.
            std::erase_if(*migrated_kept, [&](const CacheKey& key) {
                if (work_.copies.contains(key) || !store_.Groups()[key.group_id].Index().Contains(Pool(1), key))
                    return true;
                const auto location = store_.LocationOf(Pool(1), key.group_id, key);
                if (!location) return true;
                const auto* c = by_location_[1].Find(*location);
                return c != nullptr && work_.removed[1].contains(*c);
            });
            result->host_kept = std::move(*migrated_kept);
        } else {
            KeySet kept;
            std::vector<std::size_t> copy_positions;

            std::vector<RecoveryIndex::Path> kept_paths;
            for (std::size_t u = 0; u < checkpoints_.points.size(); ++u) {
                if (!checkpoints_.baseline[u] || work_.dropped.contains(u)) continue;
                const auto& route = Route(checkpoints_.points[u].hash);
                FatalCheck(route.Available(), "a joint GDS plan lost an unauthorized recovery point");
                // Preview Host inputs are already readable and physically excluded. A new
                // Host reservation cannot replace any of them.
                if (work_.copies.empty() || route.host_paths.empty() ||
                    (preview_ && preview_->Holds(checkpoints_.points[u].hash)))
                    continue;
                bool migrating = false;
                const auto check_copy = [&](const CacheKey& key) { migrating |= work_.copies.contains(key); };
                if (layout_ || !VisitPagePaths(route.host_paths, check_copy)) {
                    EnsureLayout();
                    if (copy_positions.empty()) {
                        for (const auto& key : work_.copies) copy_positions.push_back(*layout_->Position(key));
                        SortGdsCoordinates(copy_positions, std::identity{});
                    }
                    migrating = std::ranges::any_of(layout_->Intervals(route.host_paths), [&](auto range) {
                        const auto at = std::ranges::lower_bound(copy_positions, range.first);
                        return at != copy_positions.end() && *at < range.past_end;
                    });
                }
                if (migrating) kept_paths.insert(kept_paths.end(), route.host_paths.begin(), route.host_paths.end());
            }
            Visit(kept_paths, [&](const CacheKey& key) {
                if (!work_.copies.contains(key) && store_.Groups()[key.group_id].Index().Contains(Pool(1), key))
                    kept.insert(key);
            });
            result->host_kept.assign(kept.begin(), kept.end());
        }
        for (auto u : work_.dropped) result->losses.push_back(checkpoints_.points[u].hash);
        result->fresh_rejections = work_.fresh_rejections;
        result->stats = work_.stats;
        result->trace = std::move(work_.trace);
        result->stats.committed_plans = 1;
        result->stats.planning_nanoseconds =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started_).count();
        result->stats.device_copies_released = result->device_removals.size();
        result->stats.host_copies_reserved = result->host_copies.size();
        return result;
    }

    void VisitCleaningCandidates(const std::function<bool(HostCleaningCandidate)>& visit) {
        ProfileSpan profile_span{"Planner::Cleaning"};
        GatherCandidates(0, constraints_);
        GatherCandidates(1, constraints_);
        const auto coverage = Cover();
        struct Ranked {
            std::size_t unit;
            double score;
        };
        std::vector<Ranked> result;
        std::vector<double> sizes(checkpoints_.points.size(), 0);
        for (const auto& component : components_[1]) {
            if (!component.position || coverage->counts.users[1][*component.position] != 1) continue;
            sizes[coverage->counts.owners[1][*component.position] - 1] += 1.0 / Pool(1).Packing(component.group);
        }
        for (std::size_t u = 0; u < checkpoints_.points.size(); ++u) {
            if (!checkpoints_.baseline[u] || held_[u] || sizes[u] <= 0) continue;
            const auto [benefit, fallback] = Benefit(u, coverage->routes);
            if (benefit <= 0) continue;
            const auto& route = Route(checkpoints_.points[u].hash);
            double extra_read_cost = 0;
            // Intervals may merge adjacent coordinates from different groups.
            // Union paths within each group before applying its block cost.
            std::vector<RecoveryIndex::Path> group_paths;
            for (std::size_t group = 0; group < store_.Groups().size(); ++group) {
                group_paths.clear();
                for (const auto& path : route.host_paths)
                    if (path.first.group_id == group) group_paths.push_back(path);
                std::size_t blocks = 0;
                for (const auto range : layout_->Intervals(group_paths)) blocks += range.past_end - range.first;
                if (blocks > 0)
                    extra_read_cost += static_cast<double>(blocks) * store_.EvictionConfig().disk_block_costs.at(group);
            }
            if (extra_read_cost >= benefit || route.host_paths.empty()) continue;
            result.push_back({u, checkpoints_.points[u].host_stamp + benefit / sizes[u]});
        }
        std::ranges::sort(result, [&](const auto& a, const auto& b) {
            return std::tuple{a.score, checkpoints_.points[a.unit].sequence} <
                   std::tuple{b.score, checkpoints_.points[b.unit].sequence};
        });
        // Keep dependencies as ranges until this candidate reaches the write
        // budget. A dense checkpoint chain must not expand every prefix first.
        for (const auto& ranked : result) {
            const auto u = ranked.unit;
            HostCleaningCandidate candidate{
                checkpoints_.points[u].hash, ranked.score, checkpoints_.points[u].sequence, {}};
            const auto& route = Route(checkpoints_.points[u].hash);
            Visit(route.host_paths, [&](const CacheKey& key) { candidate.keys.push_back(key); });
            Visit(route.disk_paths, [&](const CacheKey& key) { candidate.disk_dependencies.push_back(key); });
            if (!visit(std::move(candidate))) break;
        }
    }

private:
    using Rank = std::tuple<bool, double, bool, std::uint64_t, std::size_t>;
    struct DropIndex {
        static constexpr auto missing = std::numeric_limits<std::size_t>::max();
        std::size_t tier;
        bool fractional_packing{};
        std::unordered_map<std::size_t, std::size_t> copy_order;
        // Per point: its route's flags and whether it counts towards coverage.
        std::vector<RouteState> routes;
        std::vector<bool> active;
        std::array<DropIntervals, 2> intervals;
        std::vector<std::array<std::vector<RecoveryInterval>, 2>> paths;
        std::array<std::vector<std::size_t>, 2> component_at;
        std::unordered_set<std::size_t> copies;
        std::vector<std::uint8_t> eligible;
        std::vector<DropRelief> relief;
        std::vector<std::vector<std::size_t>> children;
        std::vector<std::size_t> nearest;
        std::vector<std::optional<Rank>> ranks;
        std::vector<std::int32_t> fallback;
        DropPriority order;
        std::unordered_set<std::size_t> dirty;
        std::unordered_set<std::size_t> changed_routes;
        // Points this plan can no longer make progress on: a pinned State that
        // forbids losing them, or a point whose copies are all shared.
        std::unordered_set<std::size_t> blocked;
        static constexpr std::size_t relief_block_size = 256;
        std::unordered_map<std::size_t, DropRelief> range_totals;
        DropIndex(std::size_t tier, std::size_t points)
            : tier{tier},
              routes(points),
              active(points),
              paths(points),
              relief(points),
              children(points),
              nearest(points, missing),
              ranks(points),
              fallback(points),
              order(points) {}
    };

    DropRelief PageRelief(const DropIndex& index, std::size_t pos) const {
        if (index.tier == 0 && !index.eligible.empty())
            return {static_cast<double>(index.eligible[pos]), index.eligible[pos]};
        DropRelief result;
        const auto tier = index.tier;
        const auto c = index.component_at[tier][pos];
        if (c != DropIndex::missing && !work_.removed[tier].contains(c)) {
            const auto& component = components_[tier][c];
            result = {1.0 / Pool(tier).Packing(component.group), !component.demoted};
        }
        if (tier == 1 && index.copies.contains(pos)) {
            result.blocks += 1.0 / Pool(1).Packing(layout_->KeyAt(pos).group_id);
            ++result.ordinary;
        }
        return result;
    }

    DropRelief RangeRelief(const DropIndex& index, std::size_t tier, std::size_t first, std::size_t end) const {
        if (tier != index.tier) return {};
        if (index.tier == 0 && !index.eligible.empty()) {
            const auto n = std::count(index.eligible.begin() + first, index.eligible.begin() + end, 1);
            return {static_cast<double>(n), n};
        }
        DropRelief result;
        for (auto p = first; p < end; ++p) result += PageRelief(index, p);
        return result;
    }

    DropRelief SplitRelief(DropIndex& index, std::size_t tier, std::size_t first, std::size_t end) const {
        constexpr auto width = DropIndex::relief_block_size;
        if (tier != index.tier || index.fractional_packing || end - first < 2 * width)
            return RangeRelief(index, tier, first, end);
        const auto aligned = ((first + width - 1) / width) * width;
        auto result = RangeRelief(index, tier, first, aligned);
        auto pos = aligned;
        for (; pos + width <= end; pos += width) {
            auto [it, inserted] = index.range_totals.try_emplace(pos / width);
            if (inserted) it->second = RangeRelief(index, tier, pos, pos + width);
            result += it->second;
        }
        result += RangeRelief(index, tier, pos, end);
        return result;
    }

    std::unique_ptr<DropIndex> BuildDropIndex(std::size_t tier) {
        ProfileSpan span{tier == 0 ? "Planner::BuildDropIndex(Device)" : "Planner::BuildDropIndex(Host)"};
        EnsureLayout();
        if (!capacity_[0]) GatherCandidates(0, nullptr);
        auto index = std::make_unique<DropIndex>(tier, checkpoints_.points.size());
        for (const auto& group : store_.Groups())
            index->fractional_packing |= !std::has_single_bit(static_cast<unsigned>(Pool(tier).Packing(group.Id())));
        if (UsingDeviceView()) {
            ProfileSpan eligible_span{"DropIndex::Eligible"};
            index->eligible.resize(device_pages_.size());
            // A protected location is no victim; without any, the page map's
            // owner count alone settles the whole bitmap.
            const auto* protected_locations = constraints_ && !constraints_->protected_locations.empty()
                                                  ? &constraints_->protected_locations
                                                  : nullptr;
            for (std::size_t pos = 0; pos < device_pages_.size(); ++pos) {
                const auto* page = device_pages_[pos];
                bool eligible = page != nullptr && page->unique() && !work_.removed[0].contains(pos);
                if (eligible && protected_locations != nullptr)
                    eligible = !protected_locations->contains((*page)->Location());
                index->eligible[pos] = eligible;
            }
            // A drop selected on either tier releases the point's Host copies
            // too, so the Host position map is still built.
            auto& host_ids = index->component_at[1];
            host_ids.assign(layout_->Size(), DropIndex::missing);
            for (std::size_t c = 0; c < components_[1].size(); ++c)
                if (const auto p = components_[1][c].position; p && !work_.removed[1].contains(c)) host_ids[*p] = c;
        } else {
            for (std::size_t t = 0; t < 2; ++t) {
                auto& ids = index->component_at[t];
                ids.assign(layout_->Size(), DropIndex::missing);
                for (std::size_t c = 0; c < components_[t].size(); ++c)
                    if (const auto p = components_[t][c].position; p && !work_.removed[t].contains(c)) ids[*p] = c;
            }
        }
        for (const auto& key : work_.copies)
            if (const auto pos = layout_->Position(key)) index->copies.insert(*pos);
        std::array<std::vector<DropIntervals::Endpoint>, 2> endpoints;
        std::vector<std::size_t> lineage;
        {
            ProfileSpan authoring_span{"DropIndex::Authoring"};
            for (std::size_t u = 0; u < checkpoints_.points.size(); ++u) {
                const auto& parent = checkpoints_.points[u].parent;
                auto it = parent ? checkpoints_.by_hash.find(*parent) : checkpoints_.by_hash.end();
                if (it == checkpoints_.by_hash.end())
                    lineage.push_back(u);
                else
                    index->children[it->second].push_back(u);
                const auto& route = Route(checkpoints_.points[u].hash);
                index->routes[u] = RouteState::Of(route);
                index->active[u] = CountsTowardsCoverage(u);
                if (!index->active[u]) continue;
                for (std::size_t t = 0; t < 2; ++t) {
                    auto& paths = index->paths[u][t];
                    paths = layout_->Intervals(t ? route.host_paths : route.device_paths);
                    for (auto r : paths) {
                        endpoints[t].push_back({r.first, u + 1, 1});
                        endpoints[t].push_back({r.past_end, u + 1, -1});
                    }
                }
            }
        }
        for (std::size_t t = 0; t < 2; ++t)
            index->intervals[t].Build(
                endpoints[t], layout_->Size(), [&](auto first, auto end) { return RangeRelief(*index, t, first, end); },
                [&](auto u, auto value) { index->relief[u] += value; });
        for (std::size_t i = 0; i < lineage.size(); ++i) {
            const auto parent = lineage[i];
            for (auto u : index->children[parent]) {
                index->nearest[u] = FallbackForChildren(*index, parent);
                lineage.push_back(u);
            }
        }
        {
            ProfileSpan ranks_span{"DropIndex::Ranks"};
            for (std::size_t u = 0; u < checkpoints_.points.size(); ++u) RefreshRank(*index, u);
        }
        return index;
    }

    // Reordering sums of 1/3 (or another non-binary fraction) changes GDS
    // tie breaks. Reproduce the physical census order on this owner's
    // exclusive pages. The common power-of-two geometry has exact sums.
    double FractionalBlocks(DropIndex& index, std::size_t u) const {
        std::vector<std::size_t> physical, copies;
        const auto t = index.tier;
        for (auto range : index.paths[u][t]) {
            index.intervals[t].Exclusive(range, u + 1, [&](auto first, auto end) {
                for (auto p = first; p < end; ++p) {
                    const auto c = ComponentIdAt(index, t, p);
                    if (c != DropIndex::missing && !work_.removed[t].contains(c)) physical.push_back(c);
                    if (t == 1 && index.copies.contains(p)) copies.push_back(p);
                }
            });
        }
        SortGdsCoordinates(physical, std::identity{});
        double blocks = 0;
        for (auto c : physical) blocks += 1.0 / Pool(t).Packing(CopyInfo(t, c).group);
        if (!copies.empty()) {
            if (index.copy_order.empty()) {
                std::size_t order = 0;
                for (const auto& key : work_.copies)
                    if (const auto pos = layout_->Position(key)) index.copy_order.emplace(*pos, order++);
            }
            SortGdsCoordinates(copies, [&](auto p) { return index.copy_order.at(p); });
            for (auto p : copies) blocks += 1.0 / Pool(t).Packing(layout_->KeyAt(p).group_id);
        }
        return blocks;
    }

    void RefreshRank(DropIndex& index, std::size_t u) {
        ProfileSpan span{"Planner::RefreshDropRank"};
        if (auto& rank = index.ranks[u]) {
            index.order.Erase(u);
            rank.reset();
        }
        if (!checkpoints_.baseline[u] || work_.dropped.contains(u) || index.blocked.contains(u)) return;
        // A pinned State only forbids losing the point. Its remaining copies
        // stay releasable, so the Device order still ranks it.
        if (index.tier != 0 && held_[u]) return;
        if (index.fractional_packing) index.relief[u].blocks = FractionalBlocks(index, u);
        const auto relief = index.relief[u];
        if (relief.blocks <= 0) return;
        const auto [gain, fallback] = Benefit(u, index.routes, index.nearest);
        const double stamp = index.tier == 0 ? checkpoints_.points[u].stamp : checkpoints_.points[u].host_stamp;
        index.fallback[u] = fallback;
        index.ranks[u] = {relief.ordinary != 0, stamp + gain / relief.blocks, checkpoints_.points[u].fresh,
                          checkpoints_.points[u].sequence, u};
        index.order.Insert(u, relief.ordinary != 0, std::get<1>(*index.ranks[u]), checkpoints_.points[u].fresh,
                           checkpoints_.points[u].sequence);
    }

    // Reconcile the routes whose residency or availability moved since the
    // last read, then reinsert the points whose relief or score changed. The
    // order is refreshed only here, so every caller sees one consistent rank.
    void RefreshDropPrologue(DropIndex& index) {
        for (auto u : index.changed_routes) RefreshDropRoute(index, u);
        index.changed_routes.clear();
        for (auto u : index.dirty) RefreshRank(index, u);
        index.dirty.clear();
    }

    // Whether the point's whole Device path stays readable without its Device
    // copies: every key it reads has a resident Host or Disk copy, or a
    // reservation this plan already placed on Host.
    bool PointCoveredOnLowerTier(const DropIndex& index, std::size_t u) const {
        for (const auto range : index.paths[u][0])
            for (auto pos = range.first; pos < range.past_end; ++pos)
                if (!LowerTierReadable(layout_->KeyAt(pos))) return false;
        return true;
    }

    // Whether a key stays readable without its Device copy: a resident Host or
    // Disk copy, or a reservation this plan already placed on Host.
    bool LowerTierReadable(const CacheKey& key) const {
        return work_.view.Present(key, CacheTier::kHost) || work_.view.Present(key, CacheTier::kDisk) ||
               store_.HasReservedHostKey(key);
    }

    // Release this point's Device pages until the demand fits. A demoted page
    // goes first, then the point's State, then the deepest resident page: the
    // order a point's own pages were ranked in before the score chose the
    // point. The cut is as short as the demand needs, so a point that is only
    // partly wanted keeps the rest. Pages shared with another live point are
    // released here too; the caller's Preserve step reserves whatever those
    // routes still need. The whole cut is applied once, so a step costs one
    // view update and one Preserve however many pages it takes.
    // The point's live Device pages in release order: a demoted page first,
    // then the point's State, then the deepest resident page. This is the
    // order a point's own pages were ranked in before the score chose it.
    std::vector<std::size_t> DevicePagesInReleaseOrder(
        const DropIndex& index, std::size_t u, std::size_t limit = std::numeric_limits<std::size_t>::max()) const {
        // The release order is a demoted page first, then the point's State,
        // then the deepest resident page: descending in (demoted, State,
        // position). A path's positions arrive ascending, so each of the four
        // classes is already ordered and reading it back releases the pages
        // in that order without sorting the whole path.
        std::array<std::vector<std::size_t>, 4> classes;
        if (UsingDeviceView()) {
            // The view refuses a demoted entry, so only the two State classes
            // are ever filled.
            for (const auto range : index.paths[u][0])
                for (auto pos = range.first; pos < range.past_end; ++pos) {
                    if (!index.eligible[pos] || work_.removed[0].contains(pos)) continue;
                    classes[2 + static_cast<std::size_t>(store_.GroupIsState(DeviceGroupAt(pos)))].push_back(pos);
                }
        } else {
            for (const auto range : index.paths[u][0])
                for (auto pos = range.first; pos < range.past_end; ++pos) {
                    const auto c = index.component_at[0][pos];
                    if (c == DropIndex::missing || work_.removed[0].contains(c)) continue;
                    const auto& component = components_[0][c];
                    classes[static_cast<std::size_t>(component.demoted) * 2 +
                            static_cast<std::size_t>(store_.GroupIsState(component.group))]
                        .push_back(pos);
                }
        }
        std::size_t total = 0;
        for (const auto& pages : classes) total += pages.size();
        std::vector<std::size_t> order;
        order.reserve(std::min(total, limit));
        // Demoted before ordinary, State before KV, deepest position first.
        for (auto klass = classes.rbegin(); klass != classes.rend(); ++klass)
            for (auto pos = klass->rbegin(); pos != klass->rend() && order.size() < limit; ++pos) order.push_back(*pos);
        return order;
    }

    // With copies forbidden a cut passes Preserve exactly when every page it
    // releases keeps a lower-tier copy: the victim's own route reads each of
    // them. A removal lowers the parent shortfall by at most one, so the first
    // Shortfall(0) pages of the release order are certainly released, and an
    // uncovered page among them dooms the trial. Anything deeper is left to
    // the trial: a page the cut never reaches costs nothing. The probe can
    // only prove failure, never the reverse.
    // The same verdict for the shared cut, in the order it releases. A page
    // no route names cannot break one, so it counts as covered.
    bool SharedCutCannotPreserve() {
        ProfileSpan span{"Release::SharedProbe"};
        const auto guaranteed = Shortfall(0);
        if (guaranteed <= 0) return false;
        const auto& pool = Pool(0);
        std::pmr::monotonic_buffer_resource scratch;
        const CacheEvictionCandidates::LocationSet empty{&scratch};
        CacheEvictionCandidates candidates{store_.Groups(), pool, CheckpointAging{}};
        std::int64_t checked = 0;
        bool doomed = false;
        while (checked < guaranteed) {
            const auto candidate = candidates.Next(constraints_ ? std::span{constraints_->request_reclaim_candidates}
                                                                : std::span<const CacheEvictionCandidates::Candidate>{},
                                                   constraints_ ? constraints_->protected_locations : empty,
                                                   constraints_ ? constraints_->request_reclaim_locations : empty,
                                                   [](CacheBlockLocation) { return false; });
            if (!candidate) break;
            const auto key = store_.Groups()[candidate->group_id].Index().KeyOf(pool, candidate->location);
            // A page no route names cannot break one, so it counts as covered.
            if (key && !LowerTierReadable(*key)) {
                doomed = true;
                break;
            }
            ++checked;
        }
        return doomed || checked == 0;
    }

    bool CutCannotPreserve(const DropIndex& index, std::size_t u) {
        ProfileSpan span{"Release::CutProbe"};
        const auto guaranteed = Shortfall(0);
        if (guaranteed <= 0) return false;
        for (const auto pos : DevicePagesInReleaseOrder(index, u, static_cast<std::size_t>(guaranteed)))
            if (!LowerTierReadable(layout_->KeyAt(pos))) return true;
        return false;
    }

    // Every page cut here keeps a readable copy below Device, so no route can
    // change and no Host reservation is needed: no trial, no route
    // re-resolution, no Host capacity check. A key a placement protection
    // keeps on Device still skips the cut.
    bool ReleaseCoveredDevicePages(DropIndex& index, std::size_t u) {
        std::vector<RecoveryIndex::View::Change> changes;
        for (const auto pos : DevicePagesInReleaseOrder(index, u)) {
            if (Fits(0)) break;
            const auto& key = layout_->KeyAt(pos);
            if (!LowerTierReadable(key)) continue;
            if (protection_ && protection_->Required(key)) continue;
            const auto c = ComponentIdAt(index, 0, pos);
            if (c != DropIndex::missing)
                if (auto change = RecordRemoval(0, c)) changes.push_back(*change);
        }
        if (changes.empty()) return false;
        for (const auto& hash : ApplyChanges(changes))
            if (auto it = checkpoints_.by_hash.find(hash); it != checkpoints_.by_hash.end())
                index.changed_routes.insert(it->second);
        index.changed_routes.insert(u);
        return true;
    }

    // Release this point's Device pages until the demand fits. The cut is as
    // short as the demand needs, so a point that is only partly wanted keeps
    // the rest. Pages shared with another live point are released here too;
    // the caller's Preserve step then reserves whatever those routes need.
    bool ReleaseDevicePages(DropIndex& index, std::size_t u) {
        std::vector<RecoveryIndex::View::Change> changes;
        for (const auto pos : DevicePagesInReleaseOrder(index, u)) {
            if (Fits(0)) break;
            const auto c = ComponentIdAt(index, 0, pos);
            if (c == DropIndex::missing) continue;
            if (auto change = RecordRemoval(0, c)) changes.push_back(*change);
        }
        if (changes.empty()) return false;
        for (const auto& hash : ApplyChanges(changes))
            if (auto it = checkpoints_.by_hash.find(hash); it != checkpoints_.by_hash.end())
                index.changed_routes.insert(it->second);
        // The point itself keeps its route, so nothing else reports it.
        index.changed_routes.insert(u);
        return true;
    }

    // One score-ordered step: take the lowest-scoring point and release what
    // it alone still occupies. A point whose Device path already has a
    // lower-tier copy for every page gives its copies back for free.
    // Otherwise the copies are reserved on Host, and failing that the point
    // is lost. A point a pinned State keeps alive is blocked from loss but
    // still has its remaining copies released.
    bool ReleaseDevicePressure() {
        auto index = std::move(drop_indices_[0]);
        if (!index) index = BuildDropIndex(0);
        {
            ProfileSpan prologue_span{"Release::Prologue"};
            RefreshDropPrologue(*index);
        }
        const auto first = index->order.First();
        // Write-through forbids the copy a release would need to re-home a
        // route, so a cut that reaches an uncovered page can only fail. Both
        // probes below can prove exactly that, before a trial pays for it.
        const bool copies_forbidden = !store_.WritesBackEvictions();
        if (!first) {
            // No point owns a page on its own. Shared pages are the only
            // Device relief left, and the trial re-homes every route they
            // serve or rejects the whole cut.
            if (copies_forbidden && SharedCutCannotPreserve()) {
                drop_indices_[0] = std::move(index);
                return false;
            }
            bool released = false;
            {
                ProfileSpan release_span{"Release::Shared"};
                Trial trial{*this};
                if (ReleaseSharedDevicePages() && Preserve(store_.WritesBackEvictions()) && FundHost(true)) {
                    trial.Commit();
                    released = true;
                }
            }
            drop_indices_[0] = std::move(index);
            return released;
        }
        const auto u = *first;
        // A point whose whole Device path is readable below Device gives its
        // pages back with no trial. No route changes, so Preserve would
        // reserve nothing and FundHost would face the same Host demand; the
        // trial path would reach the same cut at the cost of re-resolving
        // routes. A partial cut is kept: the next step re-ranks the point.
        if (PointCoveredOnLowerTier(*index, u)) {
            ProfileSpan release_span{"Release::Covered"};
            if (ReleaseCoveredDevicePages(*index, u)) {
                RefreshDropPrologue(*index);
                drop_indices_[0] = std::move(index);
                return true;
            }
        }
        if (copies_forbidden && CutCannotPreserve(*index, u)) {
            // The trial would release these pages, fail to preserve the
            // victim's route, and roll back. Take the verdict it would reach.
            if (held_[u]) {
                BlockVictim(*index, u);
                drop_indices_[0] = std::move(index);
                return true;
            }
            drop_indices_[0] = std::move(index);
            return Drop(0);
        }
        bool released = false;
        {
            ProfileSpan release_span{"Release::Page"};
            Trial trial{*this};
            // Preserve turns a released page into a Host reservation only
            // where a route still needs it. A page with a lower copy needs
            // none, so the common case stays a plain removal.
            if (ReleaseDevicePages(*index, u) && Preserve(store_.WritesBackEvictions()) && FundHost(true)) {
                trial.Commit();
                released = true;
            }
        }
        if (released) {
            RefreshDropPrologue(*index);
            drop_indices_[0] = std::move(index);
            return true;
        }
        // Every page this point still uses is pinned or shared beyond what the
        // Host can back. Stop offering it as a victim while the rest of the
        // score order continues.
        if (held_[u]) {
            BlockVictim(*index, u);
            drop_indices_[0] = std::move(index);
            return true;
        }
        drop_indices_[0] = std::move(index);
        return Drop(0);
    }

    // The eligible Device census in the order the eviction policy ranks it,
    // as component ids of this plan's census. The score order drives every
    // ordinary release, so only the two fallbacks below need this; they walk
    // the epochs when they fire instead of every census paying for the walk.
    // Visiting stops when `visit` returns false.
    template <typename Visit>
    void VisitDeviceCensusInEvictionOrder(const Visit& visit) const {
        // The census does not index itself by location (GatherDeviceCandidates),
        // so this rare walk resolves the components it visits: a position-keyed
        // array filled once, and one small map for the copies the layout does
        // not place. Only the pages the walk actually reaches are resolved, so
        // the cost follows the cut, not the pool.
        constexpr auto kNoComponent = std::numeric_limits<std::uint32_t>::max();
        const auto& pool = Pool(0);
        std::pmr::monotonic_buffer_resource scratch;
        std::vector<std::uint32_t> at(layout_ ? layout_->Size() : 0, kNoComponent);
        FlatHashMap<CacheBlockLocation, std::uint32_t> unplaced{&scratch};
        if (!UsingDeviceView()) {
            for (std::size_t c = 0; c < components_[0].size(); ++c) {
                const auto& component = components_[0][c];
                if (component.position)
                    at[*component.position] = static_cast<std::uint32_t>(c);
                else
                    unplaced.TryEmplace(component.location, static_cast<std::uint32_t>(c));
            }
        }
        const CacheEvictionCandidates::LocationSet empty{&scratch};
        CacheEvictionCandidates candidates{store_.Groups(), pool, CheckpointAging{}};
        while (auto c = candidates.Next(constraints_ ? std::span{constraints_->request_reclaim_candidates}
                                                     : std::span<const CacheEvictionCandidates::Candidate>{},
                                        constraints_ ? constraints_->protected_locations : empty,
                                        constraints_ ? constraints_->request_reclaim_locations : empty,
                                        [](CacheBlockLocation) { return false; })) {
            auto component = kNoComponent;
            const auto key = store_.Groups()[c->group_id].Index().KeyOf(pool, c->location);
            if (UsingDeviceView()) {
                // The position names the copy; a position without a resident
                // page is not in the census.
                const auto position = key && layout_ ? layout_->Position(*key) : std::nullopt;
                if (position && *position < device_pages_.size() && device_pages_[*position] != nullptr)
                    component = static_cast<std::uint32_t>(*position);
                if (component != kNoComponent && !visit(component)) return;
                continue;
            }
            const auto position = key && layout_ ? layout_->Position(*key) : std::nullopt;
            if (position && *position < at.size()) {
                component = at[*position];
            } else if (const auto* found = unplaced.Find(c->location)) {
                // A component the layout does not place, which is every one of
                // them for a preview plan.
                component = *found;
            }
            if (component != kNoComponent && !visit(component)) return;
        }
    }

    // A page no point owns alone still frees a block once every route that
    // needs it can be served from Host (or Disk). The trial validates exactly
    // that, so a page is only released with its routes already re-homed.
    // Oldest first: this cut keeps whatever the routes still need on Host, so
    // taking the least recently used pages first is what keeps the points the
    // score order would have kept.
    bool ReleaseSharedDevicePages() {
        std::vector<RecoveryIndex::View::Change> changes;
        VisitDeviceCensusInEvictionOrder([&](std::size_t c) {
            if (Fits(0)) return false;
            if (!work_.removed[0].contains(c))
                if (auto change = RecordRemoval(0, c)) changes.push_back(*change);
            return true;
        });
        if (changes.empty()) return false;
        ApplyChanges(changes);
        return true;
    }

    // Rare recovery path: the score order has no victim left, but the eligible
    // census shown above can still satisfy the demand. Take it in census
    // order, then charge every route the cut broke.
    bool ReleaseDeviceByCapacity() {
        std::vector<RecoveryIndex::View::Change> changes;
        VisitDeviceCensusInEvictionOrder([&](std::size_t c) {
            if (work_.removed[0].contains(c)) return true;
            if (auto change = RecordRemoval(0, c)) changes.push_back(*change);
            ++work_.stats.fallback_blocks;
            return !Fits(0);
        });
        return FinishPhysicalFallback(changes);
    }

    void BlockVictim(DropIndex& index, std::size_t u) {
        index.blocked.insert(u);
        RefreshRank(index, u);
    }

    std::size_t FallbackForChildren(const DropIndex& index, std::size_t parent) const {
        return !work_.dropped.contains(parent) && index.routes[parent].available ? parent : index.nearest[parent];
    }
    // A live memory checkpoint insulates its descendants from a change above it.
    void MarkFallbackUsers(DropIndex& index, std::size_t u) {
        std::vector<std::size_t> parents{u};
        while (!parents.empty()) {
            const auto parent = parents.back();
            parents.pop_back();
            const auto fallback = FallbackForChildren(index, parent);
            for (auto v : index.children[parent]) {
                if (!store_.DiskPool() && index.nearest[v] == fallback) continue;
                index.nearest[v] = fallback;
                index.dirty.insert(v);
                const auto& route = index.routes[v];
                if (work_.dropped.contains(v) || !route.available || route.disk_read_cost != 0) parents.push_back(v);
            }
        }
    }

    template <typename OnExclusiveLoss>
    void AdjustDropPath(DropIndex& index, std::size_t tier, std::size_t u, RecoveryInterval range, int delta,
                        OnExclusiveLoss on_loss) {
        index.intervals[tier].Adjust(
            range, u + 1, delta, [&](auto first, auto end) { return SplitRelief(index, tier, first, end); },
            [&](auto first, auto end, DropIntervals::Run& run) {
                if (run.users == 1 && tier == index.tier) {
                    index.relief[run.owners - 1] -= run.relief;
                    index.dirty.insert(run.owners - 1);
                }
                run.users += delta;
                run.owners ^= u + 1;
                if (run.users == 1 && tier == index.tier) {
                    index.relief[run.owners - 1] += run.relief;
                    index.dirty.insert(run.owners - 1);
                }
                if (run.users == 0) on_loss(first, end, run);
            });
    }

    void RefreshDropRoute(DropIndex& index, std::size_t u) {
        const auto& route = Route(checkpoints_.points[u].hash);
        const auto state = RouteState::Of(route);
        const bool active = CountsTowardsCoverage(u);
        const bool was_active = index.active[u];
        if (state == index.routes[u] && active == was_active && !index.changed_routes.contains(u)) return;
        const bool fallback_changed = was_active != active || index.routes[u].available != state.available ||
                                      index.routes[u].disk_read_cost != state.disk_read_cost;
        for (std::size_t t = 0; t < 2; ++t) {
            auto& previous = index.paths[u][t];
            const auto keep = [](auto, auto, auto&) {};
            // A dropped point keeps its last intervals but stops counting, so
            // the stored set is the difference to remove, never the new one.
            if (!was_active) previous.clear();
            auto updated = active ? layout_->Intervals(t ? route.host_paths : route.device_paths)
                                  : std::vector<RecoveryInterval>{};
            if (updated == previous) continue;
            Difference(previous, updated,
                       [&](auto first, auto end) { AdjustDropPath(index, t, u, {first, end}, -1, keep); });
            Difference(updated, previous,
                       [&](auto first, auto end) { AdjustDropPath(index, t, u, {first, end}, 1, keep); });
            previous = std::move(updated);
        }
        index.active[u] = active;
        index.routes[u] = state;
        if (fallback_changed) MarkFallbackUsers(index, u);
        index.dirty.insert(u);
    }

    void ReleaseDropPage(DropIndex& index, std::size_t tier, std::size_t pos,
                         std::vector<RecoveryIndex::View::Change>& changes) {
        if (tier == index.tier && !index.range_totals.empty())
            index.range_totals.erase(pos / DropIndex::relief_block_size);
        const auto& key = layout_->KeyAt(pos);
        auto c = ComponentIdAt(index, tier, pos);
        if (tier == 0 && UsingDeviceView() && index.eligible[pos]) {
            // The position is the copy: nothing to materialize.
            c = pos;
            index.eligible[pos] = 0;
        }
        if (tier == 1 && host_exclusions_ && c == DropIndex::missing) {
            const auto location = store_.LocationOf(Pool(1), key.group_id, key);
            if (location && CanRemoveHost(key, *location)) {
                const auto [id, added] = by_location_[1].TryEmplace(*location, components_[1].size());
                if (added) AddComponent(1, key.group_id, &key, *location, pos, false, false);
                c = *id;
            }
        }
        if (c != DropIndex::missing)
            if (auto change = RecordRemoval(tier, c)) changes.push_back(*change);
        if (tier == 1 && index.copies.erase(pos) && ChangeCopy(key, false)) {
            index.copy_order.clear();
            changes.push_back({key, CacheTier::kHost, false});
        }
    }

    void ReleaseDroppedPoint(DropIndex& index, std::size_t u) {
        std::vector<RecoveryIndex::View::Change> changes;
        for (std::size_t t = 0; t < 2; ++t) {
            for (auto range : index.paths[u][t])
                AdjustDropPath(index, t, u, range, -1, [&](auto first, auto end, auto& run) {
                    for (auto pos = first; pos < end; ++pos) ReleaseDropPage(index, t, pos, changes);
                    run.relief = {};
                });
            // The point's own State can also have an unused second copy.
            for (const auto& group : store_.Groups()) {
                if (!store_.GroupIsState(group.Id())) continue;
                const CacheKey key{.group_id = group.Id(), .content_hash = checkpoints_.points[u].hash};
                const auto pos = layout_->Position(key);
                if (!pos) continue;
                auto& run = index.intervals[t].At(*pos);
                const auto lost = t == index.tier ? PageRelief(index, *pos) : DropRelief{};
                ReleaseDropPage(index, t, *pos, changes);
                run.relief -= lost;
                if (run.users == 1 && lost.blocks) {
                    index.relief[run.owners - 1] -= lost;
                    index.dirty.insert(run.owners - 1);
                }
            }
        }
        index.active[u] = false;
        index.dirty.insert(u);
        MarkFallbackUsers(index, u);
        for (const auto& hash : ApplyChanges(changes))
            if (auto it = checkpoints_.by_hash.find(hash); it != checkpoints_.by_hash.end())
                RefreshDropRoute(index, it->second);
        for (auto v : index.dirty) RefreshRank(index, v);
        index.dirty.clear();
    }

    void GatherCandidates(std::size_t tier, const AdmissionCandidateConstraints* constraints) {
        ProfileSpan candidates_span{tier == 0 ? "Planner::Candidates(Device)" : "Planner::Candidates(Host)"};
        const auto& pool = Pool(tier);
        // A failed fixed-route attempt may have pushed components without a
        // location map. Rebuild both so this census is the sole candidate set.
        components_[tier].clear();
        by_location_[tier].clear();
        capacity_[tier] = std::make_unique<CacheEvictionPlan>(pool, store_.Groups());
        std::size_t entries = 0;
        for (const auto& group : store_.Groups()) entries += group.Index().NumEntries(pool);
        // Every Host location in a preview came from a published canonical lookup.
        // If their distinct count covers the entire Host index, it has no eligible victim.
        const bool host_fully_protected = tier == 1 && preview_ && preview_->NumProtectedHostLocations() == entries;
        if (tier == 1 && (host_exclusions_ || host_fully_protected)) {
            for (std::size_t u = 0; u < checkpoints_.points.size(); ++u) {
                for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
                    if (!store_.GroupIsState(g)) continue;
                    const CacheKey key{.group_id = static_cast<std::uint32_t>(g),
                                       .content_hash = checkpoints_.points[u].hash};
                    const auto location = store_.LocationOf(pool, g, key);
                    if (location && (host_fully_protected || !CanRemoveHost(key, *location))) held_[u] = true;
                }
            }
            return;
        }
        if (tier == 0 && constraints) entries += constraints->request_reclaim_candidates.size();
        components_[tier].reserve(entries);
        if (tier != 0) by_location_[tier].reserve(entries);
        if (tier == 0)
            GatherDeviceCandidates(constraints);
        else
            GatherHostCandidatesInEvictionOrder(constraints);
        for (std::size_t u = 0; u < checkpoints_.points.size(); ++u) {
            for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
                if (!store_.GroupIsState(g)) continue;
                const CacheKey key{.group_id = static_cast<std::uint32_t>(g),
                                   .content_hash = checkpoints_.points[u].hash};
                const auto loc = store_.LocationOf(pool, g, key);
                if (!loc) continue;
                // A State copy the census did not list is one this plan cannot
                // release, so the point it identifies stays held. The index
                // answers that directly; the census keeps no location index.
                // A reclaim location is listed even when its block is pinned,
                // because the request releases it itself.
                const auto& index = store_.Groups()[g].Index();
                const bool offered = tier == 0 ? index.OrderedCandidateAt(pool, *loc).has_value()
                                               : index.UnpinnedCandidateAt(pool, *loc).has_value();
                const bool reclaim =
                    constraints != nullptr && tier == 0 && constraints->request_reclaim_locations.contains(*loc);
                const bool protected_here =
                    constraints != nullptr &&
                    (tier == 0 ? constraints->protected_locations : constraints->host_protected_locations)
                        .contains(*loc);
                if (!reclaim && (!offered || protected_here)) held_[u] = true;
            }
        }
    }
    // The Device census is a set, not an order: the score index ranks the
    // points and each release step reads candidates by layout position. One
    // pass over each group's index yields exactly the entries an epoch
    // traversal would offer, with the key and metadata the components need,
    // and leaves out the per-candidate index lookups an ordered walk repeats.
    // Components are numbered in index order; the paths that still consume
    // that numbering say so (ReleaseSharedDevicePages, ReleaseDeviceByCapacity
    // and FractionalBlocks).
    // The page map, when a page's owner count alone decides eligibility: no
    // entry is demoted and none was left suspended by an earlier traversal,
    // so a unique page is exactly one an epoch walk would offer, at a layout
    // position the map already knows. Empty otherwise, which takes the census
    // through the walk that reads every entry.
    std::span<const CacheBlockRef* const> DevicePagesOfferedByOwnerCount() const {
        if (!layout_ || preview_) return {};
        for (const auto& group : store_.Groups())
            // A suspended entry left the eviction order, so the order holds
            // one node per entry exactly when none is suspended.
            if (static_cast<std::size_t>(group.Index().NumEntries(Pool(0))) !=
                group.Index().PotentiallyEvictableEntries(Pool(0)))
                return {};
        // Rejects a demoted entry or session, which only the walk ranks.
        return store_.RecoveryDependencies().IndexedDevicePages();
    }

    void GatherDeviceCandidates(const AdmissionCandidateConstraints* constraints) {
        const auto& pool = Pool(0);
        // A tier's index holds one entry per location, and the reclaim
        // candidates below are exactly the locations the pass above skipped,
        // so no two components share a location and none needs deduplicating.
        // Nothing in the general path reads the Device location map either:
        // the release primitive reaches a component by layout position.
        const auto add = [&](const CacheKey& key, CacheBlockLocation location, std::optional<std::size_t> position,
                             bool demoted, bool reclaim) {
            AddComponent(0, key.group_id, &key, location, position, reclaim, demoted);
        };
        // A reclaiming request supplies its own releases below, and a
        // protected location is no victim at all.
        const auto excluded = [&](CacheBlockLocation location) {
            return constraints && (constraints->protected_locations.contains(location) ||
                                   constraints->request_reclaim_locations.contains(location));
        };
        // A plan that releases the request's own reclaimable blocks, or that
        // reads a publication preview, has copies the page map does not carry.
        // Those keep the ordered census, which enumerates them itself.
        const bool reclaim = constraints != nullptr && (!constraints->request_reclaim_candidates.empty() ||
                                                        !constraints->request_reclaim_locations.empty());
        if (!reclaim && !preview_) {
            const auto pages = DevicePagesOfferedByOwnerCount();
            const auto groups_at = store_.RecoveryDependencies().IndexedDeviceGroups();
            if (!pages.empty() && !groups_at.empty()) {
                // The census is the view: nothing is materialized per copy.
                using_device_view_ = true;
                device_pages_ = pages;
                device_groups_ = groups_at;
                return;
            }
        }
        if (const auto pages = DevicePagesOfferedByOwnerCount(); !pages.empty()) {
            // Each page's block control sits somewhere else in memory, so its
            // owner count is one miss per position. Read them ahead: the walk
            // is purely sequential and the controls are far apart.
            constexpr std::size_t kPrefetchAhead = 16;
            for (std::size_t pos = 0; pos < pages.size(); ++pos) {
                if (const auto ahead = pos + kPrefetchAhead; ahead < pages.size() && pages[ahead] != nullptr)
                    pages[ahead]->Prefetch();
                if (pages[pos] == nullptr || !pages[pos]->unique()) continue;
                const auto location = (*pages[pos])->Location();
                if (!excluded(location)) add(layout_->KeyAt(pos), location, pos, false, false);
            }
        } else {
            for (const auto& group : store_.Groups())
                group.Index().ForEachOfferedEntry(pool, [&](const CacheKey& key, CacheBlockLocation location,
                                                            const PrefixCacheIndex::EvictionMetadata& metadata) {
                    if (!excluded(location))
                        add(key, location, layout_ ? layout_->Position(key) : std::nullopt, metadata.demoted, false);
                });
        }
        if (!constraints) return;
        for (const auto& candidate : constraints->request_reclaim_candidates) {
            const auto& index = store_.Groups()[candidate.group_id].Index();
            const bool reclaim = constraints->request_reclaim_locations.contains(candidate.location);
            if (const auto key = index.KeyOf(pool, candidate.location)) {
                add(*key, candidate.location, layout_ ? layout_->Position(*key) : std::nullopt, candidate.demoted,
                    reclaim);
            } else {
                // A released table block the index never published. The
                // request frees it, so the plan's capacity upper bound must
                // count it even though no route names it.
                AddComponent(0, candidate.group_id, nullptr, candidate.location, std::nullopt, reclaim,
                             candidate.demoted);
            }
        }
    }

    // The Host census is read in eviction order: a Host reservation funded
    // from a free Host block takes the first candidate the order offers
    // (Coverage::FreeHostCandidates), so the order decides which block it is.
    void GatherHostCandidatesInEvictionOrder(const AdmissionCandidateConstraints* constraints) {
        const auto& pool = Pool(1);
        std::pmr::monotonic_buffer_resource scratch;
        const CacheEvictionCandidates::LocationSet empty{&scratch};
        CacheEvictionCandidates candidates{store_.Groups(), pool, CheckpointAging{}};
        while (auto c = candidates.Next(std::span<const CacheEvictionCandidates::Candidate>{},
                                        constraints ? constraints->host_protected_locations : empty, empty,
                                        [](CacheBlockLocation) { return false; })) {
            auto key = store_.Groups()[c->group_id].Index().KeyOf(pool, c->location);
            if (!by_location_[1].TryEmplace(c->location, components_[1].size()).second) continue;
            AddComponent(1, c->group_id, key ? &*key : nullptr, c->location,
                         key && layout_ ? layout_->Position(*key) : std::nullopt, false, c->demoted);
        }
    }

    bool CanRemoveHost(const CacheKey& key, CacheBlockLocation location) const {
        return !host_exclusions_->host_protected_locations.contains(location) &&
               store_.Groups()[key.group_id].Index().UnpinnedCandidateAt(Pool(1), location).has_value();
    }
    // The component's key: the layout holds it at `position`, unless the
    // component was admitted without one.
    // One census copy, whichever representation holds it: a position in the
    // dense view, or a Component otherwise.
    struct DeviceCopy {
        std::uint32_t group;
        CacheBlockLocation location;
        const CacheKey* key;
        std::optional<std::size_t> position;
        bool request_reclaim;
        bool demoted;
    };
    bool UsingDeviceView() const { return using_device_view_; }
    // The census copy at `position` on `tier`, as an id the release primitives
    // accept; DropIndex::missing when the plan may not release it.
    std::size_t ComponentIdAt(const DropIndex& index, std::size_t tier, std::size_t position) const {
        if (tier == 0 && using_device_view_) return index.eligible[position] != 0 ? position : DropIndex::missing;
        if (index.component_at[tier].empty()) return DropIndex::missing;
        return index.component_at[tier][position];
    }
    std::uint32_t DeviceGroupAt(std::size_t position) const { return device_groups_[position]; }
    DeviceCopy CopyInfo(std::size_t tier, std::size_t c) const {
        if (tier == 0 && using_device_view_) {
            FatalCheck(c < device_pages_.size() && device_pages_[c] != nullptr, "a view copy names a resident page");
            const auto& key = layout_->KeyAt(c);
            return {key.group_id, (*device_pages_[c])->Location(), &key, c, false, false};
        }
        const auto& component = components_[tier][c];
        return {component.group,    component.location,        ComponentKey(component),
                component.position, component.request_reclaim, component.demoted};
    }
    const CacheKey* ComponentKey(const Component& component) const {
        if (component.key_slot == Component::kNoKey) return nullptr;
        if (component.key_slot != Component::kLayoutKey) return &component_keys_[component.key_slot];
        return component.position ? &layout_->KeyAt(*component.position) : nullptr;
    }
    // Admit one copy to a tier's census. `key` is empty for a released table
    // block the index does not publish: the census counts its capacity even
    // though no route reads it, exactly as the ordered census does.
    std::size_t AddComponent(std::size_t tier, std::uint32_t group, const CacheKey* key, CacheBlockLocation location,
                             std::optional<std::size_t> position, bool reclaim, bool demoted) {
        auto key_slot = key != nullptr ? Component::kLayoutKey : Component::kNoKey;
        if (key != nullptr && !position) {
            key_slot = static_cast<std::uint32_t>(component_keys_.size());
            component_keys_.push_back(*key);
        }
        components_[tier].push_back({group, key_slot, location, position, reclaim, demoted});
        return components_[tier].size() - 1;
    }
    TieredGdsPlan::Member MemberOf(const DeviceCopy& copy) const {
        return {copy.group, copy.location, copy.key ? std::optional<CacheKey>{*copy.key} : std::nullopt,
                copy.request_reclaim};
    }
    bool HasLowerCopy(std::size_t c) const {
        const auto copy = CopyInfo(0, c);
        const auto* key = copy.key;
        return !key || !copy.position || work_.view.Present(*key, CacheTier::kHost) ||
               work_.view.Present(*key, CacheTier::kDisk) || store_.HasReservedHostKey(*key);
    }

    void RecordUndo(Undo change) {
        if (!trials_.empty()) undo_.push_back(std::move(change));
    }
    void Rollback(std::size_t mark) {
        while (undo_.size() > mark) {
            const auto& change = undo_.back();
            if (const auto* removal = std::get_if<RemovalUndo>(&change)) {
                const auto copy = CopyInfo(removal->tier, removal->component);
                work_.removed[removal->tier].erase(removal->component);
                UpdateDropComponent(removal->tier, removal->component, true);
                capacity_[removal->tier]->Restore(copy.group, copy.location);
            } else if (const auto* copy = std::get_if<CopyUndo>(&change)) {
                if (copy->added)
                    work_.copies.erase(copy->key);
                else
                    work_.copies.insert(copy->key);
                copy_blocks_by_bucket_[copy->key.group_id][copy->bucket] += copy->added ? -1 : 1;
                UpdateDropCopy(copy->key, !copy->added);
            } else if (const auto* loss = std::get_if<DropUndo>(&change)) {
                work_.dropped.erase(loss->unit);
                MarkDropRoute(loss->unit);
            } else {
                MarkDropRoute(std::get<RouteUndo>(change).unit);
            }
            undo_.pop_back();
        }
    }

    // Releasing every eligible Device copy must be able to satisfy the demand.
    // The census is that set exactly, and the shadow starts from the pool as
    // it stands, so every page the plan could still release counts once.
    // Whether the demand fits only becomes truer as more pages leave, so the
    // walk stops at the first fit: a demand for a few thousand blocks settles
    // after a few thousand removals, not one per resident page.
    bool AllEligibleDeviceFits() {
        CacheEvictionPlan capacity{Pool(0), store_.Groups()};
        if (UsingDeviceView()) {
            std::size_t next = 0;
            return capacity.SelectUntilFits(demand_[0], [&] {
                while (next < device_pages_.size()) {
                    const auto position = next++;
                    const auto* page = device_pages_[position];
                    if (page == nullptr || !page->unique() || work_.removed[0].contains(position)) continue;
                    const auto location = (*page)->Location();
                    if (constraints_ && constraints_->protected_locations.contains(location)) continue;
                    capacity.Remove(device_groups_[position], location);
                    return true;
                }
                return false;
            });
        }
        std::size_t next = 0;
        return capacity.SelectUntilFits(demand_[0], [&] {
            if (next == components_[0].size()) return false;
            const auto& component = components_[0][next++];
            capacity.Remove(component.group, component.location);
            return true;
        });
    }

    // Exhaust copy-only relief before any migration or logical loss. Lower
    // copies stay unchanged throughout this pass, so one protection mask
    // proves the entire cut, including Disk and reserved Host inputs.
    void ReleaseSafeDeviceCopies() {
        ProfileSpan span{"Planner::ReleaseSafeDeviceCopies"};
        EnsureLayout();
        RecoveryIndex::PlacementProtection required{work_.view};
        std::vector<std::size_t> candidates;
        const auto consider = [&](std::size_t c) {
            const auto copy = CopyInfo(0, c);
            if (copy.key != nullptr && required.Required(*copy.key)) return;
            if (copy.key != nullptr && protection_ != nullptr && protection_->Required(*copy.key)) return;
            candidates.push_back(c);
        };
        if (UsingDeviceView()) {
            for (std::size_t pos = 0; pos < device_pages_.size(); ++pos) {
                const auto* page = device_pages_[pos];
                if (page == nullptr || !page->unique() || work_.removed[0].contains(pos)) continue;
                if (constraints_ != nullptr && constraints_->protected_locations.contains((*page)->Location()))
                    continue;
                consider(pos);
            }
        } else {
            for (std::size_t c = 0; c < components_[0].size(); ++c)
                if (!work_.removed[0].contains(c)) consider(c);
        }
        const auto rank = [&](std::size_t c) {
            const auto copy = CopyInfo(0, c);
            return std::tuple{!copy.demoted, -Depth(copy.key), !store_.GroupIsState(copy.group), copy.group, c};
        };
        std::ranges::sort(candidates, {}, rank);
        std::vector<RecoveryIndex::View::Change> changes;
        for (const auto c : candidates) {
            if (Fits(0)) break;
            if (auto change = RecordRemoval(0, c)) changes.push_back(*change);
        }
        ApplyChanges(changes);
    }

    // Physical capacity picks this cut independently of route availability.
    // Removing more Device copies cannot restore a lost route. Resolve the
    // union once and account for each lost checkpoint in the final overlay.
    // As in the no-Host planner, this exceptional block fallback has no finite
    // exclusive-unit score and does not advance either watermark.
    bool FinishPhysicalFallback(std::vector<RecoveryIndex::View::Change>& changes) {
        FatalCheck(Fits(0), "the complete eligible Device census must satisfy its proven demand");
        ApplyChanges(changes);
        for (std::size_t u = 0; u < checkpoints_.points.size(); ++u) {
            if (!checkpoints_.baseline[u] || work_.dropped.contains(u) ||
                Resolve(checkpoints_.points[u].hash, false).Available())
                continue;
            DropPoint(u);
            ++work_.stats.fallback_units;
            ObserveGdsScore(work_.trace, {checkpoints_.points[u].hash, CacheTier::kDevice,
                                          GdsScoreObservation::Cause::kCapacityFallback, checkpoints_.points[u].tokens,
                                          0, checkpoints_.points[u].stamp, 0, 0, work_.stats.watermark});
        }
        return true;
    }

    const RecoveryIndex::Entry& Route(const ContentHash& hash) const {
        return preview_ ? preview_->At(hash, work_.view) : work_.view.At(hash);
    }
    RecoveryIndex::Entry Resolve(const ContentHash& hash, bool allow_copy) const {
        return preview_ ? preview_->Resolve(hash, work_.view, allow_copy) : work_.view.Resolve(hash, allow_copy);
    }
    std::size_t NumTiers() const { return store_.HostPool() ? 2 : 1; }
    const BlockPool& Pool(std::size_t tier) const { return tier == 0 ? store_.DevicePool() : *store_.HostPool(); }
    std::int32_t Depth(const CacheKey* key) const {
        const auto* node = key ? store_.Boundaries().Find(key->content_hash) : nullptr;
        return node ? node->boundary_tokens : 0;
    }
    void EnsureLayout() {
        if (layout_) return;
        layout_ = store_.RecoveryDependencies().Layout({});
        for (auto& tier : components_)
            for (auto& component : tier)
                if (const auto* key = ComponentKey(component)) component.position = layout_->Position(*key);
    }
    // A resolver path inside one prefix page differs only in block ordinal.
    // Preservation and Host holds collect sets, so overlapping runs may visit a key twice.
    template <typename F>
    static bool VisitPagePaths(std::span<const RecoveryIndex::Path> paths, F&& visit) {
        for (const auto& [first, last] : paths) {
            if (first.content_hash != last.content_hash || first.page_offset > last.page_offset) return false;
        }
        for (const auto& path : paths) {
            auto key = path.first;
            for (;;) {
                visit(key);
                if (key.page_offset == path.last.page_offset) break;
                ++key.page_offset;
            }
        }
        return true;
    }
    template <typename F>
    void Visit(std::span<const RecoveryIndex::Path> paths, F&& f) {
        if (paths.empty() || (!layout_ && VisitPagePaths(paths, f))) return;
        EnsureLayout();
        for (auto interval : layout_->Intervals(paths))
            for (auto p = interval.first; p < interval.past_end; ++p) f(layout_->KeyAt(p));
    }
    // Placement trials may interleave with loss selection. Update eligibility at
    // the changed position and reconcile dirty routes after the view commits or rolls back.
    void MarkDropRoute(std::size_t unit) {
        // A rolled-back route is reconciled against the restored view on the next read.
        if (work_.coverage) work_.dirty_routes.insert(unit);
        if (unavailable_) changed_availability_.insert(unit);
        for (auto& index : drop_indices_)
            if (index) index->changed_routes.insert(unit);
    }
    void UpdateDropWeight(DropIndex& index, std::size_t pos, DropRelief delta) {
        if (!index.range_totals.empty()) index.range_totals.erase(pos / DropIndex::relief_block_size);
        auto& run = index.intervals[index.tier].At(pos);
        run.relief += delta;
        if (run.users == 1) {
            index.relief[run.owners - 1] += delta;
            index.dirty.insert(run.owners - 1);
        }
    }
    void UpdateDropComponent(std::size_t tier, std::size_t c, bool present) {
        const auto component = CopyInfo(tier, c);
        if (tier == 1 && work_.coverage && work_.coverage->free_host) {
            auto& free = *work_.coverage->free_host;
            if (component.position) free.at_position[*component.position] = c;
            if (present && (!component.position || work_.coverage->counts.users[1][*component.position] == 0))
                free.available.insert(c);
            else
                free.available.erase(c);
        }
        if (!component.position) return;
        for (auto& index : drop_indices_) {
            if (!index) continue;
            const auto pos = *component.position;
            if (!index->component_at[tier].empty()) index->component_at[tier][pos] = c;
            if (tier != index->tier) continue;
            const auto sign = present ? 1 : -1;
            if (index->tier == 0 && !index->eligible.empty()) index->eligible[pos] = present;
            UpdateDropWeight(
                *index, pos,
                {static_cast<double>(sign) / Pool(tier).Packing(component.group), component.demoted ? 0 : sign});
        }
    }
    void UpdateDropCopy(const CacheKey& key, bool present) {
        if (!drop_indices_[0] && !drop_indices_[1]) return;
        const auto pos = layout_->Position(key);
        if (!pos) return;
        for (auto& index : drop_indices_) {
            if (!index) continue;
            index->copy_order.clear();
            if (present)
                index->copies.insert(*pos);
            else
                index->copies.erase(*pos);
            if (index->tier == 1) {
                const auto sign = present ? 1 : -1;
                UpdateDropWeight(*index, *pos, {static_cast<double>(sign) / Pool(1).Packing(key.group_id), sign});
            }
        }
    }
    std::vector<ContentHash> ApplyChanges(std::span<const RecoveryIndex::View::Change> changes) {
        if (changes.empty()) return {};
        auto changed = work_.view.ApplyAndReport(changes);
        for (const auto& hash : changed)
            if (auto it = checkpoints_.by_hash.find(hash); it != checkpoints_.by_hash.end()) {
                MarkDropRoute(it->second);
                RecordUndo(RouteUndo{it->second});
            }
        if (preview_) {
            work_.coverage.reset();
            work_.dirty_routes.clear();
        }
        return changed;
    }
    std::optional<RecoveryIndex::View::Change> RecordRemoval(std::size_t tier, std::size_t c) {
        if (!work_.removed[tier].insert(c).second) return std::nullopt;
        UpdateDropComponent(tier, c, false);
        const auto copy = CopyInfo(tier, c);
        capacity_[tier]->Remove(copy.group, copy.location);
        RecordUndo(RemovalUndo{tier, c});
        if (copy.key != nullptr)
            return RecoveryIndex::View::Change{*copy.key, tier == 0 ? CacheTier::kDevice : CacheTier::kHost, false};
        return std::nullopt;
    }
    void Remove(std::size_t tier, std::size_t c) {
        if (auto change = RecordRemoval(tier, c)) ApplyChanges(std::span{&*change, 1});
    }
    bool ChangeCopy(const CacheKey& key, bool present, std::optional<CacheBlockLocation> location = std::nullopt) {
        if (present ? !work_.copies.insert(key).second : work_.copies.erase(key) == 0) return false;
        UpdateDropCopy(key, present);
        if (!location) location = store_.LocationOf(Pool(0), key.group_id, key);
        FatalCheck(location.has_value(), "a reserved copy has a Device source before commit");
        const auto bucket = store_.Groups()[key.group_id].Allocator().BucketOf(*location);
        auto& count = copy_blocks_by_bucket_[key.group_id][bucket];
        count += present ? 1 : -1;
        RecordUndo(CopyUndo{key, static_cast<std::size_t>(bucket), present});
        return true;
    }
    void DropPoint(std::size_t u) {
        if (!work_.dropped.insert(u).second) return;
        MarkDropRoute(u);
        RecordUndo(DropUndo{u});
    }
    // The tier's demand plus the Host copies this plan reserved: they occupy
    // their buckets before any new row does. Empty when a count overflows.
    std::optional<std::vector<BlockPlacementDemand>> ReservedDemand(std::size_t tier) const {
        auto demands = demand_[tier];
        for (std::size_t group = 0; group < demands.size(); ++group) {
            for (std::size_t bucket = 0; bucket < demands[group].blocks_by_bucket.size(); ++bucket) {
                const auto base = demands[group].blocks_by_bucket[bucket];
                const auto copies = copy_blocks_by_bucket_[group][bucket];
                if (base > std::numeric_limits<std::int64_t>::max() - copies) return std::nullopt;
                demands[group].blocks_by_bucket[bucket] = base + copies;
            }
        }
        return demands;
    }
    bool Fits(std::size_t tier) const {
        if (tier == 0 || work_.copies.empty()) return capacity_[tier]->Fits(demand_[tier]);
        const auto demands = ReservedDemand(tier);
        return demands.has_value() && capacity_[tier]->Fits(*demands);
    }
    // The empty parents the tier's demand still needs; zero exactly when it
    // fits. A selection that leaves this unchanged did not help.
    std::int64_t Shortfall(std::size_t tier) const {
        if (tier == 0 || work_.copies.empty()) return capacity_[tier]->ParentShortfall(demand_[tier]);
        const auto demands = ReservedDemand(tier);
        return demands ? capacity_[tier]->ParentShortfall(*demands) : std::numeric_limits<std::int64_t>::max();
    }
    // Both inputs are sorted unions. Shared positions retain this owner.
    template <typename Visit>
    static void Difference(std::span<const RecoveryInterval> old, std::span<const RecoveryInterval> keep, Visit visit) {
        std::size_t j = 0;
        for (auto [first, end] : old) {
            while (j < keep.size() && keep[j].past_end <= first) ++j;
            for (auto k = j; k < keep.size() && keep[k].first < end; ++k) {
                if (first < keep[k].first) visit(first, keep[k].first);
                first = std::max(first, keep[k].past_end);
                if (first >= end) break;
            }
            if (first < end) visit(first, end);
        }
    }
    void ChangeCoverage(Coverage& coverage, std::size_t unit, std::size_t tier,
                        std::span<const RecoveryInterval> before, std::span<const RecoveryInterval> after, int delta) {
        auto& counts = coverage.counts;
        Difference(before, after, [&](auto first, auto end) {
            for (auto p = first; p < end; ++p) {
                auto& users = counts.users[tier][p];
                users += delta;
                counts.owners[tier][p] ^= unit + 1;
                if (tier == 1 && coverage.free_host && (users == 0 || (delta == 1 && users == 1))) {
                    auto& free = *coverage.free_host;
                    const auto at = free.at_position.find(p);
                    if (at == free.at_position.end() || work_.removed[1].contains(at->second)) continue;
                    const auto c = at->second;
                    if (users == 0)
                        free.available.insert(c);
                    else
                        free.available.erase(c);
                }
            }
        });
    }
    bool CountsTowardsCoverage(std::size_t unit) const {
        // Every physical input of a preview route is already excluded from the
        // candidate census. Keep its lineage for fallback scoring, but count only
        // routes that can contribute a victim on their chosen tier.
        return checkpoints_.baseline[unit] && !work_.dropped.contains(unit) &&
               !(preview_ && preview_->Holds(checkpoints_.points[unit].hash));
    }
    std::shared_ptr<Coverage> Cover() {
        ProfileSpan profile_span{"Planner::Cover"};
        EnsureLayout();
        if (work_.coverage && work_.dirty_routes.empty()) return work_.coverage;
        if (work_.coverage) {
            auto& next = *work_.coverage;
            for (auto unit : work_.dirty_routes) {
                const auto& after = Route(checkpoints_.points[unit].hash);
                const bool active = CountsTowardsCoverage(unit);
                for (std::size_t tier = 0; tier < 2; ++tier) {
                    auto& previous = next.paths[unit][tier];
                    auto updated = active ? layout_->Intervals(tier ? after.host_paths : after.device_paths)
                                          : std::vector<RecoveryInterval>{};
                    if (updated == previous) continue;
                    ChangeCoverage(next, unit, tier, previous, updated, -1);
                    ChangeCoverage(next, unit, tier, updated, previous, 1);
                    previous = std::move(updated);
                }
                next.routes[unit] = RouteState::Of(after);
                next.active[unit] = active;
            }
            work_.dirty_routes.clear();
            return work_.coverage;
        }
        auto coverage = std::make_shared<Coverage>();
        auto& counts = coverage->counts;
        auto& result = *coverage;
        result.routes.reserve(checkpoints_.points.size());
        result.paths.resize(checkpoints_.points.size());
        result.active.reserve(checkpoints_.points.size());
        std::array<std::vector<std::int64_t>, 2> delta{std::vector<std::int64_t>(layout_->Size() + 1),
                                                       std::vector<std::int64_t>(layout_->Size() + 1)};
        std::array<std::vector<std::size_t>, 2> owner_delta{std::vector<std::size_t>(layout_->Size() + 1),
                                                            std::vector<std::size_t>(layout_->Size() + 1)};
        for (std::size_t unit = 0; unit < checkpoints_.points.size(); ++unit) {
            auto route = Route(checkpoints_.points[unit].hash);
            const bool active = CountsTowardsCoverage(unit);
            if (active)
                for (std::size_t tier = 0; tier < 2; ++tier) {
                    auto& paths = result.paths[unit][tier];
                    paths = layout_->Intervals(tier == 0 ? route.device_paths : route.host_paths);
                    for (const auto range : paths) {
                        ++delta[tier][range.first];
                        --delta[tier][range.past_end];
                        owner_delta[tier][range.first] ^= unit + 1;
                        owner_delta[tier][range.past_end] ^= unit + 1;
                    }
                }
            result.routes.push_back(RouteState::Of(route));
            result.active.push_back(active);
        }
        for (std::size_t tier = 0; tier < 2; ++tier) {
            counts.users[tier].resize(layout_->Size());
            counts.owners[tier].resize(layout_->Size());
            std::int64_t users = 0;
            std::size_t owners = 0;
            for (std::size_t position = 0; position < layout_->Size(); ++position) {
                users += delta[tier][position];
                owners ^= owner_delta[tier][position];
                counts.users[tier][position] = users;
                counts.owners[tier][position] = owners;
            }
        }
        work_.dirty_routes.clear();
        work_.coverage = coverage;
        return coverage;
    }
    bool Preserve(bool allow_copy) {
        ProfileSpan profile_span{"Planner::Preserve"};
        KeySet needed;
        std::vector<RecoveryIndex::Path> required;
        if (!unavailable_ || preview_) {
            unavailable_.emplace();
            for (std::size_t u = 0; u < checkpoints_.points.size(); ++u)
                if (checkpoints_.baseline[u] && !work_.dropped.contains(u) &&
                    !Route(checkpoints_.points[u].hash).Available())
                    unavailable_->insert(u);
        } else {
            for (auto u : changed_availability_) {
                if (checkpoints_.baseline[u] && !work_.dropped.contains(u) &&
                    !Route(checkpoints_.points[u].hash).Available())
                    unavailable_->insert(u);
                else
                    unavailable_->erase(u);
            }
        }
        changed_availability_.clear();
        for (auto u : *unavailable_) {
            if (!allow_copy) return false;
            const auto route = Resolve(checkpoints_.points[u].hash, true);
            if (!route.Available()) return false;
            required.insert(required.end(), route.host_paths.begin(), route.host_paths.end());
        }
        bool copyable = true;
        Visit(required, [&](const CacheKey& key) {
            if (work_.view.Present(key, CacheTier::kHost) || store_.HasReservedHostKey(key)) return;
            const auto metadata = store_.Groups()[key.group_id].Index().EvictionMetadataFor(Pool(0), key);
            if (!metadata || metadata->demoted || metadata->last_access_epoch == CacheStore::kSupersededAccessEpoch) {
                copyable = false;
                return;
            }
            needed.insert(key);
        });
        if (!copyable) return false;
        std::vector<RecoveryIndex::View::Change> changes;
        for (const auto& key : needed) {
            if (ChangeCopy(key, true)) changes.push_back({key, CacheTier::kHost, true});
        }
        ApplyChanges(changes);
        return true;
    }
    bool FundHost(bool allow_loss) {
        if (Fits(1)) return true;
        // With no Host copy to release and no clean Disk copy, only a logical
        // Host point can fund the demand. Its coverage is empty, so drop the
        // points that release its lower-tier copies without building it.
        if (components_[1].empty() && !store_.DiskPool()) {
            // Without a Host copy or a reservation no point has Host relief, so
            // a logical Host drop could only pay for building its index.
            if (!allow_loss || work_.copies.empty()) return false;
            while (Drop(1))
                if (Fits(1)) return true;
            return false;
        }
        auto coverage = Cover();
        // A copy unused by the selected legal routes is a placement victim,
        // irrespective of its old aged rank. Recheck after every logical drop.
        std::vector<RecoveryIndex::View::Change> changes;
        for (;;) {
            if (!coverage->free_host) {
                auto& free = coverage->free_host.emplace();
                free.at_position.reserve(components_[1].size());
                for (std::size_t c = 0; c < components_[1].size(); ++c) {
                    const auto p = components_[1][c].position;
                    if (p) free.at_position[*p] = c;
                    if (!work_.removed[1].contains(c) && (!p || coverage->counts.users[1][*p] == 0))
                        free.available.insert(free.available.end(), c);
                }
            }
            auto& available = coverage->free_host->available;
            while (!available.empty()) {
                const auto c = *available.begin();
                if (auto change = RecordRemoval(1, c)) changes.push_back(*change);
                if (Fits(1)) break;
            }
            // These copies have no surviving route users. Refresh their shared
            // checkpoints together before choosing a Disk substitute or a logical loss.
            ApplyChanges(changes);
            changes.clear();
            if (Fits(1)) return true;
            // Replacing an eligible Host key with the same published Disk
            // key leaves Host-or-Disk coverage unchanged. Price the added
            // reads on selected routes from their shared consumer counts;
            // do not clone and resolve a full plan for every clean key.
            // A copy whose bucket the demand does not need is lost for nothing,
            // so price only the copies that bring the demand closer to fitting.
            // Two copies sharing a parent free it only together and so help
            // neither alone; the cheapest copy overall remains the fallback.
            std::optional<std::size_t> clean, any_clean;
            double least_cost = std::numeric_limits<double>::infinity();
            double least_cost_overall = std::numeric_limits<double>::infinity();
            if (store_.DiskPool()) {
                const auto shortfall = Shortfall(1);
                for (std::size_t c = 0; c < components_[1].size(); ++c) {
                    const auto& component = components_[1][c];
                    // An unpositioned copy serves no route, so the free pass
                    // above has already taken it.
                    const auto* key = ComponentKey(component);
                    if (work_.removed[1].contains(c) || !key || !component.position ||
                        !work_.view.Present(*key, CacheTier::kDisk))
                        continue;
                    const double rank = store_.UsesGds() ? store_.EvictionConfig().disk_block_costs[component.group] *
                                                               coverage->counts.users[1][*component.position] *
                                                               Pool(1).Packing(component.group)
                                                         : 0;
                    if (!any_clean || rank < least_cost_overall) {
                        least_cost_overall = rank;
                        any_clean = c;
                    }
                    capacity_[1]->Remove(component.group, component.location);
                    const bool helps = Shortfall(1) < shortfall;
                    capacity_[1]->Restore(component.group, component.location);
                    if (helps && (!clean || rank < least_cost)) {
                        least_cost = rank;
                        clean = c;
                    }
                }
                if (!clean) clean = any_clean;
            }
            if (clean) {
                Remove(1, *clean);
                FatalCheck(Preserve(false), "a same-key Disk copy must preserve the Host route");
                ++work_.stats.host_clean_copies_released;
                if (Fits(1)) return true;
                coverage = Cover();
                continue;
            }
            if (!allow_loss || !Drop(1)) return false;
            if (Fits(1)) return true;
            coverage = Cover();
        }
    }
    std::pair<double, std::int32_t> Benefit(std::size_t u, std::span<const RouteState> routes,
                                            std::span<const std::size_t> nearest = {}) const {
        const auto& cost = *store_.EvictionConfig().prefill_cost;
        double without = cost.Between(0, checkpoints_.points[u].tokens);
        std::int32_t fallback = 0;
        const auto parent_of = [&](std::size_t child) {
            if (!nearest.empty()) return nearest[child];
            const auto& hash = checkpoints_.points[child].parent;
            const auto it = hash ? checkpoints_.by_hash.find(*hash) : checkpoints_.by_hash.end();
            return it == checkpoints_.by_hash.end() ? DropIndex::missing : it->second;
        };
        for (auto parent = parent_of(u); parent != DropIndex::missing; parent = parent_of(parent)) {
            const auto& route = routes[parent];
            if (work_.dropped.contains(parent) || !route.available) continue;
            const double candidate =
                route.disk_read_cost + cost.Between(checkpoints_.points[parent].tokens, checkpoints_.points[u].tokens);
            if (candidate < without) {
                without = candidate;
                fallback = checkpoints_.points[parent].tokens;
            }
            if (route.disk_read_cost == 0) break;
        }
        return {std::max(0.0, without - routes[u].disk_read_cost), fallback};
    }
    bool Drop(std::size_t tier) {
        ProfileSpan span{"Planner::Drop"};
        auto index = std::move(drop_indices_[tier]);
        if (!index) index = BuildDropIndex(tier);
        {
            ProfileSpan prologue_span{"Drop::Prologue"};
            RefreshDropPrologue(*index);
        }
        std::size_t chosen = DropIndex::missing;
        for (;;) {
            const auto first = index->order.First();
            if (!first) {
                drop_indices_[tier] = std::move(index);
                return false;
            }
            // A pinned State keeps the point resident on the Device tier, so a
            // loss can only happen above it. Its copies stay releasable there.
            if (tier == 0 && held_[*first]) {
                BlockVictim(*index, *first);
                continue;
            }
            chosen = *first;
            break;
        }
        const auto [ordinary, score, fresh, sequence, u] = *index->ranks[chosen];
        const auto second = index->order.Second(chosen);
        const bool rejected = fresh && ordinary && second && std::get<0>(*index->ranks[*second]) &&
                              score < std::get<1>(*index->ranks[*second]);
        // The committed debug trace contains every eligible score in publication order.
        if (spdlog::should_log(spdlog::level::debug)) {
            for (std::size_t v = 0; v < checkpoints_.points.size(); ++v) {
                if (!index->ranks[v]) continue;
                ObserveGdsScore(
                    work_.trace,
                    {checkpoints_.points[v].hash, tier ? CacheTier::kHost : CacheTier::kDevice,
                     GdsScoreObservation::Cause::kJointRoutes, checkpoints_.points[v].tokens, index->fallback[v],
                     tier ? checkpoints_.points[v].host_stamp : checkpoints_.points[v].stamp, index->relief[v].blocks,
                     std::get<1>(*index->ranks[v]), tier ? work_.stats.host_watermark : work_.stats.watermark});
            }
        }
        if (rejected) {
            work_.fresh_rejections.push_back(checkpoints_.points[u].hash);
            ++work_.stats.logical_rejections;
            ++work_.stats.retention_rejections;
        } else {
            ++work_.stats.logical_evictions;
            if (ordinary) {
                ++work_.stats.evicted_units;
                auto& watermark = tier == 0 ? work_.stats.watermark : work_.stats.host_watermark;
                watermark = std::max(watermark, score);
            } else
                ++work_.stats.demoted_units;
        }
        if (!index->routes[u].device_ready) ++work_.stats.mixed_tier_units;
        using Cause = GdsScoreObservation::Cause;
        ObserveGdsScore(work_.trace, {checkpoints_.points[u].hash, tier == 0 ? CacheTier::kDevice : CacheTier::kHost,
                                      rejected   ? Cause::kRejection
                                      : ordinary ? Cause::kEviction
                                                 : Cause::kDemotion,
                                      checkpoints_.points[u].tokens, index->fallback[u],
                                      tier == 0 ? checkpoints_.points[u].stamp : checkpoints_.points[u].host_stamp,
                                      index->relief[u].blocks, score,
                                      tier == 0 ? work_.stats.watermark : work_.stats.host_watermark});
        {
            ProfileSpan point_span{"Drop::Point"};
            DropPoint(u);
            ReleaseDroppedPoint(*index, u);
        }
        drop_indices_[tier] = std::move(index);
        return true;
    }

    std::optional<std::set<std::size_t>> unavailable_;
    std::unordered_set<std::size_t> changed_availability_;
    std::array<std::unique_ptr<DropIndex>, 2> drop_indices_;
    // consumer may treat components_[tier] as the complete residency view.
    const CacheStore& store_;
    const std::chrono::steady_clock::time_point started_;
    const AdmissionCandidateConstraints* const constraints_;
    const AdmissionCandidateConstraints* host_exclusions_{};
    RecoveryIndex::PlacementProtection* protection_{nullptr};
    const PublicationPreview* const preview_;
    std::shared_ptr<const RecoveryLayout> layout_;

    std::array<std::vector<Component>, 2> components_;
    // The dense Device view. When it is in use the range is the only Device
    // census: no record per copy exists, and each copy's group, location and
    // key are read from its layout position when a release needs them.
    bool using_device_view_{false};
    std::span<const CacheBlockRef* const> device_pages_;
    std::span<const std::uint32_t> device_groups_;
    // Keys of components the layout does not cover. A deque keeps earlier
    // keys addressable while later components are admitted.
    std::deque<CacheKey> component_keys_;
    std::pmr::monotonic_buffer_resource scratch_{};
    std::array<FlatHashMap<CacheBlockLocation, std::size_t>, 2> by_location_;
    Work work_;
    Checkpoints& checkpoints_;
    std::vector<bool> held_;
    std::array<std::vector<BlockPlacementDemand>, 2> demand_;
    std::vector<std::vector<std::int64_t>> copy_blocks_by_bucket_;
    std::array<std::unique_ptr<CacheEvictionPlan>, 2> capacity_;
    std::vector<Undo> undo_;
    std::vector<std::size_t> trials_;
};
}  // namespace

PlannedEviction TieredVictims(std::shared_ptr<const TieredGdsPlan> plan, std::pmr::memory_resource* resource) {
    PlannedEviction result;
    auto& set = result.victims.emplace_back(resource);
    set.exact_removal = true;
    set.members.reserve(plan->device_removals.size());
    for (const auto& member : plan->device_removals)
        set.members.push_back({member.group, member.location, false, member.request_reclaim});
    result.gds = std::make_unique<GdsEvictionCommit>();
    result.gds->tiered = std::move(plan);
    return result;
}

namespace {
// Try the existing physical candidate order before building logical ownership
// for the whole pool. Every removal must preserve the available recovery points.
std::shared_ptr<TieredGdsPlan> TryMirroredPlacement(const CacheStore& store, CacheTier tier,
                                                    const AdmissionCandidateConstraints& constraints,
                                                    std::span<const BlockPlacementDemand> demands,
                                                    std::chrono::steady_clock::time_point started,
                                                    std::optional<RecoveryIndex::PlacementProtection>& protection,
                                                    bool try_protected) {
    ProfileSpan span{"Gds::TryMirroredPlacement"};
    const bool device = tier == CacheTier::kDevice;
    const auto& pool = device ? store.DevicePool() : *store.HostPool();
    const auto& mirror = device ? *store.HostPool() : store.DevicePool();
    CacheEvictionCandidates candidates{store.Groups(), pool, CheckpointAging{}};
    std::vector<TieredGdsPlan::Member> prefix;
    auto next = [&]() -> std::optional<TieredGdsPlan::Member> {
        const auto c = candidates.Next(constraints.request_reclaim_candidates, constraints.protected_locations,
                                       constraints.request_reclaim_locations, [](CacheBlockLocation) { return false; });
        if (!c) return std::nullopt;
        return TieredGdsPlan::Member{c->group_id, c->location,
                                     store.Groups()[c->group_id].Index().KeyOf(pool, c->location),
                                     constraints.request_reclaim_locations.contains(c->location)};
    };
    for (;;) {
        ProfileSpan pass_span{protection ? "Mirrored::Protect" : "Mirrored::Plain"};
        CacheEvictionPlan capacity{pool, store.Groups()};
        auto plan = std::make_shared<TieredGdsPlan>();
        auto& removals = device ? plan->device_removals : plan->host_removals;
        std::size_t replay = 0, skipped = 0;
        const bool fits = capacity.SelectUntilFits(demands, [&] {
            for (;;) {
                auto member = replay < prefix.size() ? std::optional{prefix[replay++]} : next();
                if (!member) return false;
                if (member->key && protection && protection->Required(*member->key)) {
                    if (++skipped >= 16384) return false;
                    continue;
                }
                if (member->key && !protection &&
                    !store.Groups()[member->group].Index().Contains(mirror, *member->key)) {
                    // Replay this first unmirrored entry along with the accepted prefix.
                    removals.push_back(std::move(*member));
                    return false;
                }
                capacity.Remove(member->group, member->location);
                removals.push_back(std::move(*member));
                return true;
            }
        });
        if (fits) {
            RecoveryIndex::View view{store.RecoveryDependencies()};
            if (constraints.publication) constraints.publication->Apply(view);
            std::vector<RecoveryIndex::View::Change> changes;
            changes.reserve(removals.size());
            for (const auto& member : removals)
                if (member.key) changes.push_back({*member.key, tier, false});
            const auto changed = view.ApplyAndReport(changes);
            if (std::ranges::all_of(changed, [&](const auto& hash) { return device && view.At(hash).Available(); })) {
                plan->stats.watermark = store.Checkpoints().Watermark();
                plan->stats.host_watermark = store.Checkpoints().HostWatermark();
                plan->stats.committed_plans = 1;
                plan->stats.device_copies_released = plan->device_removals.size();
                plan->stats.planning_nanoseconds =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started)
                        .count();
                return plan;
            }
        }
        // A partially mirrored Device is the general case: the cursor pass
        // releases exactly the copies a protection keeps free, in the same
        // order the rest of the plan uses, so replaying this census under a
        // protection would repeat that work at a higher cost.
        if (protection || !try_protected || device) return nullptr;
        prefix = std::move(removals);
        {
            ProfileSpan protect_span{"Mirrored::BuildProtection"};
            protection.emplace(store.RecoveryDependencies(), tier);
        }
    }
}
// The mirrored leaf supplies the same logical key on Host. Check current
// ownership and group/bucket capacity before selecting the physical block.
std::shared_ptr<TieredGdsPlan> SelectPublishedMirrors(const CacheStore& store,
                                                      const AdmissionCandidateConstraints& constraints,
                                                      std::span<const BlockPlacementDemand> demands,
                                                      std::chrono::steady_clock::time_point started) {
    const auto& device = store.DevicePool();
    for (const auto& group : store.Groups())
        if (group.Index().HasDemotedEntries(device)) return nullptr;
    CacheEvictionPlan capacity{device, store.Groups()};
    auto plan = std::make_shared<TieredGdsPlan>();
    bool fits = false;
    std::size_t skipped = 0;
    store.RecoveryDependencies().VisitDeviceMirrors([&](const CacheKey& key) {
        const auto group = key.group_id;
        const auto location = store.LocationOf(device, group, key);
        const auto& index = store.Groups()[group].Index();
        if (!location || constraints.protected_locations.contains(*location) ||
            constraints.request_reclaim_locations.contains(*location) || !index.OrderedCandidateAt(device, *location))
            return ++skipped < 256;
        capacity.Remove(group, *location);
        plan->device_removals.push_back({group, *location, key, false});
        fits = capacity.Fits(demands);
        return !fits;
    });
    if (!fits) return nullptr;
    plan->stats.watermark = store.Checkpoints().Watermark();
    plan->stats.host_watermark = store.Checkpoints().HostWatermark();
    plan->stats.committed_plans = 1;
    plan->stats.device_copies_released = plan->device_removals.size();
    plan->stats.planning_nanoseconds =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count();
    return plan;
}
// An optional replica can use only Host capacity outside existing recovery
// paths. Keep a single candidate cursor across rows. A failed bucket can
// leave tentative capacity for a later row in another bucket; minimize the
// final cut against only the accepted rows before committing it.
TieredHostAllocation PlaceOptionalHostCopies(const CacheStore& store, std::span<const std::uint32_t> groups,
                                             std::span<const std::int32_t> buckets,
                                             std::chrono::steady_clock::time_point started) {
    RecoveryIndex::PlacementProtection protection{store.RecoveryDependencies(), CacheTier::kHost};
    const auto& pool = *store.HostPool();
    const auto& cached = store.Groups();
    CacheEvictionPlan capacity{pool, cached};
    CacheEvictionCandidates candidates{cached, pool, CheckpointAging{}};
    std::pmr::monotonic_buffer_resource scratch;
    const CacheEvictionCandidates::LocationSet empty{&scratch};
    auto plan = std::make_shared<TieredGdsPlan>();
    std::vector<bool> accepted(groups.size(), false);
    auto demand = EmptyBlockDemands(store);
    const auto next = [&] {
        while (auto candidate = candidates.Next({}, empty, empty, [](CacheBlockLocation) { return false; })) {
            const auto& index = cached[candidate->group_id].Index();
            const auto key = index.KeyOf(pool, candidate->location);
            if (key && protection.Required(*key)) continue;
            capacity.Remove(candidate->group_id, candidate->location);
            plan->host_removals.push_back({candidate->group_id, candidate->location, key, false});
            return true;
        }
        return false;
    };
    std::size_t placed = 0;
    for (std::size_t row = 0; row < groups.size(); ++row) {
        auto& count = demand[groups[row]].blocks_by_bucket[buckets[row]];
        ++count;
        if (capacity.SelectUntilFits(demand, next)) {
            accepted[row] = true;
            ++placed;
        } else {
            --count;
        }
    }
    if (placed != groups.size()) {
        // Keep old candidates ahead of new ones when either is sufficient.
        auto& victims = plan->host_removals;
        std::vector<bool> keep(victims.size());
        for (auto i = victims.size(); i > 0; --i) {
            const auto& member = victims[i - 1];
            capacity.Restore(member.group, member.location);
            if (!capacity.Fits(demand)) {
                capacity.Remove(member.group, member.location);
                keep[i - 1] = true;
            }
        }
        std::size_t i = 0;
        std::erase_if(victims, [&](const auto&) { return !keep[i++]; });
    }
    plan->stats.watermark = store.Checkpoints().Watermark();
    plan->stats.host_watermark = store.Checkpoints().HostWatermark();
    plan->stats.committed_plans = 1;
    plan->stats.host_copy_rejections = groups.size() - placed;
    plan->stats.planning_nanoseconds =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count();
    return {std::move(plan), std::move(accepted), placed};
}
}  // namespace

std::optional<PlannedEviction> PlanTieredDeviceEviction(const CacheStore& store,
                                                        const AdmissionCandidateConstraints& constraints,
                                                        std::span<const BlockPlacementDemand> demands,
                                                        std::pmr::memory_resource* resource) {
    ProfileSpan profile_span{"Gds::TieredPlanAttempt"};
    const auto started = std::chrono::steady_clock::now();
    std::optional<RecoveryIndex::PlacementProtection> protection;
    if (!store.DiskPool() && !constraints.publication && store.HostPool()) {
        if (auto plan = SelectPublishedMirrors(store, constraints, demands, started))
            return TieredVictims(std::move(plan), resource);
    }
    std::optional<Planner::Checkpoints> checkpoints;
    if (!store.WritesBackEvictions() && !store.DiskPool()) {
        if (auto plan =
                TryMirroredPlacement(store, CacheTier::kDevice, constraints, demands, started, protection, true))
            return TieredVictims(std::move(plan), resource);
    }
    Planner planner{store, &constraints, checkpoints, started};
    if (!planner.FitDevice(demands, protection ? &*protection : nullptr)) return std::nullopt;
    auto result = TieredVictims(planner.Finish(), resource);
    return result;
}

std::optional<PlannedEviction> PlanTieredCompaction(const CacheStore& store,
                                                    const AdmissionCandidateConstraints& constraints,
                                                    const CacheKey& key, std::pmr::memory_resource* resource) {
    ProfileSpan profile_span{"Gds::TieredPlanAttempt"};
    std::optional<Planner::Checkpoints> checkpoints;
    Planner planner{store, &constraints, checkpoints, std::chrono::steady_clock::now()};
    if (!planner.ReleaseDeviceCopy(key)) return std::nullopt;
    return TieredVictims(planner.Finish(), resource);
}

TieredHostAllocation PlanTieredHostAllocation(const CacheStore& store, std::span<const std::uint32_t> groups,
                                              std::span<const std::int32_t> buckets,
                                              std::span<const std::size_t> segment_ends, bool allow_logical_loss,
                                              bool prefix) {
    ProfileSpan profile_span{"Gds::HostPlanAttempt"};
    auto demand = EmptyBlockDemands(store);
    for (std::size_t i = 0; i < groups.size(); ++i) ++demand[groups[i]].blocks_by_bucket[buckets[i]];
    CacheEvictionPlan empty{*store.HostPool(), store.Groups()};
    if (empty.Fits(demand)) {
        auto plan = std::make_shared<TieredGdsPlan>();
        plan->stats.watermark = store.Checkpoints().Watermark();
        plan->stats.host_watermark = store.Checkpoints().HostWatermark();
        return {std::move(plan), std::vector<bool>(groups.size(), true), segment_ends.size()};
    }
    const auto started = std::chrono::steady_clock::now();
    if (!store.DiskPool() && !store.WritesBackEvictions()) {
        std::pmr::monotonic_buffer_resource scratch;
        const AdmissionCandidateConstraints empty_constraints{&scratch};
        const bool optional_rows =
            !allow_logical_loss && !prefix && segment_ends.size() == groups.size() &&
            std::ranges::equal(segment_ends, std::views::iota(std::size_t{1}, groups.size() + 1));
        std::optional<RecoveryIndex::PlacementProtection> protection;
        if (auto plan = TryMirroredPlacement(store, CacheTier::kHost, empty_constraints, demand, started, protection,
                                             !optional_rows))
            return {std::move(plan), std::vector<bool>(groups.size(), true), segment_ends.size()};
        if (optional_rows) return PlaceOptionalHostCopies(store, groups, buckets, started);
    }
    std::optional<Planner::Checkpoints> checkpoints;
    Planner planner{store, nullptr, checkpoints, started};
    std::vector<bool> accepted(groups.size(), false);
    // A failed single-row trial restores exactly the same Work and demand.
    // Reuse that result only until another segment changes the plan.
    std::set<std::pair<std::uint32_t, std::int32_t>> failed_rows;
    std::size_t first = 0, count = 0;
    for (auto end : segment_ends) {
        _assert(end >= first && end <= groups.size(), "Host segments cover rows in order");
        const auto row = end - first == 1 ? std::optional{std::pair{groups[first], buckets[first]}} : std::nullopt;
        const bool rejected = row && failed_rows.contains(*row);
        if (!rejected && planner.AddHostRows(groups.subspan(first, end - first), buckets.subspan(first, end - first),
                                             allow_logical_loss)) {
            std::fill(accepted.begin() + first, accepted.begin() + end, true);
            ++count;
            failed_rows.clear();
        } else {
            if (prefix) break;
            if (row && !rejected) failed_rows.insert(*row);
        }
        first = end;
    }
    auto plan = planner.Finish();
    if (!allow_logical_loss) {
        auto counted = std::make_shared<TieredGdsPlan>(*plan);
        counted->stats.host_copy_rejections = std::ranges::count(accepted, false);
        plan = std::move(counted);
    }
    return {std::move(plan), std::move(accepted), count};
}
void VisitGdsHostCleaningCandidates(const CacheStore& store, const std::function<bool(HostCleaningCandidate)>& visit) {
    ProfileSpan profile_span{"Gds::CleaningAttempt"};
    std::optional<Planner::Checkpoints> checkpoints;
    Planner{store, nullptr, checkpoints, std::chrono::steady_clock::now()}.VisitCleaningCandidates(visit);
}

}  // namespace tokenspeed
