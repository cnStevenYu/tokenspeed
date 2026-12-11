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
#include "cache/coordinator/gds_profile.h"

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
#include "cache/coordinator/gds_source_index.h"
#include "cache/coordinator/gds_drop_index.h"
#include "cache/coordinator/gds_copy_relief.h"
#include "cache/coordinator/gds_capacity_units.h"
#include "cache/coordinator/gds_candidate_index.h"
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
    std::pmr::monotonic_buffer_resource scratch;
    RecoveryIndex::View view;
    std::shared_ptr<Coverage> coverage;
    std::pmr::unordered_set<std::size_t> dirty_routes;
    std::array<std::pmr::unordered_set<std::size_t>, 2> removed;
    std::pmr::unordered_set<CacheKey, CacheKeyHash> copies;
    std::pmr::unordered_set<std::size_t> dropped;
    GdsEvictionStats stats;
    GdsTrace trace;
    std::vector<ContentHash> fresh_rejections;
    explicit Work(const RecoveryIndex& index)
        : view{index},
          dirty_routes{&scratch},
          removed{std::pmr::unordered_set<std::size_t>{&scratch}, std::pmr::unordered_set<std::size_t>{&scratch}},
          copies{&scratch},
          dropped{&scratch} {}
    Work(const Work&) = delete;
    Work& operator=(const Work&) = delete;
};
// The scalar facts a plan reads from a recovery route. A logical drop keeps
// each point's paths separately as layout intervals, so the plan copies these
// flags instead of every route's path vectors.
struct RouteState {
    bool available{};
    bool device_ready{};
    bool disk_recoverable{};
    double disk_read_cost{};
    double load_read_cost{std::numeric_limits<double>::infinity()};
    bool operator==(const RouteState&) const = default;
    static RouteState Of(const RecoveryIndex::Entry& entry) {
        return {entry.Available(), entry.device_ready, entry.disk_recoverable, entry.disk_read_cost,
                entry.load_read_cost};
    }
};
struct Coverage {
    // Per point: its route's flags and layout intervals, so a route change is
    // applied as a difference between the old and new interval sets.
    std::vector<RouteState> routes;
    std::vector<std::shared_ptr<const GdsCoveragePaths>> paths;
    std::vector<bool> active;
    std::vector<std::size_t> owners;
    std::unordered_map<std::size_t, std::size_t> units_by_owner;
    std::array<GdsRouteCoverage, 2> counts;
    std::unique_ptr<GdsCandidateFrontier> catalogue_free_host;
};

// Physical ordering proposes placements. Only Drop() authorizes logical loss.
// Both tiers use the same route overlay, ownership census and GDS decisions.
class Planner {
    struct RemovalUndo {
        std::size_t tier;
        std::vector<std::size_t> components;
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
            std::optional<Checkpoints>& checkpoints, std::chrono::steady_clock::time_point started,
            GdsPlanDiagnostics* diagnostics)
        : store_{store},
          diagnostics_{diagnostics},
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
        capacity_units_[0].emplace(store.DevicePool(), store.Groups().size());
        if (store.HostPool()) capacity_units_[1].emplace(*store.HostPool(), store.Groups().size());
        for (std::size_t group = 0; group < copy_blocks_by_bucket_.size(); ++group)
            copy_blocks_by_bucket_[group].assign(store.Groups()[group].Allocator().ShardCount(), 0);
        work_.stats.watermark = store.Checkpoints().Watermark();
        work_.stats.host_watermark = store.Checkpoints().HostWatermark();
        if (store.HostPool()) capacity_[1] = std::make_unique<CacheEvictionPlan>(*store.HostPool(), store.Groups());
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
    bool FitDevice(std::span<const BlockPlacementDemand> demand) {
        auto cpu_profile = CpuProfile(GdsProfileStage::FitDevice, 0);
        ProfileSpan profile_span{"Planner::FitDevice"};
        if (!capacity_[0]) capacity_[0] = std::make_unique<CacheEvictionPlan>(Pool(0), store_.Groups());
        demand_[0].assign(demand.begin(), demand.end());
        if (Fits(0)) return cpu_profile.Return(true);
        GatherCandidates(0, constraints_);
        if (Fits(0)) return cpu_profile.Return(true);
        while (!Fits(0))
            // The score order refuses devices a pinned State or a shared page
            // keeps alive. Physical capacity still cuts the demand out of the
            // eligible census and charges each resulting loss.
            if (!ReleaseDevicePressure()) return cpu_profile.Return(ReleaseDeviceByCapacity());
        return cpu_profile.Return(true);
    }

    bool AddHostRows(std::span<const std::uint32_t> groups, std::span<const std::int32_t> buckets, bool allow_loss) {
        auto cpu_profile = CpuProfile(GdsProfileStage::AddHostRows, 1);
        EnsureHostCandidates();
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
        auto cpu_profile = CpuProfile(GdsProfileStage::Finish, -1);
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
        // Order the small scalar classes first, then compare hashes only
        // within equal depth/group classes. The final order is unchanged.
        SortGdsCoordinates(copies,
                           [](const RankedCopy& copy) { return (std::uint64_t{copy.kv} << 32) | copy.key->group_id; });
        SortGdsCoordinates(copies,
                           [](const RankedCopy& copy) { return static_cast<std::uint32_t>(copy.depth) ^ 0x80000000u; });
        for (std::size_t first = 0; first < copies.size();) {
            auto end = first + 1;
            const auto& head = copies[first];
            while (end < copies.size() && copies[end].depth == head.depth && copies[end].kv == head.kv &&
                   copies[end].key->group_id == head.key->group_id)
                ++end;
            std::ranges::sort(std::span{copies}.subspan(first, end - first),
                              [](const RankedCopy& a, const RankedCopy& b) {
                                  const auto& lhs = a.key->content_hash;
                                  const auto& rhs = b.key->content_hash;
                                  if (lhs != rhs) {
                                      if (lhs.digest() && rhs.digest()) return *lhs.digest() < *rhs.digest();
                                      return lhs.ToString() < rhs.ToString();
                                  }
                                  return a.key->page_offset < b.key->page_offset;
                              });
            first = end;
        }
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
                if (work_.copies.contains(key)) return true;
                const auto location = store_.LocationOf(Pool(1), key.group_id, key);
                if (!location) return true;
                const auto c = ComponentIdAtLocation(1, *location);
                return c && work_.removed[1].contains(*c);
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
        std::vector<std::size_t> cleaning_candidates;
        for (std::size_t c = 0; c < CandidateCount(1); ++c)
            if (Offered(1, c)) cleaning_candidates.push_back(c);
        // Non-binary packing sums must retain the Host eviction order.
        std::ranges::sort(cleaning_candidates, [&](auto a, auto b) { return CandidateBefore(1, a, b); });
        for (auto c : cleaning_candidates) {
            if (!Offered(1, c)) continue;
            const auto component = CopyInfo(1, c);
            if (!component.position) continue;
            const auto value = coverage->counts[1].At(*component.position);
            if (value.users != 1) continue;
            sizes[coverage->units_by_owner.at(value.owners)] += 1.0 / Pool(1).Packing(component.group);
        }
        for (std::size_t u = 0; u < checkpoints_.points.size(); ++u) {
            if (!checkpoints_.baseline[u] || held_[u] || sizes[u] <= 0) continue;
            const auto [without, fallback] = WithoutPoint(u, coverage->routes);
            const double benefit = std::max(0.0, without - coverage->routes[u].load_read_cost);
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
    struct CandidateView {
        Planner& planner;
        std::size_t tier;
        GdsCandidateCatalogue& catalogue;
        std::size_t slots_count;
        bool coordinate_order{false};
        bool base_enabled{true};
        GdsCandidateRangeView slots;
        GdsCandidateRangeView positions;
        std::unordered_set<std::size_t> excluded;
        std::unordered_map<std::size_t, std::size_t> extra_positions;
        CandidateView(Planner& planner, std::size_t tier, GdsCandidateCatalogue& catalogue)
            : planner{planner},
              tier{tier},
              catalogue{catalogue},
              slots_count{catalogue.Slots()},
              slots{catalogue.BySlot(), this, Less},
              positions{catalogue.ByPosition(), this, Less} {}
        static bool Less(const void* context, std::size_t a, std::size_t b) {
            const auto& view = *static_cast<const CandidateView*>(context);
            if (a < view.slots_count && b < view.slots_count) {
                if (view.coordinate_order) return view.catalogue.Find(a)->position < view.catalogue.Find(b)->position;
                return view.catalogue.Before(a, b);
            }
            if (a < view.slots_count) return true;
            if (b < view.slots_count) return false;
            return a < b;
        }
        bool Offered(std::size_t c) const {
            if (planner.work_.removed[tier].contains(c) || excluded.contains(c)) return false;
            if (c >= slots_count) return c - slots_count < planner.components_[tier].size();
            const auto* info = catalogue.Find(c);
            return base_enabled && info && info->offered;
        }
        void Set(std::size_t c, bool present) {
            const auto copy = planner.CopyInfo(tier, c);
            GdsCandidateSummary value;
            if (present && Offered(c))
                value = {1.0 / planner.Pool(tier).Packing(copy.group),
                         !copy.demoted,
                         1,
                         c,
                         copy.position ? kNoGdsCandidate : c,
                         planner.capacity_units_[tier]->Weight(copy.group)};
            value.revision = catalogue.NextRevision();
            if (c < slots_count) {
                slots.SetLeaf(catalogue.SlotLeaf(c), value);
                if (copy.position) positions.SetLeaf(catalogue.PositionLeaf(c), value);
            } else {
                slots.Set(c, value);
                if (copy.position) positions.Set(*copy.position, value);
            }
        }
        GdsCapacitySummary Capacity(std::size_t first, std::size_t end) const {
            const auto base = catalogue.CapacityInRange(first, end);
            if (base_enabled && (!positions.Modified() || positions.Revision(first, end) == base.revision)) return base;
            return positions.Capacity(first, end);
        }
        void ExcludeAll() {
            base_enabled = false;
            slots.Clear();
            positions.Clear();
        }
        void Exclude(CacheBlockLocation location) {
            if (const auto id = catalogue.Find(location)) {
                excluded.insert(*id);
                Set(*id, false);
            }
        }
        std::size_t At(std::size_t position) const {
            const auto extra = extra_positions.find(position);
            const auto c = extra == extra_positions.end() ? catalogue.AtPosition(position) : extra->second;
            return c != kNoGdsCandidate && Offered(c) ? c : kNoGdsCandidate;
        }
    };
    struct CandidateIdLess {
        const Planner* planner;
        std::size_t tier;
        bool operator()(std::size_t a, std::size_t b) const {
            const auto* view = planner->candidate_views_[tier].get();
            return view ? CandidateView::Less(view, a, b) : a < b;
        }
    };
    using Rank = std::tuple<bool, double, bool, std::uint64_t, std::size_t>;
    enum class DeviceBatchKind : std::size_t { kBacked, kOther };
    struct DeviceBatch {
        std::shared_ptr<const std::vector<RecoveryInterval>> ranges;
        double relief{0};
        std::int64_t relief_units{0};
        std::optional<Rank> rank;
    };
    static std::size_t BatchUnits(std::size_t points) {
        if (points > std::numeric_limits<std::size_t>::max() / 2) throw std::length_error("GDS batch count overflow");
        return points * 2 + 1;
    }
    struct DropIndex {
        static constexpr auto missing = std::numeric_limits<std::size_t>::max();
        std::size_t tier;
        // Per point: its route's flags and whether it counts towards coverage.
        std::vector<RouteState> routes;
        std::vector<bool> active;
        std::array<GdsDropCoverage, 2> intervals;
        std::vector<std::shared_ptr<const GdsCoveragePaths>> paths;
        std::unordered_set<std::size_t> copies;
        std::vector<DropRelief> relief;
        std::vector<std::vector<std::size_t>> children;
        std::vector<std::size_t> nearest;
        std::vector<std::optional<Rank>> ranks;
        std::vector<std::int32_t> fallback;
        DropPriority order;
        std::vector<std::array<DeviceBatch, 2>> batches;
        DropPriority batch_order;
        std::set<std::size_t, CandidateIdLess> unowned;
        std::unique_ptr<GdsCandidateFrontier> catalogue_unowned;
        bool unowned_queued{false};
        bool unowned_dirty{false};
        bool logical_ready;
        bool host_positions_ready{false};
        std::unordered_set<std::size_t> dirty;
        std::unordered_set<std::size_t> changed_routes;
        // Points this plan can no longer make progress on: a pinned State that
        // forbids losing them, or a point whose copies are all shared.
        std::unordered_set<std::size_t> blocked;
        static constexpr std::size_t relief_block_size = 256;
        std::unordered_map<std::size_t, DropRelief> range_totals;
        DropIndex(const Planner* planner, std::size_t tier, std::size_t points)
            : tier{tier},
              routes(points),
              active(points),
              paths(points),
              relief(points),
              children(points),
              nearest(points, missing),
              ranks(points),
              fallback(points),
              order(points),
              batches(tier == 0 ? points : 0),
              batch_order(tier == 0 ? BatchUnits(points) : 0),
              unowned{CandidateIdLess{planner, 0}},
              logical_ready{tier != 0} {}
    };

    DropRelief PageRelief(const DropIndex& index, std::size_t pos) const {
        DropRelief result;
        const auto tier = index.tier;
        const auto c = ComponentIdAt(index, tier, pos);
        if (c != DropIndex::missing && !work_.removed[tier].contains(c)) {
            const auto component = CopyInfo(tier, c);
            result = {1.0 / Pool(tier).Packing(component.group), !component.demoted,
                      capacity_units_[tier]->Weight(component.group)};
        }
        if (tier == 1 && index.copies.contains(pos)) {
            result.blocks += 1.0 / Pool(1).Packing(layout_->KeyAt(pos).group_id);
            ++result.ordinary;
            result.units += capacity_units_[1]->Weight(layout_->KeyAt(pos).group_id);
        }
        return result;
    }

    DropRelief RangeRelief(const DropIndex& index, std::size_t tier, std::size_t first, std::size_t end) const {
        if (tier != index.tier) return {};
        if (end - first == 1) return PageRelief(index, first);
        if (candidate_views_[tier]) {
            const auto value = candidate_views_[tier]->Capacity(first, end);
            DropRelief result{capacity_units_[tier]->Blocks(value.units), value.ordinary, value.units};
            if (tier == 1) result += copy_relief_->Query(first, end);
            return result;
        }
        DropRelief result;
        for (auto p = first; p < end; ++p) result += PageRelief(index, p);
        return result;
    }

    DropRelief SplitRelief(DropIndex& index, std::size_t tier, std::size_t first, std::size_t end) const {
        constexpr auto width = DropIndex::relief_block_size;
        if (tier != index.tier || end - first < 2 * width) return RangeRelief(index, tier, first, end);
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
        auto cpu_profile = CpuProfile(GdsProfileStage::BuildDropIndex, static_cast<int>(tier));
        ProfileSpan span{tier == 0 ? "Planner::BuildDropIndex(Device)" : "Planner::BuildDropIndex(Host)"};
        EnsureLayout();
        if (!capacity_[0]) GatherCandidates(0, nullptr);
        if (tier == 1 && !copy_relief_) {
            std::vector<GdsCopyRelief::Entry> copies;
            copies.reserve(work_.copies.size());
            for (const auto& key : work_.copies)
                if (const auto position = layout_->Position(key))
                    copies.push_back(
                        {*position, 1.0 / Pool(1).Packing(key.group_id), capacity_units_[1]->Weight(key.group_id)});
            copy_relief_.emplace(layout_->Size(), std::move(copies));
        }
        auto index = std::make_unique<DropIndex>(this, tier, checkpoints_.points.size());
        if (host_candidates_ready_) PrepareHostPositions(*index);
        for (const auto& key : work_.copies)
            if (const auto pos = layout_->Position(key)) index->copies.insert(*pos);
        const auto coverage = Cover();
        for (std::size_t t = 0; t < 2; ++t)
            index->intervals[t].Bind(coverage->counts[t], coverage->owners, coverage->units_by_owner);
        std::vector<std::size_t> lineage;
        {
            ProfileSpan authoring_span{"DropIndex::Authoring"};
            auto cpu_subprofile = CpuProfile(GdsProfileStage::DropIndexAuthoring, static_cast<int>(tier));
            for (std::size_t u = 0; u < checkpoints_.points.size(); ++u) {
                const auto& parent = checkpoints_.points[u].parent;
                auto it = parent ? checkpoints_.by_hash.find(*parent) : checkpoints_.by_hash.end();
                if (it == checkpoints_.by_hash.end())
                    lineage.push_back(u);
                else
                    index->children[it->second].push_back(u);
                index->routes[u] = coverage->routes[u];
                index->active[u] = coverage->active[u];
                index->paths[u] = coverage->paths[u];
            }
        }
        index->intervals[tier].Initialize(
            layout_->Size(), [&](auto first, auto end) { return RangeRelief(*index, tier, first, end); },
            [&](auto u, auto value) { index->relief[u] += value; });
        if (tier == 0) InitializeUnowned(*index);
        for (std::size_t i = 0; i < lineage.size(); ++i) {
            const auto parent = lineage[i];
            for (auto u : index->children[parent]) {
                index->nearest[u] = FallbackForChildren(*index, parent);
                lineage.push_back(u);
            }
        }
        {
            ProfileSpan ranks_span{"DropIndex::Ranks"};
            auto cpu_subprofile = CpuProfile(GdsProfileStage::DropIndexRanks, static_cast<int>(tier));
            for (std::size_t u = 0; u < checkpoints_.points.size(); ++u) RefreshRank(*index, u);
        }
        return index;
    }

    double FractionalBlocks(const DropIndex& index, std::size_t u) const {
        auto cpu_profile = CpuProfile(GdsProfileStage::FractionalBlocks, static_cast<int>(index.tier));
        return capacity_units_[index.tier]->Blocks(index.relief[u].units);
    }

    void EnsureHostCandidates() {
        if (store_.HostPool() && !host_candidates_ready_) GatherCandidates(1, constraints_);
    }

    void PrepareHostPositions(DropIndex& index) {
        if (index.host_positions_ready || !store_.HostPool()) return;
        EnsureHostCandidates();
        index.host_positions_ready = true;
    }

    void QueueUnowned(DropIndex& index) {
        index.unowned_dirty = false;
        const bool any =
            index.catalogue_unowned ? index.catalogue_unowned->First().has_value() : !index.unowned.empty();
        const auto id = index.batches.size() * 2;
        if (!any && index.unowned_queued) {
            index.batch_order.Erase(id);
            index.unowned_queued = false;
        } else if (any && !index.unowned_queued) {
            index.batch_order.Insert(id, true, 0, false, 0);
            index.unowned_queued = true;
        }
    }
    void SetUnowned(DropIndex& index, std::size_t c, bool include) {
        if (index.catalogue_unowned) {
            if (const auto position = CopyInfo(0, c).position) index.catalogue_unowned->Refresh(*position);
        } else if (include && !work_.removed[0].contains(c))
            index.unowned.insert(c);
        else
            index.unowned.erase(c);
        index.unowned_dirty = true;
    }
    std::optional<std::size_t> FirstUnowned(DropIndex& index) const {
        if (index.catalogue_unowned) return index.catalogue_unowned->First();
        return index.unowned.empty() ? std::nullopt : std::optional{*index.unowned.begin()};
    }
    void InitializeUnowned(DropIndex& index) {
        if (auto* view = candidate_views_[0].get()) {
            index.catalogue_unowned = std::make_unique<GdsCandidateFrontier>(
                view->positions, view->slots, view, CandidateView::Less, view->coordinate_order);
            index.intervals[0].Unowned({0, layout_->Size()},
                                       [&](auto first, auto end) { index.catalogue_unowned->Add(first, end); });
            QueueUnowned(index);
            return;
        }
        for (std::size_t c = 0; c < components_[0].size(); ++c)
            if (!components_[0][c].position && !work_.removed[0].contains(c)) SetUnowned(index, c, true);
        index.intervals[0].Unowned({0, layout_->Size()}, [&](auto first, auto end) {
            for (auto pos = first; pos < end; ++pos) {
                const auto c = ComponentIdAt(index, 0, pos);
                if (c != DropIndex::missing && !work_.removed[0].contains(c)) SetUnowned(index, c, true);
            }
        });
    }

    void MarkDeviceBatchOwner(DropIndex& index, std::size_t pos) {
        if (ComponentIdAt(index, 0, pos) == DropIndex::missing) return;
        const auto& run = index.intervals[0].At(pos);
        if (run.users == 1) index.dirty.insert(run.owners - 1);
    }

    // Boundaries describe proposed changes; eligibility comes from the live
    // candidate overlay. Physical Host removal never clears a reserved promise.
    struct SourceProjection final : GdsSourceProjection {
        const Planner& planner;
        const DropIndex& index;
        std::array<std::vector<RecoveryInterval>, 2> ranges;
        int lower;
        int qualification;
        SourceProjection(const Planner& planner, const DropIndex& index,
                         std::array<std::vector<RecoveryInterval>, 2> ranges, int lower, int qualification)
            : planner{planner}, index{index}, ranges{std::move(ranges)}, lower{lower}, qualification{qualification} {}
        static std::optional<bool> Inside(std::span<const RecoveryInterval> ranges, RecoveryInterval range) {
            const auto at = std::lower_bound(ranges.begin(), ranges.end(), range.first,
                                             [](auto a, auto first) { return a.past_end <= first; });
            if (at == ranges.end() || at->first >= range.past_end) return false;
            if (at->first <= range.first && at->past_end >= range.past_end) return true;
            return std::nullopt;
        }
        std::int64_t Eligible(std::size_t tier, RecoveryInterval range) const {
            if (range.past_end - range.first == 1) {
                const auto c = planner.ComponentIdAt(index, tier, range.first);
                const auto physical = c != DropIndex::missing &&
                                      (qualification == 0 || planner.CopyInfo(tier, c).demoted == (qualification == 2));
                return physical || (tier == 1 && qualification != 2 && index.copies.contains(range.first));
            }
            const auto value = planner.candidate_views_[tier]
                                   ? planner.candidate_views_[tier]->Capacity(range.first, range.past_end)
                                   : GdsCapacitySummary{};
            auto count = qualification == 0   ? value.eligible
                         : qualification == 1 ? value.ordinary
                                              : value.eligible - value.ordinary;
            if (tier == 1 && planner.copy_relief_ && qualification != 2)
                count += planner.copy_relief_->Query(range.first, range.past_end).ordinary;
            return count;
        }
        std::optional<std::size_t> SingleTier(RecoveryInterval range) const {
            const auto device = Inside(ranges[0], range), host = Inside(ranges[1], range);
            if (!device || !host || *device == *host) return std::nullopt;
            return *device ? 0 : 1;
        }
        std::size_t Mode(std::size_t tier, RecoveryInterval range) const {
            const auto value = planner.candidate_views_[tier]
                                   ? planner.candidate_views_[tier]->Capacity(range.first, range.past_end)
                                   : GdsCapacitySummary{};
            auto all = value.eligible;
            if (tier == 1 && planner.copy_relief_)
                all += planner.copy_relief_->Query(range.first, range.past_end).ordinary;
            const auto effective = qualification && Eligible(tier, range) == all ? 0 : qualification;
            return tier == 0 ? static_cast<std::size_t>(effective * 3 + lower + 1) : 9 + effective;
        }
        std::uint64_t Revision(std::size_t tier, RecoveryInterval range) const {
            return planner.candidate_views_[tier]
                       ? planner.candidate_views_[tier]->Capacity(range.first, range.past_end).revision
                       : 0;
        }
        std::optional<GdsSourceSummary> Project(RecoveryInterval range,
                                                const GdsSourceSummary& sources) const override {
            if (const auto change = Uniform(range, sources)) return sources.Project(*change);
            const auto tier = SingleTier(range);
            if (!tier || !planner.candidate_views_[*tier]) return std::nullopt;
            const auto bit = static_cast<std::uint8_t>(1 << *tier);
            const auto eligible = Eligible(*tier, range);
            if (!eligible) return sources;
            std::optional<std::uint8_t> single;
            for (std::uint8_t mask = 0; mask < 16; ++mask)
                if (sources.counts[mask]) {
                    if (single) {
                        single.reset();
                        break;
                    }
                    single = mask;
                }
            // A uniform source needs only the eligible count, including a
            // sparse qualification pattern; no leaf walk is necessary.
            if (single && eligible <= sources.counts[*single]) {
                const auto changed = GdsSourceTransform{bit, 0, lower}.Apply(*single);
                auto result = sources;
                result.counts[*single] -= eligible;
                result.counts[changed] += eligible;
                return result;
            }
            const auto revision = Revision(*tier, range);
            const auto cached = planner.candidate_views_[*tier]->catalogue.JointSources(range, Mode(*tier, range),
                                                                                        sources.revision, revision);
            if (cached) return GdsSourceSummary{*cached, sources.revision};
            // The two Device source classes partition all eligible removals.
            // Reuse their summaries when a logical loss first asks for both.
            if (*tier == 0 && lower == -1) {
                const auto mode = Mode(*tier, range);
                std::array<std::optional<std::array<std::int64_t, 16>>, 2> parts;
                for (std::size_t kind = 0; kind < parts.size(); ++kind) {
                    std::int64_t possible = 0;
                    for (std::uint8_t mask = 1; mask < 16; mask += 2)
                        if (static_cast<std::size_t>((mask & 14) != 0) == kind) possible += sources.counts[mask];
                    parts[kind] = possible ? planner.candidate_views_[0]->catalogue.JointSources(
                                                 range, mode + kind + 1, sources.revision, revision)
                                           : std::optional{sources.counts};
                }
                if (parts[0] && parts[1]) {
                    auto result = sources;
                    for (std::size_t mask = 0; mask < result.counts.size(); ++mask)
                        result.counts[mask] = (*parts[0])[mask] + (*parts[1])[mask] - sources.counts[mask];
                    planner.candidate_views_[0]->catalogue.RememberJointSources(range, mode, sources.revision, revision,
                                                                                result.counts);
                    return result;
                }
            }
            return std::nullopt;
        }
        void Remember(RecoveryInterval range, const GdsSourceSummary& sources,
                      const GdsSourceSummary& result) const override {
            const auto tier = SingleTier(range);
            if (!tier || !planner.candidate_views_[*tier]) return;
            planner.candidate_views_[*tier]->catalogue.RememberJointSources(range, Mode(*tier, range), sources.revision,
                                                                            Revision(*tier, range), result.counts);
        }
        std::optional<GdsSourceTransform> Uniform(RecoveryInterval range,
                                                  const GdsSourceSummary& sources) const override {
            GdsSourceTransform result{0, 0, lower};
            for (std::size_t tier = 0; tier < 2; ++tier) {
                const auto inside = Inside(ranges[tier], range);
                if (!inside) return std::nullopt;
                if (!*inside) continue;
                const auto bit = static_cast<std::uint8_t>(1 << tier);
                const auto present = sources.Present(bit);
                if (!present) continue;
                const auto eligible = Eligible(tier, range);
                if (!eligible) continue;
                if (eligible != present) return std::nullopt;
                result.remove |= bit;
            }
            return result;
        }
    };
    static void MergeRanges(std::vector<RecoveryInterval>& ranges) {
        std::ranges::sort(ranges, {}, &RecoveryInterval::first);
        std::size_t used = 0;
        for (auto range : ranges) {
            if (used && ranges[used - 1].past_end >= range.first)
                ranges[used - 1].past_end = std::max(ranges[used - 1].past_end, range.past_end);
            else
                ranges[used++] = range;
        }
        ranges.resize(used);
    }
    std::vector<RecoveryInterval> ExclusiveRanges(const DropIndex& index, std::size_t u, std::size_t tier,
                                                  bool state_copies) const {
        std::vector<RecoveryInterval> ranges;
        for (const auto range : (*index.paths[u])[tier])
            index.intervals[tier].Exclusive(range, u + 1,
                                            [&](auto first, auto end) { ranges.push_back({first, end}); });
        if (state_copies)
            for (const auto& group : store_.Groups()) {
                if (!store_.GroupIsState(group.Id())) continue;
                const CacheKey key{.group_id = group.Id(), .content_hash = checkpoints_.points[u].hash};
                if (const auto pos = layout_->Position(key)) ranges.push_back({*pos, *pos + 1});
            }
        MergeRanges(ranges);
        return ranges;
    }
    double ProjectedRecoveryCost(const DropIndex& index, std::size_t u, const SourceProjection& projection,
                                 const std::vector<std::uint64_t>* prepared) const {
        auto cpu_profile = CpuProfile(GdsProfileStage::ReferenceRecoveryCost, static_cast<int>(index.tier));
        const auto [without, fallback] = WithoutPoint(u, index.routes, index.nearest);
        const auto& hash = checkpoints_.points[u].hash;
        std::vector<std::uint64_t> proposal = prepared ? *prepared : std::vector<std::uint64_t>{};
        if (!prepared)
            for (std::size_t tier = 0; tier < 2; ++tier) {
                proposal.push_back(projection.ranges[tier].size());
                for (const auto range : projection.ranges[tier]) {
                    const auto value = candidate_views_[tier]
                                           ? candidate_views_[tier]->Capacity(range.first, range.past_end)
                                           : GdsCapacitySummary{};
                    proposal.insert(proposal.end(), {range.first, range.past_end, value.revision});
                }
            }
        proposal.push_back(static_cast<std::uint64_t>(projection.lower + 1));
        const auto slot = projection.lower < 0 ? index.tier : 2 + static_cast<std::size_t>(projection.lower == 0);
        const auto load = preview_ && preview_->Holds(hash)
                              ? std::optional{Route(hash).load_read_cost}
                              : work_.view.LoadCost(hash, layout_, projection, proposal, slot);
        return load ? std::min(without, *load) : without;
    }
    double LogicalRecoveryCost(DropIndex& index, std::size_t u) {
        auto cpu_profile = CpuProfile(GdsProfileStage::LogicalRecoveryCost, static_cast<int>(index.tier));
        if (!work_.copies.empty() && !copy_relief_) {
            std::vector<GdsCopyRelief::Entry> copies;
            for (const auto& key : work_.copies)
                if (const auto pos = layout_->Position(key))
                    copies.push_back(
                        {*pos, 1.0 / Pool(1).Packing(key.group_id), capacity_units_[1]->Weight(key.group_id)});
            copy_relief_.emplace(layout_->Size(), std::move(copies));
        }
        SourceProjection projection{
            *this,
            index,
            {ExclusiveRanges(index, u, 0, true),
             store_.HostPool() ? ExclusiveRanges(index, u, 1, true) : std::vector<RecoveryInterval>{}},
            -1,
            0};
        return ProjectedRecoveryCost(index, u, projection, nullptr);
    }

    void RefreshLogicalRank(DropIndex& index, std::size_t u) {
        if (auto& rank = index.ranks[u]) {
            index.order.Erase(u);
            rank.reset();
        }
        if (!checkpoints_.baseline[u] || work_.dropped.contains(u) || index.blocked.contains(u)) return;
        if (index.tier != 0 && held_[u]) return;
        index.relief[u].blocks = FractionalBlocks(index, u);
        const auto relief = index.relief[u];
        if (relief.blocks <= 0) return;
        const auto [without, fallback] = WithoutPoint(u, index.routes, index.nearest);
        const double cost = LogicalRecoveryCost(index, u);
        const double stamp = index.tier == 0 ? checkpoints_.points[u].stamp : checkpoints_.points[u].host_stamp;
        index.fallback[u] = fallback;
        const auto rank = work_.view.RankScore(checkpoints_.points[u].hash, index.tier,
                                               {stamp, cost, relief.blocks, relief.ordinary != 0,
                                                checkpoints_.points[u].fresh, checkpoints_.points[u].sequence});
        index.ranks[u] = {std::get<0>(rank), std::get<1>(rank), std::get<2>(rank), std::get<3>(rank), u};
        index.order.Insert(u, relief.ordinary != 0, std::get<1>(*index.ranks[u]), checkpoints_.points[u].fresh,
                           checkpoints_.points[u].sequence);
    }

    void RefreshDeviceBatches(DropIndex& index, std::size_t u) {
        auto cpu_profile = CpuProfile(GdsProfileStage::BuildDeviceBatches, 0);
        auto& batches = index.batches[u];
        for (std::size_t kind = 0; kind < batches.size(); ++kind) {
            auto& batch = batches[kind];
            if (batch.rank) index.batch_order.Erase(u * 2 + kind);
            batch = DeviceBatch{};
        }
        if (!index.active[u] || work_.dropped.contains(u)) return;
        const auto ranges = std::make_shared<const std::vector<RecoveryInterval>>(ExclusiveRanges(index, u, 0, false));
        const auto sources = work_.view.Sources(layout_);
        std::vector<std::uint64_t> signature;
        signature.reserve(2 + ranges->size() * 6);
        signature.push_back(ranges->size());
        for (auto range : *ranges) {
            if (range.past_end - range.first == 1) {
                const auto c = ComponentIdAt(index, 0, range.first);
                const auto value = PageRelief(index, range.first);
                const auto backed = c != DropIndex::missing && work_.view.HasLowerCopy(layout_->KeyAt(range.first));
                signature.insert(signature.end(),
                                 {range.first, range.past_end, 1, static_cast<std::uint64_t>(value.units),
                                  static_cast<std::uint64_t>(value.ordinary), backed});
            } else {
                const auto value = candidate_views_[0]->Capacity(range.first, range.past_end);
                signature.insert(signature.end(),
                                 {range.first, range.past_end, 0, value.revision, 0, sources.Revision(range)});
            }
        }
        const auto relief = work_.view.DeviceBatchRelief(checkpoints_.points[u].hash, layout_, signature, [&] {
            RecoveryIndex::DeviceRelief result{};
            const auto& required = work_.view.RequiredRanges(checkpoints_.points[u].hash, layout_);
            for (std::size_t kind = 0; kind < batches.size(); ++kind) {
                SourceProjection projection{*this, index, {*ranges, {}}, kind == 0 ? 1 : 0, 0};
                SourceProjection ordinary{*this, index, {*ranges, {}}, kind == 0 ? 1 : 0, 1};
                for (std::size_t group = 0; group < required.size(); ++group) {
                    std::size_t next = 0;
                    for (auto needed : required[group]) {
                        while (next < ranges->size() && (*ranges)[next].past_end <= needed.first) ++next;
                        for (auto at = next; at < ranges->size() && (*ranges)[at].first < needed.past_end; ++at) {
                            const RecoveryInterval here{std::max(needed.first, (*ranges)[at].first),
                                                        std::min(needed.past_end, (*ranges)[at].past_end)};
                            if (here.first >= here.past_end) continue;
                            // State and split-window leaves already have a
                            // catalogue identity; querying the source tree
                            // would merge 16-bin summaries along every ancestor.
                            if (here.past_end - here.first == 1) {
                                const auto value = PageRelief(index, here.first);
                                if (value.units && work_.view.HasLowerCopy(layout_->KeyAt(here.first)) == (kind == 0)) {
                                    result[kind].units += value.units;
                                    result[kind].ordinary += value.ordinary;
                                }
                                continue;
                            }
                            const auto before = sources.Query(here, nullptr);
                            const auto change = projection.Uniform(here, before);
                            const auto after = change ? before.Project(*change) : sources.Query(here, &projection);
                            const auto removed = before.Present(1) - after.Present(1);
                            result[kind].units += removed * capacity_units_[0]->Weight(group);
                            const auto value = candidate_views_[0]->Capacity(here.first, here.past_end);
                            if (value.ordinary == value.eligible)
                                result[kind].ordinary += removed;
                            else if (value.ordinary)
                                result[kind].ordinary += before.Present(1) - sources.Query(here, &ordinary).Present(1);
                        }
                    }
                }
            }
            return result;
        });
        for (std::size_t kind = 0; kind < batches.size(); ++kind) {
            auto& batch = batches[kind];
            batch.ranges = ranges;
            batch.relief_units = relief[kind].units;
            const bool ordinary = relief[kind].ordinary != 0;
            if (!batch.relief_units) continue;
            batch.relief = capacity_units_[0]->Blocks(batch.relief_units);
            SourceProjection projection{*this, index, {*ranges, {}}, kind == 0 ? 1 : 0, 0};
            const auto cost = ProjectedRecoveryCost(index, u, projection, &signature);
            const auto rank =
                work_.view.RankScore(checkpoints_.points[u].hash, 2 + kind,
                                     {ordinary ? checkpoints_.points[u].stamp : 0, ordinary ? cost : 0, batch.relief,
                                      true, checkpoints_.points[u].fresh, checkpoints_.points[u].sequence});
            const double score = std::get<1>(rank);
            const auto id = u * 2 + kind;
            batch.rank = {std::get<0>(rank), score, std::get<2>(rank), std::get<3>(rank), id};
            index.batch_order.Insert(id, true, score, checkpoints_.points[u].fresh, checkpoints_.points[u].sequence);
        }
    }

    void RefreshRank(DropIndex& index, std::size_t u) {
        auto cpu_profile = CpuProfile(GdsProfileStage::RefreshRank, static_cast<int>(index.tier));
        ProfileSpan profile_span{"Planner::RefreshDropRank"};
        if (index.logical_ready) RefreshLogicalRank(index, u);
        if (index.tier == 0) RefreshDeviceBatches(index, u);
    }

    // Reconcile the routes whose residency or availability moved since the
    // last read, then reinsert the points whose relief or score changed. The
    // order is refreshed only here, so every caller sees one consistent rank.
    void RefreshDropPrologue(DropIndex& index) {
        auto cpu_profile = CpuProfile(GdsProfileStage::RefreshDropPrologue, static_cast<int>(index.tier));
        for (auto u : index.changed_routes) RefreshDropRoute(index, u);
        index.changed_routes.clear();
        for (auto u : index.dirty) RefreshRank(index, u);
        index.dirty.clear();
        if (index.tier == 0 && index.unowned_dirty) QueueUnowned(index);
    }

    // Whether a key stays readable without its Device copy: a resident Host or
    // Disk copy, or a reservation this plan already placed on Host.
    bool LowerTierReadable(const CacheKey& key) const { return work_.view.HasLowerCopy(key); }

    // A guaranteed prefix without lower copies cannot pass a shared WT trial.
    // The full trial still validates every route affected by the actual cut.
    bool SharedCutCannotPreserve() {
        auto cpu_profile = CpuProfile(GdsProfileStage::SharedCutCannotPreserve, 0);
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
            if (key && !LowerTierReadable(*key)) {
                doomed = true;
                break;
            }
            ++checked;
        }
        return doomed || checked == 0;
    }

    // Release only the selected fixed batch; its caller validates preservation
    // and reserves Host copies or separately authorizes a logical loss.
    bool ReleaseDeviceBatch(DropIndex& index, std::size_t u, DeviceBatchKind kind) {
        auto cpu_profile = CpuProfile(GdsProfileStage::ReleaseDevicePages, 0);
        std::vector<RecoveryIndex::View::Change> changes;
        const auto& batch = index.batches[u][static_cast<std::size_t>(kind)];
        const auto sources = work_.view.Sources(layout_);
        auto shortfall = Shortfall(0);
        std::int64_t since_check = 0;
        SourceProjection ordinary{*this, index, {*batch.ranges, {}}, kind == DeviceBatchKind::kBacked ? 1 : 0, 1};
        SourceProjection demoted{*this, index, {*batch.ranges, {}}, kind == DeviceBatchKind::kBacked ? 1 : 0, 2};
        std::array<std::vector<RecoveryInterval>, 2> classified;
        const auto& required = work_.view.RequiredRanges(checkpoints_.points[u].hash, layout_);
        for (std::size_t group = 0; group < required.size(); ++group) {
            auto& ranges = classified[store_.GroupIsState(group)];
            std::size_t next = 0;
            for (auto needed : required[group]) {
                while (next < batch.ranges->size() && (*batch.ranges)[next].past_end <= needed.first) ++next;
                for (auto at = next; at < batch.ranges->size() && (*batch.ranges)[at].first < needed.past_end; ++at) {
                    const RecoveryInterval here{std::max(needed.first, (*batch.ranges)[at].first),
                                                std::min(needed.past_end, (*batch.ranges)[at].past_end)};
                    if (here.first < here.past_end) ranges.push_back(here);
                }
            }
        }
        MergeRanges(classified[0]);
        // State groups name distinct required leaves. Keep their descriptors
        // separate so the ordered cut can use their catalogue identities.
        std::ranges::sort(classified[1], {}, &RecoveryInterval::first);
        const auto release = [&](RecoveryInterval here) {
            for (auto pos = here.past_end; pos > here.first && shortfall > 0;) {
                const auto c = ComponentIdAt(index, 0, --pos);
                if (c == DropIndex::missing) continue;
                if (auto change = RecordRemoval(0, c)) changes.push_back(*change);
                if (++since_check >= shortfall) {
                    shortfall = Shortfall(0);
                    since_check = 0;
                }
            }
            return shortfall > 0;
        };
        // Descending (demoted, State, coordinate) is the existing batch order.
        // Required group ranges classify State without inspecting candidate
        // pages, including interleaved groups in an appended layout.
        for (int klass = 3; klass >= 0 && shortfall > 0; --klass)
            for (auto it = classified[klass % 2].rbegin(); it != classified[klass % 2].rend() && shortfall > 0; ++it) {
                if (it->past_end - it->first == 1) {
                    const auto c = ComponentIdAt(index, 0, it->first);
                    if (c == DropIndex::missing) continue;
                    const auto copy = CopyInfo(0, c);
                    if (static_cast<int>(copy.demoted) != klass / 2) continue;
                    if (work_.view.HasLowerCopy(*copy.key) == (kind == DeviceBatchKind::kBacked)) release(*it);
                    continue;
                }
                sources.VisitSelected(
                    *it,
                    [&](auto here, const auto& value) -> std::optional<bool> {
                        const auto candidates = candidate_views_[0]->Capacity(here.first, here.past_end);
                        if (!candidates.eligible) return false;
                        const auto eligible =
                            klass / 2 ? candidates.eligible - candidates.ordinary : candidates.ordinary;
                        if (!eligible) return false;
                        const auto& projection = klass / 2 ? demoted : ordinary;
                        // Reuse the visited source node. An unresolved joint
                        // intersection descends once through VisitSelected,
                        // rather than restarting a query from the root.
                        const auto projected = projection.Project(here, value);
                        if (!projected) return std::nullopt;
                        const auto selected = value.Present(1) - projected->Present(1);
                        if (!selected) return false;
                        if (selected == static_cast<std::int64_t>(here.past_end - here.first) && eligible == selected)
                            return true;
                        return std::nullopt;
                    },
                    true, release);
            }
        if (changes.empty()) return false;
        ApplyChanges(changes);
        index.changed_routes.insert(u);
        return true;
    }

    void BlockDeviceBatch(DropIndex& index, std::size_t u, DeviceBatchKind kind) {
        auto& batch = index.batches[u][static_cast<std::size_t>(kind)];
        if (batch.rank) index.batch_order.Erase(u * 2 + static_cast<std::size_t>(kind));
        batch.rank.reset();
    }

    bool ReleaseDevicePressure() {
        auto cpu_profile = CpuProfile(GdsProfileStage::ReleaseDevicePressure, 0);
        if (!drop_indices_[0]) drop_indices_[0] = BuildDropIndex(0);
        auto& index = *drop_indices_[0];
        RefreshDropPrologue(index);
        const auto first = index.batch_order.First();
        if (first && *first == index.batches.size() * 2) {
            std::vector<RecoveryIndex::View::Change> changes;
            while (!Fits(0)) {
                const auto c = FirstUnowned(index);
                if (!c) break;
                FatalCheck(!work_.removed[0].contains(*c), "the unowned frontier never offers a removed copy");
                if (auto change = RecordRemoval(0, *c)) changes.push_back(*change);
            }
            ApplyChanges(changes);
            RefreshDropPrologue(index);
            return true;
        }
        if (!first) {
            // Shared/unowned copies retain the existing joint capacity recovery.
            if (!store_.WritesBackEvictions() && SharedCutCannotPreserve()) return false;
            Trial trial{*this};
            if (!ReleaseSharedDevicePages() || !Preserve(store_.WritesBackEvictions()) || !FundHost(true)) return false;
            trial.Commit();
            RefreshDropPrologue(index);
            return true;
        }
        const auto u = *first / 2;
        const auto kind = static_cast<DeviceBatchKind>(*first % 2);
        if (kind == DeviceBatchKind::kBacked) {
            const bool released = ReleaseDeviceBatch(index, u, kind);
            RefreshDropPrologue(index);
            if (!released) BlockDeviceBatch(index, u, kind);
            return true;
        }
        if (store_.WritesBackEvictions()) {
            bool released = false;
            {
                Trial trial{*this};
                if (ReleaseDeviceBatch(index, u, kind) && Preserve(true) && FundHost(true)) {
                    trial.Commit();
                    released = true;
                }
            }
            RefreshDropPrologue(index);
            if (released) return true;
        }
        if (held_[u]) {
            BlockDeviceBatch(index, u, kind);
            return true;
        }
        // Migration failure does not authorize loss: price the full logical
        // action independently before changing identity or watermarks.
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
        if (const auto* view = candidate_views_[0].get()) {
            std::pmr::monotonic_buffer_resource scratch;
            const CacheEvictionCandidates::LocationSet empty{&scratch};
            CacheEvictionCandidates candidates{store_.Groups(), Pool(0), CheckpointAging{}};
            while (auto c = candidates.Next(constraints_ ? std::span{constraints_->request_reclaim_candidates}
                                                         : std::span<const CacheEvictionCandidates::Candidate>{},
                                            constraints_ ? constraints_->protected_locations : empty,
                                            constraints_ ? constraints_->request_reclaim_locations : empty,
                                            [](CacheBlockLocation) { return false; })) {
                const auto id = ComponentIdAtLocation(0, c->location);
                if (id && view->Offered(*id) && !visit(*id)) return;
            }
            return;
        }
    }

    // A page no point owns alone still frees a block once every route that
    // needs it can be served from Host (or Disk). The trial validates exactly
    // that, so a page is only released with its routes already re-homed.
    // Oldest first: this cut keeps whatever the routes still need on Host, so
    // taking the least recently used pages first is what keeps the points the
    // score order would have kept.
    bool ReleaseSharedDevicePages() {
        auto cpu_profile = CpuProfile(GdsProfileStage::ReleaseSharedDevicePages, 0);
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
        auto cpu_profile = CpuProfile(GdsProfileStage::ReleaseDeviceByCapacity, 0);
        if (!AllEligibleDeviceFits()) return false;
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
                if (work_.dropped.contains(v) || !route.available || route.load_read_cost != 0) parents.push_back(v);
            }
        }
    }

    template <typename OnExclusiveLoss>
    void AdjustDropPath(DropIndex& index, std::size_t tier, std::size_t u, RecoveryInterval range, int delta,
                        OnExclusiveLoss on_loss) {
        index.intervals[tier].Adjust(range, u + 1, delta, [&](auto first, auto end, auto before, auto after) {
            const auto relief = SplitRelief(index, tier, first, end);
            if (before.users == 1 && tier == index.tier) {
                index.relief[before.owners - 1] -= relief;
                index.dirty.insert(before.owners - 1);
            }
            if (after.users == 1 && tier == index.tier) {
                index.relief[after.owners - 1] += relief;
                index.dirty.insert(after.owners - 1);
            }
            if (tier == 0 && index.tier == 0 && index.catalogue_unowned) {
                if (before.users == 0 && after.users != 0)
                    index.catalogue_unowned->Remove(first, end);
                else if (before.users != 0 && after.users == 0)
                    index.catalogue_unowned->Add(first, end);
                index.unowned_dirty = true;
            } else if (tier == 0 && index.tier == 0)
                for (auto pos = first; pos < end; ++pos) {
                    const auto c = ComponentIdAt(index, 0, pos);
                    if (c != DropIndex::missing) SetUnowned(index, c, after.users == 0);
                }
            if (after.users == 0) on_loss(first, end, after);
        });
    }

    void RefreshDropRoute(DropIndex& index, std::size_t u) {
        auto cpu_profile = CpuProfile(GdsProfileStage::RefreshDropRoute, static_cast<int>(index.tier));
        const auto& route = Route(checkpoints_.points[u].hash);
        const auto state = RouteState::Of(route);
        const bool active = CountsTowardsCoverage(u);
        const bool was_active = index.active[u];
        if (state == index.routes[u] && active == was_active && !index.changed_routes.contains(u)) return;
        const bool fallback_changed = was_active != active || index.routes[u].available != state.available ||
                                      index.routes[u].load_read_cost != state.load_read_cost;
        const auto updated = CoveragePaths(u, route, active);
        if (updated != index.paths[u])
            for (std::size_t t = 0; t < 2; ++t) {
                const auto& previous = (*index.paths[u])[t];
                const auto& next = (*updated)[t];
                const auto keep = [](auto, auto, auto&) {};
                Difference(previous, next,
                           [&](auto first, auto end) { AdjustDropPath(index, t, u, {first, end}, -1, keep); });
                Difference(next, previous,
                           [&](auto first, auto end) { AdjustDropPath(index, t, u, {first, end}, 1, keep); });
            }
        index.paths[u] = updated;
        index.active[u] = active;
        index.routes[u] = state;
        if (fallback_changed) MarkFallbackUsers(index, u);
        index.dirty.insert(u);
    }

    void ReleaseDropPage(DropIndex& index, std::size_t tier, std::size_t pos,
                         std::vector<RecoveryIndex::View::Change>& changes) {
        if (tier == 1 && index.tier == 0) MarkDeviceBatchOwner(index, pos);
        if (tier == index.tier && !index.range_totals.empty())
            index.range_totals.erase(pos / DropIndex::relief_block_size);
        const auto& key = layout_->KeyAt(pos);
        auto c = ComponentIdAt(index, tier, pos);
        if (c != DropIndex::missing)
            if (auto change = RecordRemoval(tier, c)) changes.push_back(*change);
        // Drop detaches its index while removing pages. Refresh its frontier
        // after the candidate view changes, even without an attached index.
        if (c != DropIndex::missing && tier == 0 && index.tier == 0) SetUnowned(index, c, false);
        if (tier == 1 && index.copies.erase(pos) && ChangeCopy(key, false)) {
            changes.push_back({key, CacheTier::kHost, false});
        }
    }

    void ReleaseDroppedPoint(DropIndex& index, std::size_t u) {
        auto cpu_profile = CpuProfile(GdsProfileStage::ReleaseDroppedPoint, static_cast<int>(index.tier));
        std::vector<RecoveryIndex::View::Change> changes;
        for (std::size_t t = 0; t < 2; ++t) {
            for (auto range : (*index.paths[u])[t])
                AdjustDropPath(index, t, u, range, -1, [&](auto first, auto end, auto& run) {
                    for (auto pos = first; pos < end; ++pos) ReleaseDropPage(index, t, pos, changes);
                });
            // The point's own State can also have an unused second copy.
            for (const auto& group : store_.Groups()) {
                if (!store_.GroupIsState(group.Id())) continue;
                const CacheKey key{.group_id = group.Id(), .content_hash = checkpoints_.points[u].hash};
                const auto pos = layout_->Position(key);
                if (!pos) continue;
                const auto run = index.intervals[t].At(*pos);
                const auto lost = t == index.tier ? PageRelief(index, *pos) : DropRelief{};
                ReleaseDropPage(index, t, *pos, changes);
                if (run.users == 1 && lost.blocks) {
                    index.relief[run.owners - 1] -= lost;
                    index.dirty.insert(run.owners - 1);
                }
            }
        }
        index.paths[u] = std::make_shared<const GdsCoveragePaths>();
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
        auto cpu_profile = CpuProfile(GdsProfileStage::GatherCandidates, static_cast<int>(tier));
        ProfileSpan candidates_span{tier == 0 ? "Planner::Candidates(Device)" : "Planner::Candidates(Host)"};
        const auto& pool = Pool(tier);
        if (tier == 1) host_candidates_ready_ = true;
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
        if (host_fully_protected) {
            GatherHostCandidates(nullptr);
            candidate_views_[1]->ExcludeAll();
        }
        components_[tier].reserve(tier == 0 && constraints ? constraints->request_reclaim_candidates.size() : 0);
        if (tier == 0)
            GatherDeviceCandidates(constraints);
        else if (!host_fully_protected)
            GatherHostCandidates(constraints);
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
    // Device candidates retain each group's prefix-index insertion order.
    // Ordinary entries are borrowed from the persistent catalogue; only
    // request releases need additional plan-local components.
    void GatherDeviceCandidates(const AdmissionCandidateConstraints* constraints) {
        auto cpu_profile = CpuProfile(GdsProfileStage::GatherDeviceCandidates, 0);
        const auto& pool = Pool(0);
        // A plan that releases the request's own reclaimable blocks, or that
        // reads a publication preview, has copies the page map does not carry.
        // Those keep the ordered census, which enumerates them itself.
        const bool reclaim = constraints != nullptr && (!constraints->request_reclaim_candidates.empty() ||
                                                        !constraints->request_reclaim_locations.empty());
        EnsureLayout();
        auto& catalogue = store_.RecoveryDependencies().CandidateCatalogue(CacheTier::kDevice);
        candidate_views_[0] = std::make_unique<CandidateView>(*this, 0, catalogue);
        bool coordinate_order = !reclaim && !preview_ && catalogue.CoordinateOrderEligible();
        for (const auto& group : store_.Groups())
            coordinate_order &= static_cast<std::size_t>(group.Index().NumEntries(pool)) ==
                                group.Index().PotentiallyEvictableEntries(pool);
        candidate_views_[0]->coordinate_order = coordinate_order;
        if (constraints) {
            constraints->protected_locations.ForEach([&](auto location) { candidate_views_[0]->Exclude(location); });
            constraints->request_reclaim_locations.ForEach(
                [&](auto location) { candidate_views_[0]->Exclude(location); });
        }
        if (!constraints) return;
        for (const auto& candidate : constraints->request_reclaim_candidates) {
            const auto& index = store_.Groups()[candidate.group_id].Index();
            const bool reclaim = constraints->request_reclaim_locations.contains(candidate.location);
            if (const auto key = index.KeyOf(pool, candidate.location)) {
                const auto id = catalogue.Find(candidate.location);
                const auto position = id ? catalogue.Find(*id)->position : std::nullopt;
                const auto extra =
                    AddComponent(0, key->group_id, &*key, candidate.location, position, reclaim, candidate.demoted);
                by_location_[0].TryEmplace(candidate.location, extra);
            } else {
                // A released table block the index never published. The
                // request frees it, so the plan's capacity upper bound must
                // count it even though no route names it.
                const auto extra = AddComponent(0, candidate.group_id, nullptr, candidate.location, std::nullopt,
                                                reclaim, candidate.demoted);
                by_location_[0].TryEmplace(candidate.location, extra);
            }
        }
    }

    // The Host census is read in eviction order: a Host reservation funded
    // from a free Host block takes the first candidate the order offers
    // (Coverage::FreeHostCandidates), so the order decides which block it is.
    void GatherHostCandidates(const AdmissionCandidateConstraints* constraints) {
        auto cpu_profile = CpuProfile(GdsProfileStage::GatherHostCandidates, 1);
        auto& catalogue = store_.RecoveryDependencies().CandidateCatalogue(CacheTier::kHost);
        candidate_views_[1] = std::make_unique<CandidateView>(*this, 1, catalogue);
        if (constraints)
            constraints->host_protected_locations.ForEach(
                [&](auto location) { candidate_views_[1]->Exclude(location); });
    }

    // One catalogue entry or request-local reclaim alias.
    struct DeviceCopy {
        std::uint32_t group;
        CacheBlockLocation location;
        const CacheKey* key;
        std::optional<std::size_t> position;
        bool request_reclaim;
        bool demoted;
    };
    std::size_t CandidateCount(std::size_t tier) const {
        return candidate_views_[tier] ? candidate_views_[tier]->slots_count + components_[tier].size()
                                      : components_[tier].size();
    }
    bool Offered(std::size_t tier, std::size_t c) const {
        return candidate_views_[tier] ? candidate_views_[tier]->Offered(c) : !work_.removed[tier].contains(c);
    }
    bool CandidateBefore(std::size_t tier, std::size_t a, std::size_t b) const {
        return candidate_views_[tier] ? CandidateView::Less(candidate_views_[tier].get(), a, b) : a < b;
    }
    std::optional<std::size_t> ComponentIdAtLocation(std::size_t tier, CacheBlockLocation location) const {
        if (const auto* extra = by_location_[tier].Find(location)) return *extra;
        if (const auto* view = candidate_views_[tier].get()) return view->catalogue.Find(location);
        return std::nullopt;
    }
    // The census copy at `position` on `tier`, as an id the release primitives
    // accept; DropIndex::missing when the plan may not release it.
    std::size_t ComponentIdAt(const DropIndex& index, std::size_t tier, std::size_t position) const {
        if (candidate_views_[tier]) return candidate_views_[tier]->At(position);
        return DropIndex::missing;
    }
    DeviceCopy CopyInfo(std::size_t tier, std::size_t c) const {
        if (const auto* view = candidate_views_[tier].get()) {
            if (c < view->slots_count) {
                const auto* info = view->catalogue.Find(c);
                FatalCheck(info, "a catalogue component names a live entry");
                return {info->key->group_id, info->location, info->key, info->position, false, info->demoted};
            }
            c -= view->slots_count;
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
        const auto local = components_[tier].size() - 1;
        if (auto* view = candidate_views_[tier].get()) {
            const auto id = view->slots_count + local;
            if (position) view->extra_positions[*position] = id;
            view->Set(id, true);
            return id;
        }
        return local;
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
    void RecordRemovalUndo(std::size_t tier, std::size_t component) {
        if (trials_.empty()) return;
        if (undo_.size() > trials_.back()) {
            auto* batch = std::get_if<RemovalUndo>(&undo_.back());
            if (batch && batch->tier == tier) {
                batch->components.push_back(component);
                return;
            }
        }
        undo_.push_back(RemovalUndo{tier, {component}});
    }
    void Rollback(std::size_t mark) {
        auto cpu_profile = CpuProfile(GdsProfileStage::Rollback, -1);
        while (undo_.size() > mark) {
            const auto& change = undo_.back();
            if (const auto* removal = std::get_if<RemovalUndo>(&change)) {
                for (auto it = removal->components.rbegin(); it != removal->components.rend(); ++it) {
                    const auto copy = CopyInfo(removal->tier, *it);
                    work_.removed[removal->tier].erase(*it);
                    UpdateDropComponent(removal->tier, *it, true);
                    capacity_[removal->tier]->Restore(copy.group, copy.location);
                }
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
        auto cpu_profile = CpuProfile(GdsProfileStage::AllEligibleDeviceFits, 0);
        CacheEvictionPlan capacity{Pool(0), store_.Groups()};
        for (auto c : work_.removed[0]) {
            const auto copy = CopyInfo(0, c);
            capacity.Remove(copy.group, copy.location);
        }
        if (auto* view = candidate_views_[0].get()) {
            auto available = view->slots;
            return capacity.SelectUntilFits(demand_[0], [&] {
                const auto c = available.Total().first;
                if (c == kNoGdsCandidate) return false;
                available.Set(c, {});
                const auto copy = CopyInfo(0, c);
                capacity.Remove(copy.group, copy.location);
                return true;
            });
        }
        std::size_t next = 0;
        return capacity.SelectUntilFits(demand_[0], [&] {
            while (next < components_[0].size() && work_.removed[0].contains(next)) ++next;
            if (next == components_[0].size()) return false;
            const auto& component = components_[0][next++];
            capacity.Remove(component.group, component.location);
            return true;
        });
    }

    // Rare capacity recovery records every route the cut loses.
    bool FinishPhysicalFallback(std::vector<RecoveryIndex::View::Change>& changes) {
        auto cpu_profile = CpuProfile(GdsProfileStage::FinishPhysicalFallback, 0);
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
        auto cpu_profile = CpuProfile(GdsProfileStage::Resolve, -1);
        return preview_ ? preview_->Resolve(hash, work_.view, allow_copy) : work_.view.Resolve(hash, allow_copy);
    }
    std::size_t NumTiers() const { return store_.HostPool() ? 2 : 1; }
    const BlockPool& Pool(std::size_t tier) const { return tier == 0 ? store_.DevicePool() : *store_.HostPool(); }
    std::int32_t Depth(const CacheKey* key) const {
        const auto* node = key ? store_.Boundaries().Find(key->content_hash) : nullptr;
        return node ? node->boundary_tokens : 0;
    }
    void EnsureLayout() {
        auto cpu_profile = CpuProfile(GdsProfileStage::EnsureLayout, -1);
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
    void UpdateDropWeight(DropIndex& index, std::size_t pos, DropRelief delta, GdsDropCoverage::Run run) {
        if (!index.range_totals.empty()) index.range_totals.erase(pos / DropIndex::relief_block_size);
        if (run.users == 1) {
            index.relief[run.owners - 1] += delta;
            index.dirty.insert(run.owners - 1);
        }
    }
    void UpdateDropComponent(std::size_t tier, std::size_t c, bool present) {
        const auto component = CopyInfo(tier, c);
        if (candidate_views_[tier]) candidate_views_[tier]->Set(c, present);
        if (tier == 0 && drop_indices_[0] && !component.position) SetUnowned(*drop_indices_[0], c, present);
        if (tier == 1 && work_.coverage && work_.coverage->catalogue_free_host && component.position)
            work_.coverage->catalogue_free_host->Refresh(*component.position);
        if (!component.position) return;
        for (auto& index : drop_indices_) {
            if (!index || tier != index->tier) continue;
            const auto pos = *component.position;
            const auto run = index->intervals[tier].At(pos);
            if (tier == 0 && run.users == 0) SetUnowned(*index, c, present);
            const auto sign = present ? 1 : -1;
            UpdateDropWeight(*index, pos,
                             {static_cast<double>(sign) / Pool(tier).Packing(component.group),
                              component.demoted ? 0 : sign, sign * capacity_units_[tier]->Weight(component.group)},
                             run);
        }
    }
    void UpdateDropCopy(const CacheKey& key, bool present) {
        if (!copy_relief_ && layout_) {
            std::vector<GdsCopyRelief::Entry> prior;
            for (const auto& existing : work_.copies) {
                if (present && existing == key) continue;
                if (const auto pos = layout_->Position(existing))
                    prior.push_back({*pos, 1.0 / Pool(1).Packing(existing.group_id),
                                     capacity_units_[1]->Weight(existing.group_id)});
            }
            if (!present)
                if (const auto pos = layout_->Position(key))
                    prior.push_back(
                        {*pos, 1.0 / Pool(1).Packing(key.group_id), capacity_units_[1]->Weight(key.group_id)});
            copy_relief_.emplace(layout_->Size(), std::move(prior));
        }
        if (copy_relief_)
            if (const auto position = layout_->Position(key))
                copy_relief_->Adjust(*position, 1.0 / Pool(1).Packing(key.group_id), present ? 1 : -1,
                                     capacity_units_[1]->Weight(key.group_id));
        if (!drop_indices_[0] && !drop_indices_[1]) return;
        const auto pos = layout_->Position(key);
        if (!pos) return;
        for (auto& index : drop_indices_) {
            if (!index) continue;
            if (index->tier == 0) MarkDeviceBatchOwner(*index, *pos);
            if (present)
                index->copies.insert(*pos);
            else
                index->copies.erase(*pos);
            if (index->tier == 1) {
                const auto sign = present ? 1 : -1;
                UpdateDropWeight(*index, *pos,
                                 {static_cast<double>(sign) / Pool(1).Packing(key.group_id), sign,
                                  sign * capacity_units_[1]->Weight(key.group_id)},
                                 index->intervals[1].At(*pos));
            }
        }
    }
    std::vector<ContentHash> ApplyChanges(std::span<const RecoveryIndex::View::Change> changes) {
        auto cpu_profile = CpuProfile(GdsProfileStage::ApplyChanges, -1);
        if (changes.empty()) return {};
        auto changed = work_.view.ApplyAndReport(changes);
        if (drop_indices_[0])
            for (const auto& change : changes)
                if (const auto pos = layout_->Position(change.key)) MarkDeviceBatchOwner(*drop_indices_[0], *pos);
        for (const auto& hash : changed)
            if (auto it = checkpoints_.by_hash.find(hash); it != checkpoints_.by_hash.end()) {
                MarkDropRoute(it->second);
                RecordUndo(RouteUndo{it->second});
            }
        return changed;
    }
    std::optional<RecoveryIndex::View::Change> RecordRemoval(std::size_t tier, std::size_t c) {
        auto cpu_profile = CpuProfile(GdsProfileStage::RecordRemoval, static_cast<int>(tier));
        if (!work_.removed[tier].insert(c).second) return std::nullopt;
        UpdateDropComponent(tier, c, false);
        const auto copy = CopyInfo(tier, c);
        capacity_[tier]->Remove(copy.group, copy.location);
        RecordRemovalUndo(tier, c);
        if (copy.key != nullptr)
            return RecoveryIndex::View::Change{*copy.key, tier == 0 ? CacheTier::kDevice : CacheTier::kHost, false};
        return std::nullopt;
    }
    void Remove(std::size_t tier, std::size_t c) {
        if (auto change = RecordRemoval(tier, c)) ApplyChanges(std::span{&*change, 1});
    }
    bool ChangeCopy(const CacheKey& key, bool present, std::optional<CacheBlockLocation> location = std::nullopt) {
        auto cpu_profile = CpuProfile(GdsProfileStage::ChangeCopy, 1);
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
        auto cpu_profile = CpuProfile(GdsProfileStage::ReservedDemand, static_cast<int>(tier));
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
        auto cpu_profile = CpuProfile(GdsProfileStage::Fits, static_cast<int>(tier));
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
        auto& counts = coverage.counts[tier];
        Difference(before, after, [&](auto first, auto end) {
            const RecoveryInterval range{first, end};
            if (tier == 1 && delta == 1 && coverage.catalogue_free_host)
                for (auto unused : counts.Unowned(range))
                    coverage.catalogue_free_host->Remove(unused.first, unused.past_end);
            counts.Adjust(range, coverage.owners[unit], delta);
            if (tier == 1 && delta == -1 && coverage.catalogue_free_host)
                for (auto unused : counts.Unowned(range))
                    coverage.catalogue_free_host->Add(unused.first, unused.past_end);
        });
    }
    bool CountsTowardsCoverage(std::size_t unit) const {
        // Preview inputs are protected. Keep their lineage for fallback scoring,
        // but count only routes that can contribute a victim.
        return checkpoints_.baseline[unit] && !work_.dropped.contains(unit) &&
               !(preview_ && preview_->Holds(checkpoints_.points[unit].hash));
    }
    std::shared_ptr<const GdsCoveragePaths> CoveragePaths(std::size_t unit, const RecoveryIndex::Entry& route,
                                                          bool active) const {
        static const auto empty = std::make_shared<const GdsCoveragePaths>();
        if (!active || !route.Available()) return empty;
        const auto& hash = checkpoints_.points[unit].hash;
        if (!work_.view.HasRouteOverride(hash)) {
            const auto base = store_.RecoveryDependencies().CoverageRecord(hash);
            if (base && base->active) return base->paths;
        }
        return work_.view.CoveragePaths(hash, layout_);
    }
    void RefreshCoverage(Coverage& coverage, std::size_t unit) {
        const auto& after = Route(checkpoints_.points[unit].hash);
        const bool active = CountsTowardsCoverage(unit);
        auto updated = CoveragePaths(unit, after, active);
        if (coverage.paths[unit] != updated) {
            const auto& previous = *coverage.paths[unit];
            for (std::size_t tier = 0; tier < 2; ++tier) {
                ChangeCoverage(coverage, unit, tier, previous[tier], (*updated)[tier], -1);
                ChangeCoverage(coverage, unit, tier, (*updated)[tier], previous[tier], 1);
            }
        }
        coverage.paths[unit] = std::move(updated);
        coverage.routes[unit] = RouteState::Of(after);
        coverage.active[unit] = active;
    }
    std::shared_ptr<Coverage> Cover() {
        auto cpu_profile = CpuProfile(GdsProfileStage::Cover, -1);
        ProfileSpan profile_span{"Planner::Cover"};
        EnsureLayout();
        if (!work_.coverage) {
            const auto snapshot = store_.RecoveryDependencies().CoverageSnapshot();
            FatalCheck(snapshot.layout == layout_, "a coverage snapshot uses the plan's committed coordinates");
            auto coverage = std::make_shared<Coverage>();
            coverage->counts = snapshot.tiers;
            const auto points = checkpoints_.points.size();
            coverage->routes.resize(points);
            coverage->active.resize(points);
            coverage->paths.reserve(points);
            coverage->owners.reserve(points);
            for (std::size_t unit = 0; unit < points; ++unit) {
                const auto base = store_.RecoveryDependencies().CoverageRecord(checkpoints_.points[unit].hash);
                coverage->owners.push_back(base ? base->owner : 0);
                coverage->paths.push_back(base ? base->paths : std::make_shared<const GdsCoveragePaths>());
                if (base) coverage->units_by_owner.emplace(base->owner, unit);
                RefreshCoverage(*coverage, unit);
            }
            work_.coverage = std::move(coverage);
        } else {
            // Trial destructors mark routes before the source view rolls back;
            // reconcile only here, after that view has restored its state.
            for (auto unit : work_.dirty_routes) RefreshCoverage(*work_.coverage, unit);
        }
        work_.dirty_routes.clear();
        return work_.coverage;
    }
    bool Preserve(bool allow_copy) {
        auto cpu_profile = CpuProfile(GdsProfileStage::Preserve, -1);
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
        auto cpu_profile = CpuProfile(GdsProfileStage::FundHost, 1);
        if (Fits(1)) return true;
        EnsureHostCandidates();
        // With no Host copy to release and no clean Disk copy, only a logical
        // Host point can fund the demand. Its coverage is empty, so drop the
        // points that release its lower-tier copies without building it.
        if ((candidate_views_[1] ? candidate_views_[1]->slots.Total().eligible == 0 : components_[1].empty()) &&
            !store_.DiskPool()) {
            // Without a Host copy or a reservation no point has Host relief, so
            // a logical Host drop could only pay for building its index.
            if (!allow_loss || work_.copies.empty()) return false;
            while (Drop(1))
                if (Fits(1)) return true;
            return false;
        }
        auto coverage = Cover();
        const auto prepare_frontier = [&] {
            auto* view = candidate_views_[1].get();
            if (!coverage->catalogue_free_host) {
                coverage->catalogue_free_host = std::make_unique<GdsCandidateFrontier>(
                    view->positions, view->slots, view, CandidateView::Less, false);
                for (auto unused : coverage->counts[1].Unowned({0, layout_->Size()}))
                    coverage->catalogue_free_host->Add(unused.first, unused.past_end);
            }
        };
        // A copy unused by the selected legal routes is a placement victim,
        // irrespective of its old aged rank. Recheck after every logical drop.
        std::vector<RecoveryIndex::View::Change> changes;
        for (;;) {
            prepare_frontier();
            const auto reserved = ReservedDemand(1);
            if (!reserved) return false;
            GdsCandidateFrontier::Cursor cursor{*coverage->catalogue_free_host};
            capacity_[1]->SelectUntilFits(*reserved, [&] {
                const auto c = cursor.Next();
                if (!c) return false;
                if (auto change = RecordRemoval(1, *c)) changes.push_back(*change);
                return true;
            });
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
                for (std::size_t c = 0; c < CandidateCount(1); ++c) {
                    if (!Offered(1, c)) continue;
                    const auto component = CopyInfo(1, c);
                    // An unpositioned copy serves no route, so the free pass
                    // above has already taken it.
                    const auto* key = component.key;
                    if (work_.removed[1].contains(c) || !key || !component.position ||
                        !work_.view.Present(*key, CacheTier::kDisk))
                        continue;
                    const double rank = store_.UsesGds() ? store_.EvictionConfig().disk_block_costs[component.group] *
                                                               coverage->counts[1].At(*component.position).users *
                                                               Pool(1).Packing(component.group)
                                                         : 0;
                    if (!any_clean || rank < least_cost_overall ||
                        (rank == least_cost_overall && CandidateBefore(1, c, *any_clean))) {
                        least_cost_overall = rank;
                        any_clean = c;
                    }
                    capacity_[1]->Remove(component.group, component.location);
                    const bool helps = Shortfall(1) < shortfall;
                    capacity_[1]->Restore(component.group, component.location);
                    if (helps &&
                        (!clean || rank < least_cost || (rank == least_cost && CandidateBefore(1, c, *clean)))) {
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
    std::pair<double, std::int32_t> WithoutPoint(std::size_t u, std::span<const RouteState> routes,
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
                route.load_read_cost + cost.Between(checkpoints_.points[parent].tokens, checkpoints_.points[u].tokens);
            if (candidate < without) {
                without = candidate;
                fallback = checkpoints_.points[parent].tokens;
            }
            if (route.load_read_cost == 0) break;
        }
        return {without, fallback};
    }
    bool Drop(std::size_t tier) {
        auto cpu_profile = CpuProfile(GdsProfileStage::Drop, static_cast<int>(tier));
        ProfileSpan span{"Planner::Drop"};
        auto index = std::move(drop_indices_[tier]);
        if (!index) index = BuildDropIndex(tier);
        if (tier == 0 && !index->logical_ready) {
            PrepareHostPositions(*index);
            index->logical_ready = true;
            for (std::size_t u = 0; u < checkpoints_.points.size(); ++u) RefreshLogicalRank(*index, u);
        }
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
    std::optional<GdsCopyRelief> copy_relief_{};
    // consumer may treat components_[tier] as the complete residency view.
    GdsProfileScope CpuProfile(GdsProfileStage stage, int tier) const {
        return {diagnostics_, stage, tier,
                [](const void* value) {
                    const auto& p = *static_cast<const Planner*>(value);
                    return GdsProfileState{
                        .layout_keys = p.layout_ ? p.layout_->Size() : 0,
                        .points = p.checkpoints_.points.size(),
                        .candidates = {(p.candidate_views_[0]
                                            ? static_cast<std::size_t>(p.candidate_views_[0]->slots.EligibleCount())
                                            : p.components_[0].size()),
                                       p.candidate_views_[1]
                                           ? static_cast<std::size_t>(p.candidate_views_[1]->slots.EligibleCount())
                                           : p.components_[1].size()},
                        .removed = {p.work_.removed[0].size(), p.work_.removed[1].size()},
                        .copies = p.work_.copies.size(),
                        .dropped = p.work_.dropped.size(),
                        .dirty_routes = p.work_.dirty_routes.size(),
                        .undo_entries = p.undo_.size(),
                        .preview = p.preview_ != nullptr,
                        .dense_device_view = false,
                        .coverage = p.work_.coverage != nullptr};
                },
                this};
    }

    const CacheStore& store_;
    std::array<std::optional<GdsCapacityUnits>, 2> capacity_units_;
    GdsPlanDiagnostics* diagnostics_;
    const std::chrono::steady_clock::time_point started_;
    const AdmissionCandidateConstraints* const constraints_;
    const PublicationPreview* const preview_;
    std::shared_ptr<const RecoveryLayout> layout_;

    std::array<std::vector<Component>, 2> components_;
    std::array<std::unique_ptr<CandidateView>, 2> candidate_views_;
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
    bool host_candidates_ready_{false};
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
// Host paths use one persistent order, including mirror and optional placement.
class GdsHostCandidateCursor {
public:
    explicit GdsHostCandidateCursor(const CacheStore& store)
        : layout_{store.RecoveryDependencies().Layout({})},
          catalogue_{store.RecoveryDependencies().CandidateCatalogue(CacheTier::kHost)},
          slots_{catalogue_.BySlot(), &catalogue_, Less},
          positions_{catalogue_.ByPosition(), &catalogue_, Less},
          frontier_{positions_, slots_, &catalogue_, Less, false} {
        frontier_.Add(0, layout_->Size());
    }
    void Protect(const RecoveryIndex::PlacementProtection& protection) {
        for (auto interval : layout_->Intervals(protection.RequiredPaths()))
            frontier_.Remove(interval.first, interval.past_end);
    }
    std::optional<TieredGdsPlan::Member> Next() {
        const auto id = frontier_.First();
        if (!id) return std::nullopt;
        const auto& entry = *catalogue_.Find(*id);
        slots_.Set(*id, {});
        if (entry.position) {
            positions_.Set(*entry.position, {});
            frontier_.Refresh(*entry.position);
        }
        return TieredGdsPlan::Member{entry.key->group_id, entry.location, *entry.key, false};
    }

private:
    static bool Less(const void* context, std::size_t a, std::size_t b) {
        return static_cast<const GdsCandidateCatalogue*>(context)->Before(a, b);
    }
    std::shared_ptr<const RecoveryLayout> layout_;
    GdsCandidateCatalogue& catalogue_;
    GdsCandidateRangeView slots_, positions_;
    GdsCandidateFrontier frontier_;
};
// Try the existing physical candidate order before building logical ownership
// for the whole pool. Every removal must preserve the available recovery points.
std::shared_ptr<TieredGdsPlan> TryMirroredHostPlacement(const CacheStore& store,
                                                        std::span<const BlockPlacementDemand> demands,
                                                        std::chrono::steady_clock::time_point started,
                                                        std::optional<RecoveryIndex::PlacementProtection>& protection,
                                                        bool try_protected) {
    ProfileSpan span{"Gds::TryMirroredPlacement"};
    const auto& pool = *store.HostPool();
    const auto& mirror = store.DevicePool();
    GdsHostCandidateCursor candidates{store};
    std::vector<TieredGdsPlan::Member> prefix;
    for (;;) {
        ProfileSpan pass_span{protection ? "Mirrored::Protect" : "Mirrored::Plain"};
        CacheEvictionPlan capacity{pool, store.Groups()};
        auto plan = std::make_shared<TieredGdsPlan>();
        auto& removals = plan->host_removals;
        std::size_t replay = 0;
        const bool fits = capacity.SelectUntilFits(demands, [&] {
            for (;;) {
                auto member = replay < prefix.size() ? std::optional{prefix[replay++]} : candidates.Next();
                if (!member) return false;
                if (member->key && protection && protection->Required(*member->key)) {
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
            std::vector<RecoveryIndex::View::Change> changes;
            changes.reserve(removals.size());
            for (const auto& member : removals)
                if (member.key) changes.push_back({*member.key, CacheTier::kHost, false});
            const auto changed = view.ApplyAndReport(changes);
            if (changed.empty()) {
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
        // A Host input without a Device mirror requires route protection.
        // Skip protected ranges through their summaries on the second pass.
        if (protection || !try_protected) return nullptr;
        prefix = std::move(removals);
        {
            ProfileSpan protect_span{"Mirrored::BuildProtection"};
            protection.emplace(store.RecoveryDependencies(), CacheTier::kHost);
            candidates.Protect(*protection);
        }
    }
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
    GdsHostCandidateCursor candidates{store};
    candidates.Protect(protection);
    auto plan = std::make_shared<TieredGdsPlan>();
    std::vector<bool> accepted(groups.size(), false);
    auto demand = EmptyBlockDemands(store);
    const auto next = [&] {
        while (auto candidate = candidates.Next()) {
            capacity.Remove(candidate->group, candidate->location);
            plan->host_removals.push_back(std::move(*candidate));
            return true;
        }
        return false;
    };
    std::size_t placed = 0;
    std::set<std::pair<std::uint32_t, std::int32_t>> rejected;
    for (std::size_t row = 0; row < groups.size(); ++row) {
        const auto owner = std::pair{groups[row], buckets[row]};
        if (rejected.contains(owner)) continue;
        auto& count = demand[groups[row]].blocks_by_bucket[buckets[row]];
        ++count;
        if (capacity.SelectUntilFits(demand, next)) {
            accepted[row] = true;
            ++placed;
            rejected.clear();
        } else {
            --count;
            rejected.insert(owner);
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
    auto diagnostics = GdsPlanDiagnostics::Start(store, demands, CacheTier::kDevice);
    GdsProfileScope attempt{diagnostics.get(), GdsProfileStage::Attempt, -1, nullptr, nullptr};
    ProfileSpan profile_span{"Gds::TieredPlanAttempt"};
    const auto started = std::chrono::steady_clock::now();
    const auto victims = [&](std::shared_ptr<const TieredGdsPlan> plan) {
        GdsProfileScope build{diagnostics.get(), GdsProfileStage::BuildVictims, -1, nullptr, nullptr};
        return TieredVictims(std::move(plan), resource);
    };
    std::optional<Planner::Checkpoints> checkpoints;
    std::optional<Planner> planner;
    {
        GdsProfileScope initialization{diagnostics.get(), GdsProfileStage::PlannerInit, -1, nullptr, nullptr};
        planner.emplace(store, &constraints, checkpoints, started, diagnostics.get());
    }
    if (!planner->FitDevice(demands)) {
        if (diagnostics) diagnostics->Outcome(false, "fit_device");
        attempt.Return(false);
        {
            GdsProfileScope cleanup{diagnostics.get(), GdsProfileStage::PlannerCleanup, -1, nullptr, nullptr};
            planner.reset();
        }
        return std::nullopt;
    }
    auto result = victims(planner->Finish());
    {
        GdsProfileScope cleanup{diagnostics.get(), GdsProfileStage::PlannerCleanup, -1, nullptr, nullptr};
        planner.reset();
    }
    if (diagnostics) diagnostics->Outcome(true, "fit_device");
    attempt.Return(true);
    return result;
}

std::optional<PlannedEviction> PlanTieredCompaction(const CacheStore& store,
                                                    const AdmissionCandidateConstraints& constraints,
                                                    const CacheKey& key, std::pmr::memory_resource* resource) {
    ProfileSpan profile_span{"Gds::TieredPlanAttempt"};
    std::optional<Planner::Checkpoints> checkpoints;
    Planner planner{store, &constraints, checkpoints, std::chrono::steady_clock::now(), nullptr};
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
    auto diagnostics = GdsPlanDiagnostics::Start(store, demand, CacheTier::kHost);
    GdsProfileScope attempt{diagnostics.get(), GdsProfileStage::Attempt, 1, nullptr, nullptr};
    CacheEvictionPlan empty{*store.HostPool(), store.Groups()};
    if (empty.Fits(demand)) {
        auto plan = std::make_shared<TieredGdsPlan>();
        plan->stats.watermark = store.Checkpoints().Watermark();
        plan->stats.host_watermark = store.Checkpoints().HostWatermark();
        if (diagnostics) diagnostics->Outcome(true, "host_free");
        attempt.Return(true);
        return {std::move(plan), std::vector<bool>(groups.size(), true), segment_ends.size()};
    }
    const auto started = std::chrono::steady_clock::now();
    if (!store.DiskPool() && !store.WritesBackEvictions()) {
        const bool optional_rows =
            !allow_logical_loss && !prefix && segment_ends.size() == groups.size() &&
            std::ranges::equal(segment_ends, std::views::iota(std::size_t{1}, groups.size() + 1));
        std::optional<RecoveryIndex::PlacementProtection> protection;
        GdsProfileScope mirrors{diagnostics.get(), GdsProfileStage::MirroredPlacement, 1, nullptr, nullptr};
        if (auto plan = TryMirroredHostPlacement(store, demand, started, protection, !optional_rows)) {
            if (diagnostics) diagnostics->Outcome(true, "host_mirrored");
            attempt.Return(true);
            return {std::move(plan), std::vector<bool>(groups.size(), true), segment_ends.size()};
        }
        if (optional_rows) {
            GdsProfileScope copies{diagnostics.get(), GdsProfileStage::OptionalHostCopies, 1, nullptr, nullptr};
            auto result = PlaceOptionalHostCopies(store, groups, buckets, started);
            const bool accepted = std::ranges::any_of(result.accepted, std::identity{});
            if (diagnostics) diagnostics->Outcome(accepted, "host_optional");
            attempt.Return(accepted);
            return result;
        }
    }
    std::optional<Planner::Checkpoints> checkpoints;
    std::optional<Planner> storage;
    {
        GdsProfileScope initialization{diagnostics.get(), GdsProfileStage::PlannerInit, 1, nullptr, nullptr};
        storage.emplace(store, nullptr, checkpoints, started, diagnostics.get());
    }
    auto& planner = *storage;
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
    {
        GdsProfileScope cleanup{diagnostics.get(), GdsProfileStage::PlannerCleanup, 1, nullptr, nullptr};
        storage.reset();
    }
    if (diagnostics) diagnostics->Outcome(count > 0, "host_plan");
    attempt.Return(count > 0);
    return {std::move(plan), std::move(accepted), count};
}
void VisitGdsHostCleaningCandidates(const CacheStore& store, const std::function<bool(HostCleaningCandidate)>& visit) {
    ProfileSpan profile_span{"Gds::CleaningAttempt"};
    std::optional<Planner::Checkpoints> checkpoints;
    Planner{store, nullptr, checkpoints, std::chrono::steady_clock::now(), nullptr}.VisitCleaningCandidates(visit);
}

}  // namespace tokenspeed
