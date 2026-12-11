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

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <thread>
#include <stdexcept>
#include <limits>
#include <numeric>
#include <random>
#include <tuple>
#include <unordered_set>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "cache/coordinator/admission_planner.h"
#include "cache/coordinator/gds_coverage.h"
#include "cache/coordinator/gds_source_index.h"
#include "cache/coordinator/gds_drop_index.h"
#include "cache/coordinator/gds_copy_relief.h"
#include "cache/coordinator/gds_candidate_index.h"

#include "cache/coordinator/gds_planner.h"
#include "cache/coordinator/gds_tiered.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/coordinator/gds_profile.h"
#include "cache/coordinator/recovery_route.h"
#include "core/profile_span.h"
#include "fsm/forward_states.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache_test_access.h"
#include "cache/tier/peer_exports.h"
#include "cache/tier/transfer_manager.h"
#include "scheduler/operations/prefill_chunk.h"

namespace tokenspeed::test {
namespace {
constexpr std::int32_t kPage = 4;
struct Point {
    std::vector<std::int32_t> tokens;
    std::vector<std::string> hashes;
    std::optional<TailPublication> tail;
    explicit Point(std::int32_t size) : tokens(static_cast<std::size_t>(size)) {
        std::iota(tokens.begin(), tokens.end(), 1);
        Rehash();
    }
    void Rehash() {
        hashes.clear();
        tail.reset();
        const auto size = tokens.size();
        ContentHash prior;
        for (std::size_t i = 0; i + kPage <= tokens.size(); i += kPage) {
            prior = HashPrefixPage(std::span{tokens}.subspan(i, kPage), prior);
            hashes.push_back(prior.ToString());
        }
        if (size % kPage)
            tail = TailPublication{.tail_tokens = static_cast<std::int32_t>(size % kPage),
                                   .hash = HashPrefixPage(std::span{tokens}.subspan(hashes.size() * kPage), prior)};
    }
    ContentHash Hash() const { return tail ? tail->hash : ContentHash{hashes.back()}; }
};
std::vector<CacheGroupSpec> Specs() {
    return {{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
}
void PublishPoint(CacheCoordinator& cache, const Point& point) {
    std::vector<BlockTable> tables(cache.NumGroups());
    auto admitted = AdmitForTest(cache, tables, static_cast<std::int32_t>(point.tokens.size()));
    ASSERT_TRUE(admitted);
    cache.CacheCompletedBlocks(
        tables,
        RequestProgress{.completed_pages = CompletedPages{.tokens = point.tokens,
                                                          .prefix_hashes = point.hashes,
                                                          .tail = point.tail,
                                                          .publish_state = true,
                                                          .boundary_kind = CacheBoundaryKind::kEndpoint,
                                                          .stream_completed_to_host = true},
                        .num_computed_tokens = static_cast<std::int32_t>(point.tokens.size())},
        admitted->access_epoch);
    cache.Free(tables);
}

// The independent per-key query is the matcher-facing route contract. Check
// exact dependencies too: matching just the ready bit can hide stale ranges.
void CheckIndexedRoute(CacheCoordinator& cache, const Point& point) {
    const auto& store = CacheCoordinatorTestAccess::Store(cache);
    std::vector<ContentHash> hashes;
    for (const auto& hash : point.hashes) hashes.emplace_back(hash);
    const auto contains = [&](const CacheKey& key, CacheTier tier) {
        const auto* pool = tier == CacheTier::kDevice ? &store.DevicePool() : store.HostPool();
        return pool && store.Groups()[key.group_id].Index().Contains(*pool, key);
    };
    auto expected = ResolveRecoveryRoute(store, hashes, point.Hash(), static_cast<std::int32_t>(point.tokens.size()),
                                         store.HostPool() != nullptr, true, contains);
    const auto& actual = store.RecoveryDependencies().At(point.Hash());
    EXPECT_EQ(actual.ready, expected.has_value());
    EXPECT_EQ(actual.device_ready, expected && expected->device_only);
    if (!expected)
        expected = ResolveRecoveryRoute(store, hashes, point.Hash(), static_cast<std::int32_t>(point.tokens.size()),
                                        store.HostPool() != nullptr, true, [&](const CacheKey& key, CacheTier tier) {
                                            return contains(key, tier) ||
                                                   (tier == CacheTier::kHost && store.PendingHostKeys().contains(key));
                                        });
    EXPECT_EQ(actual.pending, !actual.ready && expected.has_value());
    std::unordered_map<CacheKey, std::optional<CacheKey>, CacheKeyHash> previous;
    for (const auto& leaf : store.RecoveryDependencies().Leaves()) previous.emplace(leaf.key, leaf.previous);
    std::unordered_set<CacheKey, CacheKeyHash> wanted, found;
    if (expected)
        for (const auto& dependency : expected->dependencies)
            if (dependency.tier == CacheTier::kDevice) wanted.insert(dependency.key);
    for (const auto& path : actual.device_paths) {
        auto key = path.last;
        for (;;) {
            found.insert(key);
            if (key == path.first) break;
            ASSERT_TRUE(previous.at(key));
            key = *previous.at(key);
        }
    }
    EXPECT_EQ(found, wanted);
}

class GdsEviction : public testing::Test {
protected:
    BlockPool device{64, {1, 1}};
    BlockPool host{64, {1, 1}};
    CacheCoordinator cache;
    std::pmr::monotonic_buffer_resource arena;
    std::vector<CacheBlockRef> pins;

    GdsEviction() : GdsEviction(false, false) {}
    GdsEviction(bool write_back, bool stream)
        : cache{MakeCoordinator(Specs(), kPage, device, false, (write_back || stream) ? &host : nullptr, nullptr,
                                nullptr, stream, write_back, 0)} {
        cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
    }
    void Publish(const Point& point) {
        std::vector<BlockTable> tables(2);
        auto admitted = AdmitForTest(cache, tables, static_cast<std::int32_t>(point.tokens.size()));
        ASSERT_TRUE(admitted);
        cache.CacheCompletedBlocks(
            tables,
            RequestProgress{.completed_pages = CompletedPages{.tokens = point.tokens,
                                                              .prefix_hashes = point.hashes,
                                                              .tail = point.tail,
                                                              .publish_state = true,
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint,
                                                              .stream_completed_to_host = true},
                            .num_computed_tokens = static_cast<std::int32_t>(point.tokens.size())},
            admitted->access_epoch);
        cache.Free(tables);
    }
    void CheckProductionAttribution() {
        const Point parent{16}, produced{32};
        Publish(parent);
        Use(parent);
        auto stats = std::make_shared<CheckpointProductionStats>();
        auto receipt = std::make_shared<CheckpointLifecycle>(stats, 1);
        {
            std::vector<BlockTable> tables(2);
            auto admission = AdmitForTest(cache, tables, 32);
            ASSERT_TRUE(admission);
            std::vector<CacheBlockRef> extra{CacheBlockRef{}, device.AcquireBlock(1)};
            receipt->Materialize();
            cache.CacheCompletedBlocks(tables,
                                       {.completed_pages = CompletedPages{.tokens = produced.tokens,
                                                                          .prefix_hashes = produced.hashes,
                                                                          .state_checkpoint_pages = 8,
                                                                          .state_checkpoint_blocks = extra,
                                                                          .checkpoint_lifecycle = receipt},
                                        .num_computed_tokens = 32},
                                       admission->access_epoch);
            cache.Free(tables);
        }
        ASSERT_TRUE(Holds(produced));
        EXPECT_EQ(stats->published, 1u);
        Fill();
        std::vector<CacheBlockRef> host_pins;
        while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
        EXPECT_FALSE(Plan(1000));
        EXPECT_EQ(stats->fresh_rejected, 0u);
        {
            auto preview = Plan(1);
            ASSERT_TRUE(preview);
        }
        EXPECT_EQ(stats->fresh_rejected, 0u);
        auto plan = Plan(1);
        ASSERT_TRUE(plan);
        CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
        EXPECT_FALSE(Holds(produced));
        EXPECT_TRUE(Holds(parent));
        EXPECT_EQ(stats->fresh_rejected, 1u);
        EXPECT_EQ(stats->rejected_extra_blocks, 1u);
        EXPECT_EQ(stats->rejected_unmeasured, 1u);
        receipt->RejectFresh();
        EXPECT_EQ(stats->fresh_rejected, 1u);
        EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
    }
    void Use(const Point& point) {
        auto acquired = CacheCoordinatorTestAccess::MatchPromptPrefix(
            cache, PromptPrefix{.prefix_hashes = point.hashes,
                                .tokens = point.tokens,
                                .max_tokens = static_cast<std::int32_t>(point.tokens.size())});
    }
    void Fill() {
        while (device.NumEmptyLcmBlocks() > 0) pins.push_back(device.AcquireBlock(0));
    }
    std::optional<PlannedEviction> Plan(std::int64_t count) {
        auto& store = CacheCoordinatorTestAccess::Store(cache);
        CacheEvictionPlan capacity{device, store.Groups()};
        AdmissionCandidateConstraints constraints{&arena};
        std::array<BlockPlacementDemand, 2> demand{};
        for (auto& group : demand) group.blocks_by_bucket = {0};
        demand[1].any_bucket_blocks = count;
        return PlanGdsEviction(store, constraints, demand, capacity, &arena);
    }
    bool Holds(const Point& point) {
        return cache.GroupPrefixIndex(1).Contains(device, CacheKey{.group_id = 1, .content_hash = point.Hash()});
    }
    std::size_t Blocks(const PlannedEviction& plan) {
        std::size_t count = 0;
        for (const auto& set : plan.victims) count += set.members.size();
        return count;
    }
};

TEST(GdsAdmission, NoEvictionStillPublishesAndAllocates) {
    for (const auto config : {PrefixCacheEvictionConfig::Lru(), PrefixCacheEvictionConfig::Gds({0.25, 0})}) {
        SCOPED_TRACE(config.policy == PrefixCacheEvictionConfig::Policy::kGds ? "gds" : "lru");
        BlockPool device{16, {1, 1}};
        auto cache = MakeCoordinator(Specs(), kPage, device, false, nullptr, nullptr, nullptr, false, false, 0);
        cache.ConfigureEviction(config);
        std::vector<BlockTable> tables(2);
        const Point point{4};
        auto first = AdmitForTest(cache, tables, 4);
        ASSERT_TRUE(first);
        const CacheBlockLocation published = tables[0].Blocks().front()->Location();
        const RequestProgress progress{.completed_pages = CompletedPages{.tokens = point.tokens,
                                                                         .prefix_hashes = point.hashes,
                                                                         .publish_state = true,
                                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                       .num_computed_tokens = 4};
        auto next = AdmitForTest(cache, tables, GroupDemand{.extent = DenseGrowth{4}}, progress);
        ASSERT_TRUE(next);
        EXPECT_EQ(tables[0].NumBlocks(), 2);
        EXPECT_EQ(tables[0].Blocks().front()->Location(), published);
        ASSERT_EQ(next->new_page_ids.size(), 2u);
        EXPECT_EQ(next->new_page_ids[0].size(), 1u);
        EXPECT_EQ(cache.Prober().ProbePrefix(point.hashes).device.num_common_tokens, 4);
        EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
        EXPECT_EQ(cache.GdsStats().committed_plans, 0u);
        cache.Free(tables);
        EXPECT_EQ(cache.Prober().ProbePrefix(point.hashes).device.num_common_tokens, 4);
    }
}

TEST_F(GdsEviction, AdmissionCommitsGdsMetadataWithoutPhysicalVictims) {
    std::vector<BlockTable> tables(2);
    auto first = AdmitForTest(cache, tables, 4);
    ASSERT_TRUE(first);
    const std::array demands{
        GroupDemand{.table = &tables[0], .extent = DenseGrowth{4}},
        GroupDemand{.table = &tables[1], .extent = StateStep{StateStep::Kind::kKeep}},
    };
    // Exercise commit independently of selection: logical metadata remains
    // work even when the plan removes no physical Device blocks.
    AdmissionPlan plan{.prefix = cache.Prober().ProbePrefix({})};
    plan.eviction.gds = std::make_unique<GdsEvictionCommit>();
    plan.eviction.gds->stats.watermark = 0.8;
    plan.eviction.gds->stats.committed_plans = 1;
    auto result = CacheCoordinatorTestAccess::CommitAdmission(
        cache, std::move(plan), demands, RequestProgress{.num_computed_tokens = 4}, first->access_epoch);
    EXPECT_EQ(tables[0].NumBlocks(), 2);
    ASSERT_EQ(result.new_page_ids.size(), 2u);
    EXPECT_EQ(result.new_page_ids[0].size(), 1u);
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0.8);
    EXPECT_EQ(cache.GdsStats().committed_plans, 1u);
    cache.Free(tables);
}

TEST_F(GdsEviction, SharedPrefixChangesTheSizeWithoutRefreshingTheStamp) {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    Fill();
    auto first = Plan(1);
    ASSERT_TRUE(first);
    EXPECT_EQ(Blocks(*first), 5u);
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
    CacheCoordinatorTestAccess::CommitVictims(cache, *first);
    EXPECT_TRUE(Holds(r4));
    EXPECT_FALSE(Holds(r8));
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0.8);
    Fill();
    auto second = Plan(1);
    ASSERT_TRUE(second);
    EXPECT_EQ(Blocks(*second), 5u);
    EXPECT_DOUBLE_EQ(second->gds->stats.watermark, 0.8);
}

TEST_F(GdsEviction, EvictsMiddleStateWithoutDiscardingSharedKV) {
    struct DebugScores {
        spdlog::level::level_enum previous{spdlog::get_level()};
        DebugScores() { spdlog::set_level(spdlog::level::debug); }
        ~DebugScores() { spdlog::set_level(previous); }
    } debug_scores;
    Point r4{16}, r6{24}, r8{32};
    Publish(r4);
    Publish(r6);
    Publish(r8);
    Use(r6);
    CacheCoordinatorTestAccess::Store(cache).Checkpoints().CommitWatermark(2);
    Use(r4);
    Use(r8);
    Fill();
    auto plan = Plan(1);
    ASSERT_TRUE(plan);
    ASSERT_EQ(Blocks(*plan), 1u);
    const auto choice =
        std::ranges::find(plan->gds->trace, GdsScoreObservation::Cause::kEviction, &GdsScoreObservation::cause);
    ASSERT_NE(choice, plan->gds->trace.end());
    EXPECT_EQ(choice->hash, r6.Hash());
    EXPECT_EQ(choice->tokens, 24);
    EXPECT_EQ(choice->fallback_tokens, 16);
    EXPECT_DOUBLE_EQ(choice->relief, 1);
    EXPECT_DOUBLE_EQ(choice->score, 2);
    // Observing the prospective choice neither advances time nor evicts it.
    EXPECT_TRUE(Holds(r6));
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 2);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_TRUE(Holds(r4));
    EXPECT_FALSE(Holds(r6));
    EXPECT_TRUE(Holds(r8));
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 2);
    Fill();
    auto after = Plan(1);
    ASSERT_TRUE(after);
    EXPECT_EQ(Blocks(*after), 5u);
    EXPECT_DOUBLE_EQ(after->gds->stats.watermark, 2.8);
    // Reproducing the middle state interns the existing KV identities.
    pins.clear();
    Publish(r6);
    Fill();
    auto republished = Plan(1);
    ASSERT_TRUE(republished);
    EXPECT_EQ(Blocks(*republished), 3u);
    EXPECT_DOUBLE_EQ(republished->gds->stats.watermark, 2 + 2.0 / 3);
}

TEST_F(GdsEviction, MovedPlansCommitEachLogicalDecisionOnceAcrossSeveralBlocks) {
    const Point parent{16}, child{32};
    Publish(parent);
    Publish(child);
    Use(parent);
    Use(child);
    Fill();
    {
        auto discarded = Plan(1);
        ASSERT_TRUE(discarded);
        auto moved = std::move(*discarded);
        discarded.reset();
    }
    EXPECT_TRUE(Holds(parent));
    EXPECT_TRUE(Holds(child));
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 0);
    EXPECT_EQ(cache.GdsStats().committed_plans, 0u);
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);

    auto selected = Plan(1);
    ASSERT_TRUE(selected);
    auto moved = std::move(*selected);
    selected.reset();
    CacheCoordinatorTestAccess::CommitVictims(cache, moved);
    EXPECT_TRUE(Holds(parent));
    EXPECT_FALSE(Holds(child));
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 5);
    EXPECT_EQ(cache.GdsStats().committed_plans, 1u);
    EXPECT_EQ(cache.GdsStats().evicted_units, 1u);
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0.8);

    Fill();
    auto next = Plan(1);
    ASSERT_TRUE(next);
    CacheCoordinatorTestAccess::CommitVictims(cache, *next);
    EXPECT_FALSE(Holds(parent));
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 5);
    EXPECT_EQ(cache.GdsStats().committed_plans, 2u);
    EXPECT_EQ(cache.GdsStats().evicted_units, 2u);
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0.8);
}

TEST_F(GdsEviction, UnpublishedMiddleCheckpointChangesScoringWithoutMutatingTheIndex) {
    Point r4{16}, r6{24}, r8{32};
    Publish(r4);
    Publish(r8);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    store.Checkpoints().CommitWatermark(2);
    Use(r4);
    Use(r8);
    std::vector<BlockTable> tables(2);
    const auto producer = AdmitForTest(cache, tables, 24);
    ASSERT_TRUE(producer);
    const CheckpointPublication publication{.tokens = r6.tokens, .prefix_hashes = r6.hashes, .publish_state = true};
    std::array<GroupDemand, 2> demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{4}},
                                       GroupDemand{.table = &tables[1], .extent = StateStep{StateStep::Kind::kRotate}}};
    const auto before = store.RecoveryDependencies().GetStats();
    AdmissionCandidateConstraints constraints{&arena};
    constraints.publication = std::make_unique<PublicationPreview>(store, demands, publication);
    for (const auto& [tier, location] : constraints.publication->Protected())
        constraints.protected_locations.insert(location);
    Fill();
    CacheEvictionPlan capacity{device, store.Groups()};
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[1].any_bucket_blocks = 1;
    auto plan = PlanGdsEviction(store, constraints, demand, capacity, &arena);
    ASSERT_TRUE(plan);
    EXPECT_EQ(Blocks(*plan), 3u);
    EXPECT_DOUBLE_EQ(plan->gds->stats.watermark, 2 + 2.0 / 3);
    EXPECT_FALSE(Holds(r6));
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 2);
    EXPECT_EQ(store.RecoveryDependencies().GetStats().points, before.points);
    EXPECT_EQ(store.RecoveryDependencies().GetStats().route_updates, before.route_updates);
    for (const auto& set : plan->victims)
        for (const auto& member : set.members) EXPECT_FALSE(constraints.protected_locations.contains(member.location));
    demand[1].any_bucket_blocks = 64;
    CacheEvictionPlan impossible{device, store.Groups()};
    EXPECT_FALSE(PlanGdsEviction(store, constraints, demand, impossible, &arena));
    EXPECT_EQ(cache.GdsStats().evicted_units, 0u);
    EXPECT_FALSE(Holds(r6));
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    cache.CacheCompletedBlocks(tables, {.completed_pages = publication, .num_computed_tokens = 24},
                               producer->access_epoch);
    EXPECT_TRUE(Holds(r6));
    EXPECT_TRUE(store.RecoveryDependencies().At(r6.Hash()).ready);
    cache.Free(tables);
}

TEST_F(GdsEviction, PublicationPreviewHandlesExactTailsWithoutClaimingIncompleteState) {
    Point longer{23}, middle{21};
    Publish(longer);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    std::vector<BlockTable> tables(2);
    ASSERT_TRUE(AdmitForTest(cache, tables, 21));
    const CheckpointPublication publication{
        .tokens = middle.tokens, .prefix_hashes = middle.hashes, .tail = middle.tail, .publish_state = true};
    std::array<GroupDemand, 2> demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{0}},
                                       GroupDemand{.table = &tables[1], .extent = StateStep{StateStep::Kind::kKeep}}};
    const PublicationPreview preview{store, demands, publication};
    const auto points = preview.Points(store);
    const auto existing = std::ranges::find(points, longer.Hash(), &CheckpointTree::RecoveryPoint::hash);
    ASSERT_NE(existing, points.end());
    EXPECT_EQ(existing->parent, middle.Hash());
    EXPECT_FALSE(Holds(middle));
    cache.Free(tables);
    const PublicationPreview missing{store, demands, publication};
    EXPECT_FALSE(missing.Holds(middle.Hash()));
    EXPECT_EQ(missing.Points(store).size(), 1u);
}

TEST(CheckpointMaterialization, OutputBecomesMaterializedOnlyAtItsComputedFrontier) {
    BlockPool pool{4, {1}};
    auto stats = std::make_shared<CheckpointProductionStats>();
    fsm::CacheProgress progress;
    progress.state_checkpoint_tokens = 16;
    progress.state_checkpoint_blocks.push_back(pool.AcquireBlock(0));
    progress.checkpoint_lifecycle = std::make_shared<CheckpointLifecycle>(stats, 1);
    EXPECT_FALSE(progress.TakeMaterializedCheckpoint(12));
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 3);
    auto materialized = progress.TakeMaterializedCheckpoint(20);
    ASSERT_TRUE(materialized);
    EXPECT_EQ(materialized->tokens, 16);
    EXPECT_EQ(materialized->computed_tokens, 20);
    EXPECT_EQ(stats->allocated, 1u);
    EXPECT_EQ(stats->materialized, 1u);
    EXPECT_EQ(stats->published, 0u);
    EXPECT_FALSE(progress.TakeMaterializedCheckpoint(24));
    materialized.reset();
    EXPECT_EQ(stats->cancelled, 1u);
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 4);
}

TEST(CheckpointMaterialization, RetriedPublicationDoesNotDuplicateLifecycleEvents) {
    auto stats = std::make_shared<CheckpointProductionStats>();
    auto output = std::make_shared<CheckpointLifecycle>(stats, 2);
    output->Materialize();
    output->Materialize();
    output->Publish();
    output->Publish();
    output.reset();
    EXPECT_EQ(stats->allocated, 1u);
    EXPECT_EQ(stats->extra_blocks, 2u);
    EXPECT_EQ(stats->materialized, 1u);
    EXPECT_EQ(stats->published, 1u);
    EXPECT_EQ(stats->cancelled, 0u);
}

TEST_F(GdsEviction, FreshLossChargesPublishedProductionOnlyAtCommit) {
    CheckProductionAttribution();
}

TEST_F(GdsEviction, RejectsFreshRetentionWithoutAdvancingWatermark) {
    Point r4{16}, r8{32};
    Publish(r4);
    Use(r4);
    Publish(r8);
    Fill();
    auto plan = Plan(1);
    ASSERT_TRUE(plan);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_FALSE(Holds(r8));
    EXPECT_TRUE(Holds(r4));
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
}

TEST_F(GdsEviction, FailedPressureAndReadOnlyProbesDoNotChangeTheCache) {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    Fill();
    for (int retry = 0; retry < 3; ++retry) {
        EXPECT_FALSE(Plan(12));
        EXPECT_EQ(cache.Prober().ProbePrefix(r8.hashes).device.num_common_tokens, 32);
        EXPECT_TRUE(Holds(r4));
        EXPECT_TRUE(Holds(r8));
        EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
    }
    auto plan = Plan(1);
    ASSERT_TRUE(plan);
    EXPECT_DOUBLE_EQ(plan->gds->stats.watermark, 0.8);
}

TEST_F(GdsEviction, PinnedStateCannotBeUsedToFundCapacity) {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    auto held = CacheCoordinatorTestAccess::MatchPrefix(cache, r8.hashes);
    Fill();
    auto plan = Plan(1);
    ASSERT_TRUE(plan);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_FALSE(Holds(r4));
    EXPECT_TRUE(Holds(r8));
}

TEST_F(GdsEviction, SamePageTailsUseTokenLineage) {
    Point shorter{17}, longer{19};
    Publish(longer);
    Publish(shorter);
    Use(longer);
    Use(shorter);
    Fill();
    auto plan = Plan(1);
    ASSERT_TRUE(plan);
    // Both own a State and a tail block. The deeper point gains only two tokens.
    EXPECT_EQ(Blocks(*plan), 2u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_TRUE(Holds(shorter));
    EXPECT_FALSE(Holds(longer));
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0.25);
}

TEST_F(GdsEviction, RepeatedPressurePlansReuseResidentDependencies) {
    for (int pages = 1; pages <= 16; ++pages) Publish(Point{pages * kPage});
    Fill();
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    const auto before = index.GetStats();
    for (int repeat = 0; repeat < 8; ++repeat) {
        auto plan = Plan(3);
        ASSERT_TRUE(plan);
        EXPECT_GT(Blocks(*plan), 0);
    }
    EXPECT_EQ(index.GetStats().route_updates, before.route_updates);
    EXPECT_EQ(index.GetStats().range_visits, before.range_visits);
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
    CheckIndexedRoute(cache, Point{64});
}

TEST_F(GdsEviction, ResidencyChangesOnlyRefreshAffectedRecoveryPoints) {
    Point r4{16}, r8{32}, branch{32};
    branch.tokens[0] = -1;
    branch.Rehash();
    Publish(r4);
    Publish(r8);
    Publish(branch);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const auto before = store.RecoveryDependencies().GetStats().route_updates;
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{r8.hashes[5]}};
    const auto location = store.LocationOf(device, 0, key);
    ASSERT_TRUE(location);
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *location,
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    EXPECT_EQ(store.RecoveryDependencies().GetStats().route_updates, before + 1);
    EXPECT_FALSE(store.RecoveryDependencies().At(r8.Hash()).ready);
    EXPECT_TRUE(store.RecoveryDependencies().At(r4.Hash()).ready);
    EXPECT_TRUE(store.RecoveryDependencies().At(branch.Hash()).ready);
    CheckIndexedRoute(cache, r4);
    CheckIndexedRoute(cache, r8);
    CheckIndexedRoute(cache, branch);
    auto replacement = device.AcquireBlock(0);
    cache.GroupPrefixIndex(0).Register(device, replacement, key, 1, 5, CacheBoundaryKind::kChunk, nullptr, nullptr);
    EXPECT_EQ(store.RecoveryDependencies().GetStats().route_updates, before + 2);
    CheckIndexedRoute(cache, r8);
    EXPECT_TRUE(store.RecoveryDependencies().At(r8.Hash()).device_ready);
}

TEST_F(GdsEviction, ClearDropsRangesAndRepublicationHasNoStaleDependencies) {
    const Point point{27};
    Publish(point);
    CheckIndexedRoute(cache, point);
    ASSERT_TRUE(cache.ClearCache());
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    EXPECT_EQ(index.GetStats().points, 0u);
    EXPECT_EQ(index.GetStats().ranges, 0u);
    EXPECT_EQ(index.GetStats().leaves, 0u);
    Publish(point);
    CheckIndexedRoute(cache, point);
    EXPECT_TRUE(index.At(point.Hash()).device_ready);
}

TEST_F(GdsEviction, MultipleBranchVictimsUpdateSharedRangeCapacity) {
    Point shared{16}, left{32}, right{32};
    right.tokens[16] = -1;
    right.Rehash();
    Publish(shared);
    Publish(left);
    Publish(right);
    Use(shared);
    Use(left);
    Use(right);
    CheckIndexedRoute(cache, shared);
    CheckIndexedRoute(cache, left);
    CheckIndexedRoute(cache, right);
    Fill();
    auto plan = Plan(11);
    ASSERT_TRUE(plan);
    EXPECT_EQ(Blocks(*plan), 15u);
    EXPECT_DOUBLE_EQ(plan->gds->stats.watermark, 0.8);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_FALSE(Holds(shared));
    EXPECT_FALSE(Holds(left));
    EXPECT_FALSE(Holds(right));
    EXPECT_EQ(CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies().GetStats().ranges, 0u);
}

TEST(PersistentRecovery, DenseCheckpointsKeepSharedRangeMemoryBounded) {
    constexpr int points = 256;
    BlockPool device{points * 4, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, nullptr, nullptr, nullptr, false, false, 0);
    cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
    for (int pages = 1; pages <= points; ++pages) PublishPoint(cache, Point{pages * kPage});
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    const auto stats = index.GetStats();
    EXPECT_EQ(stats.points, points);
    // A quadratic per-checkpoint history representation exceeds this budget.
    EXPECT_LT(stats.ranges, 8u * points);
    EXPECT_EQ(stats.leaves, 2u * points);
    CheckIndexedRoute(cache, Point{points * kPage});
    ASSERT_TRUE(cache.ClearCache());
    EXPECT_EQ(index.GetStats().ranges, 0u);
}

TEST(RecoveryCoverage, RangeSubtractionsMatchIndividualLiveConsumers) {
    constexpr std::size_t n = 73;
    for (unsigned seed = 0; seed < 32; ++seed) {
        std::mt19937 random(seed);
        std::vector<RecoveryInterval> ranges;
        std::vector<std::unordered_set<std::size_t>> consumers(n);
        std::vector<bool> eligible(n, true);
        for (std::size_t i = 0; i < n; ++i) eligible[i] = i % 5 != 0;
        for (std::size_t u = 1; u <= 64; ++u) {
            const auto first = random() % n;
            const auto end = first + 1 + random() % (n - first);
            ranges.push_back({first, end});
            for (auto i = first; i < end; ++i) consumers[i].insert(u);
        }
        std::vector<RecoveryCoverage::Leaf> initial(n);
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t owners = 0;
            for (auto u : consumers[i]) owners ^= u;
            initial[i] = {eligible[i], static_cast<std::int64_t>(consumers[i].size()), owners};
        }
        RecoveryCoverage coverage{initial};
        std::vector<std::size_t> order(64);
        std::iota(order.begin(), order.end(), 1);
        std::shuffle(order.begin(), order.end(), random);
        for (auto u : order) {
            const auto range = ranges[u - 1];
            std::vector<std::size_t> exclusive, expected;
            coverage.ForEachExclusive(range, u, [&](auto i) { exclusive.push_back(i); });
            for (auto i = range.first; i < range.past_end; ++i)
                if (eligible[i] && consumers[i].size() == 1) expected.push_back(i);
            EXPECT_EQ(exclusive, expected);
            std::vector<std::size_t> changed, wanted;
            coverage.Remove(range, u, [&](std::size_t i, std::int64_t count, std::size_t owner) {
                changed.push_back(i);
                EXPECT_EQ(count, static_cast<std::int64_t>(consumers[i].size()) - 1);
                if (count == 1) {
                    auto remaining = consumers[i];
                    remaining.erase(u);
                    EXPECT_EQ(owner, *remaining.begin());
                } else
                    EXPECT_EQ(owner, 0u);
            });
            for (auto i = range.first; i < range.past_end; ++i) {
                consumers[i].erase(u);
                if (eligible[i] && consumers[i].size() <= 1) wanted.push_back(i);
                if (consumers[i].empty() && eligible[i]) {
                    coverage.Disable(i);
                    eligible[i] = false;
                }
            }
            EXPECT_EQ(changed, wanted);
        }
    }
}

TEST(GdsDropPriority, FirstAndRunnerUpFollowThePolicyAcrossRekeysAndErases) {
    constexpr std::size_t units = 97;
    DropPriority order{units};
    using Key = std::tuple<bool, double, bool, std::uint64_t, std::size_t>;
    std::array<std::optional<Key>, units> current{};
    std::set<Key> reference;
    std::mt19937 random{132};
    for (int step = 0; step < 12000; ++step) {
        const auto unit = random() % units;
        if (current[unit]) reference.erase(*current[unit]);
        current[unit].reset();
        order.Erase(unit);
        if (random() % 4) {
            const bool ordinary = random() % 2;
            const double score = (random() % 31) * 0.125;
            const bool fresh = random() % 2;
            const auto sequence = random() % 8;
            current[unit] = Key{ordinary, score, fresh, sequence, unit};
            reference.insert(*current[unit]);
            order.Insert(unit, ordinary, score, fresh, sequence);
        }
        if (reference.empty()) {
            ASSERT_FALSE(order.First());
        } else {
            const auto first = std::get<4>(*reference.begin());
            ASSERT_EQ(order.First(), first);
            const auto second = std::next(reference.begin());
            const auto expected = second == reference.end() ? std::nullopt : std::optional{std::get<4>(*second)};
            ASSERT_EQ(order.Second(first), expected);
        }
    }
}

TEST(GdsDropCoverage, ChangingARouteCanSplitSharedRunsAndRestoreThePreviousOwners) {
    DropIntervals coverage;
    std::vector<DropIntervals::Endpoint> ends{{0, 1, 1}, {8, 1, -1}, {3, 2, 1}, {7, 2, -1}};
    const auto weight = [](auto first, auto end) {
        return DropRelief{static_cast<double>(end - first), static_cast<std::int64_t>(end - first)};
    };
    coverage.Build(ends, 8, weight, [](auto, auto) {});
    const auto update = [&](int delta) {
        coverage.Adjust({2, 5}, 3, delta, weight, [&](auto, auto, auto& run) {
            run.users += delta;
            run.owners ^= 3;
        });
    };
    update(1);
    for (std::size_t pos = 0; pos < 8; ++pos) {
        const bool b = 3 <= pos && pos < 7;
        const bool c = 2 <= pos && pos < 5;
        EXPECT_EQ(coverage.At(pos).users, 1 + b + c);
        EXPECT_EQ(coverage.At(pos).owners, 1 ^ (b ? 2 : 0) ^ (c ? 3 : 0));
    }
    update(-1);
    for (std::size_t pos = 0; pos < 8; ++pos) {
        EXPECT_EQ(coverage.At(pos).users, 1 + (3 <= pos && pos < 7));
        EXPECT_EQ(coverage.At(pos).owners, 1 ^ (3 <= pos && pos < 7 ? 2 : 0));
    }
}

class SingleRoutePressure : public testing::TestWithParam<bool> {};

TEST_P(SingleRoutePressure, ChangedDemandSelectsTheSharedHistoryOnlyWhenNecessary) {
    BlockPool device{32, {1, 1}}, host{32, {1, 1}};
    const bool write_back = GetParam();
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, write_back, 0);
    cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
    const Point parent{16}, child{32};
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    for (const auto* point : {&parent, &child}) {
        PublishPoint(cache, *point);
        const CacheKey key{.group_id = 1, .content_hash = point->Hash()};
        {
            auto block = host.AcquireBlock(1);
            cache.Host().CacheHostBlock(block, key, std::nullopt);
        }
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 1, *store.LocationOf(device, 1, key),
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    }
    std::vector<CacheBlockRef> pins;
    while (device.NumEmptyLcmBlocks()) pins.push_back(device.AcquireBlock(0));
    for (const int demand : {1, 5, 1}) {
        std::vector<BlockTable> tables(2);
        const std::array<GroupDemand, 2> groups{
            GroupDemand{.table = &tables[0], .extent = DenseGrowth{kPage * demand}},
            GroupDemand{.table = &tables[1], .extent = StateStep{StateStep::Kind::kKeep}}};
        auto plan = planAdmission(store, CheckpointAging{}, cache.Prober().ProbePrefix({}), groups, std::nullopt,
                                  std::nullopt, {}, {}, write_back);
        ASSERT_TRUE(plan && plan->eviction.gds && plan->eviction.gds->tiered);
        const auto& cut = *plan->eviction.gds->tiered;
        if (write_back) {
            EXPECT_TRUE(cut.losses.empty());
            EXPECT_EQ(cut.host_copies.size(), static_cast<std::size_t>(demand));
            EXPECT_EQ(cut.host_kept.size(), demand == 1 ? 1u : 2u);
            EXPECT_NE(std::ranges::find(cut.host_kept, CacheKey{.group_id = 1, .content_hash = child.Hash()}),
                      cut.host_kept.end());
        } else {
            EXPECT_TRUE(cut.host_copies.empty());
            EXPECT_EQ(cut.losses.size(), demand == 1 ? 1u : 2u);
            EXPECT_NE(std::ranges::find(cut.losses, child.Hash()), cut.losses.end());
            EXPECT_EQ(cut.device_removals.size(), demand == 1 ? 4u : 8u);
        }
    }
}

TEST_P(SingleRoutePressure, EachPlanReadsCurrentPinsProtectionAndLocation) {
    BlockPool device{12, {1, 1}}, host{12, {1, 1}};
    const bool write_back = GetParam();
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, write_back, 0);
    cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
    const Point point{16};
    PublishPoint(cache, point);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    {
        auto block = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(block, state, std::nullopt);
    }
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 1, *store.LocationOf(device, 1, state),
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    std::vector<CacheBlockRef> busy;
    while (device.NumEmptyLcmBlocks()) busy.push_back(device.AcquireBlock(0));
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 1;
    const auto select = [&]() {
        CacheEvictionPlan capacity{device, store.Groups()};
        auto plan = PlanGdsEviction(store, constraints, demand, capacity, &arena);
        EXPECT_TRUE(plan && plan->gds && plan->gds->tiered);
        return plan && plan->gds ? plan->gds->tiered : nullptr;
    };
    const auto initial = select();
    ASSERT_TRUE(initial && !initial->device_removals.empty());
    const auto victim = initial->device_removals.front();
    ASSERT_TRUE(victim.key);
    const auto includes = [&](const auto& plan, CacheBlockLocation location) {
        return plan && std::ranges::any_of(plan->device_removals,
                                           [&](const auto& member) { return member.location == location; });
    };
    auto& index = store.Groups()[0].Index();
    auto held = index.Find(device, *victim.key);
    ASSERT_TRUE(held);
    EXPECT_FALSE(includes(select(), victim.location));
    held.reset();
    EXPECT_TRUE(includes(select(), victim.location));
    constraints.protected_locations.insert(victim.location);
    EXPECT_FALSE(includes(select(), victim.location));
    constraints.protected_locations.clear();

    auto dest = std::move(busy.back());
    busy.pop_back();
    const auto moved = dest->Location();
    index.Relocate(device, victim.location, dest);
    dest.reset();
    busy.push_back(device.AcquireBlock(0));
    const auto after = select();
    EXPECT_FALSE(includes(after, victim.location));
    EXPECT_TRUE(includes(after, moved));
}

INSTANTIATE_TEST_SUITE_P(WritePolicies, SingleRoutePressure, testing::Bool());

class GdsWriteBack : public GdsEviction {
protected:
    GdsWriteBack() : GdsEviction(true, false) {}
    TierTransferManager transfers{cache};
    void CompareHostLoss(int incoming_tokens, int resident_tokens, bool reject_incoming, bool fresh) {
        Point incoming{incoming_tokens}, resident{resident_tokens};
        incoming.tokens[0] = 100;
        incoming.Rehash();
        Publish(incoming);
        Publish(resident);
        if (!fresh) Use(incoming);
        Use(resident);
        auto& store = CacheCoordinatorTestAccess::Store(cache);
        auto production = std::make_shared<CheckpointProductionStats>();
        auto receipt = std::make_shared<CheckpointLifecycle>(production, 1);
        receipt->Materialize();
        receipt->Publish();
        store.Checkpoints().AttachProduction(incoming.Hash(), receipt);
        const CacheKey state{.group_id = 1, .content_hash = resident.Hash()};
        {
            auto block = host.AcquireBlock(1);
            cache.Host().CacheHostBlock(block, state, std::nullopt);
        }
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 1, *store.LocationOf(device, 1, state),
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
        Fill();
        std::vector<CacheBlockRef> host_pins;
        while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
        AdmissionCandidateConstraints constraints{&arena};
        // These history copies remain on Device; pressure asks to release
        // the incoming point, not to migrate the resident point's suffix.
        for (const auto& hash : resident.hashes) {
            const CacheKey key{.group_id = 0, .content_hash = ContentHash{hash}};
            constraints.protected_locations.insert(*store.LocationOf(device, 0, key));
        }
        std::array<BlockPlacementDemand, 2> demand{};
        for (auto& group : demand) group.blocks_by_bucket = {0};
        demand[1].any_bucket_blocks = 1;
        CacheEvictionPlan capacity{device, store.Groups()};
        auto plan = PlanGdsEviction(store, constraints, demand, capacity, &arena);
        ASSERT_TRUE(plan);
        EXPECT_EQ(cache.GdsStats().logical_evictions, 0u);
        EXPECT_EQ(production->fresh_rejected, 0u);
        CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
        EXPECT_EQ(production->fresh_rejected, fresh && reject_incoming ? 1u : 0u);
        EXPECT_EQ(production->rejected_extra_blocks, production->fresh_rejected);
        EXPECT_EQ(production->rejected_unmeasured, production->fresh_rejected);
        auto op = transfers.StartEvictionStores();
        if (reject_incoming)
            EXPECT_FALSE(op);
        else {
            ASSERT_TRUE(op);
            transfers.CompleteWriteBack(op->op_id);
        }
        EXPECT_EQ(cache.Prober().ProbePrefix(incoming.hashes).host.num_common_tokens,
                  reject_incoming ? 0 : incoming_tokens);
        EXPECT_EQ(cache.Prober().ProbePrefix(resident.hashes).host.num_common_tokens,
                  reject_incoming ? resident_tokens : 0);
        EXPECT_EQ(cache.GdsStats().logical_evictions, fresh ? 0u : 1u);
        EXPECT_EQ(cache.GdsStats().logical_rejections, fresh ? 1u : 0u);
        if (fresh) EXPECT_DOUBLE_EQ(cache.GdsStats().host_watermark, 0);
        EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
    }
};

class GdsProfileRecording final : public GdsProfileSink {
public:
    GdsProfileRecording() : previous_{SetGdsProfileSinkForThread(this)} {}
    ~GdsProfileRecording() override { SetGdsProfileSinkForThread(previous_); }
    void Publish(const GdsProfileReport& report) override { reports.push_back(report); }
    std::vector<GdsProfileReport> reports;

private:
    GdsProfileSink* previous_;
};

const GdsProfileStageStats& ProfileStage(const GdsProfileReport& report, GdsProfileStage stage, int tier) {
    return report.stages[static_cast<std::size_t>(stage) * 3 + static_cast<std::size_t>(tier + 1)];
}

TEST_F(GdsWriteBack, CpuProfilePreservesSelectionAndAccountsForNestedStages) {
    const Point root{16}, child{32};
    Publish(root);
    Publish(child);
    Fill();
    auto baseline = Plan(1);
    ASSERT_TRUE(baseline);
    const auto victims = [](const PlannedEviction& plan) {
        std::vector<std::tuple<std::uint32_t, std::int32_t, std::int32_t>> result;
        for (const auto& set : plan.victims)
            for (const auto& member : set.members)
                result.emplace_back(member.group_id, member.location.lcm_block_id, member.location.slot_index);
        std::ranges::sort(result);
        return result;
    };
    GdsProfileRecording recording;
    const auto before = cache.GdsStats().committed_plans;
    auto profiled = Plan(1);
    ASSERT_TRUE(profiled);
    EXPECT_EQ(victims(*baseline), victims(*profiled));
    EXPECT_EQ(cache.GdsStats().committed_plans, before);
    ASSERT_EQ(recording.reports.size(), 1u);
    const auto& report = recording.reports.front();
    EXPECT_TRUE(report.success);
    EXPECT_EQ(report.free_parents[0], device.NumEmptyLcmBlocks());
    const auto& fit = ProfileStage(report, GdsProfileStage::FitDevice, 0);
    EXPECT_EQ(fit.calls, 1u);
    EXPECT_EQ(fit.successful_returns, 1u);
    EXPECT_GT(fit.after.points, 0u);
    EXPECT_GT(fit.after.removed[0], 0u);
    const auto& attempt = ProfileStage(report, GdsProfileStage::Attempt, -1);
    EXPECT_EQ(attempt.calls, 1u);
    std::int64_t cpu = 0, wall = 0;
    for (const auto& stage : report.stages) {
        if (!stage.calls) continue;
        ASSERT_TRUE(stage.cpu_available);
        EXPECT_GE(stage.cpu_ns, stage.self_cpu_ns);
        EXPECT_GE(stage.self_cpu_ns, 0);
        EXPECT_GE(stage.self_wall_ns, 0);
        cpu += stage.self_cpu_ns;
        wall += stage.self_wall_ns;
    }
    EXPECT_GT(attempt.cpu_ns, 0);
    EXPECT_EQ(cpu, attempt.cpu_ns);
    EXPECT_EQ(wall, attempt.wall_ns);
}

TEST_F(GdsWriteBack, CpuProfileReportsFailedCapacityWithoutChangingTheCache) {
    const Point point{16};
    Publish(point);
    Fill();
    const auto free = device.NumEmptyLcmBlocks();
    const auto watermark = cache.GdsWatermark();
    GdsProfileRecording recording;
    EXPECT_FALSE(Plan(1000));
    ASSERT_EQ(recording.reports.size(), 1u);
    const auto& report = recording.reports.front();
    EXPECT_FALSE(report.success);
    EXPECT_STREQ(report.path, "fit_device");
    EXPECT_EQ(ProfileStage(report, GdsProfileStage::FitDevice, 0).failed_returns, 1u);
    EXPECT_EQ(device.NumEmptyLcmBlocks(), free);
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), watermark);
    EXPECT_TRUE(Holds(point));
}

TEST(GdsCpuProfile, RecordsPackedParentOccupancyAndThreadCpuRatherThanSleepTime) {
    auto specs = Specs();
    specs[0].cache_blocks_per_lcm_block = 4;
    specs[1].cache_blocks_per_lcm_block = 2;
    BlockPool device{8, {4, 2}}, host{8, {4, 2}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
    auto first = device.AcquireBlock(0), second = device.AcquireBlock(0), state = device.AcquireBlock(1);
    auto host_copy = host.AcquireBlock(0);
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 3;
    GdsProfileRecording recording;
    {
        EXPECT_THROW(GdsPlanDiagnostics::Start(CacheCoordinatorTestAccess::Store(cache), demand, CacheTier::kDisk),
                     std::invalid_argument);
        auto diagnostics =
            GdsPlanDiagnostics::Start(CacheCoordinatorTestAccess::Store(cache), demand, CacheTier::kDevice);
        ASSERT_TRUE(diagnostics);
        {
            GdsProfileScope outer{diagnostics.get(), GdsProfileStage::Attempt, -1, nullptr, nullptr};
            GdsProfileScope sleep{diagnostics.get(), GdsProfileStage::Fits, 0, nullptr, nullptr};
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        diagnostics->Outcome(true, "clock_test");
    }
    ASSERT_EQ(recording.reports.size(), 1u);
    const auto& report = recording.reports.front();
    ASSERT_EQ(report.layout.size(), 4u);
    const auto& full = report.layout[0];
    EXPECT_EQ(full.packing, 4);
    EXPECT_EQ(full.bound_parents, 1);
    EXPECT_EQ(full.partial_parents, 1);
    EXPECT_EQ(full.occupied_slots, 2);
    EXPECT_EQ(full.parent_occupancy.at(2), 1u);
    EXPECT_EQ(full.free_slots_by_bucket, std::vector<std::int64_t>{2});
    EXPECT_EQ(full.demand.any_bucket_blocks, 3);
    EXPECT_EQ(report.free_parents[0], 6);
    EXPECT_EQ(report.layout[1].parent_occupancy.at(1), 1u);
    EXPECT_EQ(report.layout[2].occupied_slots, 1);
    const auto& sleep = ProfileStage(report, GdsProfileStage::Fits, 0);
    ASSERT_TRUE(sleep.cpu_available);
    EXPECT_GE(sleep.wall_ns, 10000000);
    EXPECT_LT(sleep.cpu_ns, sleep.wall_ns / 2);
}

TEST_F(GdsWriteBack, FreshLossChargesPublishedProductionOnlyAtCommit) {
    CompareHostLoss(16, 32, true, true);
}

TEST_F(GdsWriteBack, WriteBackBecomesRecoverableOnlyAfterAckAndKeepsDeviceSourceUnpinned) {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    Fill();
    auto plan = Plan(1);
    ASSERT_TRUE(plan);
    auto moved = std::move(*plan);
    plan.reset();
    CacheCoordinatorTestAccess::CommitVictims(cache, moved);
    EXPECT_EQ(cache.GdsStats().committed_plans, 1u);
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 1);
    auto op = transfers.StartEvictionStores();
    ASSERT_TRUE(op);
    EXPECT_FALSE(op->source_pinned);
    EXPECT_EQ(op->transfers.size(), 1u);
    EXPECT_EQ(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens, 16);
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
    transfers.CompleteWriteBack(op->op_id);
    EXPECT_EQ(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens, 32);
    EXPECT_TRUE(Holds(r4));
    // R8's Host State still needs Device KV. Removing R4 must preserve it.
    Fill();
    auto middle = Plan(1);
    ASSERT_TRUE(middle);
    ASSERT_EQ(Blocks(*middle), 1u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *middle);
    EXPECT_TRUE(Holds(r4));
    auto suffix = transfers.StartEvictionStores();
    ASSERT_TRUE(suffix);
    EXPECT_EQ(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens, 16);
    transfers.CompleteWriteBack(suffix->op_id);
    EXPECT_EQ(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens, 32);
    EXPECT_EQ(cache.GdsStats().logical_evictions, 0u);
    EXPECT_EQ(cache.GdsStats().committed_plans, 2u);
}

TEST_F(GdsWriteBack, AdmissionPreviewPreservesTheNewPointDuringRequiredMigration) {
    Point r4{16}, r6{24}, r8{32};
    Publish(r4);
    Publish(r8);
    std::vector<BlockTable> tables(2);
    ASSERT_TRUE(AdmitForTest(cache, tables, 24));
    Fill();
    const RequestProgress progress{
        .completed_pages =
            CheckpointPublication{.tokens = r6.tokens, .prefix_hashes = r6.hashes, .publish_state = true},
        .num_computed_tokens = 24};
    auto admitted = AdmitForTest(cache, tables, GroupDemand{.extent = DenseGrowth{4}}, progress);
    ASSERT_TRUE(admitted);
    EXPECT_TRUE(Holds(r6));
    auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    EXPECT_TRUE(index.At(r6.Hash()).ready);
    auto stores = transfers.StartEvictionStores();
    ASSERT_TRUE(stores);
    transfers.CompleteWriteBack(stores->op_id);
    EXPECT_TRUE(index.At(r6.Hash()).ready);
    const auto stats = cache.GdsStats();
    EXPECT_EQ(stats.ready_units + stats.pending_units + stats.broken_units, stats.dependency_points);
    EXPECT_GT(stats.host_copies_reserved, 0u);
    cache.Free(tables);
}

TEST_F(GdsWriteBack, LogicalLossCanFundAHostBackedPreviewWithoutDroppingItsSharedInputs) {
    const Point old{16}, endpoint{20};
    Publish(old);
    Use(old);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey shared{.group_id = 0, .content_hash = ContentHash{old.hashes[1]}};
    {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, shared, std::nullopt);
    }
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *store.LocationOf(device, 0, shared),
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    std::vector<BlockTable> tables(2);
    ASSERT_TRUE(AdmitForTest(cache, tables, 20));
    Fill();
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));

    // Only the older State can fund this chunk. Its history is still needed by the new endpoint.
    const CheckpointPublication publication{
        .tokens = endpoint.tokens, .prefix_hashes = endpoint.hashes, .first_new_prefix_page = 4, .publish_state = true};
    const RequestProgress progress{.completed_pages = publication, .num_computed_tokens = 20};
    ASSERT_TRUE(AdmitForTest(cache, tables, cache.Prober().ProbePrefix({}), GroupDemand{.extent = DenseGrowth{4}},
                             progress, StateStep{StateStep::Kind::kKeep}));
    EXPECT_FALSE(Holds(old));
    EXPECT_TRUE(Holds(endpoint));
    const auto& route = store.RecoveryDependencies().At(endpoint.Hash());
    EXPECT_TRUE(route.ready);
    EXPECT_FALSE(route.device_ready);
    EXPECT_EQ(route.host_paths, (std::vector<RecoveryIndex::Path>{{shared, shared}}));
    EXPECT_TRUE(store.LocationOf(host, 0, shared));
    EXPECT_FALSE(transfers.StartEvictionStores());
    cache.Free(tables);
}

TEST_F(GdsWriteBack, PreviewKeepsCrossPageHostInputsOfAMigratedCheckpoint) {
    Point donor{24}, endpoint{12};
    endpoint.tokens.front() = 99;
    endpoint.Rehash();
    Publish(donor);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    std::vector<CacheKey> host_history;
    for (std::size_t i = 0; i < 3; ++i) {
        const CacheKey key{.group_id = 0, .content_hash = ContentHash{donor.hashes[i]}};
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *store.LocationOf(device, 0, key),
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
        host_history.push_back(key);
    }

    std::vector<BlockTable> tables(2);
    ASSERT_TRUE(AdmitForTest(cache, tables, 12));
    Fill();
    const CheckpointPublication publication{
        .tokens = endpoint.tokens, .prefix_hashes = endpoint.hashes, .publish_state = true};
    const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{4}},
                             GroupDemand{.table = &tables[1], .extent = StateStep{StateStep::Kind::kKeep}}};
    auto plan = planAdmissionWith<AdmissionPlanner>(store, CheckpointAging{}, cache.Prober().ProbePrefix({}), demands,
                                                    12, std::nullopt, {}, {}, true, &publication);
    ASSERT_TRUE(plan && plan->eviction.gds && plan->eviction.gds->tiered);
    const auto& migration = *plan->eviction.gds->tiered;
    ASSERT_EQ(migration.host_copies.size(), 1u);
    EXPECT_EQ(migration.host_copies.front(), (CacheKey{.group_id = 1, .content_hash = donor.Hash()}));
    EXPECT_TRUE(std::ranges::is_permutation(migration.host_kept, host_history));
    EXPECT_TRUE(migration.losses.empty());
    EXPECT_FALSE(Holds(endpoint));
}

TEST_F(GdsWriteBack, PendingWriteBackProtectsSharedHistoryAcrossAdmissions) {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    Fill();
    auto first = Plan(1);
    ASSERT_TRUE(first);
    CacheCoordinatorTestAccess::CommitVictims(cache, *first);
    auto op = transfers.StartEvictionStores();
    ASSERT_TRUE(op);
    EXPECT_FALSE(op->source_pinned);
    Fill();
    auto second = Plan(1);
    ASSERT_TRUE(second);
    ASSERT_EQ(Blocks(*second), 1u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *second);
    EXPECT_TRUE(Holds(r4));
    auto suffix = transfers.StartEvictionStores();
    ASSERT_TRUE(suffix);
    EXPECT_EQ(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens, 16);
    transfers.CompleteWriteBack(op->op_id);
    EXPECT_EQ(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens, 16);
    transfers.CompleteWriteBack(suffix->op_id);
    EXPECT_EQ(cache.Prober().ProbePrefix(r8.hashes).host.num_common_tokens, 32);
}

TEST_F(GdsWriteBack, ImportedHostStateProtectsSharedDeviceHistory) {
    Point r4{16}, r8{32};
    Publish(r8);
    Use(r8);
    {
        auto metadata = cache.TrackRecoveryMetadata(
            PromptPrefix{.prefix_hashes = r4.hashes, .tokens = r4.tokens, .max_tokens = 16}, 16);
        auto state = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(state, CacheKey{.group_id = 1, .content_hash = r4.Hash()}, std::nullopt);
    }
    ASSERT_EQ(cache.Prober().ProbePrefix(r4.hashes).host.num_common_tokens, 16);
    Fill();
    auto plan = Plan(1);
    ASSERT_TRUE(plan);
    EXPECT_EQ(Blocks(*plan), 1u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_EQ(cache.Prober().ProbePrefix(r4.hashes).host.num_common_tokens, 16);
}

TEST_F(GdsEviction, CancelledImportDropsItsMetadataWithoutChangingResidency) {
    const Point point{19};
    auto& tree = CacheCoordinatorTestAccess::Store(cache).Checkpoints();
    {
        auto metadata = cache.TrackRecoveryMetadata(
            PromptPrefix{.prefix_hashes = point.hashes, .tokens = point.tokens, .max_tokens = 19}, 19);
        EXPECT_EQ(tree.Size(), 1u);
        EXPECT_EQ(cache.Prober().ProbePrefix(point.hashes).device.num_common_tokens, 0);
        EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
    }
    EXPECT_EQ(tree.Size(), 0u);
    EXPECT_EQ(tree.PrefixSegments(), 0u);
}

TEST_F(GdsWriteBack, LayoutTracksRegisteredLeavesAndKeepsPreviewKeysPrivate) {
    const Point point{16};
    Publish(point);
    RecoveryIndex index{CacheCoordinatorTestAccess::Store(cache)};
    auto empty = index.Layout({});
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    auto registration = index.Register(point.Hash(), 16);
    auto committed = index.Layout({});
    EXPECT_FALSE(empty->Position(state));
    ASSERT_TRUE(committed->Position(state));

    const CacheKey child{.group_id = 1, .content_hash = Point{20}.Hash()};
    const std::array additions{RecoveryIndex::Leaf{child, state}, RecoveryIndex::Leaf{child, state}};
    auto preview = index.Layout(additions);
    EXPECT_EQ(preview->Size(), committed->Size() + 1);
    const std::array path{RecoveryIndex::Path{state, child}};
    std::vector<CacheKey> covered;
    for (const auto range : preview->Intervals(path))
        for (auto pos = range.first; pos < range.past_end; ++pos) covered.push_back(preview->KeyAt(pos));
    EXPECT_EQ(covered, (std::vector<CacheKey>{state, child}));
    EXPECT_FALSE(index.Layout({})->Position(child));

    registration.Reset();
    EXPECT_EQ(index.Layout({})->Size(), 0u);
    EXPECT_TRUE(committed->Position(state));
    EXPECT_TRUE(preview->Position(child));
}

TEST_F(GdsWriteBack, IncrementalLayoutJoinsLateHistoryAndRevivesRetiredKeys) {
    const Point point{32};
    std::vector<CacheKey> keys;
    for (const auto& hash : point.hashes) keys.push_back({.group_id = 0, .content_hash = ContentHash{hash}});
    std::vector<RecoveryIndex::Leaf> leaves;
    for (std::size_t i = 2; i < 6; ++i) leaves.push_back({keys[i], keys[i - 1]});
    RecoveryLayout layout{leaves};
    const auto original = layout.Position(keys[5]);
    layout.Append({keys[1], keys[0]});
    layout.Append({keys[0], std::nullopt});
    const auto check = [&](std::size_t first, std::size_t last) {
        const std::array path{RecoveryIndex::Path{keys[first], keys[last]}};
        std::unordered_set<CacheKey, CacheKeyHash> found, wanted;
        for (auto i = first; i <= last; ++i) wanted.insert(keys[i]);
        for (auto range : layout.Intervals(path))
            for (auto pos = range.first; pos < range.past_end; ++pos) found.insert(layout.KeyAt(pos));
        EXPECT_EQ(found, wanted);
    };
    check(0, 5);
    layout.Retire(keys[2]);
    EXPECT_FALSE(layout.Position(keys[2]));
    check(3, 5);
    layout.Append({keys[2], keys[1]});
    check(0, 5);
    layout.Append({keys[6], keys[3]});
    layout.Append({keys[7], keys[6]});
    const std::array branch{RecoveryIndex::Path{keys[3], keys[7]}};
    std::unordered_set<CacheKey, CacheKeyHash> found;
    for (auto range : layout.Intervals(branch))
        for (auto pos = range.first; pos < range.past_end; ++pos) found.insert(layout.KeyAt(pos));
    EXPECT_EQ(found, (std::unordered_set<CacheKey, CacheKeyHash>{keys[3], keys[6], keys[7]}));
    EXPECT_EQ(layout.Position(keys[5]), original);
}

TEST_F(GdsWriteBack, CandidatePositionsSeedAnIndexAttachedToPublishedResidency) {
    const Point point{16};
    Publish(point);
    const auto& store = CacheCoordinatorTestAccess::Store(cache);
    RecoveryIndex index{store};
    auto registration = index.Register(point.Hash(), 16);
    const auto layout = index.Layout({});
    auto& catalogue = index.CandidateCatalogue(CacheTier::kDevice);
    ASSERT_TRUE(catalogue.CoordinateOrderEligible());
    for (const auto& leaf : index.Leaves()) {
        const auto position = layout->Position(leaf.key);
        ASSERT_TRUE(position);
        ASSERT_NE(catalogue.AtPosition(*position), kNoGdsCandidate);
        EXPECT_EQ(catalogue.Find(catalogue.AtPosition(*position))->location,
                  store.LocationOf(device, leaf.key.group_id, leaf.key));
    }
}

TEST_F(GdsWriteBack, IncrementalCandidatePositionsTrackPublicationAndUnregisteredCopies) {
    const Point parent{16}, endpoint{24};
    Publish(parent);
    const auto& store = CacheCoordinatorTestAccess::Store(cache);
    const auto& recovery = store.RecoveryDependencies();
    std::unordered_map<CacheKey, std::size_t, CacheKeyHash> positions;
    {
        const auto layout = recovery.Layout({});
        ASSERT_FALSE(!recovery.CandidateCatalogue(CacheTier::kDevice).CoordinateOrderEligible());
        for (const auto& leaf : recovery.Leaves()) positions.emplace(leaf.key, *layout->Position(leaf.key));
    }
    const CacheKey key{.group_id = 0, .content_hash = endpoint.Hash()};
    CacheBlockLocation location;
    {
        auto block = device.AcquireBlock(0);
        ASSERT_TRUE(block);
        location = block->Location();
        cache.GroupPrefixIndex(0).Register(device, block, key, CacheCoordinatorTestAccess::NextAccessEpoch(cache), 0,
                                           CacheBoundaryKind::kEndpoint, nullptr, {});
    }
    EXPECT_TRUE(!recovery.CandidateCatalogue(CacheTier::kDevice).CoordinateOrderEligible());
    EXPECT_TRUE(!recovery.CandidateCatalogue(CacheTier::kDevice).CoordinateOrderEligible());
    {
        auto metadata = cache.TrackRecoveryMetadata(
            PromptPrefix{.prefix_hashes = endpoint.hashes, .tokens = endpoint.tokens, .max_tokens = 24}, 24);
        const auto layout = recovery.Layout({});
        auto& catalogue = recovery.CandidateCatalogue(CacheTier::kDevice);
        ASSERT_TRUE(catalogue.CoordinateOrderEligible());
        const auto position = layout->Position(key);
        ASSERT_TRUE(position);
        ASSERT_NE(catalogue.AtPosition(*position), kNoGdsCandidate);
        EXPECT_EQ(catalogue.Find(catalogue.AtPosition(*position))->location, location);
        for (const auto& [old_key, old_position] : positions) EXPECT_EQ(layout->Position(old_key), old_position);
    }
    EXPECT_TRUE(!recovery.CandidateCatalogue(CacheTier::kDevice).CoordinateOrderEligible());
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, location,
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    EXPECT_FALSE(!recovery.CandidateCatalogue(CacheTier::kDevice).CoordinateOrderEligible());
    Publish(endpoint);
    const auto layout = recovery.Layout({});
    auto& catalogue = recovery.CandidateCatalogue(CacheTier::kDevice);
    ASSERT_TRUE(catalogue.CoordinateOrderEligible());
    for (const auto& leaf : recovery.Leaves()) {
        const auto position = layout->Position(leaf.key);
        ASSERT_TRUE(position);
        ASSERT_NE(catalogue.AtPosition(*position), kNoGdsCandidate);
        EXPECT_EQ(catalogue.Find(catalogue.AtPosition(*position))->location,
                  store.LocationOf(device, leaf.key.group_id, leaf.key));
    }
    CheckIndexedRoute(cache, parent);
    CheckIndexedRoute(cache, endpoint);
}

TEST_F(GdsWriteBack, RetiredLayoutHolesStayBoundedAcrossUniqueMetadataChurn) {
    const Point parent{16};
    Publish(parent);
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    for (int cycle = 0; cycle < 600; ++cycle) {
        Point extension{20};
        extension.tokens[16] = cycle + 100;
        extension.Rehash();
        {
            auto metadata = cache.TrackRecoveryMetadata(
                PromptPrefix{.prefix_hashes = extension.hashes, .tokens = extension.tokens, .max_tokens = 20}, 20);
            const auto layout = index.Layout({});
            EXPECT_TRUE(layout->Position({.group_id = 1, .content_hash = extension.Hash()}));
            EXPECT_LE(layout->Size(), index.GetStats().leaves * 2 + 1024);
        }
        const auto layout = index.Layout({});
        EXPECT_LE(layout->Size(), index.GetStats().leaves * 2 + 1024);
        EXPECT_FALSE(layout->Position({.group_id = 1, .content_hash = extension.Hash()}));
        EXPECT_FALSE(!index.CandidateCatalogue(CacheTier::kDevice).CoordinateOrderEligible());
    }
    CheckIndexedRoute(cache, parent);
}

TEST_F(GdsWriteBack, PreviewExtendsRegisteredHistoryAcrossHostAndProtectsDistinctProducers) {
    const Point parent{16}, endpoint{24};
    Publish(parent);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const auto& index = store.RecoveryDependencies();
    const CacheKey host_key{.group_id = 0, .content_hash = ContentHash{parent.hashes[1]}};
    auto host_copy = host.AcquireBlock(0);
    cache.Host().CacheHostBlock(host_copy, host_key, std::nullopt);
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *store.LocationOf(device, 0, host_key),
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    // Republish the parent's last KV from a different producer, then extend it.
    std::vector<BlockTable> tables(2);
    ASSERT_TRUE(AdmitForTest(cache, tables, 24));
    CheckpointPublication publication{
        .tokens = endpoint.tokens, .prefix_hashes = endpoint.hashes, .first_new_prefix_page = 3, .publish_state = true};
    const std::array demands{GroupDemand{.table = &tables[0]}, GroupDemand{.table = &tables[1]}};
    const PublicationPreview preview{store, demands, publication};
    ASSERT_TRUE(preview.Holds(endpoint.Hash()));
    const RecoveryIndex::View view{index};
    const auto& route = preview.At(endpoint.Hash(), view);
    EXPECT_TRUE(route.ready);
    EXPECT_FALSE(route.device_ready);
    EXPECT_EQ(route.host_paths, (std::vector<RecoveryIndex::Path>{{host_key, host_key}}));
    EXPECT_FALSE(index.HasLeaf({.group_id = 1, .content_hash = endpoint.Hash()}));
    EXPECT_EQ(preview.Leaves().size(), 3u);
    EXPECT_EQ(index.Layout(preview.Leaves())->Size(), index.Layout({})->Size() + 3);

    const CacheKey shared{.group_id = 0, .content_hash = parent.Hash()};
    const auto canonical = store.LocationOf(device, 0, shared);
    ASSERT_TRUE(canonical);
    const auto producer = tables[0].Blocks()[3]->Location();
    ASSERT_NE(*canonical, producer);
    EXPECT_EQ(std::ranges::count(preview.Protected(), std::pair{CacheTier::kDevice, *canonical}), 1);
    EXPECT_EQ(std::ranges::count(preview.Protected(), std::pair{CacheTier::kDevice, producer}), 1);
    EXPECT_EQ(std::ranges::count(preview.Protected(), std::pair{CacheTier::kHost, host_copy->Location()}), 1);
    EXPECT_EQ(preview.Protected().size(), 8u);
    EXPECT_FALSE(Holds(endpoint));

    const CacheKey hole{.group_id = 0, .content_hash = ContentHash{parent.hashes[2]}};
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *store.LocationOf(device, 0, hole),
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    const PublicationPreview incomplete{store, demands, publication};
    EXPECT_FALSE(incomplete.Holds(endpoint.Hash()));
    EXPECT_TRUE(incomplete.Leaves().empty());
    EXPECT_EQ(incomplete.Protected().size(), 5u);
    EXPECT_EQ(std::ranges::count(incomplete.Protected(), std::pair{CacheTier::kHost, host_copy->Location()}), 0);
}

TEST_F(GdsEviction, PreviewSharesNewLeavesBetweenIntermediateAndFinalCheckpoint) {
    const Point middle{12}, endpoint{24};
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    std::vector<BlockTable> tables(2);
    ASSERT_TRUE(AdmitForTest(cache, tables, 24));
    std::vector<CacheBlockRef> checkpoint{CacheBlockRef{}, device.AcquireBlock(1)};
    const CheckpointPublication publication{.tokens = endpoint.tokens,
                                            .prefix_hashes = endpoint.hashes,
                                            .publish_state = true,
                                            .state_checkpoint_pages = 3,
                                            .state_checkpoint_blocks = checkpoint};
    const std::array demands{GroupDemand{.table = &tables[0]}, GroupDemand{.table = &tables[1]}};
    const PublicationPreview preview{store, demands, publication};
    EXPECT_TRUE(preview.Holds(middle.Hash()));
    EXPECT_TRUE(preview.Holds(endpoint.Hash()));
    EXPECT_EQ(preview.Leaves().size(), 8u);
    EXPECT_EQ(preview.Protected().size(), 8u);
    const auto points = preview.Points(store);
    auto final = std::ranges::find(points, endpoint.Hash(), &CheckpointTree::RecoveryPoint::hash);
    ASSERT_NE(final, points.end());
    EXPECT_EQ(final->parent, middle.Hash());
    EXPECT_EQ(store.RecoveryDependencies().Layout({})->Size(), 0u);
}

TEST_F(GdsWriteBack, HostCopyBetweenDevicePagesResumesAtTheSameCheckpoint) {
    const Point point{32};
    Publish(point);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey seventh{.group_id = 0, .content_hash = ContentHash{point.hashes[6]}};
    const CacheKey eighth{.group_id = 0, .content_hash = ContentHash{point.hashes[7]}};
    {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, seventh, std::nullopt);
    }
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *store.LocationOf(device, 0, seventh),
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    EXPECT_TRUE(store.RecoveryDependencies().At(point.Hash()).ready);
    {
        auto probe = cache.Prober().ProbePrefix(point.hashes);
        ASSERT_EQ(probe.host.num_common_tokens, 32);
        const auto listing = cache.Prober().ListPrefix(probe);
        auto exported = cache.ExportPrefix(PrefixProbe{probe});
        std::vector<BlockTable> tables(2);
        // Exhaust the destination bucket. A failed ordinary admission must
        // leave the tables empty and the exported source references valid.
        auto pinned = device.AcquireBlocks(0, device.NumFreeSlots(0));
        auto rejected = AdmitForTest(cache, tables, PrefixProbe{probe}, GroupDemand{.extent = DenseGrowth{512}});
        EXPECT_FALSE(rejected);
        EXPECT_EQ(tables[0].NumBlocks(), 0);
        EXPECT_EQ(tables[1].NumBlocks(), 0);
        pinned.clear();
        auto admitted = AdmitForTest(cache, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{1}});
        ASSERT_TRUE(admitted);
        ASSERT_EQ(admitted->load_pairs.size(), 1u);
        EXPECT_EQ(admitted->host_kv_load_tokens, kPage);
        const auto& load = admitted->load_pairs.front();
        EXPECT_EQ(load.source, store.Groups()[0].Index().Find(host, seventh));
        EXPECT_EQ(load.destination, tables[0].Blocks()[6]);
        for (int slot = 0; slot < 8; ++slot) {
            const CacheKey key{.group_id = 0, .content_hash = ContentHash{point.hashes[slot]}};
            const auto tier = slot == 6 ? CacheTier::kHost : CacheTier::kDevice;
            const auto page = std::ranges::find(listing.pages, key, &PrefixProber::ListedPage::key);
            ASSERT_NE(page, listing.pages.end());
            EXPECT_EQ(page->slot, slot);
            EXPECT_EQ(page->tier, tier);
            const auto ref = std::ranges::find(exported.blocks, key, &CacheCoordinator::ExportedBlock::key);
            ASSERT_NE(ref, exported.blocks.end());
            EXPECT_EQ(ref->slot, slot);
            EXPECT_EQ(ref->tier, tier);
            if (slot != 6) EXPECT_EQ(tables[0].Blocks()[slot], store.Groups()[0].Index().Find(device, key));
        }
        cache.Free(tables);
    }
    CheckIndexedRoute(cache, point);
    {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, eighth, std::nullopt);
    }
    EXPECT_TRUE(store.RecoveryDependencies().At(point.Hash()).ready);
    EXPECT_FALSE(store.RecoveryDependencies().At(point.Hash()).device_ready);
    CheckIndexedRoute(cache, point);
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(cache, seventh));
    CheckIndexedRoute(cache, point);
    EXPECT_FALSE(store.RecoveryDependencies().At(point.Hash()).ready);
}

TEST(PersistentRecovery, MixedTailSlotsArePrivateAndLoadedInTheirSourceBuckets) {
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2}};
    BlockPool device{32, {2}}, host{32, {2}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, false, 0);
    Point point{7};
    const auto hash = point.tail->hash;
    const auto put = [&](const CacheKey& key, bool on_device) {
        if (on_device) {
            auto ref = device.AcquireBlock(0);
            cache.GroupPrefixIndex(0).Register(device, ref, key, 1, 0, CacheBoundaryKind::kEndpoint, nullptr, nullptr);
        } else {
            auto ref = host.AcquireBlock(0);
            cache.Host().CacheHostBlock(ref, key, std::nullopt);
        }
    };
    for (int offset = 0; offset < 2; ++offset) {
        put({.group_id = 0, .content_hash = ContentHash{point.hashes.front()}, .page_offset = offset}, offset == 1);
        put({.group_id = 0, .content_hash = hash, .page_offset = offset}, offset == 0);
    }
    cache.Host().CacheHostTail(ContentHash{point.hashes.front()}, *point.tail);
    auto probe = cache.Prober().ProbePromptPrefix(
        {.prefix_hashes = point.hashes, .tokens = point.tokens, .max_tokens = 7, .tail = point.tail});
    ASSERT_EQ(probe.host.num_common_tokens, 7);
    std::vector<BlockTable> tables(1);
    auto result = AdmitForTest(cache, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{1}});
    ASSERT_TRUE(result);
    ASSERT_EQ(tables[0].NumBlocks(), 4);
    ASSERT_EQ(result->host_kv_load_tokens, 3);
    ASSERT_EQ(result->load_pairs.size(), 2u);
    EXPECT_EQ(result->load_pairs[0].destination, tables[0].Blocks()[0]);
    EXPECT_EQ(result->load_pairs[1].destination, tables[0].Blocks()[3]);
    const auto& index = cache.GroupPrefixIndex(0);
    const auto full =
        index.Find(device, {.group_id = 0, .content_hash = ContentHash{point.hashes[0]}, .page_offset = 1});
    EXPECT_EQ(tables[0].Blocks()[1], full);
    const auto original = index.Find(device, {.group_id = 0, .content_hash = hash, .page_offset = 0});
    ASSERT_TRUE(original);
    EXPECT_NE(tables[0].Blocks()[2], original);
    ASSERT_EQ(result->pages_to_copy[0].size(), 1u);
    EXPECT_EQ(result->pages_to_copy[0][0].second, cache.Allocator(0).ResolveCacheBlockId(*tables[0].Blocks()[2]));
    cache.Free(tables);
}

TEST(PersistentRecovery, SlidingSinkAndPartialTailsMatchKeyBasedRoutes) {
    for (int window : {1, 3, 9}) {
        for (int grain : {1, 2, 4}) {
            auto specs = Specs();
            specs.push_back(CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                                           .sliding_window = window,
                                           .sink_tokens = window >= kPage ? 2 : 0,
                                           .cache_blocks_per_lcm_block = 1,
                                           .block_granularity = grain});
            BlockPool device{128, {1, 1, 1}}, host{128, {1, 1, 1}};
            auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, true, 0);
            cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
            for (int tokens : {15, 16, 19, 24, 27}) {
                const Point point{tokens};
                PublishPoint(cache, point);
                CheckIndexedRoute(cache, point);
            }
            ASSERT_TRUE(cache.ClearCache());
            EXPECT_EQ(CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies().GetStats().ranges, 0u);
        }
    }
}

TEST_F(GdsWriteBack, HostWithoutCapacityRequiresJointLogicalEviction) {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    Fill();
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks() > 0) host_pins.push_back(host.AcquireBlock(0));
    auto plan = Plan(1);
    ASSERT_TRUE(plan);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_FALSE(transfers.StartEvictionStores());
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 5);
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
    EXPECT_GT(cache.GdsStats().host_watermark, 0);
    EXPECT_EQ(cache.GdsStats().logical_evictions, 1u);
    EXPECT_TRUE(Holds(r4));
    EXPECT_EQ(cache.Prober().ProbePrefix(r8.hashes).device.num_common_tokens, 16);
}

TEST_F(GdsWriteBack, ExplicitPeerDemotionIsDroppedWithoutWriteBack) {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    cache.SetCheckpointDemotion(true);
    const std::array keys{CacheKey{.group_id = 1, .content_hash = r4.Hash()}};
    const auto demoted = cache.DemoteEntriesWithEvents(keys, CacheCoordinator::DemotionCause::kPeerHandoff);
    ASSERT_EQ(demoted.size(), 1u);
    EXPECT_EQ(demoted[0].key, keys[0]);
    EXPECT_EQ(demoted[0].tier, CacheTier::kDevice);
    EXPECT_EQ(demoted[0].cause, CacheCoordinator::DemotionCause::kPeerHandoff);
    Fill();
    auto plan = Plan(1);
    ASSERT_TRUE(plan);
    ASSERT_EQ(Blocks(*plan), 1u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_FALSE(Holds(r4));
    EXPECT_TRUE(Holds(r8));
    EXPECT_FALSE(transfers.StartEvictionStores());
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
}

TEST_F(GdsEviction, SupersededRetentionHintDoesNotOverrideDeviceGds) {
    Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    Use(r4);
    Use(r8);
    cache.SetCheckpointDemotion(true);
    const std::array keys{CacheKey{.group_id = 1, .content_hash = r4.Hash()}};
    EXPECT_EQ(cache.DemoteEntries(keys, CacheCoordinator::DemotionCause::kSupersededCheckpoint), 0);
    Fill();
    auto plan = Plan(1);
    ASSERT_TRUE(plan);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_TRUE(Holds(r4));
    EXPECT_FALSE(Holds(r8));
}

TEST_F(GdsWriteBack, AdmissionProtectsHostHitsBeforeTheyBecomePins) {
    Point hit{16}, other{32};
    other.tokens[0] = 100;
    other.Rehash();
    Publish(hit);
    Publish(other);
    Use(hit);
    Use(other);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey state{.group_id = 1, .content_hash = hit.Hash()};
    {
        auto block = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(block, state, std::nullopt);
    }
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 1, *store.LocationOf(device, 1, state),
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    Fill();
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    auto prefix = cache.Prober().ProbePrefix(hit.hashes);
    std::array<GroupDemand, 2> groups{};
    auto constraints = BuildAdmissionCandidateConstraints(store, groups, std::nullopt, prefix, {}, &arena, nullptr);
    EXPECT_TRUE(constraints.host_protected_locations.contains(*store.LocationOf(host, 1, state)));
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[1].any_bucket_blocks = 1;
    CacheEvictionPlan capacity{device, store.Groups()};
    auto plan = PlanGdsEviction(store, constraints, demand, capacity, &arena);
    ASSERT_TRUE(plan);
    auto acquired = CacheCoordinatorTestAccess::MatchPrefix(cache, hit.hashes);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_EQ(acquired.host.num_common_tokens, 16);
    EXPECT_TRUE(cache.GroupPrefixIndex(1).Contains(host, state));
}

TEST_F(GdsWriteBack, HostFullCanCancelCheaperIncomingMigration) {
    CompareHostLoss(16, 32, true, false);
}

TEST_F(GdsWriteBack, HostFullCanEvictCheaperResidentAndReserveMigration) {
    CompareHostLoss(32, 16, false, false);
}

TEST_F(GdsWriteBack, HostPressureRejectsCheaperFreshMigrationWithoutAging) {
    CompareHostLoss(16, 32, true, true);
}

TEST_F(GdsWriteBack, UnreservedWriteBackIsNotARecoveryPromise) {
    Point point{16};
    Publish(point);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    CacheEvictor::EvictedSegment optional;
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 1, *store.LocationOf(device, 1, state),
                                                           &CacheEvictor::DeviceEvictionStats::admission, &optional));
    ASSERT_EQ(optional.members.size(), 1u);
    EXPECT_TRUE(store.PendingHostKeys().contains(state));
    EXPECT_FALSE(store.HasReservedHostKey(state));
    EXPECT_FALSE(store.RecoveryDependencies().At(point.Hash()).pending);
    EXPECT_EQ(cache.Prober().ProbePrefix(point.hashes).host.num_common_tokens, 0);
}

TEST_F(GdsWriteBack, OverlayChangesBothTiersWithoutChangingTheLiveIndex) {
    Point point{19};
    Publish(point);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    RecoveryIndex::View view{store.RecoveryDependencies()};
    const std::array changes{RecoveryIndex::View::Change{state, CacheTier::kHost, true},
                             RecoveryIndex::View::Change{state, CacheTier::kDevice, false}};
    view.Apply(changes);
    EXPECT_TRUE(view.Resolve(point.Hash(), false).ready);
    EXPECT_FALSE(view.Resolve(point.Hash(), false).device_ready);
    const RecoveryIndex::View::Change lost{state, CacheTier::kHost, false};
    view.Apply(std::span{&lost, 1});
    EXPECT_FALSE(view.Resolve(point.Hash(), false).ready);
    EXPECT_TRUE(store.RecoveryDependencies().At(point.Hash()).device_ready);
    EXPECT_TRUE(Holds(point));
}

TEST_F(GdsWriteBack, HostOnlyPressureUsesTheSameLogicalRetentionDecision) {
    Point point{16};
    Publish(point);
    Use(point);
    Fill();
    auto migration = Plan(5);
    ASSERT_TRUE(migration);
    CacheCoordinatorTestAccess::CommitVictims(cache, *migration);
    auto op = transfers.StartEvictionStores();
    ASSERT_TRUE(op);
    transfers.CompleteWriteBack(op->op_id);
    ASSERT_EQ(cache.Prober().ProbePrefix(point.hashes).host.num_common_tokens, 16);
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    const std::array<std::uint32_t, 1> groups{1};
    const std::array<std::int32_t, 1> buckets{0};
    const auto before = cache.GdsStats();
    auto allocated = cache.Host().AcquireHostBlocks(groups, buckets);
    ASSERT_EQ(allocated.blocks.size(), 1u);
    EXPECT_TRUE(allocated.blocks[0]);
    EXPECT_EQ(cache.Prober().ProbePrefix(point.hashes).host.num_common_tokens, 0);
    EXPECT_EQ(cache.GdsStats().logical_evictions, 1u);
    EXPECT_GT(cache.GdsStats().host_watermark, 0);
    EXPECT_EQ(cache.GdsStats().committed_plans, before.committed_plans + 1);
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), before.watermark);
}

TEST_F(GdsWriteBack, WholeHostLandingRollsBackAndRetriesWithSharedCheckpointHistory) {
    const Point shorter{16}, longer{24};
    Publish(shorter);
    Publish(longer);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    for (const auto& hash : longer.hashes) {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, {.group_id = 0, .content_hash = ContentHash{hash}}, std::nullopt);
    }
    // The first page is the only Host copy required by both checkpoints.
    // Pin the State blocks so an oversized landing cannot sacrifice either point.
    const CacheKey first{.group_id = 0, .content_hash = ContentHash{longer.hashes.front()}};
    auto location = store.LocationOf(device, 0, first);
    ASSERT_TRUE(location);
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *location,
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    for (const Point* point : {&shorter, &longer}) {
        auto state = cache.GroupPrefixIndex(1).Find(device, {.group_id = 1, .content_hash = point->Hash()});
        ASSERT_TRUE(state);
        pins.push_back(std::move(state));
    }
    while (host.NumEmptyLcmBlocks()) pins.push_back(host.AcquireBlock(0));

    std::vector<std::uint32_t> groups(longer.hashes.size(), 0);
    std::vector<std::int32_t> buckets(groups.size(), 0);
    auto rejected = cache.Host().AcquireHostLanding(groups, buckets);
    EXPECT_EQ(rejected.stats.allocated, 0u);
    for (const auto& hash : longer.hashes)
        EXPECT_TRUE(cache.Host().ContainsHostCachedBlock({.group_id = 0, .content_hash = ContentHash{hash}}));

    groups.pop_back();
    buckets.pop_back();
    auto accepted = cache.Host().AcquireHostLanding(groups, buckets);
    ASSERT_EQ(accepted.stats.allocated, groups.size());
    for (std::size_t i = 0; i < longer.hashes.size(); ++i)
        EXPECT_EQ(cache.Host().ContainsHostCachedBlock({.group_id = 0, .content_hash = ContentHash{longer.hashes[i]}}),
                  i == 0);
    for (const Point* point : {&shorter, &longer}) {
        CheckIndexedRoute(cache, *point);
        EXPECT_EQ(cache.Prober().ProbePrefix(point->hashes).host.num_common_tokens,
                  static_cast<std::int32_t>(point->tokens.size()));
    }
    EXPECT_EQ(cache.GdsStats().logical_evictions, 0u);
    EXPECT_EQ(cache.GdsStats().logical_rejections, 0u);
    EXPECT_DOUBLE_EQ(cache.GdsStats().host_watermark, 0);
}

TEST_F(GdsWriteBack, FailedJointPlanLeavesResidencyAndWatermarksUntouched) {
    Point point{19};
    Publish(point);
    Use(point);
    Fill();
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    const auto before = cache.GdsStats();
    auto impossible = Plan(64);
    EXPECT_FALSE(impossible);
    EXPECT_TRUE(Holds(point));
    EXPECT_EQ(cache.GdsStats().logical_evictions, before.logical_evictions);
    EXPECT_EQ(cache.GdsStats().watermark, before.watermark);
    EXPECT_EQ(cache.GdsStats().host_watermark, before.host_watermark);
    EXPECT_FALSE(transfers.StartEvictionStores());
}

TEST(GdsCapacityCompleteness, PinnedStateDoesNotReserveUnownedHistory) {
    for (bool write_back : {false, true}) {
        for (bool gds : {false, true}) {
            SCOPED_TRACE(testing::Message() << "write_back=" << write_back << " gds=" << gds);
            BlockPool device{16, {1, 1}}, host{16, {1, 1}};
            auto cache =
                MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, !write_back, write_back, 0);
            if (gds) cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
            const Point point{16};
            PublishPoint(cache, point);
            auto state = cache.GroupPrefixIndex(1).Find(device, CacheKey{.group_id = 1, .content_hash = point.Hash()});
            ASSERT_TRUE(state);
            std::vector<CacheBlockRef> device_pins, host_pins;
            while (device.NumEmptyLcmBlocks()) device_pins.push_back(device.AcquireBlock(0));
            while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
            std::vector<BlockTable> tables(2);
            const auto admission = AdmitForTest(cache, tables, kPage);
            // Legacy write-back keeps the whole segment while its State is
            // held. Its write-through path can already reclaim this history.
            if (!gds && write_back) {
                EXPECT_FALSE(admission);
                continue;
            }
            ASSERT_TRUE(admission);
            EXPECT_TRUE(
                cache.GroupPrefixIndex(1).Contains(device, CacheKey{.group_id = 1, .content_hash = point.Hash()}));
            if (gds) {
                EXPECT_GT(cache.GdsStats().fallback_blocks, 0u);
                EXPECT_EQ(cache.GdsStats().fallback_units, 1u);
                EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
                EXPECT_DOUBLE_EQ(cache.GdsStats().host_watermark, 0);
            }
            TierTransferManager transfers{cache};
            EXPECT_FALSE(transfers.StartEvictionStores());
            cache.Free(tables);
        }
    }
}

TEST(GdsCapacityCompleteness, WriteThroughFallbackPreservesUnrelatedHeldBranch) {
    BlockPool device{32, {1, 1}}, host{32, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, true, false, 0);
    cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
    const Point root{8}, child{16};
    Point other{12};
    other.tokens[0] = 100;
    other.Rehash();
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    std::vector<CacheBlockRef> pins;
    for (const auto* point : std::array<const Point*, 3>{&root, &child, &other}) {
        PublishPoint(cache, *point);
        auto state = cache.GroupPrefixIndex(1).Find(device, {.group_id = 1, .content_hash = point->Hash()});
        ASSERT_TRUE(state);
        pins.push_back(std::move(state));
    }
    for (const auto& hash : other.hashes) {
        auto kv = cache.GroupPrefixIndex(0).Find(device, {.group_id = 0, .content_hash = ContentHash{hash}});
        ASSERT_TRUE(kv);
        pins.push_back(std::move(kv));
    }
    while (device.NumEmptyLcmBlocks()) pins.push_back(device.AcquireBlock(0));
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 4;
    auto plan = PlanTieredDeviceEviction(store, constraints, demand, &arena);
    ASSERT_TRUE(plan);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_EQ(cache.GdsStats().fallback_blocks, 4u);
    EXPECT_EQ(cache.GdsStats().fallback_units, 2u);
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0.0);
    EXPECT_FALSE(store.RecoveryDependencies().At(root.Hash()).Available());
    EXPECT_FALSE(store.RecoveryDependencies().At(child.Hash()).Available());
    EXPECT_TRUE(store.RecoveryDependencies().At(other.Hash()).Available());
}

TEST_F(GdsWriteBack, PhysicalFallbackAccountsForSharedLossesAndPreservesProtectedKeys) {
    const Point r4{16}, r8{32};
    Publish(r4);
    Publish(r8);
    auto s4 = cache.GroupPrefixIndex(1).Find(device, CacheKey{.group_id = 1, .content_hash = r4.Hash()});
    auto s8 = cache.GroupPrefixIndex(1).Find(device, CacheKey{.group_id = 1, .content_hash = r8.Hash()});
    ASSERT_TRUE(s4);
    ASSERT_TRUE(s8);
    Fill();
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey protected_key{.group_id = 0, .content_hash = ContentHash{r4.hashes.front()}};
    AdmissionCandidateConstraints constraints{&arena};
    constraints.protected_locations.insert(*store.LocationOf(device, 0, protected_key));
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[1].any_bucket_blocks = 8;
    CacheEvictionPlan impossible{device, store.Groups()};
    EXPECT_FALSE(PlanGdsEviction(store, constraints, demand, impossible, &arena));
    EXPECT_EQ(cache.GdsStats().fallback_units, 0u);
    EXPECT_EQ(cache.Prober().ProbePrefix(r8.hashes).device.num_common_tokens, 32);

    demand[1].any_bucket_blocks = 7;
    CacheEvictionPlan capacity{device, store.Groups()};
    auto plan = PlanGdsEviction(store, constraints, demand, capacity, &arena);
    ASSERT_TRUE(plan);
    EXPECT_EQ(cache.GdsStats().fallback_units, 0u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 7);
    EXPECT_TRUE(cache.GroupPrefixIndex(0).Contains(device, protected_key));
    EXPECT_TRUE(Holds(r4));
    EXPECT_TRUE(Holds(r8));
    EXPECT_EQ(cache.GdsStats().fallback_units, 2u);
    EXPECT_EQ(cache.GdsStats().fallback_blocks, 7u);
    EXPECT_FALSE(store.RecoveryDependencies().At(r4.Hash()).Available());
    EXPECT_FALSE(store.RecoveryDependencies().At(r8.Hash()).Available());
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
    EXPECT_DOUBLE_EQ(cache.GdsStats().host_watermark, 0);
    EXPECT_FALSE(transfers.StartEvictionStores());
}

TEST_F(GdsWriteBack, PhysicalFallbackRetainsInitialSafeDeviceReleases) {
    Point a{32}, b{16};
    b.tokens[0] = 100;
    b.Rehash();
    Publish(a);
    Publish(b);
    auto held_state = cache.GroupPrefixIndex(1).Find(device, {.group_id = 1, .content_hash = a.Hash()});
    ASSERT_TRUE(held_state);
    std::vector<CacheBlockRef> host_pins;
    const auto publish_host = [&](const CacheKey& key) {
        auto block = host.AcquireBlock(key.group_id);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
        host_pins.push_back(std::move(block));
    };
    for (const auto& hash : b.hashes) publish_host({.group_id = 0, .content_hash = ContentHash{hash}});
    publish_host({.group_id = 1, .content_hash = b.Hash()});
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    Fill();

    // B's five Device copies are safe. A's held State prevents ordinary
    // ranking, so one more unit requires the exceptional physical fallback.
    auto plan = Plan(6);
    ASSERT_TRUE(plan);
    const auto& result = *plan->gds->tiered;
    EXPECT_EQ(result.losses, std::vector<ContentHash>{a.Hash()});
    EXPECT_EQ(result.stats.fallback_blocks, 1u);
    EXPECT_TRUE(result.host_copies.empty());
    EXPECT_TRUE(result.host_removals.empty());
    EXPECT_TRUE(result.fresh_rejections.empty());
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 6);
    EXPECT_EQ(cache.Prober().ProbePrefix(b.hashes).host.num_common_tokens, 16);
    EXPECT_FALSE(CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies().At(a.Hash()).Available());
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
    EXPECT_DOUBLE_EQ(cache.GdsStats().host_watermark, 0);
}

TEST(GdsCapacityCompleteness, EveryFeasibleLegacyAdmissionAlsoFitsGds) {
    for (bool write_back : {false, true}) {
        for (int hold_mask = 0; hold_mask < 8; ++hold_mask) {
            for (int tokens : {4, 16, 40}) {
                bool lru_fits = false;
                for (bool gds : {false, true}) {
                    SCOPED_TRACE(testing::Message() << "write_back=" << write_back << " held=" << hold_mask
                                                    << " tokens=" << tokens << " gds=" << gds);
                    BlockPool device{64, {1, 1}}, host{16, {1, 1}};
                    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, !write_back,
                                                 write_back, 0);
                    if (gds) cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
                    std::array<Point, 3> points{Point{11}, Point{23}, Point{32}};
                    points[2].tokens.back() = 100;
                    points[2].Rehash();
                    for (const auto& point : points) PublishPoint(cache, point);
                    std::vector<CacheBlockRef> held, device_pins, host_pins;
                    for (std::size_t i = 0; i < points.size(); ++i)
                        if (hold_mask & (1 << i))
                            held.push_back(cache.GroupPrefixIndex(1).Find(
                                device, CacheKey{.group_id = 1, .content_hash = points[i].Hash()}));
                    while (device.NumEmptyLcmBlocks()) device_pins.push_back(device.AcquireBlock(0));
                    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
                    std::vector<BlockTable> tables(2);
                    const auto admission = AdmitForTest(cache, tables, tokens);
                    if (!gds)
                        lru_fits = admission.has_value();
                    else if (lru_fits)
                        EXPECT_TRUE(admission);
                    cache.Free(tables);
                }
            }
        }
    }
}

// Compaction names its victim instead of reading a candidate census, so the
// eligibility the census used to establish must still hold: a block the index
// is not the only owner of cannot be taken, even with its route duplicated.
TEST_F(GdsWriteBack, CompactionSkipsACopyTheIndexDoesNotSolelyOwn) {
    Point point{16};
    Publish(point);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    {
        auto block = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(block, state, std::nullopt);
    }
    AdmissionCandidateConstraints constraints{&arena};
    auto owner = cache.GroupPrefixIndex(1).Find(device, state);
    ASSERT_TRUE(owner);
    EXPECT_FALSE(PlanTieredCompaction(store, constraints, state, &arena));
    owner.reset();
    EXPECT_TRUE(PlanTieredCompaction(store, constraints, state, &arena));
}

TEST_F(GdsWriteBack, CompactionMayRemoveADuplicateButNeverTheLastRoute) {
    Point point{16};
    Publish(point);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    AdmissionCandidateConstraints constraints{&arena};
    EXPECT_FALSE(PlanTieredCompaction(store, constraints, state, &arena));
    {
        auto block = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(block, state, std::nullopt);
    }
    auto safe = PlanTieredCompaction(store, constraints, state, &arena);
    ASSERT_TRUE(safe);
    CacheCoordinatorTestAccess::CommitVictims(cache, *safe);
    EXPECT_FALSE(Holds(point));
    EXPECT_EQ(cache.Prober().ProbePrefix(point.hashes).host.num_common_tokens, 16);
    EXPECT_EQ(cache.GdsStats().logical_evictions, 0u);
    EXPECT_FALSE(transfers.StartEvictionStores());
}

TEST_F(GdsWriteBack, SupersededHintDoesNotOverrideHostGds) {
    Point point{16};
    Publish(point);
    const CacheKey key{.group_id = 1, .content_hash = point.Hash()};
    {
        auto block = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
    }
    cache.SetCheckpointDemotion(true);
    EXPECT_EQ(cache.DemoteEntries(std::span{&key, 1}, CacheCoordinator::DemotionCause::kSupersededCheckpoint), 0);
    EXPECT_FALSE(cache.GroupPrefixIndex(1).Inspect(host, key)->metadata.demoted);
    EXPECT_FALSE(cache.GroupPrefixIndex(1).Inspect(device, key)->metadata.demoted);
}

class GdsWriteThrough : public GdsEviction {
protected:
    GdsWriteThrough() : GdsEviction(false, true) {}
    TierTransferManager transfers{cache};
};

TEST_F(GdsWriteThrough, CpuProfileRecordsHostDemandWithoutAllocatingOrRemovingDeviceBlocks) {
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const std::array<std::uint32_t, 1> groups{0};
    const std::array<std::int32_t, 1> buckets{0};
    const std::array<std::size_t, 1> segments{1};
    const auto free_device = device.NumEmptyLcmBlocks();
    const auto free_host = host.NumEmptyLcmBlocks();
    GdsProfileRecording recording;
    auto result = PlanTieredHostAllocation(store, groups, buckets, segments, false, false);
    ASSERT_EQ(result.accepted.size(), 1u);
    EXPECT_TRUE(result.accepted[0]);
    ASSERT_EQ(recording.reports.size(), 1u);
    const auto& report = recording.reports.front();
    EXPECT_EQ(report.demand_tier, CacheTier::kHost);
    EXPECT_TRUE(report.success);
    EXPECT_STREQ(report.path, "host_free");
    EXPECT_EQ(report.layout[0].demand.blocks_by_bucket.size(), 0u);
    EXPECT_EQ(report.layout[2].demand.blocks_by_bucket, std::vector<std::int64_t>{1});
    EXPECT_EQ(device.NumEmptyLcmBlocks(), free_device);
    EXPECT_EQ(host.NumEmptyLcmBlocks(), free_host);
}

TEST_F(GdsWriteThrough, OptionalHostStoresAdvanceInBoundedAckedBatches) {
    Point point{24};
    Publish(point);
    ASSERT_TRUE(cache.Host().HasPendingStores());

    const auto key_for = [](const CacheTransfer& row) {
        return CacheKey{
            .group_id = row.group_id, .content_hash = ContentHash{row.content_hash}, .page_offset = row.page_offset};
    };
    const auto first = transfers.StartOptionalStores(1, 1);
    ASSERT_TRUE(first);
    ASSERT_EQ(first->transfers.size(), 1u);
    const auto first_key = key_for(first->transfers.front());
    EXPECT_TRUE(first->source_pinned);
    EXPECT_TRUE(cache.Host().HasPendingStores());
    EXPECT_FALSE(cache.Host().ContainsHostCachedBlock(first_key));
    EXPECT_FALSE(transfers.StartOptionalStores(2, 1));

    transfers.CompleteWriteBack(first->op_id);
    EXPECT_TRUE(cache.Host().ContainsHostCachedBlock(first_key));

    const auto second = transfers.StartOptionalStores(2, 2);
    ASSERT_TRUE(second);
    ASSERT_EQ(second->transfers.size(), 2u);
    for (const CacheTransfer& row : second->transfers) {
        EXPECT_NE(key_for(row), first_key);
        EXPECT_FALSE(cache.Host().ContainsHostCachedBlock(key_for(row)));
    }
    transfers.CompleteWriteBack(second->op_id);
    for (const CacheTransfer& row : second->transfers) {
        EXPECT_TRUE(cache.Host().ContainsHostCachedBlock(key_for(row)));
    }
    EXPECT_EQ(cache.GdsStats().logical_evictions, 0u);

    ASSERT_TRUE(cache.Host().HasPendingStores());
    EXPECT_TRUE(cache.ClearDeviceCache());
    EXPECT_FALSE(cache.Host().HasPendingStores());
    EXPECT_FALSE(transfers.StartOptionalStores(2, 2));
}

TEST(GdsHostPlacement, RejectionsDoNotHideOtherBucketsOrCapacityInTheNextPlan) {
    for (const bool allow_loss : {false, true}) {
        SCOPED_TRACE(allow_loss);
        auto specs = Specs();
        specs[0].cache_blocks_per_lcm_block = 2;
        specs[0].shard_count = 2;
        BlockPool device{16, {2, 1}}, host{8, {2, 1}};
        auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, false, 0);
        cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
        // Only one KV slot in bucket 1 is free. Neither bucket 0 nor State
        // can use it, and all occupied slots have live owners.
        auto kv_pin = host.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{0});
        ASSERT_EQ(kv_pin.size(), 1u);
        std::vector<CacheBlockRef> state_pins;
        while (host.NumEmptyLcmBlocks()) state_pins.push_back(host.AcquireBlock(1));
        const std::array<std::uint32_t, 6> groups{1, 1, 0, 0, 1, 0};
        const std::array<std::int32_t, 6> buckets{0, 0, 0, 1, 0, 1};
        const auto allocate = [&](auto group_ids, auto owners) {
            return allow_loss ? cache.Host().AcquireHostBlocks(group_ids, owners)
                              : cache.Host().AcquireHostCopies(group_ids, owners);
        };
        auto placed = allocate(std::span{groups}, std::span{buckets});
        ASSERT_EQ(placed.blocks.size(), groups.size());
        EXPECT_EQ(placed.stats.allocated, 1u);
        EXPECT_EQ(placed.stats.unallocated, 5u);
        for (std::size_t i = 0; i < groups.size(); ++i) EXPECT_EQ(bool(placed.blocks[i]), i == 3);
        EXPECT_EQ(cache.GdsStats().host_copy_rejections, allow_loss ? 0u : 5u);
        EXPECT_EQ(cache.GdsStats().logical_evictions, 0u);
        EXPECT_DOUBLE_EQ(cache.GdsStats().host_watermark, 0);

        // A refusal belongs to one plan: releasing an owner makes the same
        // group/bucket demand succeed on the next call.
        ASSERT_FALSE(state_pins.empty());
        state_pins.pop_back();
        auto retry = allocate(std::span{groups}.first(1), std::span{buckets}.first(1));
        ASSERT_EQ(retry.stats.allocated, 1u);
        EXPECT_TRUE(retry.blocks.front());
    }
}

TEST_F(GdsWriteThrough, OptionalCopyCannotEvictAnotherPointsOnlyHostRoute) {
    Point old{16}, incoming{20};
    incoming.tokens[0] = 100;
    incoming.Rehash();
    Publish(old);
    auto copy = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    ASSERT_TRUE(copy);
    ASSERT_TRUE(copy->source_pinned);
    transfers.CompleteWriteBack(copy->op_id);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey key{.group_id = 1, .content_hash = old.Hash()};
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 1, *store.LocationOf(device, 1, key),
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    Publish(incoming);
    auto optional = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    if (optional) transfers.CompleteWriteBack(optional->op_id);
    EXPECT_TRUE(Holds(incoming));
    EXPECT_EQ(cache.Prober().ProbePrefix(old.hashes).host.num_common_tokens, 16);
    EXPECT_EQ(cache.GdsStats().logical_evictions, 0u);
    EXPECT_GT(cache.GdsStats().host_copy_rejections, 0u);
}

TEST(GdsHostPlacement, SuccessfulSegmentsAndRollbackPreserveDeviceHeldMixedTierState) {
    for (const bool allow_loss : {false, true}) {
        for (const bool prefix : {false, true}) {
            SCOPED_TRACE(testing::Message() << "allow_loss=" << allow_loss << " prefix=" << prefix);
            auto specs = Specs();
            specs.push_back(specs.back());
            BlockPool device{64, {1, 1, 1}}, host{7, {1, 1, 1}};
            auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, false, 0);
            cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
            const Point old{16};
            Point other{20};
            other.tokens[0] = 100;
            other.Rehash();
            PublishPoint(cache, old);
            PublishPoint(cache, other);
            const CacheKey required{.group_id = 1, .content_hash = old.Hash()};
            std::vector<CacheKey> copies{required};
            for (const auto& hash : old.hashes) copies.push_back({.group_id = 0, .content_hash = ContentHash{hash}});
            for (const std::uint32_t group : {1u, 2u})
                copies.push_back({.group_id = group, .content_hash = other.Hash()});
            for (const auto& key : copies) {
                auto block = host.AcquireBlock(key.group_id);
                ASSERT_TRUE(block);
                cache.Host().CacheHostBlock(block, key, std::nullopt);
            }
            auto& store = CacheCoordinatorTestAccess::Store(cache);
            ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(
                cache, required.group_id, *store.LocationOf(device, required.group_id, required),
                &CacheEvictor::DeviceEvictionStats::admission, nullptr));
            // State is split across tiers. A live Device State owner forbids
            // logical loss even when Host placement is allowed to choose it.
            auto held = cache.GroupPrefixIndex(2).Find(device, {.group_id = 2, .content_hash = old.Hash()});
            ASSERT_TRUE(held);
            ASSERT_TRUE(store.RecoveryDependencies().At(old.Hash()).ready);
            ASSERT_FALSE(store.RecoveryDependencies().At(old.Hash()).device_ready);
            const auto before = store.RecoveryDependencies().GetStats();
            const std::array<std::uint32_t, 11> groups{};
            const std::array<std::int32_t, 11> buckets{};
            const std::array<std::size_t, 3> ends{2, 7, 11};
            // Six copies are redundant. After two successful rows, a five-row
            // segment must roll back. The final four fit unless prefix stops.
            auto selected = PlanTieredHostAllocation(store, groups, buckets, ends, allow_loss, prefix);
            // Compare two segmented pressure plans. An impossible final segment
            // keeps both in the general planner. Moving the rejection to the end
            // must select the same physical victims for the successful segments.
            const std::array<std::size_t, 3> direct_ends{2, prefix ? 10u : 6u, 14};
            const std::array<std::uint32_t, 14> direct_groups{};
            const std::array<std::int32_t, 14> direct_buckets{};
            const auto direct =
                PlanTieredHostAllocation(store, direct_groups, direct_buckets, direct_ends, allow_loss, prefix);
            ASSERT_EQ(direct.accepted_segments, prefix ? 1u : 2u);
            ASSERT_EQ(selected.plan->host_removals.size(), direct.plan->host_removals.size());
            for (std::size_t i = 0; i < direct.plan->host_removals.size(); ++i) {
                EXPECT_EQ(selected.plan->host_removals[i].location, direct.plan->host_removals[i].location);
                EXPECT_EQ(selected.plan->host_removals[i].key, direct.plan->host_removals[i].key);
            }
            std::vector<bool> expected(groups.size(), !prefix);
            std::fill(expected.begin(), expected.begin() + 2, true);
            std::fill(expected.begin() + 2, expected.begin() + 7, false);
            EXPECT_EQ(selected.accepted, expected);
            EXPECT_EQ(selected.accepted_segments, prefix ? 1u : 2u);
            ASSERT_EQ(selected.plan->host_removals.size(), prefix ? 2u : 6u);
            EXPECT_TRUE(selected.plan->device_removals.empty());
            EXPECT_TRUE(selected.plan->losses.empty());
            EXPECT_TRUE(selected.plan->fresh_rejections.empty());
            EXPECT_DOUBLE_EQ(selected.plan->stats.watermark, 0);
            EXPECT_DOUBLE_EQ(selected.plan->stats.host_watermark, 0);
            EXPECT_EQ(selected.plan->stats.host_copy_rejections, allow_loss ? 0u : prefix ? 9u : 5u);
            for (const auto& key : copies) EXPECT_TRUE(cache.Host().ContainsHostCachedBlock(key));
            EXPECT_EQ(store.RecoveryDependencies().GetStats().route_updates, before.route_updates);

            std::pmr::monotonic_buffer_resource arena;
            auto victims = TieredVictims(selected.plan, &arena);
            CacheCoordinatorTestAccess::CommitVictims(cache, victims);
            EXPECT_TRUE(cache.Host().ContainsHostCachedBlock(required));
            EXPECT_EQ(host.NumEmptyLcmBlocks(), prefix ? 2 : 6);
            EXPECT_EQ(cache.Prober().ProbePrefix(old.hashes).host.num_common_tokens, 16);
            EXPECT_EQ(cache.Prober().ProbePrefix(other.hashes).device.num_common_tokens, 20);
            CheckIndexedRoute(cache, old);
            CheckIndexedRoute(cache, other);
            EXPECT_EQ(cache.GdsStats().logical_evictions, 0u);
            EXPECT_EQ(cache.GdsStats().logical_rejections, 0u);
        }
    }
}

TEST(GdsHostPlacement, OptionalRowsRespectPackedParentsAndBucketsAfterRollback) {
    auto specs = Specs();
    specs[0].cache_blocks_per_lcm_block = 2;
    specs[0].shard_count = 2;
    BlockPool device{16, {2, 1}}, host{2, {2, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, false, 0);
    cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
    const Point point{16};
    PublishPoint(cache, point);
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    {
        const std::array<std::int32_t, 2> buckets{0, 1};
        auto blocks = host.AcquireBlocksInBuckets(0, buckets);
        ASSERT_EQ(blocks.size(), 2u);
        for (std::size_t i = 0; i < blocks.size(); ++i)
            cache.Host().CacheHostBlock(blocks[i], {.group_id = 0, .content_hash = ContentHash{point.hashes[i]}},
                                        std::nullopt);
        auto block = host.AcquireBlock(1);
        ASSERT_TRUE(block);
        cache.Host().CacheHostBlock(block, state, std::nullopt);
    }
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 1, *store.LocationOf(device, 1, state),
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    const std::array<std::uint32_t, 3> groups{0, 1, 0};
    const std::array<std::int32_t, 3> buckets{0, 0, 1};
    // The first accepted KV row occupies half a parent. Removing the other
    // duplicate cannot fund State, but can fund the last row's other bucket.
    auto placed = cache.Host().AcquireHostCopies(groups, buckets);
    ASSERT_EQ(placed.blocks.size(), 3u);
    ASSERT_TRUE(placed.blocks[0]);
    EXPECT_FALSE(placed.blocks[1]);
    ASSERT_TRUE(placed.blocks[2]);
    EXPECT_EQ(store.Groups()[0].Allocator().BucketOf(placed.blocks[0]->Location()), 0);
    EXPECT_EQ(store.Groups()[0].Allocator().BucketOf(placed.blocks[2]->Location()), 1);
    EXPECT_EQ(placed.blocks[0]->Location().lcm_block_id, placed.blocks[2]->Location().lcm_block_id);
    EXPECT_EQ(placed.stats.allocated, 2u);
    EXPECT_EQ(placed.stats.unallocated, 1u);
    EXPECT_EQ(host.NumEmptyLcmBlocks(), 0);
    EXPECT_TRUE(cache.Host().ContainsHostCachedBlock(state));
    EXPECT_EQ(cache.Prober().ProbePrefix(point.hashes).host.num_common_tokens, 16);
    CheckIndexedRoute(cache, point);
    EXPECT_EQ(cache.GdsStats().host_copy_rejections, 1u);
    EXPECT_EQ(cache.GdsStats().logical_evictions, 0u);
    EXPECT_DOUBLE_EQ(cache.GdsStats().host_watermark, 0);
}

TEST_F(GdsWriteThrough, SharedWriteThroughMirrorsKeepEveryCheckpointRecoverableAfterCommit) {
    const std::array points{Point{16}, Point{24}, Point{31}};
    for (const auto& point : points) {
        Publish(point);
        auto copy = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        ASSERT_TRUE(copy);
        transfers.CompleteWriteBack(copy->op_id);
        Use(point);
    }
    Fill();
    auto plan = Plan(5);
    ASSERT_TRUE(plan);
    EXPECT_EQ(Blocks(*plan), 5u);
    for (const auto& point : points) EXPECT_TRUE(Holds(point));
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 5);
    EXPECT_EQ(cache.GdsStats().logical_evictions, 0u);
    for (const auto& point : points) {
        EXPECT_TRUE(CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies().At(point.Hash()).ready);
        CheckIndexedRoute(cache, point);
    }
}

TEST_F(GdsWriteThrough, PlacementProtectsOnlyMissingHostCopiesAcrossSharedHistoryAndTail) {
    Point prior{12}, point{31};
    Publish(prior);
    Publish(point);
    auto copy = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    ASSERT_TRUE(copy);
    transfers.CompleteWriteBack(copy->op_id);
    const auto& store = cache.Store();
    const auto key = [&](std::size_t page) {
        return CacheKey{.group_id = 0, .content_hash = ContentHash{point.hashes[page]}};
    };
    const auto hole = key(3);
    const auto loc = store.LocationOf(host, 0, hole);
    ASSERT_TRUE(loc);
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(cache, hole));
    {
        RecoveryIndex::PlacementProtection plan{store.RecoveryDependencies(), CacheTier::kDevice};
        EXPECT_FALSE(plan.Required(key(0)));
        EXPECT_TRUE(plan.Required(hole));
        EXPECT_FALSE(plan.Required(key(4)));
        EXPECT_FALSE(plan.Required(CacheKey{.group_id = 1, .content_hash = point.Hash()}));
    }
    for (auto page : {4u, 5u}) {
        const auto loc = store.LocationOf(device, 0, key(page));
        ASSERT_TRUE(loc);
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *loc,
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    }
    CheckIndexedRoute(cache, prior);
    CheckIndexedRoute(cache, point);
    EXPECT_TRUE(store.RecoveryDependencies().At(point.Hash()).ready);
    RecoveryIndex::PlacementProtection plan{store.RecoveryDependencies(), CacheTier::kHost};
    EXPECT_FALSE(plan.Required(key(0)));
    EXPECT_TRUE(plan.Required(key(4)));
    EXPECT_FALSE(plan.Required(CacheKey{.group_id = 0, .content_hash = point.Hash()}));
}

TEST_F(GdsWriteThrough, ReusingRangesAfterClearKeepsOnlyTheNewHostRouteProtected) {
    for (int branch = 1; branch <= 3; ++branch) {
        Point point{31};
        point.tokens.front() = branch;
        point.Rehash();
        Publish(point);
        auto write = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
        ASSERT_TRUE(write);
        transfers.CompleteWriteBack(write->op_id);
        const auto& store = cache.Store();
        const CacheKey key{.group_id = 0, .content_hash = ContentHash{point.hashes.front()}};
        {
            RecoveryIndex::PlacementProtection device_plan{store.RecoveryDependencies(), CacheTier::kDevice};
            RecoveryIndex::PlacementProtection host_plan{store.RecoveryDependencies(), CacheTier::kHost};
            EXPECT_FALSE(device_plan.Required(key));
            EXPECT_FALSE(host_plan.Required(key));
        }
        const auto location = store.LocationOf(device, 0, key);
        ASSERT_TRUE(location);
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *location,
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
        {
            RecoveryIndex::PlacementProtection host_plan{store.RecoveryDependencies(), CacheTier::kHost};
            EXPECT_TRUE(host_plan.Required(key));
            CheckIndexedRoute(cache, point);
        }
        ASSERT_TRUE(cache.ClearCache());
    }
}

TEST_F(GdsWriteThrough, ChangesBeyondFirstDeviceHoleUpdateOnlyTheirOwnSources) {
    Point point{31};
    Publish(point);
    auto copy = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    ASSERT_TRUE(copy);
    transfers.CompleteWriteBack(copy->op_id);
    const auto& store = cache.Store();
    const auto key = [&](int page) { return CacheKey{.group_id = 0, .content_hash = ContentHash{point.hashes[page]}}; };
    const auto evict = [&](int page) {
        auto loc = store.LocationOf(device, 0, key(page));
        ASSERT_TRUE(loc);
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *loc,
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    };
    const auto restore = [&](int page) {
        auto block = device.AcquireBlock(0);
        cache.CacheDeviceBlock(block, key(page), page, CacheBoundaryKind::kEndpoint, 1);
    };
    evict(1);
    const auto count = store.RecoveryDependencies().GetStats().route_updates;
    evict(5);
    CheckIndexedRoute(cache, point);
    restore(5);
    CheckIndexedRoute(cache, point);
    EXPECT_GT(store.RecoveryDependencies().GetStats().route_updates, count);
    restore(1);
    EXPECT_TRUE(store.RecoveryDependencies().At(point.Hash()).device_ready);
    CheckIndexedRoute(cache, point);
}

TEST_F(GdsWriteThrough, BatchedEvictionExposesCurrentRoutesToProbesAndStats) {
    Point point{31};
    Publish(point);
    auto copy = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    ASSERT_TRUE(copy);
    transfers.CompleteWriteBack(copy->op_id);
    auto& store = cache.Store();
    const auto& index = store.RecoveryDependencies();
    RecoveryIndex::View probe{index};
    const auto remove = [&](const CacheKey& key) {
        auto loc = store.LocationOf(device, key.group_id, key);
        ASSERT_TRUE(loc);
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, key.group_id, *loc,
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    };
    {
        RecoveryIndex::MutationBatch outer{index};
        remove({.group_id = 0, .content_hash = ContentHash{point.hashes[2]}});
        EXPECT_FALSE(probe.At(point.Hash()).device_ready);
        EXPECT_TRUE(index.At(point.Hash()).ready);
        {
            RecoveryIndex::MutationBatch inner{index};
            remove({.group_id = 1, .content_hash = point.Hash()});
        }
        EXPECT_EQ(index.GetStats().ready, 1u);
        CheckIndexedRoute(cache, point);
    }
    CheckIndexedRoute(cache, point);
}

TEST_F(GdsWriteThrough, SourceRemainsPinnedUntilAckAndCopiesAreNotResubmitted) {
    Point point{19};
    Publish(point);
    auto copy = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    ASSERT_TRUE(copy);
    EXPECT_TRUE(copy->source_pinned);
    EXPECT_FALSE(transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication));
    Fill();
    EXPECT_FALSE(Plan(1));
    transfers.CompleteWriteBack(copy->op_id);
    auto plan = Plan(1);
    ASSERT_TRUE(plan);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_EQ(cache.GdsStats().logical_evictions, 0u);
    EXPECT_FALSE(transfers.StartEvictionStores());
    EXPECT_TRUE(CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies().At(point.Hash()).ready);
}

TEST(CheckpointMaterialization, TailResumeAndExtraOutputFailureKeepTheSameTarget) {
    const std::array groups{
        CacheGroupConfig{.group_id = "state", .attn_kind = AttnKind::kState},
        CacheGroupConfig{
            .group_id = "window", .attn_kind = AttnKind::kSlidingWindow, .sliding_window_tokens = 5, .sink_tokens = 2}};
    const auto interior = PlanCheckpointMaterialization(16, 8, 12, 0, 16, 4, {true}, groups);
    EXPECT_TRUE(interior.NeedsExtraOutput());
    EXPECT_EQ(interior.checkpoint_offset, 8);
    EXPECT_EQ(interior.groups[0].extra_blocks, 1);
    EXPECT_EQ(interior.groups[1].history_begin, 12);
    EXPECT_EQ(interior.groups[1].history_end, 16);
    EXPECT_EQ(interior.groups[1].sink_end, 2);
    const auto fallback = interior.WithoutExtraOutput();
    EXPECT_EQ(fallback.target_tokens, 16);
    EXPECT_EQ(fallback.chunk_tokens, 8);
    EXPECT_FALSE(fallback.NeedsExtraOutput());
    EXPECT_EQ(fallback.groups[0].extra_blocks, 0);
    EXPECT_EQ(fallback.groups[1].history_begin, 12);
    const auto tail_resume = PlanCheckpointMaterialization(16, 9, 12, 0, 16, 4, {true}, groups);
    EXPECT_EQ(tail_resume.chunk_tokens, 7);
    EXPECT_FALSE(tail_resume.NeedsExtraOutput());
    const auto budget_cut = PlanCheckpointMaterialization(24, 8, 15, 0, 16, 4, {true}, groups);
    EXPECT_EQ(budget_cut.chunk_tokens, 12);
    EXPECT_FALSE(budget_cut.NeedsExtraOutput());
}

class GdsSafeDeviceCopies : public testing::TestWithParam<std::tuple<bool, bool, bool>> {};

TEST_P(GdsSafeDeviceCopies, SelectsTheCheaperBackedBatchWithoutLogicalLoss) {
    const auto [write_back, full_host, fresh] = GetParam();
    BlockPool device{64, {1, 1}}, host{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, write_back, 0);
    cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
    Point a{32}, b{16};
    b.tokens[0] = 100;
    b.Rehash();
    PublishPoint(cache, a);
    PublishPoint(cache, b);
    if (!fresh)
        for (const auto* point : {&a, &b}) {
            auto used = CacheCoordinatorTestAccess::MatchPromptPrefix(
                cache, PromptPrefix{.prefix_hashes = point->hashes,
                                    .tokens = point->tokens,
                                    .max_tokens = static_cast<std::int32_t>(point->tokens.size())});
            ASSERT_EQ(used.device.num_common_tokens, point->tokens.size());
        }

    std::vector<CacheBlockRef> host_pins;
    const auto publish_host = [&](const CacheKey& key) {
        auto block = host.AcquireBlock(key.group_id);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
        if (full_host) host_pins.push_back(std::move(block));
    };
    for (const auto& hash : b.hashes) publish_host({.group_id = 0, .content_hash = ContentHash{hash}});
    const CacheKey b_state{.group_id = 1, .content_hash = b.Hash()};
    publish_host(b_state);
    // A single Host copy covers the hole between Device pages.
    const CacheKey a_history{.group_id = 0, .content_hash = ContentHash{a.hashes[5]}};
    publish_host(a_history);
    if (full_host)
        while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    RecoveryIndex::View trial{store.RecoveryDependencies()};
    const RecoveryIndex::View::Change remove_mirror{a_history, CacheTier::kDevice, false};
    trial.Apply(std::span{&remove_mirror, 1});
    ASSERT_TRUE(trial.At(a.Hash()).Available());

    std::vector<CacheBlockRef> device_pins;
    while (device.NumEmptyLcmBlocks()) device_pins.push_back(device.AcquireBlock(0));
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[1].any_bucket_blocks = 1;
    auto plan = PlanTieredDeviceEviction(store, constraints, demand, &arena);
    ASSERT_TRUE(plan);
    const auto& result = *plan->gds->tiered;
    EXPECT_TRUE(result.losses.empty());
    EXPECT_TRUE(result.host_copies.empty());
    EXPECT_TRUE(result.host_removals.empty());
    EXPECT_TRUE(result.fresh_rejections.empty());
    ASSERT_EQ(result.device_removals.size(), 1u);
    // The shorter point has the cheaper per-key Host recovery share.
    EXPECT_EQ(result.device_removals[0].key, b_state);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_EQ(cache.Prober().ProbePrefix(a.hashes).host.num_common_tokens, 32);
    EXPECT_EQ(cache.Prober().ProbePrefix(b.hashes).host.num_common_tokens, 16);
    EXPECT_FALSE(store.Groups()[1].Index().Contains(device, b_state));
    EXPECT_TRUE(store.Groups()[1].Index().Contains(host, b_state));
    EXPECT_GE(device.NumEmptyLcmBlocks(), 1);
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
    EXPECT_DOUBLE_EQ(cache.GdsStats().host_watermark, 0);
    EXPECT_EQ(cache.GdsStats().logical_rejections, 0u);
    EXPECT_EQ(cache.GdsStats().logical_evictions, 0u);
}

INSTANTIATE_TEST_SUITE_P(TierModes, GdsSafeDeviceCopies,
                         testing::Combine(testing::Bool(), testing::Bool(), testing::Bool()));

std::vector<std::string_view> spans;
void CollectSpan(const char* name, std::int64_t, std::int64_t) {
    spans.emplace_back(name);
}

// A point whose whole Device path is readable on Host gives its Device pages
// back with no trial: no route changes, so nothing has to be reserved and no
// Host capacity is needed for the cut itself. The demand exceeds the point's
// mirrored pages, so the published-mirror fast path declines and the score
// loop takes the cut.
TEST_F(GdsWriteBack, CoveredPointKeepsItsRouteWhenCopyOnlyReliefIsPartial) {
    Point covered{16}, fresh{16};
    fresh.tokens[0] = 100;
    fresh.Rehash();
    Publish(covered);
    Publish(fresh);
    // A used mirror must still supply copy-only relief before migration.
    Use(covered);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    std::vector<CacheKey> mirrored;
    for (const auto& hash : covered.hashes) mirrored.push_back({.group_id = 0, .content_hash = ContentHash{hash}});
    mirrored.push_back({.group_id = 1, .content_hash = covered.Hash()});
    for (const auto& key : mirrored) {
        auto block = host.AcquireBlock(key.group_id);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
    }
    Fill();
    // One free Host parent, which the block beyond the mirrors migrates into.
    // With none, funding that migration would have to reclaim the covered
    // point's own Host copies, which only its loss releases.
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks() > 1) host_pins.push_back(host.AcquireBlock(0));
    AdmissionCandidateConstraints constraints{&arena};
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    // The mirrors leave one block of demand for migration.
    demand[0].any_bucket_blocks = static_cast<std::int64_t>(mirrored.size()) + 1;
    auto plan = PlanTieredDeviceEviction(store, constraints, demand, &arena);
    ASSERT_TRUE(plan);
    const auto& cut = *plan->gds->tiered;
    std::unordered_set<CacheKey, CacheKeyHash> removed;
    for (const auto& member : cut.device_removals)
        if (member.key) removed.insert(*member.key);
    for (const auto& key : mirrored) EXPECT_TRUE(removed.contains(key));
    // The covered point keeps its route: the cut neither loses it nor reserves
    // anything for it. The block beyond the mirrors comes from the other point.
    EXPECT_TRUE(cut.losses.empty());
    EXPECT_TRUE(cut.host_removals.empty());
    ASSERT_EQ(cut.host_copies.size(), 1);
    EXPECT_EQ(std::ranges::find(mirrored, cut.host_copies.front()), mirrored.end());
    EXPECT_EQ(cut.stats.watermark, 0);
    EXPECT_EQ(cut.stats.host_watermark, 0);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_TRUE(store.RecoveryDependencies().At(covered.Hash()).ready);
    EXPECT_FALSE(store.RecoveryDependencies().At(covered.Hash()).device_ready);
    // The block beyond the mirrors was migrated, not lost: the other point
    // waits for that write-back instead of losing its route.
    EXPECT_TRUE(store.RecoveryDependencies().At(fresh.Hash()).pending);
}

TEST(GdsCost, ValidatesExplicitCoefficientsAndWidensTokenArithmetic) {
    EXPECT_THROW(PrefixCacheEvictionConfig::Parse("gds", std::nullopt), std::invalid_argument);
    EXPECT_THROW(PrefixCacheEvictionConfig::Gds({0, 1}), std::invalid_argument);
    EXPECT_THROW(PrefixCacheEvictionConfig::Gds({1, -1}), std::invalid_argument);
    EXPECT_THROW(PrefixCacheEvictionConfig::Gds({std::numeric_limits<double>::infinity(), 0}), std::invalid_argument);
    EXPECT_THROW(PrefixCacheEvictionConfig::Gds({1, std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
    const PrefillCost cost{1, 2};
    EXPECT_DOUBLE_EQ(cost.Between(1000000, 1000001), 1 + 2.0 * 2000001 / 200000);
}
TEST_F(GdsWriteBack, RouteOverlayRepairsSharedHistoryAndRollsBackByValue) {
    Point ancestor{16}, left{32}, right{32};
    right.tokens[20] = 100;
    right.Rehash();
    Publish(ancestor);
    Publish(left);
    Publish(right);
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    RecoveryIndex::View view{index};
    const auto change = [&](const CacheKey& key, CacheTier tier, bool present) {
        const RecoveryIndex::View::Change event{key, tier, present};
        view.Apply(std::span{&event, 1});
    };
    const CacheKey shared{.group_id = 0, .content_hash = ContentHash{left.hashes[0]}};
    EXPECT_FALSE(view.TryRemoveDeviceCopy(shared));
    for (const Point* point : {&ancestor, &left, &right}) EXPECT_TRUE(view.At(point->Hash()).device_ready);
    change(shared, CacheTier::kDevice, false);
    for (const Point* point : {&ancestor, &left, &right}) {
        EXPECT_FALSE(view.At(point->Hash()).Available());
        EXPECT_TRUE(index.At(point->Hash()).device_ready);
    }
    change(shared, CacheTier::kDevice, true);
    for (const Point* point : {&ancestor, &left, &right}) EXPECT_TRUE(view.At(point->Hash()).device_ready);
    const CacheKey state{.group_id = 1, .content_hash = left.Hash()};
    change(state, CacheTier::kHost, true);
    EXPECT_TRUE(view.TryRemoveDeviceCopy(state));
    EXPECT_TRUE(view.At(left.Hash()).ready);
    EXPECT_FALSE(view.At(left.Hash()).device_ready);
    EXPECT_TRUE(view.At(right.Hash()).device_ready);
    auto saved = view;
    change(state, CacheTier::kHost, false);
    EXPECT_FALSE(view.At(left.Hash()).Available());
    EXPECT_TRUE(saved.At(left.Hash()).ready);
    // Already broken routes do not veto an unrelated safe release.
    const CacheKey right_state{.group_id = 1, .content_hash = right.Hash()};
    change(right_state, CacheTier::kHost, true);
    EXPECT_TRUE(view.TryRemoveDeviceCopy(right_state));
    EXPECT_TRUE(view.At(right.Hash()).ready);
    EXPECT_FALSE(view.At(left.Hash()).Available());
    view = saved;
    EXPECT_TRUE(view.At(left.Hash()).ready);
    EXPECT_FALSE(view.At(left.Hash()).device_ready);
    change(state, CacheTier::kDevice, true);
    EXPECT_TRUE(view.At(left.Hash()).device_ready);
    EXPECT_FALSE(saved.At(left.Hash()).device_ready);
    EXPECT_TRUE(index.At(left.Hash()).device_ready);
}

TEST_F(GdsWriteBack, BatchedOverlayChangesKeepExactTailRoutesAndCopyAlternativesSeparate) {
    const Point point{19};
    Publish(point);
    const auto& store = CacheCoordinatorTestAccess::Store(cache);
    RecoveryIndex::View view{store.RecoveryDependencies()};
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    const CacheKey tail{.group_id = 0, .content_hash = point.Hash()};
    const std::array remove{RecoveryIndex::View::Change{state, CacheTier::kDevice, false},
                            RecoveryIndex::View::Change{tail, CacheTier::kDevice, false}};
    view.Apply(remove);
    EXPECT_FALSE(view.At(point.Hash()).Available());
    EXPECT_TRUE(view.Resolve(point.Hash(), true).Available());
    EXPECT_FALSE(view.At(point.Hash()).Available());
    const std::array migrate{RecoveryIndex::View::Change{state, CacheTier::kHost, true},
                             RecoveryIndex::View::Change{tail, CacheTier::kHost, true}};
    view.Apply(migrate);
    const auto& route = view.At(point.Hash());
    ASSERT_TRUE(route.ready);
    EXPECT_FALSE(route.device_ready);
    EXPECT_EQ(route.host_paths.size(), 2u);
    // An unchanged batch preserves readiness; repair and removal in one
    // transaction must resolve its final contents rather than an intermediate state.
    view.Apply(migrate);
    const std::array replace{RecoveryIndex::View::Change{state, CacheTier::kHost, false},
                             RecoveryIndex::View::Change{state, CacheTier::kHost, true}};
    view.Apply(replace);
    EXPECT_TRUE(view.At(point.Hash()).ready);
    EXPECT_TRUE(store.RecoveryDependencies().At(point.Hash()).device_ready);
}

TEST(PersistentRecovery, SafeDeviceRemovalMatchesIndependentTrialOverlay) {
    auto specs = Specs();
    specs.push_back(CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                                   .sliding_window = 9,
                                   .sink_tokens = 2,
                                   .cache_blocks_per_lcm_block = 1,
                                   .block_granularity = 2});
    BlockPool device{256, {1, 1, 1}}, host{256, {1, 1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
    std::array<Point, 5> points{Point{16}, Point{19}, Point{32}, Point{27}, Point{19}};
    points.back().tokens[9] = 100;
    points.back().Rehash();
    for (const auto& point : points) PublishPoint(cache, point);
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    auto leaves = index.Leaves();
    std::mt19937 random{143};
    const auto paths = [](const auto& ranges) {
        std::vector<std::pair<CacheKey, CacheKey>> result;
        for (const auto& range : ranges) result.emplace_back(range.first, range.last);
        return result;
    };
    for (int repeat = 0; repeat < 24; ++repeat) {
        SCOPED_TRACE(repeat);
        // Include a reserved but unreadable Host copy and checkpoints whose
        // route is already broken before selection.
        const auto& key = leaves[repeat % leaves.size()].key;
        auto* node = cache.Store().Boundaries().Find(key.content_hash);
        ASSERT_NE(node, nullptr);
        CacheEvictor::PendingHostStore pending{cache.Evictor(), *node, key, cache.Store().GroupIsState(key.group_id),
                                               true};
        RecoveryIndex::View actual{index};
        std::vector<RecoveryIndex::View::Change> replicas;
        for (const auto& leaf : leaves)
            if (repeat == 0 || random() % 2) replicas.push_back({leaf.key, CacheTier::kHost, true});
        if (repeat % 3 == 1) replicas.push_back({leaves.back().key, CacheTier::kDevice, false});
        actual.Apply(replicas);
        RecoveryIndex::PlacementProtection protection{actual};
        RecoveryIndex::View batched{actual};
        std::vector<RecoveryIndex::View::Change> removals;
        std::ranges::shuffle(leaves, random);
        for (const auto& leaf : leaves) {
            SCOPED_TRACE(leaf.key.content_hash.ToString());
            auto expected = actual;
            const RecoveryIndex::View::Change removal{leaf.key, CacheTier::kDevice, false};
            expected.Apply(std::span{&removal, 1});
            const bool safe = std::ranges::all_of(points, [&](const auto& point) {
                return !actual.At(point.Hash()).Available() || expected.At(point.Hash()).Available();
            });
            ASSERT_EQ(!protection.Required(leaf.key), safe);
            if (safe) removals.push_back(removal);
            if (!safe) expected = actual;
            ASSERT_EQ(actual.TryRemoveDeviceCopy(leaf.key), safe);
            for (const auto& point : points) {
                const auto& want = expected.At(point.Hash());
                const auto& got = actual.At(point.Hash());
                EXPECT_EQ(got.ready, want.ready);
                EXPECT_EQ(got.device_ready, want.device_ready);
                EXPECT_EQ(got.pending, want.pending);
                EXPECT_EQ(paths(got.device_paths), paths(want.device_paths));
                EXPECT_EQ(paths(got.host_paths), paths(want.host_paths));
            }
            for (const auto& key : leaves)
                EXPECT_EQ(actual.Present(key.key, CacheTier::kDevice), expected.Present(key.key, CacheTier::kDevice));
        }
        batched.Apply(removals);
        for (const auto& point : points) EXPECT_EQ(batched.At(point.Hash()), actual.At(point.Hash()));
        for (const auto& leaf : leaves)
            EXPECT_EQ(batched.Present(leaf.key, CacheTier::kDevice), actual.Present(leaf.key, CacheTier::kDevice));
    }
}

TEST_F(GdsWriteBack, CommittedSafeDeviceRemovalRemainsUndoableByTheOuterTrial) {
    const Point point{19};
    Publish(point);
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    RecoveryIndex::View view{index};
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    const RecoveryIndex::View::Change backup{state, CacheTier::kHost, true};
    view.Apply(std::span{&backup, 1});
    const auto before = view.At(point.Hash());
    {
        RecoveryIndex::View::Transaction outer{view};
        {
            RecoveryIndex::View::Transaction inner{view};
            ASSERT_TRUE(view.TryRemoveDeviceCopy(state));
            EXPECT_TRUE(view.At(point.Hash()).ready);
            EXPECT_FALSE(view.At(point.Hash()).device_ready);
            inner.Commit();
        }
        EXPECT_FALSE(view.Present(state, CacheTier::kDevice));
    }
    EXPECT_EQ(view.At(point.Hash()), before);
    EXPECT_TRUE(view.Present(state, CacheTier::kDevice));
    EXPECT_TRUE(view.Present(state, CacheTier::kHost));
    EXPECT_TRUE(index.At(point.Hash()).device_ready);
}

TEST_F(GdsWriteBack, OverlayReportsOnlyRecoveryRoutesThatActuallyChange) {
    const Point ancestor{16}, point{32};
    Publish(ancestor);
    Publish(point);
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    RecoveryIndex::View view{index};
    const CacheKey state{.group_id = 1, .content_hash = ancestor.Hash()};
    const auto apply = [&](CacheTier tier, bool present) {
        const RecoveryIndex::View::Change change{state, tier, present};
        return view.ApplyAndReport(std::span{&change, 1});
    };
    EXPECT_TRUE(apply(CacheTier::kHost, true).empty());
    EXPECT_EQ(apply(CacheTier::kDevice, false), std::vector<ContentHash>{ancestor.Hash()});
    EXPECT_TRUE(view.At(ancestor.Hash()).ready);
    EXPECT_TRUE(apply(CacheTier::kDevice, false).empty());
    EXPECT_EQ(apply(CacheTier::kHost, false), std::vector<ContentHash>{ancestor.Hash()});
    EXPECT_FALSE(view.At(ancestor.Hash()).Available());
    EXPECT_EQ(view.At(point.Hash()), index.At(point.Hash()));
}

TEST_F(GdsWriteBack, RequiredDevicePrefixIsRecheckedAfterOverlayRepair) {
    const Point ancestor{16}, point{32};
    Publish(ancestor);
    Publish(point);
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    RecoveryIndex::View view{index};
    const CacheKey last{.group_id = 0, .content_hash = ContentHash{point.hashes.back()}};
    const CacheKey first{.group_id = 0, .content_hash = ContentHash{point.hashes.front()}};
    EXPECT_FALSE(view.TryRemoveDeviceCopy(last));
    EXPECT_FALSE(view.TryRemoveDeviceCopy(first));
    std::vector<RecoveryIndex::View::Change> backups;
    for (const auto& leaf : index.Leaves()) backups.push_back({leaf.key, CacheTier::kHost, true});
    view.Apply(backups);
    EXPECT_TRUE(view.TryRemoveDeviceCopy(first));
    EXPECT_TRUE(view.At(ancestor.Hash()).Available());
    EXPECT_TRUE(view.At(point.Hash()).Available());
    EXPECT_TRUE(index.At(point.Hash()).device_ready);
}

TEST_F(GdsWriteBack, RequiredDevicePrefixIsRecheckedAfterResidentRepair) {
    const Point point{32};
    Publish(point);
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    RecoveryIndex::View view{index};
    const CacheKey last{.group_id = 0, .content_hash = ContentHash{point.hashes.back()}};
    const CacheKey first{.group_id = 0, .content_hash = ContentHash{point.hashes.front()}};
    EXPECT_FALSE(view.TryRemoveDeviceCopy(last));
    EXPECT_FALSE(view.TryRemoveDeviceCopy(first));
    for (const auto& leaf : index.Leaves()) {
        auto block = host.AcquireBlock(leaf.key.group_id);
        cache.Host().CacheHostBlock(block, leaf.key, std::nullopt);
    }
    EXPECT_TRUE(view.TryRemoveDeviceCopy(first));
    EXPECT_TRUE(view.At(point.Hash()).Available());
    CheckIndexedRoute(cache, point);
}

TEST_F(GdsWriteBack, RollbackDiscardsRequiredPrefixesFromARepairedPoint) {
    const Point ancestor{16}, point{32};
    Publish(ancestor);
    Publish(point);
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    RecoveryIndex::View view{index};
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    const CacheKey last{.group_id = 0, .content_hash = ContentHash{point.hashes.back()}};
    const RecoveryIndex::View::Change remove{state, CacheTier::kDevice, false};
    view.Apply(std::span{&remove, 1});
    EXPECT_FALSE(view.At(point.Hash()).Available());
    {
        RecoveryIndex::View::Transaction trial{view};
        const RecoveryIndex::View::Change repair{state, CacheTier::kHost, true};
        view.Apply(std::span{&repair, 1});
        ASSERT_TRUE(view.At(point.Hash()).Available());
        EXPECT_FALSE(view.TryRemoveDeviceCopy(last));
    }
    EXPECT_FALSE(view.At(point.Hash()).Available());
    EXPECT_TRUE(view.TryRemoveDeviceCopy(last));
    EXPECT_EQ(view.At(ancestor.Hash()), index.At(ancestor.Hash()));
}

}  // namespace

TEST_F(GdsWriteBack, NestedTrialsRestoreSharedRoutesAndPartialTails) {
    const Point ancestor{16}, left{19};
    Point right{19};
    right.tokens[17] = 100;
    right.Rehash();
    Publish(ancestor);
    Publish(left);
    Publish(right);
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    RecoveryIndex::View view{index};
    const CacheKey shared{.group_id = 0, .content_hash = ContentHash{left.hashes.front()}};
    const CacheKey state{.group_id = 1, .content_hash = left.Hash()};
    const CacheKey tail{.group_id = 0, .content_hash = left.Hash()};
    const auto apply = [&](const CacheKey& key, CacheTier tier, bool present) {
        const RecoveryIndex::View::Change change{key, tier, present};
        view.Apply(std::span{&change, 1});
    };
    {
        RecoveryIndex::View::Transaction outer{view};
        apply(shared, CacheTier::kDevice, false);
        EXPECT_FALSE(view.At(ancestor.Hash()).Available());
        EXPECT_FALSE(view.At(right.Hash()).Available());
        {
            RecoveryIndex::View::Transaction inner{view};
            const std::array repair{RecoveryIndex::View::Change{shared, CacheTier::kDevice, true},
                                    RecoveryIndex::View::Change{state, CacheTier::kHost, true},
                                    RecoveryIndex::View::Change{state, CacheTier::kDevice, false},
                                    RecoveryIndex::View::Change{tail, CacheTier::kHost, true},
                                    RecoveryIndex::View::Change{tail, CacheTier::kDevice, false}};
            view.Apply(repair);
            EXPECT_TRUE(view.At(left.Hash()).ready);
            EXPECT_FALSE(view.At(left.Hash()).device_ready);
            EXPECT_TRUE(view.At(right.Hash()).device_ready);
            inner.Commit();
        }
        EXPECT_TRUE(view.Present(tail, CacheTier::kHost));
        EXPECT_FALSE(view.Present(state, CacheTier::kDevice));
    }
    for (const auto* point : std::array<const Point*, 3>{&ancestor, &left, &right})
        EXPECT_EQ(view.At(point->Hash()), index.At(point->Hash()));
    EXPECT_FALSE(view.Present(tail, CacheTier::kHost));
    EXPECT_FALSE(view.Present(state, CacheTier::kHost));
    EXPECT_TRUE(view.Present(shared, CacheTier::kDevice));
    {
        RecoveryIndex::View::Transaction committed{view};
        apply(state, CacheTier::kHost, true);
        apply(state, CacheTier::kDevice, false);
        const auto saved = view.At(left.Hash());
        {
            RecoveryIndex::View::Transaction failed{view};
            apply(shared, CacheTier::kDevice, false);
            apply(state, CacheTier::kHost, false);
            EXPECT_FALSE(view.At(left.Hash()).Available());
        }
        EXPECT_EQ(view.At(left.Hash()), saved);
        committed.Commit();
    }
    EXPECT_TRUE(view.At(left.Hash()).ready);
    EXPECT_FALSE(view.At(left.Hash()).device_ready);
    EXPECT_TRUE(index.At(left.Hash()).device_ready);
}

TEST_F(GdsWriteBack, CopyingAnActiveOverlayDoesNotCopyItsRollbackLifetime) {
    const Point point{19};
    Publish(point);
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    RecoveryIndex::View view{index};
    std::optional<RecoveryIndex::View> independent;
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    {
        RecoveryIndex::View::Transaction trial{view};
        const std::array migrate{RecoveryIndex::View::Change{state, CacheTier::kHost, true},
                                 RecoveryIndex::View::Change{state, CacheTier::kDevice, false}};
        view.Apply(migrate);
        independent.emplace(view);
    }
    EXPECT_EQ(view.At(point.Hash()), index.At(point.Hash()));
    ASSERT_TRUE(independent);
    const auto saved = independent->At(point.Hash());
    {
        RecoveryIndex::View::Transaction trial{*independent};
        const RecoveryIndex::View::Change remove{state, CacheTier::kHost, false};
        independent->Apply(std::span{&remove, 1});
        EXPECT_FALSE(independent->At(point.Hash()).Available());
    }
    EXPECT_EQ(independent->At(point.Hash()), saved);
    EXPECT_TRUE(independent->At(point.Hash()).ready);
    EXPECT_FALSE(independent->At(point.Hash()).device_ready);
}

TEST_F(GdsWriteBack, MirroredDeviceReleasesStopAtCapacityWithoutLogicalLoss) {
    const std::array points{Point{8}, Point{16}, Point{24}, Point{32}};
    for (const auto& point : points) {
        Publish(point);
        Use(point);
    }
    for (const auto& hash : points.back().hashes) {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, {.group_id = 0, .content_hash = ContentHash{hash}}, std::nullopt);
    }
    for (const auto& point : points) {
        auto block = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(block, {.group_id = 1, .content_hash = point.Hash()}, std::nullopt);
    }
    Fill();
    auto plan = Plan(5);
    ASSERT_TRUE(plan);
    ASSERT_TRUE(plan->gds->tiered);
    EXPECT_EQ(Blocks(*plan), 5u);
    EXPECT_TRUE(plan->gds->tiered->losses.empty());
    EXPECT_TRUE(plan->gds->tiered->host_copies.empty());
    EXPECT_TRUE(plan->gds->tiered->host_removals.empty());
    EXPECT_DOUBLE_EQ(plan->gds->tiered->stats.watermark, 0);
    EXPECT_DOUBLE_EQ(plan->gds->tiered->stats.host_watermark, 0);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 5);
    EXPECT_FALSE(transfers.StartEvictionStores());
    for (const auto& point : points) {
        EXPECT_TRUE(CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies().At(point.Hash()).ready);
        CheckIndexedRoute(cache, point);
    }
}

TEST_F(GdsWriteBack, ReleasesAMirrorAndWritesBackTheRemainingRequiredPage) {
    const Point point{16};
    Publish(point);
    const CacheKey mirror{.group_id = 0, .content_hash = ContentHash{point.hashes.front()}};
    const CacheKey migrate{.group_id = 0, .content_hash = ContentHash{point.hashes.back()}};
    {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, mirror, std::nullopt);
    }
    Fill();
    const auto& store = cache.Store();
    AdmissionCandidateConstraints constraints{&arena};
    for (const auto& group : store.Groups())
        group.Index().ForEachEntry(device, [&](const CacheKey& key, const auto& entry) {
            if (key != mirror && key != migrate) constraints.protected_locations.insert(entry.location);
        });
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 2;
    auto plan = PlanTieredDeviceEviction(store, constraints, demand, &arena);
    ASSERT_TRUE(plan);
    const auto& cut = *plan->gds->tiered;
    ASSERT_EQ(cut.device_removals.size(), 2u);
    EXPECT_EQ(cut.host_copies, std::vector<CacheKey>{migrate});
    EXPECT_TRUE(cut.losses.empty());
    EXPECT_TRUE(cut.fresh_rejections.empty());
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    auto op = transfers.StartEvictionStores();
    ASSERT_TRUE(op);
    transfers.CompleteWriteBack(op->op_id);
    EXPECT_TRUE(cache.Host().ContainsHostCachedBlock(mirror));
    EXPECT_TRUE(cache.Host().ContainsHostCachedBlock(migrate));
    EXPECT_TRUE(store.RecoveryDependencies().At(point.Hash()).ready);
}

TEST_F(GdsWriteBack, OneMirroredHistoryPageCanLeaveWithoutLogicalLoss) {
    const Point point{32};
    Publish(point);
    auto held_state = cache.GroupPrefixIndex(1).Find(device, {.group_id = 1, .content_hash = point.Hash()});
    ASSERT_TRUE(held_state);
    const CacheKey missing{.group_id = 0, .content_hash = ContentHash{point.hashes[6]}};
    {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, missing, std::nullopt);
    }
    Fill();
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    RecoveryIndex::View checked{store.RecoveryDependencies()};
    EXPECT_TRUE(checked.TryRemoveDeviceCopy(missing));
    AdmissionCandidateConstraints constraints{&arena};
    for (const auto& hash : point.hashes) {
        const CacheKey key{.group_id = 0, .content_hash = ContentHash{hash}};
        if (key != missing) constraints.protected_locations.insert(*store.LocationOf(device, 0, key));
    }
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 1;
    CacheEvictionPlan capacity{device, store.Groups()};
    auto plan = PlanGdsEviction(store, constraints, demand, capacity, &arena);
    ASSERT_TRUE(plan);
    EXPECT_EQ(Blocks(*plan), 1u);
    ASSERT_TRUE(plan->gds->tiered);
    EXPECT_TRUE(plan->gds->tiered->host_copies.empty());
    EXPECT_TRUE(plan->gds->tiered->host_removals.empty());
    EXPECT_EQ(plan->gds->tiered->stats.fallback_units, 0u);
    EXPECT_EQ(plan->gds->tiered->stats.fallback_blocks, 0u);
    EXPECT_DOUBLE_EQ(plan->gds->tiered->stats.watermark, 0);
    EXPECT_DOUBLE_EQ(plan->gds->tiered->stats.host_watermark, 0);
    EXPECT_TRUE(store.RecoveryDependencies().At(point.Hash()).device_ready);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 1);
    EXPECT_TRUE(cache.GroupPrefixIndex(0).Contains(host, missing));
    EXPECT_TRUE(Holds(point));
    EXPECT_TRUE(store.RecoveryDependencies().At(point.Hash()).Available());
    EXPECT_FALSE(transfers.StartEvictionStores());
}

// A pending Host write backs its checkpoint exactly like a resident copy does.
// With one such write in flight, a mirrored page still leaves Device without a
// migration, and the pending page keeps its own copy.
TEST_F(GdsWriteBack, PendingHostWriteStillReleasesTheMirroredPage) {
    const Point point{32};
    Publish(point);
    auto held_state = cache.GroupPrefixIndex(1).Find(device, {.group_id = 1, .content_hash = point.Hash()});
    ASSERT_TRUE(held_state);
    const CacheKey missing{.group_id = 0, .content_hash = ContentHash{point.hashes[6]}};
    const CacheKey pending_key{.group_id = 0, .content_hash = ContentHash{point.hashes[7]}};
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, missing, std::nullopt);
    }
    auto* node = store.Boundaries().Find(pending_key.content_hash);
    ASSERT_NE(node, nullptr);
    CacheEvictor::PendingHostStore earlier{cache.Evictor(), *node, pending_key, false, true};
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *store.LocationOf(device, 0, pending_key),
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    ASSERT_TRUE(store.RecoveryDependencies().At(point.Hash()).pending);
    Fill();
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    AdmissionCandidateConstraints constraints{&arena};
    for (const auto& hash : point.hashes) {
        const CacheKey key{.group_id = 0, .content_hash = ContentHash{hash}};
        if (key != missing)
            if (const auto location = store.LocationOf(device, 0, key))
                constraints.protected_locations.insert(*location);
    }
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 1;
    CacheEvictionPlan capacity{device, store.Groups()};
    auto plan = PlanGdsEviction(store, constraints, demand, capacity, &arena);
    ASSERT_TRUE(plan);
    EXPECT_EQ(Blocks(*plan), 1u);
    ASSERT_TRUE(plan->gds->tiered);
    EXPECT_TRUE(plan->gds->tiered->host_copies.empty());
    EXPECT_TRUE(plan->gds->tiered->host_removals.empty());
    EXPECT_TRUE(plan->gds->tiered->losses.empty());
    EXPECT_TRUE(store.RecoveryDependencies().At(point.Hash()).Available());
}

TEST_F(GdsEviction, RecoveryLayoutPreservesBranchesAndTails) {
    const Point shared{16}, left{32};
    Point right{35}, separate{12};
    right.tokens[20] = 100;
    right.Rehash();
    separate.tokens[0] = 200;
    separate.Rehash();
    const std::array<const Point*, 4> points{&shared, &left, &right, &separate};
    for (const auto* point : points) Publish(*point);
    const auto& index = CacheCoordinatorTestAccess::Store(cache).RecoveryDependencies();
    const auto leaves = index.Leaves();
    RecoveryLayout layout{leaves};
    std::unordered_map<CacheKey, std::optional<CacheKey>, CacheKeyHash> previous;
    for (const auto& leaf : leaves) {
        previous.emplace(leaf.key, leaf.previous);
        const auto position = layout.Position(leaf.key);
        ASSERT_TRUE(position);
        EXPECT_EQ(layout.KeyAt(*position), leaf.key);
    }
    for (const auto* point : points) {
        CheckIndexedRoute(cache, *point);
        const auto& paths = index.At(point->Hash()).device_paths;
        std::unordered_set<CacheKey, CacheKeyHash> wanted, found;
        for (const auto& path : paths) {
            auto key = path.last;
            for (;;) {
                wanted.insert(key);
                if (key == path.first) break;
                ASSERT_TRUE(previous.at(key));
                key = *previous.at(key);
            }
        }
        for (const auto range : layout.Intervals(paths))
            for (auto position = range.first; position < range.past_end; ++position)
                found.insert(layout.KeyAt(position));
        EXPECT_EQ(found, wanted);
    }
}

TEST_F(GdsWriteBack, RepeatedHostLossUpdatesCoverageAndOnlyTheHostWatermark) {
    const Point first{16};
    Point second{32}, survivor{64};
    second.tokens[0] = 100;
    second.Rehash();
    survivor.tokens[0] = 200;
    survivor.Rehash();
    const std::array<const Point*, 3> points{&first, &second, &survivor};
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    for (const auto* point : points) {
        Publish(*point);
        Use(*point);
        for (const auto& hash : point->hashes) {
            auto block = host.AcquireBlock(0);
            cache.Host().CacheHostBlock(block, {.group_id = 0, .content_hash = ContentHash{hash}}, std::nullopt);
        }
        const CacheKey state{.group_id = 1, .content_hash = point->Hash()};
        {
            auto block = host.AcquireBlock(1);
            cache.Host().CacheHostBlock(block, state, std::nullopt);
        }
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 1, *store.LocationOf(device, 1, state),
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    }
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    const std::vector<std::uint32_t> groups(30, 0);
    const std::vector<std::int32_t> buckets(30, 0);
    auto allocated = cache.Host().AcquireHostBlocks(groups, buckets);
    ASSERT_EQ(allocated.blocks.size(), 30u);
    for (const auto& block : allocated.blocks) EXPECT_TRUE(block);
    EXPECT_EQ(cache.GdsStats().logical_evictions, 2u);
    EXPECT_DOUBLE_EQ(cache.GdsStats().host_watermark, 8);
    EXPECT_DOUBLE_EQ(cache.GdsWatermark(), 0);
    EXPECT_EQ(cache.Prober().ProbePrefix(first.hashes).host.num_common_tokens, 0);
    EXPECT_EQ(cache.Prober().ProbePrefix(second.hashes).host.num_common_tokens, 0);
    EXPECT_EQ(cache.Prober().ProbePrefix(survivor.hashes).host.num_common_tokens, 64);
    EXPECT_TRUE(store.RecoveryDependencies().At(survivor.Hash()).ready);
    CheckIndexedRoute(cache, survivor);
}

TEST_F(GdsWriteBack, MigratingASharedPageHoldsHostDependenciesOnlyOnItsConsumers) {
    Point shared{16}, longer{32}, other{16};
    other.tokens.front() += 42;
    other.Rehash();
    Publish(shared);
    Publish(longer);
    Publish(other);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const CacheKey migrate{.group_id = 0, .content_hash = ContentHash{shared.hashes.front()}};
    const CacheKey kept{.group_id = 0, .content_hash = ContentHash{longer.hashes.back()}};
    const CacheKey unrelated{.group_id = 0, .content_hash = ContentHash{other.hashes.back()}};
    for (const auto& key : {kept, unrelated}) {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *store.LocationOf(device, 0, key),
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    }
    Fill();
    AdmissionCandidateConstraints constraints{&arena};
    for (const auto& group : store.Groups())
        group.Index().ForEachEntry(device, [&](const CacheKey& key, const auto& entry) {
            if (key != migrate) constraints.protected_locations.insert(entry.location);
        });
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 1;
    auto plan = PlanTieredDeviceEviction(store, constraints, demand, &arena);
    ASSERT_TRUE(plan);
    EXPECT_EQ(plan->gds->tiered->host_copies, std::vector<CacheKey>{migrate});
    EXPECT_EQ(plan->gds->tiered->host_kept, std::vector<CacheKey>{kept});
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    auto store_op = transfers.StartEvictionStores();
    ASSERT_TRUE(store_op);
    transfers.CompleteWriteBack(store_op->op_id);
    for (const auto* point : {&shared, &longer, &other})
        EXPECT_TRUE(store.RecoveryDependencies().At(point->Hash()).ready);
}

TEST_F(GdsWriteBack, BatchMigrationKeepsReadableHostInputsAndWaitsForAnEarlierWrite) {
    Point history{32};
    Publish(history);
    auto& store = cache.Store();
    const auto kv = [&](std::size_t i) {
        return CacheKey{.group_id = 0, .content_hash = ContentHash{history.hashes[i]}};
    };
    const auto kept = kv(0);
    const auto pending = kv(1);
    const auto first = kv(2);
    const auto second = kv(3);
    auto existing = host.AcquireBlock(0);
    cache.Host().CacheHostBlock(existing, kept, std::nullopt);
    existing.reset();
    auto destination = host.AcquireBlock(0);
    auto* node = store.Boundaries().Find(pending.content_hash);
    ASSERT_NE(node, nullptr);
    CacheEvictor::PendingHostStore earlier{cache.Evictor(), *node, pending, false, true};
    for (const auto& key : {kept, pending}) {
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *store.LocationOf(device, 0, key),
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    }
    ASSERT_TRUE(store.RecoveryDependencies().At(history.Hash()).pending);
    Fill();
    AdmissionCandidateConstraints constraints{&arena};
    for (const auto& group : store.Groups())
        group.Index().ForEachEntry(device, [&](const CacheKey& key, const auto& entry) {
            if (key != first && key != second) constraints.protected_locations.insert(entry.location);
        });
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 2;
    auto plan = PlanTieredDeviceEviction(store, constraints, demand, &arena);
    ASSERT_TRUE(plan && plan->gds && plan->gds->tiered);
    const auto& tiered = *plan->gds->tiered;
    EXPECT_EQ(tiered.host_copies, (std::vector<CacheKey>{second, first}));
    EXPECT_EQ(tiered.host_kept, std::vector<CacheKey>{kept});
    EXPECT_TRUE(tiered.losses.empty());
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    auto op = transfers.StartEvictionStores();
    ASSERT_TRUE(op);
    transfers.CompleteWriteBack(op->op_id);
    EXPECT_TRUE(store.RecoveryDependencies().At(history.Hash()).pending);
    cache.Host().CacheHostBlock(destination, pending, std::nullopt);
    earlier.reset();
    EXPECT_TRUE(store.RecoveryDependencies().At(history.Hash()).ready);
    CheckIndexedRoute(cache, history);
}

TEST(GdsCopyOnlyPressure, ExistingMirrorsPrecedeLogicalLossWithDisk) {
    BlockPool device{64, {1, 1}}, host{64, {1, 1}}, disk{16, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {0.01, 0.01}));
    Point a{8}, b{32};
    b.tokens[0] = 100;
    b.Rehash();
    PublishPoint(cache, a);
    PublishPoint(cache, b);
    std::vector<CacheBlockRef> host_pins;
    const auto mirror = [&](const CacheKey& key) {
        auto block = host.AcquireBlock(key.group_id);
        ASSERT_TRUE(block);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
        host_pins.push_back(std::move(block));
    };
    for (const auto& hash : b.hashes) mirror({.group_id = 0, .content_hash = ContentHash{hash}});
    mirror({.group_id = 1, .content_hash = b.Hash()});
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    std::vector<CacheBlockRef> device_pins;
    while (device.NumEmptyLcmBlocks()) device_pins.push_back(device.AcquireBlock(0));
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 1;
    auto plan = PlanTieredDeviceEviction(cache.Store(), constraints, demand, &arena);
    ASSERT_TRUE(plan);
    const auto& result = *plan->gds->tiered;
    EXPECT_TRUE(result.losses.empty());
    EXPECT_TRUE(result.host_copies.empty());
    EXPECT_TRUE(result.host_removals.empty());
    EXPECT_TRUE(result.fresh_rejections.empty());
    EXPECT_DOUBLE_EQ(result.stats.watermark, 0);
    EXPECT_DOUBLE_EQ(result.stats.host_watermark, 0);
}

TEST(GdsCopyOnlyPressure, ADeferredPeerReleaseStaysOutsideTheOfferedCensus) {
    BlockPool device{64, {1, 1}}, host{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
    const Point point{8};
    PublishPoint(cache, point);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{point.hashes.front()}};
    {
        auto copy = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(copy, key, std::nullopt);
    }
    auto& index = cache.GroupPrefixIndex(0);
    std::vector<CacheBlockRef> peer_pins{index.Find(device, key)};
    ASSERT_TRUE(peer_pins.front());
    const auto location = peer_pins.front()->Location();
    PeerPinRelease release{peer_pins};
    PrefixCacheIndex::EvictionCursor cursor;
    const auto epoch = index.PeekEvictionEpoch(device, cursor);
    ASSERT_TRUE(epoch);
    std::vector<PrefixCacheIndex::EvictionCandidate> offered;
    index.NextEvictionEpoch(device, cursor, *epoch, offered);
    ASSERT_TRUE(release.Release());
    ASSERT_FALSE(index.OrderedCandidateAt(device, location));
    ASSERT_TRUE(index.UnpinnedCandidateAt(device, location));
    std::vector<CacheBlockRef> device_pins;
    while (device.NumEmptyLcmBlocks()) device_pins.push_back(device.AcquireBlock(0));
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    for (const auto& group : cache.Store().Groups())
        group.Index().ForEachEntry(device, [&](const CacheKey& other, const auto& entry) {
            if (other != key) constraints.protected_locations.insert(entry.location);
        });
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 1;
    EXPECT_FALSE(PlanTieredDeviceEviction(cache.Store(), constraints, demand, &arena));
    release.Close();
}

TEST(GdsCopyOnlyPressure, PartialMirrorsRemainSelectedBeforeMigration) {
    BlockPool device{64, {1, 1}}, host{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
    Point a{8}, b{32};
    b.tokens[0] = 100;
    b.Rehash();
    PublishPoint(cache, a);
    PublishPoint(cache, b);
    const CacheKey mirrored{.group_id = 0, .content_hash = ContentHash{b.hashes.back()}};
    auto mirror = host.AcquireBlock(0);
    cache.Host().CacheHostBlock(mirror, mirrored, std::nullopt);
    std::vector<CacheBlockRef> host_pins{mirror};
    while (host.NumEmptyLcmBlocks() > 1) host_pins.push_back(host.AcquireBlock(0));
    std::vector<CacheBlockRef> device_pins;
    while (device.NumEmptyLcmBlocks()) device_pins.push_back(device.AcquireBlock(0));
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 2;
    auto plan = PlanTieredDeviceEviction(cache.Store(), constraints, demand, &arena);
    ASSERT_TRUE(plan);
    const auto& result = *plan->gds->tiered;
    EXPECT_TRUE(result.losses.empty());
    EXPECT_TRUE(result.fresh_rejections.empty());
    EXPECT_EQ(result.host_copies.size(), 1u);
    EXPECT_TRUE(
        std::ranges::any_of(result.device_removals, [&](const auto& removed) { return removed.key == mirrored; }));
    EXPECT_DOUBLE_EQ(result.stats.watermark, 0);
    EXPECT_DOUBLE_EQ(result.stats.host_watermark, 0);
}

TEST(PersistentRecovery, DeviceSessionsRetireWhenTheirLastDeviceCopyLeaves) {
    BlockPool device{64, {1, 1}}, host{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, false, 0);
    cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
    const Point point{8};
    PublishPoint(cache, point);
    std::vector<CacheKey> keys;
    for (const auto& hash : point.hashes) keys.push_back({.group_id = 0, .content_hash = ContentHash{hash}});
    keys.push_back({.group_id = 1, .content_hash = point.Hash()});
    for (const auto& key : keys) {
        auto copy = host.AcquireBlock(key.group_id);
        cache.Host().CacheHostBlock(copy, key, std::nullopt);
    }
    auto& recovery = cache.Store().RecoveryDependencies();
    const auto layout = recovery.Layout({});
    ASSERT_FALSE(!recovery.CandidateCatalogue(CacheTier::kDevice).CoordinateOrderEligible());
    std::vector<SessionCacheOwner> previous;
    for (int cycle = 0; cycle < 6; ++cycle) {
        SCOPED_TRACE(cycle);
        for (const auto& key : keys) {
            const auto location = cache.Store().LocationOf(device, key.group_id, key);
            ASSERT_TRUE(location);
            ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(
                cache, key.group_id, *location, &CacheEvictor::DeviceEvictionStats::admission, nullptr));
        }
        const auto session = std::make_shared<SessionCacheTag>();
        session->id = std::to_string(cycle);
        for (const auto& key : keys) {
            auto block = device.AcquireBlock(key.group_id);
            ASSERT_TRUE(block);
            cache.GroupPrefixIndex(key.group_id)
                .Register(device, block, key, CacheCoordinatorTestAccess::NextAccessEpoch(cache), 0,
                          CacheBoundaryKind::kEndpoint, nullptr, session);
        }
        for (const auto& retired : previous) retired->demoted = true;
        EXPECT_EQ(recovery.Layout({}), layout);
        auto& catalogue = recovery.CandidateCatalogue(CacheTier::kDevice);
        ASSERT_TRUE(catalogue.CoordinateOrderEligible()) << "retired Device sessions do not demote their replacements";
        for (const auto& key : keys) {
            const auto position = layout->Position(key);
            ASSERT_TRUE(position);
            ASSERT_NE(catalogue.AtPosition(*position), kNoGdsCandidate);
            EXPECT_EQ(catalogue.Find(catalogue.AtPosition(*position))->location,
                      cache.Store().LocationOf(device, key.group_id, key));
        }
        previous.push_back(session);
    }
}
TEST(GdsFixedBatch, ReclaimBatchesDoNotOfferAlreadyRemovedComponentsAgain) {
    BlockPool device{64, {1, 1}}, host{16, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1, 0}, 1024, {}));
    const Point a{8};
    Point b{8};
    b.tokens[0] = 100;
    b.Rehash();
    PublishPoint(cache, a);
    PublishPoint(cache, b);
    const CacheKey a_key{.group_id = 0, .content_hash = ContentHash{a.hashes.back()}};
    const CacheKey b_key{.group_id = 0, .content_hash = ContentHash{b.hashes.back()}};
    for (const auto& key : {a_key, b_key}) {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
    }
    std::vector<CacheBlockRef> pins;
    while (device.NumEmptyLcmBlocks()) pins.push_back(device.AcquireBlock(0));
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    const auto location = cache.Store().LocationOf(device, 0, a_key);
    const auto metadata = cache.Store().Groups()[0].Index().EvictionMetadataFor(device, a_key);
    ASSERT_TRUE(location);
    ASSERT_TRUE(metadata);
    constraints.request_reclaim_locations.insert(*location);
    constraints.request_reclaim_candidates.push_back({.last_access_epoch = metadata->last_access_epoch,
                                                      .location = *location,
                                                      .group_id = 0,
                                                      .demoted = metadata->demoted});
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 2;
    auto plan = PlanTieredDeviceEviction(cache.Store(), constraints, demand, &arena);
    ASSERT_TRUE(plan);
    const auto& result = *plan->gds->tiered;
    ASSERT_EQ(result.device_removals.size(), 2u);
    EXPECT_TRUE(std::ranges::any_of(
        result.device_removals, [&](const auto& removed) { return removed.key == a_key && removed.request_reclaim; }));
    EXPECT_TRUE(std::ranges::any_of(result.device_removals, [&](const auto& removed) { return removed.key == b_key; }));
    EXPECT_TRUE(result.losses.empty());
    EXPECT_TRUE(result.host_copies.empty());
    EXPECT_DOUBLE_EQ(result.stats.watermark, 0);
    EXPECT_DOUBLE_EQ(result.stats.host_watermark, 0);
}

TEST(GdsFixedBatch, UnownedCopiesEnterTheSameOrderWithZeroRetentionCost) {
    BlockPool device{64, {1, 1}}, host{16, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1, 0}, 1024, {}));
    const Point point{16};
    PublishPoint(cache, point);
    Point orphan{4};
    orphan.tokens[0] = 100;
    orphan.Rehash();
    {
        std::vector<BlockTable> tables(2);
        auto admission = AdmitForTest(cache, tables, 4);
        ASSERT_TRUE(admission);
        CacheFullBlocksForTest(cache, tables, orphan.hashes);
        cache.Free(tables);
    }
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{orphan.hashes.back()}};
    std::vector<CacheBlockRef> device_pins, host_pins;
    while (device.NumEmptyLcmBlocks()) device_pins.push_back(device.AcquireBlock(0));
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 1;
    auto plan = PlanTieredDeviceEviction(cache.Store(), constraints, demand, &arena);
    ASSERT_TRUE(plan);
    const auto& result = *plan->gds->tiered;
    ASSERT_EQ(result.device_removals.size(), 1u);
    EXPECT_EQ(result.device_removals.front().key, key);
    EXPECT_TRUE(result.losses.empty());
    EXPECT_TRUE(result.host_copies.empty());
    EXPECT_DOUBLE_EQ(result.stats.watermark, 0);
    EXPECT_DOUBLE_EQ(result.stats.host_watermark, 0);
}

TEST(GdsSourceCost, MixedSourcesAreSummedAndProjectionDoesNotMutateTheView) {
    BlockPool device{64, {1, 1}}, host{64, {1, 1}}, disk{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, &disk, nullptr, false, true, 0);
    // 24 tokens / 7 required keys / divisor = 0.1 per Host key.
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1, 0}, 240.0 / 7, {0.4, 0.3}));
    const Point point{24};
    PublishPoint(cache, point);
    const auto key = [&](std::size_t page) {
        return CacheKey{.group_id = 0, .content_hash = ContentHash{point.hashes[page]}};
    };
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    for (const auto& backed : {key(1), key(3)}) {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, backed, std::nullopt);
    }
    for (const auto& backed : {key(2), key(3), state}) {
        auto block = disk.AcquireBlock(backed.group_id);
        cache.Disk().CacheDiskBlock(block, backed, {});
    }
    RecoveryIndex::View view{cache.Store().RecoveryDependencies()};
    const auto before = view.At(point.Hash());
    EXPECT_TRUE(before.device_ready);
    EXPECT_TRUE(before.host_paths.empty());
    EXPECT_DOUBLE_EQ(before.load_read_cost, 0);
    std::vector<RecoveryIndex::View::Change> removed{{key(1), CacheTier::kDevice, false},
                                                     {key(2), CacheTier::kDevice, false},
                                                     {key(3), CacheTier::kDevice, false},
                                                     {state, CacheTier::kDevice, false},
                                                     {key(3), CacheTier::kDevice, false}};
    const auto cost = view.LoadCost(point.Hash(), removed);
    ASSERT_TRUE(cost);
    EXPECT_NEAR(*cost, 0.9, 1e-12);
    EXPECT_EQ(view.At(point.Hash()), before);
    {
        RecoveryIndex::View::Transaction trial{view};
        view.Apply(removed);
        EXPECT_TRUE(view.At(point.Hash()).Available());
        EXPECT_NEAR(view.At(point.Hash()).load_read_cost, 0.9, 1e-12);
    }
    EXPECT_EQ(view.At(point.Hash()), before);
    removed.push_back({key(5), CacheTier::kDevice, false});
    EXPECT_FALSE(view.LoadCost(point.Hash(), removed));
    EXPECT_EQ(view.At(point.Hash()), before);
}

TEST(GdsSourceCost, FullHostReadCostIsPointRecomputationDividedByTheCoefficient) {
    BlockPool device{64, {1, 1}}, host{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    const PrefillCost recompute{1, 0.5};
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds(recompute, 1024, {}));
    const Point point{24};
    PublishPoint(cache, point);
    std::vector<RecoveryIndex::View::Change> removed;
    const auto mirror = [&](const CacheKey& key) {
        auto block = host.AcquireBlock(key.group_id);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
        removed.push_back({key, CacheTier::kDevice, false});
    };
    for (const auto& hash : point.hashes) mirror({.group_id = 0, .content_hash = ContentHash{hash}});
    mirror({.group_id = 1, .content_hash = point.Hash()});
    RecoveryIndex::View view{cache.Store().RecoveryDependencies()};
    const auto full = view.LoadCost(point.Hash(), removed);
    ASSERT_TRUE(full);
    EXPECT_NEAR(*full, recompute.Between(0, 24) / 1024, 1e-12);
    removed.resize(1);
    const auto one = view.LoadCost(point.Hash(), removed);
    ASSERT_TRUE(one);
    EXPECT_NEAR(*one, *full / 7, 1e-12);
    EXPECT_TRUE(view.At(point.Hash()).device_ready);
}

TEST_F(GdsWriteBack, SourceCostCountsOnlyReservedPendingHostCopies) {
    const Point point{8};
    Publish(point);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{point.hashes.back()}};
    auto& store = cache.Store();
    auto* node = store.Boundaries().Find(key.content_hash);
    ASSERT_NE(node, nullptr);
    const std::array removed{RecoveryIndex::View::Change{key, CacheTier::kDevice, false}};
    {
        CacheEvictor::PendingHostStore optional{cache.Evictor(), *node, key, false, false};
        RecoveryIndex::View view{store.RecoveryDependencies()};
        EXPECT_FALSE(view.HasLowerCopy(key));
        EXPECT_FALSE(view.LoadCost(point.Hash(), removed));
    }
    {
        CacheEvictor::PendingHostStore reserved{cache.Evictor(), *node, key, false, true};
        RecoveryIndex::View view{store.RecoveryDependencies()};
        EXPECT_TRUE(view.HasLowerCopy(key));
        EXPECT_TRUE(view.LoadCost(point.Hash(), removed));
    }
    RecoveryIndex::View view{store.RecoveryDependencies()};
    EXPECT_FALSE(view.HasLowerCopy(key));
}

TEST(GdsFixedBatch, PricesTheCompleteReferenceBatchRatherThanItsFitsPrefix) {
    BlockPool device{64, {1, 1}}, host{64, {1, 1}}, disk{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, &disk, nullptr, false, true, 0);
    // For a: Host key cost = 12 / 4 / 30 = 0.1.
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1, 0}, 30, {0.9, 0.4}));
    const Point a{12};
    Point b{8};
    b.tokens[0] = 100;
    b.Rehash();
    PublishPoint(cache, a);
    PublishPoint(cache, b);
    const CacheKey host_key{.group_id = 0, .content_hash = ContentHash{a.hashes.back()}};
    const CacheKey disk_key{.group_id = 0, .content_hash = ContentHash{a.hashes.front()}};
    const CacheKey state_key{.group_id = 1, .content_hash = b.Hash()};
    {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, host_key, std::nullopt);
    }
    for (const auto& key : {disk_key, state_key}) {
        auto block = disk.AcquireBlock(key.group_id);
        cache.Disk().CacheDiskBlock(block, key, {});
    }
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    for (const auto& group : cache.Store().Groups())
        group.Index().ForEachEntry(device, [&](const CacheKey& key, const auto& entry) {
            if (key != host_key && key != disk_key && key != state_key)
                constraints.protected_locations.insert(entry.location);
        });
    std::vector<CacheBlockRef> pins;
    while (device.NumEmptyLcmBlocks()) pins.push_back(device.AcquireBlock(0));
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 1;
    GdsProfileRecording recording;
    auto plan = PlanTieredDeviceEviction(cache.Store(), constraints, demand, &arena);
    ASSERT_TRUE(plan);
    const auto& result = *plan->gds->tiered;
    // a's reference score is (0.1+0.9)/2 = 0.5; b's is 0.4.
    // Pricing only a's deepest Host prefix would incorrectly give it 0.1.
    ASSERT_EQ(result.device_removals.size(), 1u);
    EXPECT_EQ(result.device_removals.front().key, state_key);
    EXPECT_TRUE(result.losses.empty());
    EXPECT_TRUE(result.host_copies.empty());
    EXPECT_DOUBLE_EQ(result.stats.watermark, 0);
    EXPECT_DOUBLE_EQ(result.stats.host_watermark, 0);
    ASSERT_EQ(recording.reports.size(), 1u);
    EXPECT_EQ(ProfileStage(recording.reports.front(), GdsProfileStage::GatherHostCandidates, 1).calls, 0u);
    EXPECT_GT(ProfileStage(recording.reports.front(), GdsProfileStage::BuildDeviceBatches, 0).calls, 0u);
}

TEST_F(GdsWriteBack, CandidateCatalogueTracksPinsDeferredResumeAndRelocation) {
    const Point point{16};
    Publish(point);
    const auto& recovery = cache.Store().RecoveryDependencies();
    auto& catalogue = recovery.CandidateCatalogue(CacheTier::kDevice);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{point.hashes.front()}};
    const auto id = catalogue.Find(key);
    ASSERT_TRUE(id);
    const auto position = catalogue.Find(*id)->position;
    ASSERT_TRUE(position);
    const auto initial = catalogue.BySlot().At(catalogue.BySlot().Root()).value.eligible;
    auto& index = cache.GroupPrefixIndex(0);
    std::vector<CacheBlockRef> held{index.Find(device, key)};
    catalogue.Flush();
    EXPECT_FALSE(catalogue.Find(*id)->offered);
    EXPECT_EQ(catalogue.BySlot().At(catalogue.BySlot().Root()).value.eligible, initial - 1);
    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> offered;
    while (const auto epoch = index.PeekEvictionEpoch(device, cursor))
        index.NextEvictionEpoch(device, cursor, *epoch, offered);
    PeerPinRelease release{held};
    ASSERT_TRUE(release.Release());
    catalogue.Flush();
    EXPECT_FALSE(catalogue.Find(*id)->offered);
    release.Close();
    catalogue.Flush();
    EXPECT_TRUE(catalogue.Find(*id)->offered);
    EXPECT_EQ(catalogue.AtPosition(*position), *id);
    EXPECT_EQ(catalogue.BySlot().At(catalogue.BySlot().Root()).value.eligible, initial);
    const auto old_location = catalogue.Find(*id)->location;
    auto destination = device.AcquireBlock(0);
    ASSERT_TRUE(destination);
    const auto new_location = destination->Location();
    index.Relocate(device, old_location, destination);
    catalogue.Flush();
    EXPECT_FALSE(catalogue.Find(old_location));
    EXPECT_EQ(catalogue.Find(new_location), id);
    EXPECT_FALSE(catalogue.Find(*id)->offered);
    destination.reset();
    catalogue.Flush();
    EXPECT_TRUE(catalogue.Find(*id)->offered);
    EXPECT_EQ(catalogue.Find(*id)->position, position);
    EXPECT_EQ(catalogue.Find(*id)->block->use_count(), 1u);
}

TEST_F(GdsWriteBack, CandidateCatalogueKeepsUnregisteredCopiesAndReusesRetiredSlots) {
    const Point parent{16}, endpoint{24};
    Publish(parent);
    const auto& recovery = cache.Store().RecoveryDependencies();
    auto& catalogue = recovery.CandidateCatalogue(CacheTier::kDevice);
    const auto initial = catalogue.Size();
    const CacheKey key{.group_id = 0, .content_hash = endpoint.Hash()};
    CacheBlockLocation location;
    {
        auto block = device.AcquireBlock(0);
        ASSERT_TRUE(block);
        location = block->Location();
        cache.GroupPrefixIndex(0).Register(device, block, key, 10, 0, CacheBoundaryKind::kEndpoint, nullptr, {});
    }
    catalogue.Flush();
    const auto id = catalogue.Find(key);
    ASSERT_TRUE(id);
    EXPECT_EQ(catalogue.Size(), initial + 1);
    EXPECT_FALSE(catalogue.Find(*id)->position);
    EXPECT_TRUE(catalogue.Find(*id)->offered);
    {
        auto metadata = cache.TrackRecoveryMetadata(
            PromptPrefix{.prefix_hashes = endpoint.hashes, .tokens = endpoint.tokens, .max_tokens = 24}, 24);
        recovery.CandidateCatalogue(CacheTier::kDevice);
        ASSERT_TRUE(catalogue.Find(*id)->position);
        EXPECT_EQ(catalogue.AtPosition(*catalogue.Find(*id)->position), *id);
    }
    catalogue.Flush();
    EXPECT_FALSE(catalogue.Find(*id)->position);
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, location,
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    EXPECT_FALSE(catalogue.Find(key));
    EXPECT_FALSE(catalogue.Find(*id));
    EXPECT_EQ(catalogue.Size(), initial);
    const auto slots = catalogue.Slots();
    {
        auto block = device.AcquireBlock(0);
        ASSERT_TRUE(block);
        cache.GroupPrefixIndex(0).Register(device, block, key, 11, 0, CacheBoundaryKind::kEndpoint, nullptr, {});
    }
    catalogue.Flush();
    EXPECT_EQ(catalogue.Find(key), id);
    EXPECT_EQ(catalogue.Slots(), slots);
    ASSERT_TRUE(cache.ClearCache());
    EXPECT_EQ(catalogue.Size(), 0u);
    catalogue.Flush();
    EXPECT_EQ(catalogue.BySlot().At(catalogue.BySlot().Root()).value.eligible, 0);
}

TEST_F(GdsWriteBack, HostCandidateCatalogueMatchesEvictionOrderAfterMetadataUpdates) {
    const Point point{24};
    Publish(point);
    auto session = std::make_shared<SessionCacheTag>();
    session->id = "catalogue-session";
    std::vector<CacheKey> keys;
    for (std::size_t i = 0; i < point.hashes.size(); ++i) {
        keys.push_back({.group_id = 0, .content_hash = ContentHash{point.hashes[i]}});
        auto block = host.AcquireBlock(0);
        ASSERT_TRUE(block);
        cache.GroupPrefixIndex(0).Register(host, block, keys.back(), 10, static_cast<std::int32_t>(i),
                                           i % 2 ? CacheBoundaryKind::kEndpoint : CacheBoundaryKind::kChunk, nullptr,
                                           session);
    }
    auto& catalogue = cache.Store().RecoveryDependencies().CandidateCatalogue(CacheTier::kHost);
    const auto verify = [&] {
        catalogue.Flush();
        std::pmr::monotonic_buffer_resource memory;
        CacheEvictionCandidates::LocationSet empty{&memory};
        CacheEvictionCandidates walk{cache.Store().Groups(), host, CheckpointAging{}};
        std::vector<CacheBlockLocation> expected;
        while (auto next = walk.Next({}, empty, empty, [](auto) { return false; })) expected.push_back(next->location);
        GdsCandidateRangeView view{catalogue.BySlot(), &catalogue, [](const void* context, auto a, auto b) {
                                       return static_cast<const GdsCandidateCatalogue*>(context)->Before(a, b);
                                   }};
        std::vector<CacheBlockLocation> actual;
        while (view.Total().first != kNoGdsCandidate) {
            const auto id = view.Total().first;
            actual.push_back(catalogue.Find(id)->location);
            view.Set(id, {});
        }
        EXPECT_EQ(actual, expected);
        EXPECT_EQ(catalogue.BySlot().At(catalogue.BySlot().Root()).value.eligible,
                  static_cast<std::int64_t>(expected.size()));
    };
    verify();
    const auto id = *catalogue.Find(keys.front());
    // A same-epoch publication changes the boundary tier without changing recency.
    auto same = cache.GroupPrefixIndex(0).Find(host, keys.front());
    cache.GroupPrefixIndex(0).Register(host, same, keys.front(), 10, 0, CacheBoundaryKind::kEndpoint, nullptr, session);
    same.reset();
    verify();
    session->demoted = true;
    catalogue.Flush();
    EXPECT_TRUE(catalogue.Find(id)->demoted);
    EXPECT_EQ(catalogue.BySlot().At(catalogue.BySlot().Root()).value.ordinary, 0);
    session->demoted = false;
    catalogue.Flush();
    EXPECT_FALSE(catalogue.Find(id)->demoted);
    EXPECT_EQ(catalogue.BySlot().At(catalogue.BySlot().Root()).value.ordinary, 6);
    auto source = device.AcquireBlock(0);
    const std::array<CacheKey, 1> touched{keys.front()};
    const std::array<CacheBlockRef, 1> sources{source};
    cache.GroupPrefixIndex(0).TouchExisting(host, touched, sources, 10, nullptr);
    session->demoted = true;
    catalogue.Flush();
    EXPECT_FALSE(catalogue.Find(id)->demoted);
    EXPECT_EQ(catalogue.BySlot().At(catalogue.BySlot().Root()).value.ordinary, 1);
    ASSERT_TRUE(cache.GroupPrefixIndex(0).Demote(host, keys.front(), 10, 0));
    verify();
    EXPECT_TRUE(catalogue.Find(id)->demoted);
}

TEST(GdsCandidateRanges, RootGrowthSparseOverridesAndExtraSlotsPreserveTheBase) {
    const auto less = [](const void*, auto a, auto b) { return a < b; };
    GdsCandidateRanges ranges{nullptr, less};
    for (std::size_t i = 0; i < 4097; ++i) ranges.SetLeaf(ranges.Prepare(i), {1, 1, 1, i, kNoGdsCandidate});
    ranges.Flush();
    GdsCandidateRangeView view{ranges, nullptr, less};
    EXPECT_EQ(view.Total().eligible, 4097);
    EXPECT_EQ(view.Query(1024, 4096).eligible, 3072);
    for (std::size_t i = 0; i < 4097; i += 2) view.Set(i, {});
    EXPECT_EQ(view.Total().eligible, 2048);
    EXPECT_EQ(view.Total().first, 1u);
    auto trial = view;
    trial.Set(10000, {2, 0, 1, 0, 0});
    EXPECT_EQ(trial.Total().eligible, 2049);
    EXPECT_EQ(trial.Total().first, 0u);
    EXPECT_EQ(trial.Query(8192, 16384).blocks, 2);
    EXPECT_EQ(view.Total().eligible, 2048);
    GdsCandidateRangeView unchanged{ranges, nullptr, less};
    EXPECT_EQ(unchanged.Total().eligible, 4097);
    EXPECT_EQ(unchanged.Total().first, 0u);
}

TEST(GdsCandidateRanges, FreeIntervalsSplitMergeAndTrackSparseRemovalRollback) {
    const auto less = [](const void*, auto a, auto b) { return a < b; };
    GdsCandidateRanges positions{nullptr, less}, slots{nullptr, less};
    for (std::size_t i = 0; i < 1000; ++i) {
        const GdsCandidateSummary value{1, 1, 1, i, kNoGdsCandidate};
        positions.SetLeaf(positions.Prepare(i), value);
        slots.SetLeaf(slots.Prepare(i), value);
    }
    const GdsCandidateSummary unplaced{1, 1, 1, 1000, 1000};
    slots.SetLeaf(slots.Prepare(1000), unplaced);
    positions.Flush();
    slots.Flush();
    GdsCandidateRangeView by_position{positions, nullptr, less}, by_slot{slots, nullptr, less};
    GdsCandidateFrontier frontier{by_position, by_slot, nullptr, less, false};
    frontier.Add(0, 1000);
    frontier.Remove(0, 100);
    frontier.Remove(200, 800);
    EXPECT_EQ(frontier.First(), 100u);
    for (std::size_t i = 100; i < 200; ++i) {
        EXPECT_EQ(frontier.First(), i);
        by_position.Set(i, {});
        by_slot.Set(i, {});
        frontier.Refresh(i);
    }
    EXPECT_EQ(frontier.First(), 800u);
    frontier.Remove(800, 1000);
    EXPECT_EQ(frontier.First(), 1000u);
    by_slot.Set(1000, {});
    EXPECT_FALSE(frontier.First());
    by_position.Set(150, {1, 1, 1, 150, kNoGdsCandidate});
    by_slot.Set(150, {1, 1, 1, 150, kNoGdsCandidate});
    frontier.Refresh(150);
    EXPECT_EQ(frontier.First(), 150u);
    frontier.Add(0, 1000);
    EXPECT_EQ(frontier.First(), 0u);
    frontier.Remove(0, 151);
    EXPECT_EQ(frontier.First(), 200u);
}

TEST(GdsCandidateRanges, PermutedCandidatesFollowChangingFreeRangesAndEligibility) {
    const auto less = [](const void*, auto a, auto b) { return a < b; };
    GdsCandidateRanges positions{nullptr, less}, slots{nullptr, less};
    constexpr std::size_t count = 127;
    std::array<bool, count> free{}, eligible{};
    eligible.fill(true);
    for (std::size_t p = 0; p < count; ++p) {
        const auto id = p * 37 % count;
        const GdsCandidateSummary value{1, 1, 1, id, kNoGdsCandidate};
        positions.SetLeaf(positions.Prepare(p), value);
        slots.SetLeaf(slots.Prepare(id), value);
    }
    positions.Flush();
    slots.Flush();
    GdsCandidateRangeView by_position{positions, nullptr, less}, by_slot{slots, nullptr, less};
    GdsCandidateFrontier frontier{by_position, by_slot, nullptr, less, false};
    std::mt19937 random{17};
    for (int iteration = 0; iteration < 2000; ++iteration) {
        const auto first = random() % count;
        const auto end = first + 1 + random() % (count - first);
        switch (random() % 3) {
            case 0:
                frontier.Add(first, end);
                std::fill(free.begin() + first, free.begin() + end, true);
                break;
            case 1:
                frontier.Remove(first, end);
                std::fill(free.begin() + first, free.begin() + end, false);
                break;
            case 2: {
                const auto id = first * 37 % count;
                eligible[first] = !eligible[first];
                GdsCandidateSummary value;
                if (eligible[first]) value = {1, 1, 1, id, kNoGdsCandidate};
                by_position.Set(first, value);
                by_slot.Set(id, value);
                frontier.Refresh(first);
                break;
            }
        }
        std::optional<std::size_t> expected;
        for (std::size_t p = 0; p < count; ++p)
            if (free[p] && eligible[p] && (!expected || p * 37 % count < *expected)) expected = p * 37 % count;
        ASSERT_EQ(frontier.First(), expected) << iteration;
    }
}

TEST_F(GdsWriteBack, GenericLogicalLossDoesNotLeaveRemovedPagesInTheUnownedFrontier) {
    const Point a{16};
    Point b{16};
    b.tokens.front() = 101;
    b.Rehash();
    Publish(a);
    Publish(b);
    // Force the generic catalogue with a resident key outside recovery metadata.
    {
        auto block = device.AcquireBlock(0);
        ASSERT_TRUE(block);
        const CacheKey orphan{.group_id = 0, .content_hash = ContentHash{"unowned-frontier-orphan"}};
        cache.GroupPrefixIndex(0).Register(device, block, orphan, 1, 0, CacheBoundaryKind::kChunk, nullptr, {});
    }
    Fill();
    std::vector<CacheBlockRef> host_pins;
    while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(0));
    AdmissionCandidateConstraints constraints{&arena};
    std::array<BlockPlacementDemand, 2> demand{};
    for (auto& group : demand) group.blocks_by_bucket = {0};
    demand[0].any_bucket_blocks = 8;
    const auto plan = PlanTieredDeviceEviction(cache.Store(), constraints, demand, &arena);
    ASSERT_TRUE(plan);
    const auto& result = *plan->gds->tiered;
    EXPECT_TRUE(result.host_copies.empty());
    EXPECT_TRUE(result.host_removals.empty());
    EXPECT_EQ(result.losses.size() + result.fresh_rejections.size(), 2u);
    CacheCoordinatorTestAccess::CommitVictims(cache, *plan);
    EXPECT_GE(device.NumEmptyLcmBlocks(), 8);
}

TEST(GdsRouteCoverage, RangeUpdatesMatchReferenceAndKeepSnapshotsImmutable) {
    GdsRouteCoverage coverage;
    constexpr std::size_t count = 129;
    coverage.Extend(count);
    std::array<GdsRouteCoverage::Value, count> reference{};
    struct Route {
        std::size_t owner;
        RecoveryInterval range;
    };
    std::vector<Route> routes;
    std::mt19937 random{314};
    const auto verify = [&](const GdsRouteCoverage& actual, const auto& wanted) {
        std::vector<RecoveryInterval> unowned;
        for (std::size_t p = 0; p < count; ++p) {
            EXPECT_EQ(actual.At(p), wanted[p]) << p;
            if (wanted[p].users == 0) {
                if (!unowned.empty() && unowned.back().past_end == p)
                    ++unowned.back().past_end;
                else
                    unowned.push_back({p, p + 1});
            }
        }
        EXPECT_EQ(actual.Unowned({0, count}), unowned);
        for (std::size_t owner = 1; owner <= 8; ++owner) {
            std::vector<RecoveryInterval> exclusive;
            for (std::size_t p = 0; p < count; ++p)
                if (wanted[p] == (GdsRouteCoverage::Value{1, owner})) {
                    if (!exclusive.empty() && exclusive.back().past_end == p)
                        ++exclusive.back().past_end;
                    else
                        exclusive.push_back({p, p + 1});
                }
            EXPECT_EQ(actual.Exclusive({0, count}, owner), exclusive);
        }
    };
    for (std::size_t iteration = 1; iteration <= 500; ++iteration) {
        const auto saved = coverage;
        const auto previous = reference;
        Route route;
        int delta;
        if (routes.empty() || random() % 2) {
            const auto first = random() % count;
            route = {iteration, {first, first + random() % (count - first + 1)}};
            routes.push_back(route);
            delta = 1;
        } else {
            const auto i = random() % routes.size();
            route = routes[i];
            routes.erase(routes.begin() + i);
            delta = -1;
        }
        coverage.Adjust(route.range, route.owner, delta);
        for (auto p = route.range.first; p < route.range.past_end; ++p) {
            reference[p].users += delta;
            reference[p].owners ^= route.owner;
        }
        verify(coverage, reference);
        verify(saved, previous);
    }
    for (const auto& route : routes) coverage.Adjust(route.range, route.owner, -1);
    EXPECT_EQ(coverage.Unowned({0, count}), (std::vector<RecoveryInterval>{{0, count}}));
    coverage.Extend(65537);
    EXPECT_EQ(coverage.Unowned({0, 65537}), (std::vector<RecoveryInterval>{{0, 65537}}));
    coverage.Adjust({65536, 65537}, 999, 1);
    EXPECT_EQ(coverage.At(65536), (GdsRouteCoverage::Value{1, 999}));
    EXPECT_EQ(coverage.Exclusive({65535, 65537}, 999), (std::vector<RecoveryInterval>{{65536, 65537}}));
    EXPECT_TRUE(coverage.Unowned({65537, 65537}).empty());
}

TEST(GdsCandidateRanges, EmptyViewAndCoordinateFrontierPreserveCandidateQualification) {
    const auto less = [](const void*, auto a, auto b) { return a < b; };
    GdsCandidateRanges positions{nullptr, less}, slots{nullptr, less};
    for (std::size_t p = 0; p < 5; ++p) {
        const auto id = 4 - p;
        const GdsCandidateSummary value{0.25, 1, 1, id, kNoGdsCandidate};
        positions.SetLeaf(positions.Prepare(p), value);
        slots.SetLeaf(slots.Prepare(id), value);
    }
    positions.Flush();
    slots.Flush();
    GdsCandidateRangeView by_position{positions, nullptr, less}, by_slot{slots, nullptr, less};
    GdsCandidateFrontier frontier{by_position, by_slot, nullptr, less, true};
    frontier.Add(0, 5);
    EXPECT_EQ(frontier.First(), 4u);
    by_position.Set(0, {});
    by_slot.Set(4, {});
    frontier.Refresh(0);
    EXPECT_EQ(frontier.First(), 3u);
    const auto saved = by_position;
    by_position.Clear();
    by_slot.Clear();
    frontier.Refresh(1);
    EXPECT_FALSE(frontier.First());
    EXPECT_EQ(saved.Total().eligible, 4);
    EXPECT_DOUBLE_EQ(saved.Total().blocks, 1.0);
    by_position.Set(2, {0.25, 1, 1, 2, kNoGdsCandidate});
    by_slot.Set(2, {0.25, 1, 1, 2, kNoGdsCandidate});
    frontier.Refresh(2);
    EXPECT_EQ(frontier.First(), 2u);
    EXPECT_EQ(by_position.FirstPosition(0, 5), 2u);
    EXPECT_EQ(by_position.FirstPosition(3, 5), kNoGdsCandidate);
}

static void CheckPersistentCoverage(const CacheStore& store) {
    const auto& index = store.RecoveryDependencies();
    const auto snapshot = index.CoverageSnapshot();
    std::array<std::vector<GdsRouteCoverage::Value>, 2> expected;
    for (auto& tier : expected) tier.resize(snapshot.layout->Size());
    for (const auto& point : store.Checkpoints().RecoveryPoints()) {
        const auto base = index.CoverageRecord(point.hash);
        ASSERT_TRUE(base);
        const auto& route = index.At(point.hash);
        EXPECT_EQ(base->active, route.Available());
        if (!route.Available()) continue;
        for (std::size_t tier = 0; tier < 2; ++tier) {
            const auto paths = snapshot.layout->Intervals(tier ? route.host_paths : route.device_paths);
            EXPECT_EQ((*base->paths)[tier], paths);
            for (auto range : paths)
                for (auto p = range.first; p < range.past_end; ++p) {
                    ++expected[tier][p].users;
                    expected[tier][p].owners ^= base->owner;
                }
        }
    }
    for (std::size_t tier = 0; tier < 2; ++tier)
        for (std::size_t p = 0; p < expected[tier].size(); ++p)
            EXPECT_EQ(snapshot.tiers[tier].At(p), expected[tier][p]) << tier << ':' << p;
}

TEST_F(GdsWriteBack, PersistentCoverageTracksHostMixturesWithoutRebuildingForPinsOrAppends) {
    const Point parent{16}, endpoint{24};
    Publish(parent);
    const auto& store = CacheCoordinatorTestAccess::Store(cache);
    const auto& index = store.RecoveryDependencies();
    CheckPersistentCoverage(store);
    const auto rebases = index.CoverageRebases();
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{parent.hashes.front()}};
    const auto original = index.CoverageRecord(parent.Hash());
    ASSERT_TRUE(original);
    {
        auto pinned = cache.GroupPrefixIndex(0).Find(device, key);
        auto& catalogue = index.CandidateCatalogue(CacheTier::kDevice);
        catalogue.Flush();
        EXPECT_FALSE(catalogue.Find(*catalogue.Find(key))->offered);
        CheckPersistentCoverage(store);
        EXPECT_EQ(index.CoverageRecord(parent.Hash())->paths, original->paths);
    }
    auto copy = host.AcquireBlock(0);
    ASSERT_TRUE(copy);
    cache.Host().CacheHostBlock(copy, key, std::nullopt);
    copy.reset();
    CheckPersistentCoverage(store);
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *store.LocationOf(device, 0, key),
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    CheckPersistentCoverage(store);
    Publish(endpoint);
    CheckPersistentCoverage(store);
    EXPECT_EQ(index.CoverageRebases(), rebases);
}

TEST_F(GdsWriteBack, PersistentCoverageRetiresRoutesAndKeepsRetainedSnapshots) {
    const Point parent{16}, endpoint{24};
    Publish(parent);
    const auto& store = CacheCoordinatorTestAccess::Store(cache);
    const auto& index = store.RecoveryDependencies();
    CheckPersistentCoverage(store);
    const auto rebases = index.CoverageRebases();
    {
        auto metadata = cache.TrackRecoveryMetadata(
            PromptPrefix{.prefix_hashes = endpoint.hashes, .tokens = endpoint.tokens, .max_tokens = 24}, 24);
        CheckPersistentCoverage(store);
    }
    CheckPersistentCoverage(store);
    EXPECT_EQ(index.CoverageRebases(), rebases);
    const auto saved = index.CoverageSnapshot();
    std::vector<GdsRouteCoverage::Value> previous;
    for (std::size_t p = 0; p < saved.layout->Size(); ++p) previous.push_back(saved.tiers[0].At(p));
    Publish(endpoint);
    CheckPersistentCoverage(store);
    EXPECT_GT(index.CoverageRebases(), rebases);
    for (std::size_t p = 0; p < previous.size(); ++p) EXPECT_EQ(saved.tiers[0].At(p), previous[p]);
}

TEST(GdsFixedBatch, PackedLogicalReliefUsesLcmBlocksForDeviceLoss) {
    struct DebugScores {
        spdlog::level::level_enum previous{spdlog::get_level()};
        DebugScores() { spdlog::set_level(spdlog::level::debug); }
        ~DebugScores() { spdlog::set_level(previous); }
    } debug_scores;
    for (const auto packing : {2, 3, 4}) {
        SCOPED_TRACE(packing);
        BlockPool device{64, {packing, 1}}, host{64, {packing, 1}};
        const std::array specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = packing, .block_granularity = kPage},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
        auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, false, 0);
        cache.ConfigureEviction(GdsForTest(cache, {0.25, 0}, {}));
        const Point point{kPage * packing};
        PublishPoint(cache, point);
        const auto& catalogue = cache.Store().RecoveryDependencies().CandidateCatalogue(CacheTier::kDevice);
        ASSERT_EQ(catalogue.Size(), static_cast<std::size_t>(packing + 1));
        std::vector<CacheBlockRef> device_pins, host_pins;
        while (device.NumEmptyLcmBlocks()) device_pins.push_back(device.AcquireBlock(1));
        while (host.NumEmptyLcmBlocks()) host_pins.push_back(host.AcquireBlock(1));
        std::pmr::monotonic_buffer_resource arena;
        AdmissionCandidateConstraints constraints{&arena};
        std::array<BlockPlacementDemand, 2> demand{};
        for (auto& group : demand) group.blocks_by_bucket = {0};
        demand[1].any_bucket_blocks = 1;
        auto plan = PlanTieredDeviceEviction(cache.Store(), constraints, demand, &arena);
        ASSERT_TRUE(plan);
        const auto& result = *plan->gds->tiered;
        ASSERT_EQ(result.losses.size(), 1u);
        EXPECT_EQ(result.losses.front(), point.Hash());
        const auto choice =
            std::ranges::find(result.trace, GdsScoreObservation::Cause::kEviction, &GdsScoreObservation::cause);
        ASSERT_NE(choice, result.trace.end());
        ASSERT_EQ(choice->tier, CacheTier::kDevice);
        const double relief = 2;
        EXPECT_DOUBLE_EQ(choice->relief, relief);
        EXPECT_DOUBLE_EQ(choice->score, static_cast<double>(packing) / relief);
        EXPECT_TRUE(result.host_copies.empty());
    }
}

TEST_F(GdsWriteBack, PersistentCoverageTracksPromiseCancellationAndPublishedHostSources) {
    const Point point{16};
    Publish(point);
    auto& store = CacheCoordinatorTestAccess::Store(cache);
    const auto& index = store.RecoveryDependencies();
    CheckPersistentCoverage(store);
    const auto rebases = index.CoverageRebases();
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{point.hashes.front()}};
    auto* node = store.Boundaries().Find(key.content_hash);
    ASSERT_NE(node, nullptr);
    const auto original = index.CoverageRecord(point.Hash())->paths;
    {
        CacheEvictor::PendingHostStore promise{cache.Evictor(), *node, key, false, true};
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, 0, *store.LocationOf(device, 0, key),
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
        EXPECT_TRUE(index.At(point.Hash()).pending);
        CheckPersistentCoverage(store);
    }
    EXPECT_FALSE(index.At(point.Hash()).Available());
    CheckPersistentCoverage(store);
    const auto record = index.CoverageRecord(point.Hash());
    ASSERT_TRUE(record);
    EXPECT_TRUE((*record->paths)[0].empty());
    EXPECT_TRUE((*record->paths)[1].empty());
    auto copy = host.AcquireBlock(0);
    ASSERT_TRUE(copy);
    cache.Host().CacheHostBlock(copy, key, std::nullopt);
    EXPECT_TRUE(index.At(point.Hash()).Available());
    CheckPersistentCoverage(store);
    EXPECT_NE(index.CoverageRecord(point.Hash())->paths, original);
    EXPECT_EQ(index.CoverageRebases(), rebases);
}

}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST(GdsCopyReliefTest, WeightedRangesAndReservationRollback) {
    GdsCopyRelief relief{1000000, {{3, 0.5}, {100, 1.0 / 3}, {700000, 0.25}}};
    EXPECT_DOUBLE_EQ(relief.Query(0, 4).blocks, 0.5);
    EXPECT_EQ(relief.Query(4, 700000).ordinary, 1);
    EXPECT_DOUBLE_EQ(relief.Query(100, 101).blocks, 1.0 / 3);
    relief.Adjust(100, 1.0 / 3, -1);
    EXPECT_EQ(relief.Query(100, 101).ordinary, 0);
    EXPECT_DOUBLE_EQ(relief.Query(100, 101).blocks, 0);
    relief.Adjust(999999, 0.125, 1);
    EXPECT_DOUBLE_EQ(relief.Query(700000, 1000000).blocks, 0.375);
    relief.Adjust(999999, 0.125, -1);
    relief.Adjust(100, 1.0 / 3, 1);
    EXPECT_DOUBLE_EQ(relief.Query(100, 101).blocks, 1.0 / 3);
    EXPECT_EQ(relief.Query(0, 1000000).ordinary, 3);
}
TEST(GdsDropCoverageTest, SharedSnapshotsReportExclusiveTransitionsWithStableOwners) {
    GdsRouteCoverage base;
    base.Extend(100);
    base.Adjust({0, 80}, 71, 1);
    base.Adjust({40, 100}, 83, 1);
    const std::array<std::size_t, 2> owners{71, 83};
    const std::unordered_map<std::size_t, std::size_t> units{{71, 0}, {83, 1}};
    GdsDropCoverage drop;
    drop.Bind(base, owners, units);
    std::array<double, 2> relief{};
    drop.Initialize(
        100, [](auto first, auto end) { return DropRelief{double(end - first), 0}; },
        [&](auto unit, auto value) { relief[unit] += value.blocks; });
    EXPECT_EQ(relief[0], 40);
    EXPECT_EQ(relief[1], 20);
    drop.Adjust({0, 80}, 1, -1, [&](auto first, auto end, auto before, auto after) {
        if (before.users == 1) relief[before.owners - 1] -= end - first;
        if (after.users == 1) relief[after.owners - 1] += end - first;
        EXPECT_EQ(drop.At(first).users, after.users);
    });
    EXPECT_EQ(relief[0], 0);
    EXPECT_EQ(relief[1], 60);
    EXPECT_EQ(base.At(50).users, 2);
    EXPECT_EQ(base.At(50).owners, 71 ^ 83);
    EXPECT_EQ(drop.At(50).owners, 2);
    drop.Adjust({0, 80}, 1, 1, [](auto, auto, auto, auto) {});
    EXPECT_EQ(drop.At(50).users, 2);
    EXPECT_EQ(base.At(50).users, 2);
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST(GdsCandidateRanges, BatchesDuplicateUpdatesAndPreservesWeightedRollback) {
    const auto less = [](const void*, auto a, auto b) { return a < b; };
    GdsCandidateRanges base{nullptr, less};
    constexpr std::size_t size = 1024;
    for (std::size_t i = 0; i < size; ++i) base.SetLeaf(base.Prepare(i), {0.25, 1, 1, i, kNoGdsCandidate});
    base.Flush();
    GdsCandidateRangeView view{base, nullptr, less};
    GdsCandidateFrontier frontier{view, view, nullptr, less, false};
    frontier.Add(0, size);
    for (std::size_t i = 0; i < 700; ++i) {
        view.Set(i, {});
        frontier.Refresh(i);
    }
    view.Set(17, {0.5, 1, 1, 17, kNoGdsCandidate});
    EXPECT_EQ(frontier.First(), 17);
    EXPECT_DOUBLE_EQ(view.Total().blocks, (size - 700) * 0.25 + 0.5);
    EXPECT_EQ(view.Total().eligible, size - 700 + 1);
    for (std::size_t i = 0; i < 700; ++i) {
        view.Set(i, {0.25, 1, 1, i, kNoGdsCandidate});
        frontier.Refresh(i);
    }
    EXPECT_EQ(frontier.First(), 0);
    EXPECT_DOUBLE_EQ(view.Total().blocks, size * 0.25);
    EXPECT_EQ(base.At(base.Root()).value.eligible, size);
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST(GdsCoverageUpdates, AdmissionSeesTheExactTailAndCoordinateResetDiscardsOldWork) {
    GdsCoverageUpdates updates;
    updates.Reset(2048);
    for (std::size_t owner = 1; owner <= 128; ++owner) updates.Adjust(owner % 2, {owner, 1000 + owner}, owner, 1);
    updates.Publish();
    auto saved = updates.Snapshot();
    for (std::size_t tier = 0; tier < 2; ++tier) EXPECT_EQ(saved[tier].At(500).users, 64);
    for (std::size_t owner = 1; owner <= 128; ++owner) updates.Adjust(owner % 2, {owner, 1000 + owner}, owner, -1);
    updates.Publish();
    auto empty = updates.Snapshot();
    for (std::size_t tier = 0; tier < 2; ++tier) {
        EXPECT_EQ(empty[tier].At(500).users, 0);
        EXPECT_EQ(empty[tier].At(500).owners, 0);
        EXPECT_EQ(saved[tier].At(500).users, 64);
    }
    for (int repeat = 0; repeat < 20; ++repeat) {
        updates.Reset(8192);
        updates.Adjust(0, {0, 8192}, 13, 1);
        updates.Publish();
        updates.Reset(32);
        updates.Adjust(1, {2, 20}, 71, 1);
        auto current = updates.Snapshot();
        EXPECT_EQ(current[0].At(10).users, 0);
        EXPECT_EQ(current[1].At(10).users, 1);
        EXPECT_EQ(current[1].At(10).owners, 71);
    }
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST(GdsCandidateRanges, OrderedCursorBatchesRemovalsAndRestoresTheUnusedFrontier) {
    const auto less = [](const void*, auto a, auto b) { return a < b; };
    GdsCandidateRanges positions{nullptr, less}, slots{nullptr, less};
    std::vector<std::size_t> expected;
    for (std::size_t position = 0; position < 64; ++position) {
        const auto id = position * 17 % 64;
        const GdsCandidateSummary value{0.25, 1, 1, id, kNoGdsCandidate};
        positions.SetLeaf(positions.Prepare(position), value);
        slots.SetLeaf(slots.Prepare(id), value);
        if (position < 13 || (position >= 22 && position < 53)) expected.push_back(id);
    }
    slots.SetLeaf(slots.Prepare(128), {1, 1, 1, 128, 128});
    positions.Flush();
    slots.Flush();
    std::ranges::sort(expected);
    expected.push_back(128);
    GdsCandidateRangeView by_position{positions, nullptr, less}, by_slot{slots, nullptr, less};
    GdsCandidateFrontier frontier{by_position, by_slot, nullptr, less, false};
    frontier.Add(0, 13);
    frontier.Add(22, 53);
    GdsCandidateFrontier::Cursor cursor{frontier};
    for (std::size_t i = 0; i < 20; ++i) {
        const auto id = cursor.Next();
        ASSERT_EQ(id, expected[i]);
        const auto position = *id * 49 % 64;
        by_position.Set(position, {});
        by_slot.Set(*id, {});
        frontier.Refresh(position);
    }
    EXPECT_EQ(frontier.First(), expected[20]);
    for (std::size_t i = 0; i < 20; ++i) {
        const auto id = expected[i], position = id * 49 % 64;
        const GdsCandidateSummary value{0.25, 1, 1, id, kNoGdsCandidate};
        by_position.Set(position, value);
        by_slot.Set(id, value);
        frontier.Refresh(position);
    }
    GdsCandidateFrontier::Cursor restored{frontier};
    for (auto id : expected) EXPECT_EQ(restored.Next(), id);
    EXPECT_FALSE(restored.Next());
    EXPECT_EQ(frontier.First(), expected.front());
}
TEST(GdsCandidateRanges, CoordinateCursorUsesPositionsAcrossPermutedBaseRanks) {
    const auto less = [](const void*, auto a, auto b) { return a < b; };
    GdsCandidateRanges positions{nullptr, less}, slots{nullptr, less};
    for (std::size_t p = 0; p < 64; ++p) {
        const auto id = p * 17 % 64;
        positions.SetLeaf(positions.Prepare(p), {1, 1, 1, id, kNoGdsCandidate});
        slots.SetLeaf(slots.Prepare(id), {1, 1, 1, id, kNoGdsCandidate});
    }
    positions.Flush();
    slots.Flush();
    GdsCandidateRangeView by_position{positions, nullptr, less}, by_slot{slots, nullptr, less};
    GdsCandidateFrontier frontier{by_position, by_slot, nullptr, less, true};
    frontier.Add(4, 19);
    frontier.Add(30, 51);
    GdsCandidateFrontier::Cursor cursor{frontier};
    for (auto range : std::array{RecoveryInterval{4, 19}, RecoveryInterval{30, 51}})
        for (auto p = range.first; p < range.past_end; ++p) EXPECT_EQ(cursor.Next(), p * 17 % 64);
    EXPECT_FALSE(cursor.Next());
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST(GdsSourceCost, CounterfactualBatchRejectsKeysFromAnotherBranchAtTheSameOrdinal) {
    BlockPool device{512, {1, 1}}, host{512, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1, 0}, 1024, {}));
    Point a{128}, b{128};
    b.tokens.front() = 99;
    b.Rehash();
    PublishPoint(cache, a);
    PublishPoint(cache, b);
    RecoveryIndex::View view{cache.Store().RecoveryDependencies()};
    std::vector<RecoveryIndex::View::Change> wrong;
    for (const auto& hash : b.hashes)
        wrong.push_back({CacheKey{.group_id = 0, .content_hash = ContentHash{hash}}, CacheTier::kDevice, false});
    EXPECT_EQ(view.LoadCost(a.Hash(), wrong), 0);
    std::vector<RecoveryIndex::View::Change> own;
    for (const auto& hash : a.hashes)
        own.push_back({CacheKey{.group_id = 0, .content_hash = ContentHash{hash}}, CacheTier::kDevice, false});
    EXPECT_FALSE(view.LoadCost(a.Hash(), own));
    EXPECT_TRUE(view.At(a.Hash()).Available());
}
TEST(GdsSourceCost, SparseRangeCopiesAndNestedUndoRestoreCountsAcrossPages) {
    BlockPool device{2048, {1, 1}}, host{2048, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1, 0}, 1024, {}));
    const Point point{512};
    PublishPoint(cache, point);
    RecoveryIndex::View view{cache.Store().RecoveryDependencies()};
    const std::array keys{CacheKey{.group_id = 0, .content_hash = ContentHash{point.hashes[1]}},
                          CacheKey{.group_id = 0, .content_hash = ContentHash{point.hashes[65]}},
                          CacheKey{.group_id = 0, .content_hash = ContentHash{point.hashes[120]}}};
    std::optional<RecoveryIndex::View> changed_copy;
    {
        RecoveryIndex::View::Transaction outer{view};
        const std::array changes{RecoveryIndex::View::Change{keys[0], CacheTier::kDevice, false},
                                 RecoveryIndex::View::Change{keys[1], CacheTier::kDevice, false}};
        view.Apply(changes);
        {
            RecoveryIndex::View::Transaction inner{view};
            const std::array inner_changes{RecoveryIndex::View::Change{keys[0], CacheTier::kHost, true},
                                           RecoveryIndex::View::Change{keys[2], CacheTier::kDevice, false}};
            view.Apply(inner_changes);
            inner.Commit();
        }
        changed_copy.emplace(view);
        EXPECT_FALSE(view.Present(keys[2], CacheTier::kDevice));
        EXPECT_TRUE(view.Present(keys[0], CacheTier::kHost));
    }
    for (const auto& key : keys) {
        EXPECT_TRUE(view.Present(key, CacheTier::kDevice));
        EXPECT_FALSE(view.Present(key, CacheTier::kHost));
        EXPECT_FALSE(changed_copy->Present(key, CacheTier::kDevice));
    }
    EXPECT_TRUE(changed_copy->Present(keys[0], CacheTier::kHost));
    EXPECT_TRUE(view.At(point.Hash()).Available());
    EXPECT_FALSE(changed_copy->At(point.Hash()).Available());
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST(GdsCandidateRanges, NativeLeafUpdatesKeepImplicitBranchesRootGrowthAndClear) {
    const auto less = [](const void*, auto a, auto b) { return a < b; };
    GdsCandidateRanges base{nullptr, less};
    const auto a = base.Prepare(3), b = base.Prepare(15);
    base.SetLeaf(a, {0.5, 1, 1, 3, kNoGdsCandidate});
    base.SetLeaf(b, {1, 1, 1, 15, kNoGdsCandidate});
    base.Flush();
    GdsCandidateRangeView view{base, nullptr, less};
    view.Set(7, {0.25, 1, 1, 7, kNoGdsCandidate});
    EXPECT_DOUBLE_EQ(view.Total().blocks, 1.75);
    view.SetLeaf(a, {});
    EXPECT_DOUBLE_EQ(view.Total().blocks, 1.25);
    EXPECT_EQ(view.Total().first, 7);
    view.Set(1024, {2, 1, 1, 1024, 1024});
    view.SetLeaf(b, {});
    EXPECT_DOUBLE_EQ(view.Total().blocks, 2.25);
    EXPECT_EQ(view.Total().eligible, 2);
    view.Clear();
    view.SetLeaf(a, {0.5, 1, 1, 3, kNoGdsCandidate});
    EXPECT_DOUBLE_EQ(view.Total().blocks, 0.5);
    EXPECT_EQ(view.Total().first, 3);
    view.Set(7, {0.25, 1, 1, 7, kNoGdsCandidate});
    EXPECT_DOUBLE_EQ(view.Total().blocks, 0.75);
    view.SetLeaf(a, {});
    EXPECT_DOUBLE_EQ(view.Total().blocks, 0.25);
    EXPECT_DOUBLE_EQ(base.At(base.Root()).value.blocks, 1.5);
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST(GdsCandidateRanges, EligibleCountTracksNativeAndCoordinateChangesWithoutReconciliation) {
    const auto less = [](const void*, auto a, auto b) { return a < b; };
    GdsCandidateRanges base{nullptr, less};
    const auto leaf = base.Prepare(3);
    base.SetLeaf(leaf, {1, 1, 1, 3, kNoGdsCandidate});
    base.Flush();
    GdsCandidateRangeView view{base, nullptr, less};
    EXPECT_EQ(view.EligibleCount(), 1);
    view.SetLeaf(leaf, {});
    EXPECT_EQ(view.EligibleCount(), 0);
    view.Set(7, {1, 1, 1, 7, kNoGdsCandidate});
    EXPECT_EQ(view.EligibleCount(), 1);
    view.Set(7, {});
    EXPECT_EQ(view.EligibleCount(), 0);
    view.Set(7, {1, 1, 1, 7, kNoGdsCandidate});
    view.SetLeaf(leaf, {1, 1, 1, 3, kNoGdsCandidate});
    EXPECT_EQ(view.EligibleCount(), 2);
    EXPECT_EQ(view.Total().eligible, view.EligibleCount());
    view.Clear();
    EXPECT_EQ(view.EligibleCount(), 0);
    view.SetLeaf(leaf, {1, 1, 1, 3, kNoGdsCandidate});
    view.Set(1024, {1, 1, 1, 1024, 1024});
    EXPECT_EQ(view.EligibleCount(), 2);
    EXPECT_EQ(view.Total().eligible, view.EligibleCount());
    EXPECT_EQ(base.At(base.Root()).value.eligible, 1);
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST_F(GdsWriteBack, LocationMetadataLookupDoesNotEmitOwnershipChanges) {
    const Point point{32};
    Publish(point);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{point.hashes.front()}};
    auto& catalogue = cache.Store().RecoveryDependencies().CandidateCatalogue(CacheTier::kDevice);
    const auto id = catalogue.Find(key);
    ASSERT_TRUE(id);
    const auto* info = catalogue.Find(*id);
    ASSERT_TRUE(info);
    ASSERT_TRUE(info->block->unique_and_ready());
    std::size_t changes = 0;
    CacheChangeObserver observer;
    info->block->ObserveOwnership(
        observer, [](void* context, CacheChange) noexcept { ++*static_cast<std::size_t*>(context); }, &changes);
    EXPECT_EQ(cache.Store().LocationOf(device, 0, key), info->location);
    EXPECT_EQ(changes, 0);
    EXPECT_TRUE(info->block->unique_and_ready());
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST(GdsCapacityUnitsTest, NonBinaryPackingHasExactSharedUnits) {
    BlockPool pool{8, {1, 32, 9, 144, 1152}};
    GdsCapacityUnits units{pool, 5};
    EXPECT_EQ(units.Scale(), 1152);
    EXPECT_EQ(units.Weight(0), 1152);
    EXPECT_EQ(units.Weight(1), 36);
    EXPECT_EQ(units.Weight(2), 128);
    EXPECT_EQ(units.Weight(3), 8);
    EXPECT_EQ(units.Weight(4), 1);
    EXPECT_DOUBLE_EQ(units.Blocks(units.Weight(2) * 9), 1);
    EXPECT_DOUBLE_EQ(units.Blocks(units.Weight(3) * 144), 1);
}

TEST(GdsCopyReliefTest, IntegerUnitsSurviveNestedReservationCancellation) {
    GdsCopyRelief relief{1000000, {{3, 1.0 / 9, 128}, {700000, 1.0 / 144, 8}}};
    EXPECT_EQ(relief.Query(0, 1000000).units, 136);
    relief.Adjust(5, 1.0 / 1152, 1, 1);
    relief.Adjust(3, 1.0 / 9, -1, 128);
    EXPECT_EQ(relief.Query(0, 10).units, 1);
    relief.Adjust(3, 1.0 / 9, 1, 128);
    EXPECT_EQ(relief.Query(0, 10).units, 129);
    relief.Adjust(5, 1.0 / 1152, -1, 1);
    EXPECT_EQ(relief.Query(0, 1000000).units, 136);
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
class SourceProjectionForTest final : public GdsSourceProjection {
public:
    std::vector<std::pair<RecoveryInterval, GdsSourceTransform>> changes;
    std::optional<GdsSourceTransform> Uniform(RecoveryInterval range, const GdsSourceSummary&) const override {
        GdsSourceTransform result;
        for (const auto& [cut, change] : changes) {
            if (range.past_end <= cut.first || cut.past_end <= range.first) continue;
            if (range.first < cut.first || cut.past_end < range.past_end) return std::nullopt;
            result.remove |= change.remove;
            result.add |= change.add;
            result.lower = change.lower;
        }
        return result;
    }
};

TEST(GdsSourceIndexTest, BulkUpdatesSnapshotsIntersectionsAndShortCircuitOrder) {
    GdsSourceIndex sources;
    sources.Extend(1000000);
    sources.Set({{0, 1}, {10, 3}, {11, 5}, {12, 7}, {15, 9}, {700000, 2}}, 1);
    const auto snapshot = sources;
    sources.Set({{10, 0}, {11, 4}, {10, 2}}, 2);
    EXPECT_EQ(snapshot.Query({10, 13}, nullptr).Present(1), 3);
    EXPECT_EQ(sources.Query({10, 13}, nullptr).Present(1), 1);
    EXPECT_EQ(sources.Revision(), 2);
    EXPECT_EQ(sources.Revision({0, 1}), 1);
    EXPECT_EQ(sources.Revision({10, 13}), sources.Query({10, 13}, nullptr).revision);
    SourceProjectionForTest projected;
    projected.changes = {{{10, 16}, {1, 0, -1}}};
    const auto values = snapshot.Query({10, 16}, &projected);
    EXPECT_EQ(values.counts[2], 1);
    EXPECT_EQ(values.counts[4], 1);
    EXPECT_EQ(values.counts[6], 1);
    EXPECT_EQ(values.counts[8], 1);
    std::vector<std::size_t> order;
    const auto finished = snapshot.VisitSelected(
        {0, 1000000},
        [](auto range, const auto& value) -> std::optional<bool> {
            const auto count = value.Present(1);
            if (!count) return false;
            return count == static_cast<std::int64_t>(range.past_end - range.first) ? std::optional{true}
                                                                                    : std::nullopt;
        },
        true,
        [&](auto range) {
            for (auto pos = range.past_end; pos > range.first;) order.push_back(--pos);
            return order.size() < 2;
        });
    EXPECT_FALSE(finished);
    ASSERT_EQ(order.size(), 2);
    EXPECT_EQ(order[0], 15);
    EXPECT_EQ(order[1], 12);
}

TEST(GdsSourceCost, IntervalProjectionMatchesMixedSourcesAndNestedRollback) {
    BlockPool device{64, {1, 1}}, host{64, {1, 1}}, disk{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1, 0}, 240.0 / 7, {0.4, 0.3}));
    const Point point{24};
    PublishPoint(cache, point);
    const auto key = [&](std::size_t page) {
        return CacheKey{.group_id = 0, .content_hash = ContentHash{point.hashes[page]}};
    };
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    for (const auto backed : {key(1), key(3)}) {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, backed, std::nullopt);
    }
    for (const auto backed : {key(2), key(3), state}) {
        auto block = disk.AcquireBlock(backed.group_id);
        cache.Disk().CacheDiskBlock(block, backed, {});
    }
    auto& index = cache.Store().RecoveryDependencies();
    const auto layout = index.Layout({});
    RecoveryIndex::View view{index};
    SourceProjectionForTest projection;
    std::vector<RecoveryIndex::View::Change> removals;
    for (const auto removed : {key(1), key(2), key(3), state}) {
        const auto pos = layout->Position(removed);
        ASSERT_TRUE(pos);
        projection.changes.push_back({{*pos, *pos + 1}, {1, 0, -1}});
        removals.push_back({removed, CacheTier::kDevice, false});
    }
    EXPECT_EQ(view.LoadCost(point.Hash(), layout, projection), view.LoadCost(point.Hash(), removals));
    const auto base = view.Sources(layout);
    {
        RecoveryIndex::View::Transaction outer{view};
        view.Apply(removals);
        EXPECT_EQ(view.Sources(layout).Query({0, layout->Size()}, nullptr).Present(1), 3);
        {
            RecoveryIndex::View::Transaction inner{view};
            const std::array change{RecoveryIndex::View::Change{key(3), CacheTier::kHost, false}};
            view.Apply(change);
            EXPECT_EQ(view.Sources(layout).Query({0, layout->Size()}, nullptr).Present(2), 1);
        }
        EXPECT_EQ(view.Sources(layout).Query({0, layout->Size()}, nullptr).Present(2), 2);
    }
    EXPECT_EQ(view.Sources(layout).Query({0, layout->Size()}, nullptr).counts,
              base.Query({0, layout->Size()}, nullptr).counts);
    projection.changes.push_back({{*layout->Position(key(5)), *layout->Position(key(5)) + 1}, {1, 0, -1}});
    EXPECT_FALSE(view.LoadCost(point.Hash(), layout, projection));
}

TEST(GdsSourceCost, IntervalProjectionKeepsWrongBranchIdentityAndStateRequirement) {
    BlockPool device{64, {1, 1}}, host{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1, 0}, 1024, {}));
    Point a{8}, b{8};
    b.tokens[0] = 999;
    b.Rehash();
    PublishPoint(cache, a);
    PublishPoint(cache, b);
    auto& index = cache.Store().RecoveryDependencies();
    const auto layout = index.Layout({});
    RecoveryIndex::View view{index};
    SourceProjectionForTest projection;
    const CacheKey other{.group_id = 0, .content_hash = ContentHash{b.hashes[0]}};
    const auto pos = layout->Position(other);
    ASSERT_TRUE(pos);
    projection.changes = {{{*pos, *pos + 1}, {1, 0, -1}}};
    EXPECT_EQ(view.LoadCost(a.Hash(), layout, projection), 0);
    EXPECT_FALSE(view.LoadCost(b.Hash(), layout, projection));
    const CacheKey state{.group_id = 1, .content_hash = a.Hash()};
    const auto state_pos = layout->Position(state);
    ASSERT_TRUE(state_pos);
    projection.changes = {{{*state_pos, *state_pos + 1}, {1, 0, -1}}};
    EXPECT_FALSE(view.LoadCost(a.Hash(), layout, projection));
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST_F(GdsWriteThrough, PendingCopiesDeduplicateConfirmDeferAndCancelByResidency) {
    const Point point{8};
    Publish(point);
    cache.Host().DropPendingStores();
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{point.hashes.back()}};
    cache.Host().QueueStore(key);
    cache.Host().QueueStore(key);
    ASSERT_TRUE(cache.Host().HasPendingStores());
    const auto copies = cache.Host().TakePendingStores(10);
    ASSERT_EQ(copies.size(), 1);
    EXPECT_EQ(copies.front().key, key);
    cache.Host().QueueStore(key);
    EXPECT_FALSE(cache.Host().HasPendingStores());
    cache.Store().RecoveryDependencies().DeferHostCopy(key);
    EXPECT_FALSE(cache.Host().HasPendingStores());
    cache.Host().QueueStore(key);
    EXPECT_TRUE(cache.Host().HasPendingStores());
    ASSERT_EQ(cache.Host().TakePendingStores(10).size(), 1);

    {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
    }
    EXPECT_FALSE(cache.Host().HasPendingStores());
    ASSERT_TRUE(cache.Host().TryEvictHostEntry(key));
    EXPECT_FALSE(cache.Host().HasPendingStores());
    cache.Host().QueueStore(key);
    ASSERT_TRUE(cache.Host().HasPendingStores());
    ASSERT_TRUE(cache.ClearDeviceCache());
    EXPECT_FALSE(cache.Host().HasPendingStores());
}

TEST(GdsSourceCost, ResidentMemoInvalidatesOnTentativeChangesAndRollback) {
    BlockPool device{64, {1, 1}}, host{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1, 0}, 8, {}));
    const Point point{8};
    PublishPoint(cache, point);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{point.hashes.back()}};
    {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
    }
    auto& index = cache.Store().RecoveryDependencies();
    const auto layout = index.Layout({});
    RecoveryIndex::View view{index};
    SourceProjectionForTest projection;
    const std::array<std::uint64_t, 1> proposal{123};
    EXPECT_EQ(view.LoadCost(point.Hash(), layout, projection, proposal, 0), 0);
    {
        RecoveryIndex::View::Transaction trial{view};
        const std::array changes{RecoveryIndex::View::Change{key, CacheTier::kDevice, false}};
        view.Apply(changes);
        const auto cost = view.LoadCost(point.Hash(), layout, projection, proposal, 0);
        ASSERT_TRUE(cost);
        EXPECT_NEAR(*cost, 1.0 / 3, 1e-12);
    }
    EXPECT_EQ(view.LoadCost(point.Hash(), layout, projection, proposal, 0), 0);
    const auto pos = layout->Position(key);
    ASSERT_TRUE(pos);
    projection.changes = {{{*pos, *pos + 1}, {1, 0, -1}}};
    const std::array<std::uint64_t, 1> projected_proposal{124};
    EXPECT_NEAR(*view.LoadCost(point.Hash(), layout, projection, projected_proposal, 0), 1.0 / 3, 1e-12);
}

TEST(GdsSourceCost, RouteDescriptorSurvivesCostOnlyChangesAndNestedUndo) {
    BlockPool device{64, {1, 1}}, host{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1, 0}, 1024, {}));
    const Point point{8};
    PublishPoint(cache, point);
    auto& index = cache.Store().RecoveryDependencies();
    const auto layout = index.Layout({});
    RecoveryIndex::View view{index};
    const auto paths = *view.CoveragePaths(point.Hash(), layout);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{point.hashes.back()}};
    {
        RecoveryIndex::View::Transaction trial{view};
        const std::array host_change{RecoveryIndex::View::Change{key, CacheTier::kHost, true}};
        view.Apply(host_change);
        EXPECT_EQ(*view.CoveragePaths(point.Hash(), layout), paths);
        const std::array remove{RecoveryIndex::View::Change{key, CacheTier::kDevice, false}};
        view.Apply(remove);
        EXPECT_FALSE((*view.CoveragePaths(point.Hash(), layout))[1].empty());
    }
    EXPECT_EQ(*view.CoveragePaths(point.Hash(), layout), paths);
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST(GdsSourceCost, IntervalProjectionMatchesRequiredWindowsSinksTailsAndPromises) {
    auto specs = Specs();
    specs.push_back(CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                                   .sliding_window = 9,
                                   .sink_tokens = 2,
                                   .cache_blocks_per_lcm_block = 1,
                                   .block_granularity = 2});
    BlockPool device{256, {1, 1, 1}}, host{256, {1, 1, 1}}, disk{256, {1, 1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, &disk, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.25, 0}, 64, {0.3, 0.2, 0.1}));
    std::array points{Point{16}, Point{19}, Point{32}, Point{27}, Point{19}};
    points.back().tokens[9] = 100;
    points.back().Rehash();
    for (const auto& point : points) PublishPoint(cache, point);
    auto& index = cache.Store().RecoveryDependencies();
    const auto layout = index.Layout({});
    const auto leaves = index.Leaves();
    std::mt19937 random{412};
    for (int repeat = 0; repeat < 32; ++repeat) {
        const auto& promised = leaves[random() % leaves.size()].key;
        auto* node = cache.Store().Boundaries().Find(promised.content_hash);
        ASSERT_NE(node, nullptr);
        CacheEvictor::PendingHostStore pending{cache.Evictor(), *node, promised,
                                               cache.Store().GroupIsState(promised.group_id), repeat % 2 == 0};
        RecoveryIndex::View view{index};
        std::vector<RecoveryIndex::View::Change> actual, removed;
        SourceProjectionForTest projection;
        for (const auto& leaf : leaves) {
            if (random() % 4 == 0) actual.push_back({leaf.key, CacheTier::kHost, true});
            if (random() % 4 == 0) actual.push_back({leaf.key, CacheTier::kDisk, true});
            if (random() % 8 == 0) actual.push_back({leaf.key, CacheTier::kDevice, false});
            if (random() % 3 == 0) {
                const auto tier = static_cast<CacheTier>(random() % 3);
                removed.push_back({leaf.key, tier, false});
                const auto pos = layout->Position(leaf.key);
                ASSERT_TRUE(pos);
                projection.changes.push_back(
                    {{*pos, *pos + 1}, {static_cast<std::uint8_t>(1 << static_cast<int>(tier)), 0, -1}});
            }
        }
        view.Apply(actual);
        for (const auto& point : points) {
            SCOPED_TRACE(point.tokens.size());
            SCOPED_TRACE(repeat);
            const auto expected = view.LoadCost(point.Hash(), removed);
            const auto projected = view.LoadCost(point.Hash(), layout, projection);
            ASSERT_EQ(projected.has_value(), expected.has_value());
            if (expected) EXPECT_NEAR(*projected, *expected, 1e-9);
        }
    }
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST(GdsSourceCost, ResidentMemoFollowsCommittedCopiesWhenTheDeviceRouteDoesNotChange) {
    BlockPool device{64, {1, 1}}, host{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1, 0}, 8, {}));
    const Point point{8};
    PublishPoint(cache, point);
    auto& index = cache.Store().RecoveryDependencies();
    const auto layout = index.Layout({});
    RecoveryIndex::View view{index};
    SourceProjectionForTest projection;
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{point.hashes.back()}};
    const auto pos = layout->Position(key);
    ASSERT_TRUE(pos);
    projection.changes = {{{*pos, *pos + 1}, {1, 0, -1}}};
    const std::array<std::uint64_t, 1> proposal{1};
    EXPECT_FALSE(view.LoadCost(point.Hash(), layout, projection, proposal, 0));
    {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, key, std::nullopt);
    }
    EXPECT_TRUE(view.At(point.Hash()).device_ready);
    ASSERT_TRUE(view.LoadCost(point.Hash(), layout, projection, proposal, 0));
    EXPECT_NEAR(*view.LoadCost(point.Hash(), layout, projection, proposal, 0), 1.0 / 3, 1e-12);
    ASSERT_TRUE(cache.Host().TryEvictHostEntry(key));
    EXPECT_TRUE(view.At(point.Hash()).device_ready);
    EXPECT_FALSE(view.LoadCost(point.Hash(), layout, projection, proposal, 0));
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST_F(GdsWriteBack, CachedCapacityTracksPinningAndKeepsUnrelatedRangesAndMetadataUpdates) {
    const Point point{8};
    Publish(point);
    auto& index = cache.Store().RecoveryDependencies();
    const auto layout = index.Layout({});
    auto& catalogue = index.CandidateCatalogue(CacheTier::kDevice);
    catalogue.Bind(layout);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{point.hashes.back()}};
    const CacheKey other{.group_id = 0, .content_hash = ContentHash{point.hashes.front()}};
    const auto pos = layout->Position(key), other_pos = layout->Position(other);
    ASSERT_TRUE(pos);
    ASSERT_TRUE(other_pos);
    const auto before = catalogue.CapacityInRange(0, layout->Size());
    const auto unrelated = catalogue.CapacityInRange(*other_pos, *other_pos + 1);
    auto source = cache.AcquireDeviceCachedBlock(key);
    ASSERT_TRUE(source);
    const auto pinned = catalogue.CapacityInRange(0, layout->Size());
    EXPECT_EQ(pinned.units, before.units - 1);
    EXPECT_EQ(pinned.eligible, before.eligible - 1);
    const auto unchanged = catalogue.CapacityInRange(*other_pos, *other_pos + 1);
    EXPECT_EQ(unchanged.units, unrelated.units);
    EXPECT_EQ(unchanged.revision, unrelated.revision);
    source.reset();
    const auto released = catalogue.CapacityInRange(0, layout->Size());
    EXPECT_EQ(released.units, before.units);
    source = cache.AcquireDeviceCachedBlock(key);
    cache.GroupPrefixIndex(0).Register(device, source, key, 50, 1, CacheBoundaryKind::kEndpoint, nullptr, {});
    source.reset();
    const auto metadata = catalogue.CapacityInRange(0, layout->Size());
    EXPECT_EQ(metadata.units, released.units);
    EXPECT_EQ(metadata.revision, released.revision);
    GdsCandidateRangeView view{catalogue.ByPosition(), &catalogue, [](const void* context, auto a, auto b) {
                                   return static_cast<const GdsCandidateCatalogue*>(context)->Before(a, b);
                               }};
    const auto candidate = catalogue.AtPosition(*pos);
    ASSERT_NE(candidate, kNoGdsCandidate);
    view.SetLeaf(catalogue.PositionLeaf(candidate), {.revision = catalogue.NextRevision()});
    EXPECT_GT(view.Revision(*pos, *pos + 1), catalogue.CapacityInRange(*pos, *pos + 1).revision);
    EXPECT_EQ(view.Query(0, layout->Size()).units, before.units - 1);
    const auto capacity = view.Capacity(0, layout->Size());
    EXPECT_EQ(capacity.units, before.units - 1);
    EXPECT_EQ(capacity.ordinary, before.ordinary - 1);
    EXPECT_EQ(capacity.eligible, before.eligible - 1);
    EXPECT_EQ(view.Capacity(*pos, *pos + 1).units, 0);
    EXPECT_EQ(view.Capacity(*other_pos, *other_pos + 1).units, 1);
    EXPECT_EQ(catalogue.CapacityInRange(0, layout->Size()).units, before.units);
    view.Clear();
    EXPECT_EQ(view.Capacity(0, layout->Size()).eligible, 0);
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST(GdsCapacityUnitsDeathTest, RejectsUnrepresentablePackingBeforeIntegerOverflow) {
    BlockPool pool{1, {65521, 65519, 65497, 65479}};
    EXPECT_DEATH(
        {
            spdlog::set_default_logger(spdlog::stderr_color_mt("gds-capacity-test"));
            const GdsCapacityUnits capacity(pool, 4);
        },
        "GDS capacity packing LCM");
}
}  // namespace tokenspeed::test

namespace tokenspeed::test {
TEST(GdsFixedBatch, MixedBackupsAndSparsePinsSelectOnlyReadableEligibleCopiesAfterChanges) {
    BlockPool device{64, {1, 1}}, host{64, {1, 1}};
    auto cache = MakeCoordinator(Specs(), kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.25, 0}, 1024, {}));
    const Point point{128};
    PublishPoint(cache, point);
    const auto key = [&](std::size_t page) {
        return CacheKey{.group_id = 0, .content_hash = ContentHash{point.hashes[page]}};
    };
    const CacheKey state{.group_id = 1, .content_hash = point.Hash()};
    for (std::size_t page = 0; page < point.hashes.size(); ++page)
        if (page % 4 < 2) {
            auto block = host.AcquireBlock(0);
            cache.Host().CacheHostBlock(block, key(page), std::nullopt);
        }
    {
        auto block = host.AcquireBlock(1);
        cache.Host().CacheHostBlock(block, state, std::nullopt);
    }
    std::vector<CacheBlockRef> holds, fill;
    for (std::size_t page = 0; page < point.hashes.size(); page += 2)
        holds.push_back(cache.AcquireDeviceCachedBlock(key(page)));
    while (device.NumEmptyLcmBlocks()) fill.push_back(device.AcquireBlock(0));
    const auto plan = [&] {
        std::pmr::monotonic_buffer_resource arena;
        AdmissionCandidateConstraints constraints{&arena};
        auto demand = EmptyBlockDemands(cache.Store());
        demand[0].any_bucket_blocks = 6;
        auto result = PlanTieredDeviceEviction(cache.Store(), constraints, demand, &arena);
        EXPECT_TRUE(result);
        std::unordered_set<CacheKey, CacheKeyHash> selected;
        if (result)
            for (const auto& victim : result->victims)
                for (const auto& member : victim.members) {
                    const auto found = cache.Store().Groups()[member.group_id].Index().KeyOf(device, member.location);
                    EXPECT_TRUE(found);
                    if (found) selected.insert(*found);
                }
        return selected;
    };
    const auto first = plan();
    ASSERT_EQ(first.size(), 6);
    EXPECT_TRUE(first.contains(state));
    for (const auto page : {29, 25, 21, 17, 13}) EXPECT_TRUE(first.contains(key(page)));
    EXPECT_EQ(plan(), first);
    auto changed = cache.AcquireDeviceCachedBlock(key(29));
    ASSERT_TRUE(changed);
    const auto second = plan();
    ASSERT_EQ(second.size(), 6);
    EXPECT_TRUE(second.contains(state));
    EXPECT_FALSE(second.contains(key(29)));
    for (const auto page : {25, 21, 17, 13, 9}) EXPECT_TRUE(second.contains(key(page)));
    changed.reset();
    EXPECT_EQ(plan(), first);
    ASSERT_TRUE(cache.Host().TryEvictHostEntry(key(13)));
    const auto unbacked = plan();
    ASSERT_EQ(unbacked.size(), 6);
    EXPECT_TRUE(unbacked.contains(state));
    EXPECT_FALSE(unbacked.contains(key(13)));
    for (const auto page : {29, 25, 21, 17, 9}) EXPECT_TRUE(unbacked.contains(key(page)));
    {
        auto block = host.AcquireBlock(0);
        cache.Host().CacheHostBlock(block, key(13), std::nullopt);
    }
    EXPECT_EQ(plan(), first);
}

TEST(GdsFixedBatch, AppendedGroupRangesReleaseStateBeforeHistoryAtTheFirstFit) {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage}};
    BlockPool device{64, {1, 1, 1, 1}}, host{64, {1, 1, 1, 1}};
    auto cache = MakeCoordinator(specs, kPage, device, false, &host, nullptr, nullptr, false, true, 0);
    cache.ConfigureEviction(PrefixCacheEvictionConfig::Gds({0.25, 0}, 1024, {}));
    const Point parent{16}, endpoint{24};
    PublishPoint(cache, parent);
    { const auto layout = cache.Store().RecoveryDependencies().Layout({}); }
    PublishPoint(cache, endpoint);
    for (const auto group : {0u, 2u}) {
        const CacheKey key{.group_id = group, .content_hash = parent.Hash()};
        const auto location = cache.Store().LocationOf(device, group, key);
        ASSERT_TRUE(location);
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(cache, group, *location,
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    }
    for (std::uint32_t group = 0; group < specs.size(); ++group) {
        const auto keys = cache.Store().GroupIsState(group)
                              ? std::vector<CacheKey>{{.group_id = group, .content_hash = endpoint.Hash()}}
                              : cache.Store().KeysForGroup(endpoint.hashes, group);
        for (const auto& key : keys) {
            auto block = host.AcquireBlock(group);
            cache.Host().CacheHostBlock(block, key, std::nullopt);
        }
    }
    std::vector<CacheBlockRef> fill;
    while (device.NumEmptyLcmBlocks()) fill.push_back(device.AcquireBlock(1));
    std::pmr::monotonic_buffer_resource arena;
    AdmissionCandidateConstraints constraints{&arena};
    auto demand = EmptyBlockDemands(cache.Store());
    demand[1].any_bucket_blocks = 3;
    const auto plan = PlanTieredDeviceEviction(cache.Store(), constraints, demand, &arena);
    ASSERT_TRUE(plan);
    const auto& removals = plan->gds->tiered->device_removals;
    ASSERT_EQ(removals.size(), 3);
    for (const auto group : {0u, 2u})
        EXPECT_TRUE(std::ranges::any_of(removals, [&](const auto& removal) {
            return removal.key == CacheKey{.group_id = group, .content_hash = endpoint.Hash()};
        }));
    EXPECT_TRUE(plan->gds->tiered->losses.empty());
}
}  // namespace tokenspeed::test
