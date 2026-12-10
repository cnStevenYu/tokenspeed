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

#include "cache/coordinator/gds_route_coverage.h"
#include <algorithm>
#include <limits>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include "utils.h"
#include "core/profile_span.h"
namespace tokenspeed {
struct GdsRouteCoverage::Node {
    Root left, right;
    std::int64_t minimum, maximum, delta;
    std::size_t owners;
    bool Uniform() const { return !left && !right; }
};
GdsRouteCoverage::Root GdsRouteCoverage::Uniform(Value value) {
    FatalCheck(value.users >= 0, "route coverage cannot underflow");
    if (value.users == 0 && value.owners == 0) return {};
    return std::make_shared<Node>(Node{{}, {}, value.users, value.users, value.users, value.owners});
}
GdsRouteCoverage::Root GdsRouteCoverage::Apply(const Root& node, std::int64_t delta, std::size_t owner) {
    if (!delta && !owner) return node;
    if (!node) return Uniform({delta, owner});
    FatalCheck(node->minimum + delta >= 0, "route coverage cannot underflow");
    if (node->Uniform()) return Uniform({node->delta + delta, node->owners ^ owner});
    return std::make_shared<Node>(Node{node->left, node->right, node->minimum + delta, node->maximum + delta,
                                       node->delta + delta, node->owners ^ owner});
}
GdsRouteCoverage::Root GdsRouteCoverage::Merge(Root left, Root right) {
    const bool uniform_left = !left || left->Uniform(), uniform_right = !right || right->Uniform();
    if (uniform_left && uniform_right) {
        const Value a = left ? Value{left->delta, left->owners} : Value{};
        const Value b = right ? Value{right->delta, right->owners} : Value{};
        if (a == b) return left;
    }
    const auto low = std::min(left ? left->minimum : 0, right ? right->minimum : 0);
    const auto high = std::max(left ? left->maximum : 0, right ? right->maximum : 0);
    return std::make_shared<Node>(Node{std::move(left), std::move(right), low, high, 0, 0});
}
void GdsRouteCoverage::Extend(std::size_t limit) {
    FatalCheck(limit < (std::uint64_t{1} << 63), "route coordinates fit the coverage index");
    while (limit > width_) {
        root_ = Merge(root_, {});
        width_ *= 2;
    }
    limit_ = std::max(limit_, limit);
}
void GdsRouteCoverage::Adjust(RecoveryInterval range, std::size_t owner, int delta) {
    FatalCheck(owner != 0 && (delta == 1 || delta == -1), "a route update names an owner and a unit change");
    FatalCheck(range.first <= range.past_end && range.past_end <= limit_, "a route update stays inside its layout");
    if (range.first == range.past_end) return;
    root_ = Adjust(root_, 0, width_, range, owner, delta);
}
GdsRouteCoverage::Root GdsRouteCoverage::Adjust(const Root& node, std::uint64_t first, std::uint64_t width,
                                                RecoveryInterval range, std::size_t owner, int delta) {
    if (range.past_end <= first || first + width <= range.first) return node;
    if (range.first <= first && first + width <= range.past_end) return Apply(node, delta, owner);
    const bool uniform = !node || node->Uniform();
    const auto left = uniform ? node : Apply(node->left, node->delta, node->owners);
    const auto right = uniform ? node : Apply(node->right, node->delta, node->owners);
    const auto half = width / 2;
    return Merge(Adjust(left, first, half, range, owner, delta),
                 Adjust(right, first + half, half, range, owner, delta));
}
GdsRouteCoverage::Value GdsRouteCoverage::At(std::size_t position) const {
    FatalCheck(position < limit_, "a coverage query stays inside its layout");
    return At(root_, 0, width_, position, {});
}
GdsRouteCoverage::Value GdsRouteCoverage::At(const Root& node, std::uint64_t first, std::uint64_t width,
                                             std::size_t position, Value inherited) {
    if (!node) return inherited;
    inherited.users += node->delta;
    inherited.owners ^= node->owners;
    if (node->Uniform()) return inherited;
    const auto half = width / 2;
    return position < first + half ? At(node->left, first, half, position, inherited)
                                   : At(node->right, first + half, half, position, inherited);
}
void GdsRouteCoverage::Select(const Root& node, std::uint64_t first, std::uint64_t width, RecoveryInterval range,
                              Value inherited, Value wanted, std::vector<RecoveryInterval>& result) {
    if (range.past_end <= first || first + width <= range.first) return;
    const auto low = inherited.users + (node ? node->minimum : 0);
    const auto high = inherited.users + (node ? node->maximum : 0);
    if (low > wanted.users || high < wanted.users) return;
    if (node) {
        inherited.users += node->delta;
        inherited.owners ^= node->owners;
    }
    if (!node || node->Uniform()) {
        if (inherited != wanted) return;
        const RecoveryInterval found{std::max<std::size_t>(first, range.first),
                                     std::min<std::size_t>(first + width, range.past_end)};
        if (!result.empty() && result.back().past_end == found.first)
            result.back().past_end = found.past_end;
        else
            result.push_back(found);
        return;
    }
    const auto half = width / 2;
    Select(node->left, first, half, range, inherited, wanted, result);
    Select(node->right, first + half, half, range, inherited, wanted, result);
}
std::vector<RecoveryInterval> GdsRouteCoverage::Unowned(RecoveryInterval range) const {
    FatalCheck(range.first <= range.past_end && range.past_end <= limit_, "a coverage query stays inside its layout");
    std::vector<RecoveryInterval> result;
    Select(root_, 0, width_, range, {}, {}, result);
    return result;
}
std::vector<RecoveryInterval> GdsRouteCoverage::Exclusive(RecoveryInterval range, std::size_t owner) const {
    FatalCheck(owner != 0 && range.first <= range.past_end && range.past_end <= limit_,
               "an exclusive query names a layout owner");
    std::vector<RecoveryInterval> result;
    Select(root_, 0, width_, range, {}, {1, owner}, result);
    return result;
}
void GdsRouteCoverage::Visit(RecoveryInterval range, std::int64_t max_users,
                             const std::function<void(RecoveryInterval, Value)>& visit) const {
    FatalCheck(range.first <= range.past_end && range.past_end <= limit_, "a coverage visit stays inside its layout");
    Visit(root_, 0, width_, range, {}, max_users, visit);
}
void GdsRouteCoverage::Visit(const Root& node, std::uint64_t first, std::uint64_t width, RecoveryInterval range,
                             Value inherited, std::int64_t max_users,
                             const std::function<void(RecoveryInterval, Value)>& visit) {
    if (range.past_end <= first || first + width <= range.first ||
        inherited.users + (node ? node->minimum : 0) > max_users)
        return;
    if (node) {
        inherited.users += node->delta;
        inherited.owners ^= node->owners;
    }
    if (!node || node->Uniform()) {
        visit({std::max<std::size_t>(first, range.first), std::min<std::size_t>(first + width, range.past_end)},
              inherited);
        return;
    }
    const auto half = width / 2;
    Visit(node->left, first, half, range, inherited, max_users, visit);
    Visit(node->right, first + half, half, range, inherited, max_users, visit);
}
struct GdsCoverageUpdates::Impl {
    struct Change {
        std::size_t tier;
        RecoveryInterval range;
        std::size_t owner;
        int delta;
    };
    struct Batch {
        std::uint64_t generation, version;
        std::size_t limit;
        std::vector<Change> changes;
    };
    struct State {
        std::uint64_t generation{}, version{};
        std::array<GdsRouteCoverage, 2> tiers;
    };
    // These fields are owned by the producer and never read by the worker.
    std::vector<Change> pending;
    std::size_t limit{};
    std::uint64_t version{}, generation{};
    // Publish a root and retire its log prefix under the same short lock.
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::shared_ptr<const Batch>> log;
    State published;
    bool stopping{};
    std::thread worker;
    ~Impl() {
        {
            std::lock_guard lock{mutex};
            stopping = true;
        }
        ready.notify_one();
        if (worker.joinable()) worker.join();
    }
    static void Apply(State& state, const Batch& batch) {
        for (auto& tier : state.tiers) tier.Extend(batch.limit);
        for (const auto& change : batch.changes)
            state.tiers[change.tier].Adjust(change.range, change.owner, change.delta);
        state.version = batch.version;
    }
    void Run() {
        for (;;) {
            State state;
            std::shared_ptr<const Batch> batch;
            {
                std::unique_lock lock{mutex};
                ready.wait(lock, [&] { return stopping || !log.empty(); });
                if (stopping) return;
                state = published;
                batch = log.front();
            }
            Apply(state, *batch);
            State retired;
            {
                std::lock_guard lock{mutex};
                // A coordinate replacement can overtake this batch. No old
                // generation may enter the new layout's snapshot.
                if (state.generation != published.generation || state.version <= published.version) continue;
                retired = std::move(published);
                published = std::move(state);
                while (!log.empty() && log.front()->version <= published.version) log.pop_front();
            }
        }
    }
};
GdsCoverageUpdates::GdsCoverageUpdates() : impl_{std::make_unique<Impl>()} {}
GdsCoverageUpdates::~GdsCoverageUpdates() = default;
void GdsCoverageUpdates::Reset(std::size_t limit) {
    auto& impl = *impl_;
    impl.pending.clear();
    impl.limit = limit;
    ++impl.generation;
    FatalCheck(impl.generation != 0, "coverage update generations cannot overflow");
    Impl::State empty{impl.generation, impl.version, {}};
    for (auto& tier : empty.tiers) tier.Extend(limit);
    Impl::State retired;
    std::deque<std::shared_ptr<const Impl::Batch>> discarded;
    {
        std::lock_guard lock{impl.mutex};
        discarded.swap(impl.log);
        retired = std::move(impl.published);
        impl.published = std::move(empty);
    }
}
void GdsCoverageUpdates::Extend(std::size_t limit) {
    impl_->limit = std::max(impl_->limit, limit);
}
void GdsCoverageUpdates::Adjust(std::size_t tier, RecoveryInterval range, std::size_t owner, int delta) {
    FatalCheck(tier < 2 && range.past_end <= impl_->limit && owner != 0 && (delta == 1 || delta == -1),
               "a committed coverage update names a valid tier and owner");
    if (range.first != range.past_end) impl_->pending.push_back({tier, range, owner, delta});
}
void GdsCoverageUpdates::Publish() {
    auto& impl = *impl_;
    if (impl.pending.empty()) return;
    FatalCheck(++impl.version != 0, "coverage update versions cannot overflow");
    auto batch = std::make_shared<const Impl::Batch>(
        Impl::Batch{impl.generation, impl.version, impl.limit, std::move(impl.pending)});
    {
        std::lock_guard lock{impl.mutex};
        impl.log.push_back(std::move(batch));
    }
    if (!impl.worker.joinable()) impl.worker = std::thread{[&impl] { impl.Run(); }};
    impl.ready.notify_one();
}
std::array<GdsRouteCoverage, 2> GdsCoverageUpdates::Snapshot() {
    ProfileSpan span{"GdsCoverageUpdates::Tail"};
    Publish();
    auto& impl = *impl_;
    Impl::State state;
    std::vector<std::shared_ptr<const Impl::Batch>> tail;
    Impl::State retired;
    {
        std::lock_guard lock{impl.mutex};
        state = impl.published;
        tail.assign(impl.log.begin(), impl.log.end());
    }
    for (const auto& batch : tail) Impl::Apply(state, *batch);
    for (auto& tier : state.tiers) tier.Extend(impl.limit);
    {
        std::lock_guard lock{impl.mutex};
        // The control thread may finish the tail before the worker. Publish
        // that exact result so the next admission does not replay it again.
        if (state.generation == impl.published.generation && state.version > impl.published.version) {
            retired = std::move(impl.published);
            impl.published = state;
            while (!impl.log.empty() && impl.log.front()->version <= state.version) impl.log.pop_front();
        }
    }
    return state.tiers;
}
}  // namespace tokenspeed
