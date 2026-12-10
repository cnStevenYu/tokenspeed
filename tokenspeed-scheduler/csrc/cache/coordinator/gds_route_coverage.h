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
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
#include "cache/coordinator/recovery_interval.h"
namespace tokenspeed {
class RecoveryLayout;
// Immutable nodes make a coverage copy an O(1) snapshot. Range updates copy
// only changed paths and combine adjacent uniform children.
class GdsRouteCoverage {
public:
    struct Value {
        std::int64_t users{};
        std::size_t owners{};
        bool operator==(const Value&) const = default;
    };
    GdsRouteCoverage() = default;
    void Extend(std::size_t limit);
    void Adjust(RecoveryInterval range, std::size_t owner, int delta);
    Value At(std::size_t position) const;
    std::vector<RecoveryInterval> Unowned(RecoveryInterval range) const;
    std::vector<RecoveryInterval> Exclusive(RecoveryInterval range, std::size_t owner) const;
    // Visit only runs whose user count can affect exclusive relief or a free frontier.
    void Visit(RecoveryInterval range, std::int64_t max_users,
               const std::function<void(RecoveryInterval, Value)>& visit) const;

private:
    struct Node;
    using Root = std::shared_ptr<const Node>;
    static Root Uniform(Value value);
    static Root Apply(const Root& node, std::int64_t delta, std::size_t owner);
    static Root Merge(Root left, Root right);
    static Root Adjust(const Root& node, std::uint64_t first, std::uint64_t width, RecoveryInterval range,
                       std::size_t owner, int delta);
    static Value At(const Root& node, std::uint64_t first, std::uint64_t width, std::size_t position, Value inherited);
    static void Select(const Root& node, std::uint64_t first, std::uint64_t width, RecoveryInterval range,
                       Value inherited, Value wanted, std::vector<RecoveryInterval>& result);
    static void Visit(const Root& node, std::uint64_t first, std::uint64_t width, RecoveryInterval range,
                      Value inherited, std::int64_t max_users,
                      const std::function<void(RecoveryInterval, Value)>& visit);
    Root root_;
    std::uint64_t width_{1};
    std::size_t limit_{};
};
// The control thread produces immutable range changes. The worker owns only
// numeric coverage nodes; an admission applies any unpublished tail locally.
class GdsCoverageUpdates {
public:
    GdsCoverageUpdates();
    ~GdsCoverageUpdates();
    GdsCoverageUpdates(const GdsCoverageUpdates&) = delete;
    GdsCoverageUpdates& operator=(const GdsCoverageUpdates&) = delete;
    void Reset(std::size_t limit);
    void Extend(std::size_t limit);
    void Adjust(std::size_t tier, RecoveryInterval range, std::size_t owner, int delta);
    void Publish();
    std::array<GdsRouteCoverage, 2> Snapshot();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
using GdsCoveragePaths = std::array<std::vector<RecoveryInterval>, 2>;
struct GdsCoverageRecord {
    std::size_t owner{};
    std::shared_ptr<const GdsCoveragePaths> paths;
    bool active{};
};
struct GdsCoverageSnapshot {
    std::shared_ptr<const RecoveryLayout> layout;
    std::array<GdsRouteCoverage, 2> tiers;
};
}  // namespace tokenspeed
