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

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <cstddef>
#include <span>
#include <vector>

#include "cache/coordinator/gds_coordinate_order.h"
#include "cache/coordinator/gds_coverage.h"
#include "cache/coordinator/gds_route_coverage.h"

namespace tokenspeed {

// Compressed binary radix tree over the fixed-width GDS eviction key.
// Each internal node branches on a distinct, increasing bit along the path.
// Rekeying one point therefore touches at most the key width, independent
// of the number of checkpoints. Leaves are indexed by stable plan-local IDs.
class DropPriority {
public:
    explicit DropPriority(std::size_t units) : keys_(units), nodes_(units) {}

    void Erase(std::size_t unit) {
        const auto parent = nodes_[unit].parent;
        if (parent == none) {
            if (root_ == unit) root_ = none;
            return;
        }
        const auto sibling = nodes_[parent].child[nodes_[parent].child[0] == unit];
        Replace(parent, sibling);
        nodes_[unit].parent = none;
        free_.push_back(parent);
    }

    void Insert(std::size_t unit, bool ordinary, double score, bool fresh, std::uint64_t sequence) {
        // Scores are nonnegative. Normalize signed zero to preserve double equality.
        if (score == 0) score = 0.0;
        std::uint64_t bits;
        std::memcpy(&bits, &score, sizeof(bits));
        keys_[unit] = {ordinary, bits, fresh, sequence, unit};
        if (root_ == none) {
            root_ = unit;
            return;
        }
        auto other = root_;
        while (other >= keys_.size()) other = nodes_[other].child[Bit(unit, nodes_[other].bit)];
        const auto& key = keys_[unit];
        std::size_t word = 0;
        while (key[word] == keys_[other][word]) ++word;
        const auto bit = 64 * word + std::countl_zero(key[word] ^ keys_[other][word]);
        auto below = root_;
        while (below >= keys_.size() && nodes_[below].bit < bit)
            below = nodes_[below].child[Bit(unit, nodes_[below].bit)];
        std::size_t branch;
        if (free_.empty()) {
            branch = nodes_.size();
            nodes_.emplace_back();
        } else {
            branch = free_.back();
            free_.pop_back();
        }
        Replace(below, branch);
        nodes_[branch].bit = bit;
        const auto side = Bit(unit, bit);
        nodes_[branch].child[side] = unit;
        nodes_[branch].child[1 - side] = below;
        nodes_[unit].parent = nodes_[below].parent = branch;
    }

    std::optional<std::size_t> First() const {
        if (root_ == none) return std::nullopt;
        return Minimum(root_);
    }
    // For the minimum leaf its nearest right subtree contains the runner-up.
    std::optional<std::size_t> Second(std::size_t first) const {
        const auto parent = nodes_[first].parent;
        if (parent == none) return std::nullopt;
        return Minimum(nodes_[parent].child[1]);
    }

private:
    static constexpr auto none = std::numeric_limits<std::size_t>::max();
    struct Node {
        std::size_t parent{none}, bit{};
        std::array<std::size_t, 2> child{};
    };
    bool Bit(std::size_t unit, std::size_t bit) const { return (keys_[unit][bit / 64] >> (63 - bit % 64)) & 1; }
    std::size_t Minimum(std::size_t node) const {
        while (node >= keys_.size()) node = nodes_[node].child[0];
        return node;
    }
    void Replace(std::size_t old, std::size_t replacement) {
        const auto parent = nodes_[old].parent;
        nodes_[replacement].parent = parent;
        if (parent == none)
            root_ = replacement;
        else
            nodes_[parent].child[nodes_[parent].child[1] == old] = replacement;
    }
    std::vector<std::array<std::uint64_t, 5>> keys_;
    std::vector<Node> nodes_;
    std::vector<std::size_t> free_;
    std::size_t root_{none};
};

// Plan-local coverage of consecutive positions with the same route boundaries.
// XOR identifies the remaining owner when a shared run becomes exclusive.
struct DropRelief {
    double blocks{};
    std::int64_t ordinary{};
    std::int64_t units{};
    DropRelief& operator+=(DropRelief other) {
        blocks += other.blocks;
        ordinary += other.ordinary;
        units += other.units;
        return *this;
    }
    DropRelief& operator-=(DropRelief other) {
        blocks -= other.blocks;
        ordinary -= other.ordinary;
        units -= other.units;
        return *this;
    }
};

// Borrow the committed logical tree without copying its endpoints. Physical
// relief belongs to the pressure tier and is queried only for affected runs.
class GdsDropCoverage {
public:
    using Run = GdsRouteCoverage::Value;
    void Bind(const GdsRouteCoverage& counts, std::span<const std::size_t> owners,
              const std::unordered_map<std::size_t, std::size_t>& units) {
        counts_ = counts;
        owners_ = owners;
        units_ = &units;
    }
    template <typename Count, typename Exclusive>
    void Initialize(std::size_t limit, Count count, Exclusive exclusive) const {
        counts_.Visit({0, limit}, 1, [&](auto range, auto value) {
            if (value.users == 1) exclusive(units_->at(value.owners), count(range.first, range.past_end));
        });
    }
    Run At(std::size_t position) const {
        auto value = counts_.At(position);
        if (value.users == 1) value.owners = units_->at(value.owners) + 1;
        return value;
    }
    template <typename Visit>
    void Exclusive(RecoveryInterval range, std::size_t owner, Visit visit) const {
        for (auto found : counts_.Exclusive(range, owners_[owner - 1])) visit(found.first, found.past_end);
    }
    template <typename Visit>
    void Unowned(RecoveryInterval range, Visit visit) const {
        for (auto found : counts_.Unowned(range)) visit(found.first, found.past_end);
    }
    template <typename Visit>
    void Adjust(RecoveryInterval range, std::size_t owner, int delta, Visit visit) {
        // Save the root, then publish the new count before the visitor removes
        // actual pages. Its eligibility callbacks must see the updated users.
        const auto before = counts_;
        counts_.Adjust(range, owners_[owner - 1], delta);
        before.Visit(range, delta < 0 ? 2 : 1, [&](auto changed, auto old) {
            auto after = old;
            after.users += delta;
            after.owners ^= owners_[owner - 1];
            if (old.users == 1) old.owners = units_->at(old.owners) + 1;
            if (after.users == 1) after.owners = units_->at(after.owners) + 1;
            visit(changed.first, changed.past_end, old, after);
        });
    }

private:
    GdsRouteCoverage counts_;
    std::span<const std::size_t> owners_;
    const std::unordered_map<std::size_t, std::size_t>* units_{};
};

class DropIntervals {
public:
    struct Run {
        std::int64_t users{};
        std::size_t owners{};
        DropRelief relief;
    };
    struct Endpoint {
        std::size_t position, owner;
        int delta;
    };

    template <typename Count, typename Exclusive>
    void Build(std::vector<Endpoint>& ends, std::size_t limit, Count count, Exclusive exclusive) {
        ends.push_back({0, 0, 0});
        ends.push_back({limit, 0, 0});
        SortGdsCoordinates(ends, [](const auto& e) { return e.position; });
        std::vector<Node> leaves;
        Run run{};
        for (std::size_t i = 0; i < ends.size();) {
            const auto first = ends[i].position;
            do {
                run.users += ends[i].delta;
                run.owners ^= ends[i++].owner;
            } while (i < ends.size() && ends[i].position == first);
            if (i == ends.size()) break;
            const auto end = ends[i].position;
            run.relief = count(first, end);
            leaves.push_back(Node{first, end, run, run.users});
            if (run.users == 1) exclusive(run.owners - 1, run.relief);
        }
        if (leaves.empty()) return;
        nodes_.reserve(2 * leaves.size());
        BuildTree(leaves);
    }

    // A removal from a subtree with at least three users throughout cannot
    // change anyone's exclusive relief. Propagate its count/XOR lazily.
    template <typename Count, typename Visit>
    void Adjust(RecoveryInterval range, std::size_t owner, int delta, Count count, Visit visit) {
        Walk(0, range, owner, delta, count, visit);
    }

    template <typename Visit>
    void Exclusive(RecoveryInterval range, std::size_t owner, Visit visit) {
        VisitExclusive(0, range, owner, visit);
    }

    template <typename Visit>
    void Unowned(RecoveryInterval range, Visit visit) {
        if (!nodes_.empty()) VisitUnowned(0, range, visit);
    }

    Run& At(std::size_t pos) {
        auto i = std::size_t{0};
        while (nodes_[i].left) {
            Push(i);
            const auto left = nodes_[i].left;
            i = pos < nodes_[left].end ? left : nodes_[i].right;
        }
        return nodes_[i].run;
    }

private:
    struct Node {
        std::size_t first, end;
        Run run;  // At an internal node, users and owners are deferred updates.
        std::int64_t minimum;
        std::size_t left{}, right{};
    };
    std::vector<Node> nodes_;

    std::size_t BuildTree(std::span<const Node> leaves) {
        const auto i = nodes_.size();
        nodes_.push_back(leaves.front());
        if (leaves.size() == 1) return i;
        const auto mid = leaves.size() / 2;
        const auto left = BuildTree(leaves.first(mid));
        const auto right = BuildTree(leaves.subspan(mid));
        nodes_[i] = {leaves.front().first,
                     leaves.back().end,
                     {},
                     std::min(nodes_[left].minimum, nodes_[right].minimum),
                     left,
                     right};
        return i;
    }

    void Apply(std::size_t i, std::int64_t delta, std::size_t owner) {
        auto& node = nodes_[i];
        node.minimum += delta;
        node.run.users += delta;
        node.run.owners ^= owner;
    }
    void Push(std::size_t i) {
        auto& node = nodes_[i];
        if (!node.run.users && !node.run.owners) return;
        Apply(node.left, node.run.users, node.run.owners);
        Apply(node.right, node.run.users, node.run.owners);
        node.run = {};
    }

    template <typename Visit>
    void VisitUnowned(std::size_t i, RecoveryInterval range, Visit& visit) {
        const auto& node = nodes_[i];
        if (node.minimum > 0 || range.past_end <= node.first || node.end <= range.first) return;
        if (!node.left) {
            if (node.run.users == 0) visit(std::max(range.first, node.first), std::min(range.past_end, node.end));
            return;
        }
        Push(i);
        VisitUnowned(node.left, range, visit);
        VisitUnowned(node.right, range, visit);
    }

    template <typename Visit>
    void VisitExclusive(std::size_t i, RecoveryInterval range, std::size_t owner, Visit& visit) {
        const auto& node = nodes_[i];
        if (node.minimum > 1 || range.past_end <= node.first || node.end <= range.first) return;
        if (!node.left) {
            if (node.run.users == 1 && node.run.owners == owner)
                visit(std::max(range.first, node.first), std::min(range.past_end, node.end));
            return;
        }
        Push(i);
        VisitExclusive(node.left, range, owner, visit);
        VisitExclusive(node.right, range, owner, visit);
    }

    template <typename Count, typename Visit>
    void Walk(std::size_t i, RecoveryInterval range, std::size_t owner, int delta, Count& count, Visit& visit) {
        const auto first = nodes_[i].first, end = nodes_[i].end;
        if (range.past_end <= first || end <= range.first) return;
        const bool full = range.first <= first && end <= range.past_end;
        if (full && nodes_[i].minimum > (delta < 0 ? 2 : 1)) {
            Apply(i, delta, owner);
            return;
        }
        if (!nodes_[i].left) {
            if (full) {
                visit(first, end, nodes_[i].run);
                nodes_[i].minimum = nodes_[i].run.users;
                return;
            }
            // A replacement route introduced a new endpoint. Split the old
            // run on demand; the coordinate width bounds the additional depth.
            const auto mid = first + (end - first) / 2;
            auto lhs = nodes_[i].run, rhs = lhs;
            rhs.relief = count(mid, end);
            lhs.relief -= rhs.relief;
            const auto left = nodes_.size();
            nodes_.push_back({first, mid, lhs, lhs.users});
            nodes_.push_back({mid, end, rhs, rhs.users});
            nodes_[i] = {first, end, {}, lhs.users, left, left + 1};
        }
        Push(i);
        const auto left = nodes_[i].left, right = nodes_[i].right;
        Walk(left, range, owner, delta, count, visit);
        Walk(right, range, owner, delta, count, visit);
        nodes_[i].minimum = std::min(nodes_[left].minimum, nodes_[right].minimum);
    }
};

}  // namespace tokenspeed
