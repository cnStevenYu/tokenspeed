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
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>
#include "cache/coordinator/recovery_interval.h"
#include "utils.h"

namespace tokenspeed {
// Presence bits are Device, physical Host, Disk, and a guaranteed Host promise.
// A projection can clear physical Host without clearing its promise.
struct GdsSourceTransform {
    std::uint8_t remove{}, add{};
    int lower{-1};
    std::uint8_t Apply(std::uint8_t mask) const {
        auto removed = remove;
        if (lower >= 0 && static_cast<int>((mask & 14) != 0) != lower) removed &= ~std::uint8_t{1};
        return static_cast<std::uint8_t>((mask & ~removed) | add);
    }
};
struct GdsSourceSummary {
    std::array<std::int64_t, 16> counts{};
    std::uint64_t revision{};
    GdsSourceSummary& operator+=(const GdsSourceSummary& other) {
        for (std::size_t i = 0; i < counts.size(); ++i) counts[i] += other.counts[i];
        revision = std::max(revision, other.revision);
        return *this;
    }
    std::int64_t Present(std::uint8_t bit) const {
        std::int64_t result = 0;
        for (std::size_t i = 0; i < counts.size(); ++i)
            if (i & bit) result += counts[i];
        return result;
    }
    GdsSourceSummary Project(GdsSourceTransform change) const {
        GdsSourceSummary result;
        result.revision = revision;
        for (std::uint8_t mask = 0; mask < 16; ++mask) result.counts[change.Apply(mask)] += counts[mask];
        return result;
    }
};
class GdsSourceProjection {
public:
    virtual ~GdsSourceProjection() = default;
    // nullopt means the interval crosses a boundary or qualification differs.
    virtual std::optional<GdsSourceSummary> Project(RecoveryInterval range, const GdsSourceSummary& sources) const {
        if (const auto change = Uniform(range, sources)) return sources.Project(*change);
        return std::nullopt;
    }
    virtual void Remember(RecoveryInterval, const GdsSourceSummary&, const GdsSourceSummary&) const {}
    virtual std::optional<GdsSourceTransform> Uniform(RecoveryInterval range,
                                                      const GdsSourceSummary& sources) const = 0;
};
class GdsSourceIndex {
    struct Node;
    using Root = std::shared_ptr<const Node>;
    struct Node {
        Root left, right;
        GdsSourceSummary value;
        std::uint8_t mask;
    };

public:
    struct Update {
        std::size_t position;
        std::uint8_t mask;
    };
    using Filter = std::function<std::optional<bool>(RecoveryInterval, const GdsSourceSummary&)>;
    void Extend(std::size_t limit) {
        FatalCheck(limit <= (std::uint64_t{1} << 62), "source tree widths fit int64");
        while (limit > width_) {
            root_ = Merge(root_, {}, width_);
            width_ *= 2;
        }
        limit_ = std::max(limit_, limit);
    }
    void Set(std::vector<Update> updates, std::uint64_t revision) {
        if (updates.empty()) return;
        const auto before = [](auto a, auto b) { return a.position < b.position; };
        if (!std::is_sorted(updates.begin(), updates.end(), before))
            std::stable_sort(updates.begin(), updates.end(), before);
        std::size_t used = 0;
        for (auto update : updates) {
            FatalCheck(update.position < limit_ && update.mask < 16, "a source update names a valid leaf");
            if (used && updates[used - 1].position == update.position)
                updates[used - 1] = update;
            else
                updates[used++] = update;
        }
        updates.resize(used);
        root_ = Set(root_, 0, width_, updates, revision);
    }
    GdsSourceSummary Query(RecoveryInterval range, const GdsSourceProjection* projection) const {
        FatalCheck(range.first <= range.past_end && range.past_end <= limit_, "source query stays in its layout");
        return Query(root_, 0, width_, range, projection, nullptr);
    }
    GdsSourceSummary Select(RecoveryInterval range, const Filter& filter) const {
        FatalCheck(range.first <= range.past_end && range.past_end <= limit_, "source selection stays in its layout");
        return Query(root_, 0, width_, range, nullptr, &filter);
    }
    // Ordered, short-circuit traversal is used only for real cut output.
    bool VisitSelected(RecoveryInterval range, const Filter& filter, bool reverse,
                       const std::function<bool(RecoveryInterval)>& visit) const {
        FatalCheck(range.first <= range.past_end && range.past_end <= limit_, "source traversal stays in its layout");
        return VisitSelected(root_, 0, width_, range, filter, reverse, visit);
    }
    std::uint64_t Revision() const { return root_ ? root_->value.revision : 0; }
    std::uint64_t Revision(RecoveryInterval range) const {
        FatalCheck(range.first <= range.past_end && range.past_end <= limit_, "source revision stays in its layout");
        return Revision(root_, 0, width_, range);
    }
    std::size_t Size() const { return limit_; }

private:
    static Root Uniform(std::uint8_t mask, std::uint64_t width, std::uint64_t revision) {
        if (mask == 0 && revision == 0) return {};
        GdsSourceSummary value;
        value.counts[mask] = width;
        value.revision = revision;
        return std::make_shared<Node>(Node{{}, {}, value, mask});
    }
    static GdsSourceSummary Value(const Root& node, std::uint64_t width) {
        if (node && node->mask == 255) return node->value;
        GdsSourceSummary value;
        value.counts[node ? node->mask : 0] = width;
        value.revision = node ? node->value.revision : 0;
        return value;
    }
    static Root Merge(Root left, Root right, std::uint64_t half) {
        const auto a = left ? left->mask : 0, b = right ? right->mask : 0;
        const auto ar = left ? left->value.revision : 0, br = right ? right->value.revision : 0;
        if (a != 255 && a == b && ar == br) return Uniform(a, half * 2, ar);
        auto value = Value(left, half);
        value += Value(right, half);
        return std::make_shared<Node>(Node{std::move(left), std::move(right), value, 255});
    }
    static Root Child(const Root& node, bool right, std::uint64_t half) {
        if (!node) return {};
        return node->mask == 255 ? (right ? node->right : node->left) : Uniform(node->mask, half, node->value.revision);
    }
    static const Root& ReadChild(const Root& node, bool right) {
        return node && node->mask == 255 ? (right ? node->right : node->left) : node;
    }
    static Root Set(const Root& node, std::uint64_t first, std::uint64_t width, std::span<const Update> updates,
                    std::uint64_t revision) {
        if (updates.empty()) return node;
        if (updates.size() == width && updates.front().position == first &&
            updates.back().position + 1 == first + width &&
            std::ranges::all_of(updates, [&](const auto& value) { return value.mask == updates.front().mask; })) {
            const auto mask = updates.front().mask;
            if (Value(node, width).counts[mask] == static_cast<std::int64_t>(width)) return node;
            return Uniform(mask, width, revision);
        }
        if (width == 1) {
            const auto mask = node ? node->mask : 0;
            return mask == updates[0].mask ? node : Uniform(updates[0].mask, 1, revision);
        }
        const auto half = width / 2;
        const auto middle = std::lower_bound(updates.begin(), updates.end(), first + half,
                                             [](auto update, auto at) { return update.position < at; });
        const auto n = static_cast<std::size_t>(middle - updates.begin());
        return Merge(Set(Child(node, false, half), first, half, updates.first(n), revision),
                     Set(Child(node, true, half), first + half, half, updates.subspan(n), revision), half);
    }
    static GdsSourceSummary Query(const Root& node, std::uint64_t first, std::uint64_t width, RecoveryInterval range,
                                  const GdsSourceProjection* projection, const Filter* filter) {
        if (range.past_end <= first || first + width <= range.first) return {};
        if (range.first <= first && first + width <= range.past_end) {
            const auto value = Value(node, width);
            const RecoveryInterval here{first, first + width};
            if (filter) {
                if (const auto selected = (*filter)(here, value)) return *selected ? value : GdsSourceSummary{};
            } else if (projection) {
                if (const auto projected = projection->Project(here, value)) return *projected;
            } else
                return value;
            FatalCheck(width > 1, "a source leaf has a definite projection and selection");
        }
        const auto half = width / 2;
        auto result = Query(ReadChild(node, false), first, half, range, projection, filter);
        result += Query(ReadChild(node, true), first + half, half, range, projection, filter);
        if (projection && range.first <= first && first + width <= range.past_end)
            projection->Remember({first, first + width}, Value(node, width), result);
        return result;
    }
    static std::uint64_t Revision(const Root& node, std::uint64_t first, std::uint64_t width, RecoveryInterval range) {
        if (!node || range.past_end <= first || first + width <= range.first) return 0;
        if (node->mask != 255 || (range.first <= first && first + width <= range.past_end)) return node->value.revision;
        const auto half = width / 2;
        return std::max(Revision(node->left, first, half, range), Revision(node->right, first + half, half, range));
    }
    static bool VisitSelected(const Root& node, std::uint64_t first, std::uint64_t width, RecoveryInterval range,
                              const Filter& filter, bool reverse, const std::function<bool(RecoveryInterval)>& visit) {
        if (range.past_end <= first || first + width <= range.first) return true;
        if (range.first <= first && first + width <= range.past_end) {
            const RecoveryInterval here{first, first + width};
            if (const auto selected = filter(here, Value(node, width))) return !*selected || visit(here);
            FatalCheck(width > 1, "a source leaf has a definite selection");
        }
        const auto half = width / 2;
        const auto side = [&](bool right) {
            return VisitSelected(ReadChild(node, right), first + (right ? half : 0), half, range, filter, reverse,
                                 visit);
        };
        return side(reverse) && side(!reverse);
    }
    std::size_t limit_{};
    std::uint64_t width_{1};
    Root root_;
};
}  // namespace tokenspeed
