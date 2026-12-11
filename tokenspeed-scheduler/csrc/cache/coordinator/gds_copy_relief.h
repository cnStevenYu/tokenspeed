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
#include <deque>
#include <memory>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "cache/coordinator/gds_drop_index.h"

namespace tokenspeed {
// One sorted base for the Host copies already reserved by a plan. Subsequent
// reservations and cancellations update only sparse Fenwick ancestors.
class GdsCopyRelief {
public:
    struct Entry {
        std::size_t position;
        double blocks;
        std::int64_t units{};
    };
    GdsCopyRelief(std::size_t limit, std::vector<Entry> entries) : limit_{limit}, entries_{std::move(entries)} {
        FatalCheck(limit < (std::uint64_t{1} << 63), "copy relief coordinates fit the sparse index");
        std::ranges::sort(entries_, {}, &Entry::position);
        prefix_.reserve(entries_.size() + 1);
        prefix_.push_back(0);
        units_.push_back(0);
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            const auto& entry = entries_[i];
            FatalCheck(entry.position < limit_ && std::isfinite(entry.blocks) && entry.blocks > 0,
                       "a reserved Host copy has a positive LCM weight and a layout position");
            FatalCheck(i == 0 || entries_[i - 1].position != entry.position, "reserved copies have unique positions");
            prefix_.push_back(prefix_.back() + entry.blocks);
            units_.push_back(units_.back() + entry.units);
        }
    }
    void Adjust(std::size_t position, double blocks, int delta) { Adjust(position, blocks, delta, 0); }
    void Adjust(std::size_t position, double blocks, int delta, std::int64_t units) {
        FatalCheck(position < limit_ && std::isfinite(blocks) && blocks > 0 && (delta == 1 || delta == -1),
                   "a copy change names one weighted layout position");
        for (auto i = position + 1;;) {
            const auto page = i / page_size;
            if (page >= changes_.size()) changes_.resize(page + 1);
            if (!changes_[page]) changes_[page] = std::make_unique<Page>();
            auto& value = (*changes_[page])[i % page_size];
            value.blocks += blocks * delta;
            value.units += units * delta;
            value.ordinary += delta;
            const auto step = i & (~i + 1);
            if (step > limit_ - i) break;
            i += step;
        }
    }
    DropRelief Query(std::size_t first, std::size_t end) const {
        FatalCheck(first <= end && end <= limit_, "a copy relief query stays inside its layout");
        const auto begin = std::lower_bound(entries_.begin(), entries_.end(), first,
                                            [](const Entry& entry, auto p) { return entry.position < p; });
        const auto past =
            std::lower_bound(begin, entries_.end(), end, [](const Entry& entry, auto p) { return entry.position < p; });
        auto value = Changes(end);
        value -= Changes(first);
        value.blocks += prefix_[past - entries_.begin()] - prefix_[begin - entries_.begin()];
        value.units += units_[past - entries_.begin()] - units_[begin - entries_.begin()];
        value.ordinary += static_cast<std::int64_t>(past - begin);
        FatalCheck(value.ordinary >= 0, "copy reservations and cancellations remain balanced");
        // Empty ranges have no weight even after non-binary additions and cancellations.
        if (value.ordinary == 0) {
            value.blocks = 0;
            value.units = 0;
        }
        return value;
    }

private:
    DropRelief Changes(std::size_t end) const {
        DropRelief result;
        for (auto i = end; i != 0; i &= i - 1) {
            const auto page = i / page_size;
            if (page < changes_.size() && changes_[page]) result += (*changes_[page])[i % page_size];
        }
        return result;
    }
    std::size_t limit_;
    std::vector<Entry> entries_;
    std::vector<double> prefix_;
    std::vector<std::int64_t> units_;
    static constexpr std::size_t page_size = 64;
    using Page = std::array<DropRelief, page_size>;
    std::deque<std::unique_ptr<Page>> changes_;
};
}  // namespace tokenspeed
