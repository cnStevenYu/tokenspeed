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
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace tokenspeed {

// Stable unsigned-coordinate order. Small sets stay in cache; large sets
// take one linear pass per significant byte. Equal-key order is observable
// when a physical census is accumulated in its original floating-point order.
template <typename T, typename Key>
void SortGdsCoordinates(std::vector<T>& values, Key key) {
    static_assert(std::unsigned_integral<std::remove_cvref_t<decltype(key(std::declval<const T&>()))>>);
    if (values.size() < 2 || std::ranges::is_sorted(values, {}, key)) return;
    if (values.size() < 256) {
        std::stable_sort(values.begin(), values.end(), [&](const T& a, const T& b) { return key(a) < key(b); });
        return;
    }
    std::uint64_t differing = 0;
    const auto first = key(values.front());
    for (const auto& item : values) differing |= key(item) ^ first;
    std::vector<T> scratch(values.size());
    for (unsigned shift = 0; differing; shift += 8, differing >>= 8) {
        if (!(differing & 255)) continue;
        std::array<std::size_t, 256> offsets{};
        const auto digit = [&](const T& item) { return (key(item) >> shift) & 255; };
        for (const auto& item : values) ++offsets[digit(item)];
        std::size_t sum = 0;
        for (auto& offset : offsets) {
            auto count = offset;
            offset = sum;
            sum += count;
        }
        for (const auto& item : values) scratch[offsets[digit(item)]++] = item;
        values.swap(scratch);
    }
}

}  // namespace tokenspeed
