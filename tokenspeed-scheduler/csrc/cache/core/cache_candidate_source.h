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

#include <memory>

#include "cache/core/cache_block_ref.h"
#include "cache/core/cache_change_observer.h"
#include "cache/core/cache_types.h"

namespace tokenspeed {
class SessionCacheTag;
struct CacheCandidateSnapshot {
    const CacheKey* key;
    const CacheBlockRef* block;
    std::weak_ptr<SessionCacheTag> session;
    std::uint64_t last_access_epoch;
    std::int32_t logical_block_index;
    CacheBoundaryKind boundary_kind;
    bool was_acquired;
    bool demoted;
    bool ordered;
};

// The prefix entry owns this source. Borrowers get metadata and lifetime
// notifications without acquiring a CacheBlockRef or retaining the entry.
class CacheCandidateSource {
public:
    using Read = CacheCandidateSnapshot (*)(const void*);
    CacheCandidateSource(const void* context, Read read) : context_{context}, read_{read} {}
    CacheCandidateSnapshot Snapshot() const { return read_(context_); }
    void Observe(CacheChangeObserver& observer, CacheChangeObserver::Callback callback, void* context) const {
        observer.Observe(changes_, callback, context);
    }
    void Changed() noexcept { changes_.Changed(); }

private:
    const void* context_;
    Read read_;
    mutable CacheChangeSource changes_;
};
}  // namespace tokenspeed
