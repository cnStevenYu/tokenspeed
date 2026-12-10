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

#include <utility>

namespace tokenspeed {
enum class CacheChange { kChanged, kRetired };
class CacheChangeSource;

// Non-owning, persistent control-thread observation. Notifications may cancel
// observers, but callbacks must not destroy the source of a change notification.
class CacheChangeObserver {
public:
    using Callback = void (*)(void*, CacheChange) noexcept;
    CacheChangeObserver() = default;
    CacheChangeObserver(const CacheChangeObserver&) = delete;
    CacheChangeObserver& operator=(const CacheChangeObserver&) = delete;
    ~CacheChangeObserver() { Reset(); }
    void Observe(CacheChangeSource& source, Callback callback, void* context) noexcept;
    void Reset() noexcept;
    bool Observing() const noexcept { return head_ != nullptr; }

private:
    friend class CacheChangeSource;
    CacheChangeObserver** head_{nullptr};
    CacheChangeObserver* next_{nullptr};
    CacheChangeObserver* previous_{nullptr};
    Callback callback_{nullptr};
    void* context_{nullptr};
};

class CacheChangeSource {
public:
    CacheChangeSource() = default;
    CacheChangeSource(const CacheChangeSource&) = delete;
    CacheChangeSource& operator=(const CacheChangeSource&) = delete;
    ~CacheChangeSource() { Retire(); }
    void Changed() noexcept;
    void Retire() noexcept;

private:
    friend class CacheChangeObserver;
    void Link(CacheChangeObserver& observer) noexcept;
    CacheChangeObserver* observers_{nullptr};
};

inline void CacheChangeObserver::Reset() noexcept {
    if (!head_) return;
    if (previous_)
        previous_->next_ = next_;
    else
        *head_ = next_;
    if (next_) next_->previous_ = previous_;
    head_ = nullptr;
    next_ = previous_ = nullptr;
}
inline void CacheChangeSource::Link(CacheChangeObserver& observer) noexcept {
    observer.head_ = &observers_;
    observer.next_ = observers_;
    if (observers_) observers_->previous_ = &observer;
    observer.previous_ = nullptr;
    observers_ = &observer;
}
inline void CacheChangeObserver::Observe(CacheChangeSource& source, Callback callback, void* context) noexcept {
    Reset();
    callback_ = callback;
    context_ = context;
    source.Link(*this);
}
inline void CacheChangeSource::Changed() noexcept {
    auto* pending = std::exchange(observers_, nullptr);
    for (auto* observer = pending; observer; observer = observer->next_) observer->head_ = &pending;
    while (pending) {
        auto* observer = pending;
        const auto callback = observer->callback_;
        void* context = observer->context_;
        observer->Reset();
        Link(*observer);
        callback(context, CacheChange::kChanged);
    }
}
inline void CacheChangeSource::Retire() noexcept {
    while (observers_) {
        auto* observer = observers_;
        const auto callback = observer->callback_;
        void* context = observer->context_;
        observer->Reset();
        callback(context, CacheChange::kRetired);
    }
}

// Bool-compatible session state; existing assignments notify only actual changes.
class CacheSessionDemotion {
public:
    CacheSessionDemotion() = default;
    CacheSessionDemotion(bool value) : value_{value} {}
    CacheSessionDemotion(const CacheSessionDemotion& other) : value_{other.value_} {}
    CacheSessionDemotion& operator=(const CacheSessionDemotion& other) noexcept { return *this = other.value_; }
    CacheSessionDemotion& operator=(bool value) noexcept {
        if (value_ != value) {
            value_ = value;
            changes_.Changed();
        }
        return *this;
    }
    operator bool() const noexcept { return value_; }
    void Observe(CacheChangeObserver& observer, CacheChangeObserver::Callback callback, void* context) noexcept {
        observer.Observe(changes_, callback, context);
    }

private:
    bool value_{false};
    CacheChangeSource changes_;
};
}  // namespace tokenspeed
