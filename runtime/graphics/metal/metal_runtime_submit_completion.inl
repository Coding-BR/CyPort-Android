// metal_runtime.cpp, part: GPU completion tracking.
// The completion thread, lifetime of +0 objects, fg_eco, MTLSharedEvent listeners and order checks,
// completion / scheduled handlers, waitUntilCompleted.
// Included by metal_runtime.cpp inside its anonymous namespace, at this point of the file: one translation unit,
// so everything above in metal_runtime.cpp and its earlier parts is visible here (docs/runtime-audit.md,
// phase 5: split without changing the compiled code).

// --- GPU completion tracking ------------------------------------------------------------------------
// The engine learns about GPU progress only through Metal: MTLCommandBuffer completion / scheduled
// handlers, -status, -waitUntilCompleted, GPUStartTime/GPUEndTime, and MTLSharedEvent values signalled by
// encodeSignalEvent:value: (+ notifyListener:atValue:block:). One thread waits on the submission fences
// in submission order; when a fence signals it marks the command buffer completed, applies its event
// signals, fires the event listeners that became ready and runs the completion handlers (Metal also runs
// them on an internal thread). Earlier builds ran none of this: handlers were dropped, events were set at
// encode time (before the GPU work) and waitUntilCompleted returned immediately.
struct GuestBlockLiteral {
    void* isa;
    int flags;
    int reserved;
    void* invoke;
    void* descriptor;
};
// Balances darwin_Block_copy (refcounted heap blocks, Apple Block ABI).
void release_guest_block(void* raw) { darwin_Block_release(raw); }

int64_t mono_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct EventSignal {
    std::atomic<uint64_t>* value = nullptr;  // MTLSharedEvent signaled_value
    void* event = nullptr;
    uint64_t target = 0;
};
struct EventWait {
    const void* event = nullptr;
    std::atomic<uint64_t>* value = nullptr;  // MTLSharedEvent signaled_value (the CPU side of the event)
    uint64_t target = 0;
};
// Present gate (0.1.242): the encodeWaitForEvent:value: waits of a presenting command buffer that nothing committed
// before it satisfies (ev_order::on_commit), i.e. values the CPU (setSignaledValue:) or a later command buffer sets.
// Metal's GPU stops at such a wait, so the drawable is shown only once the value is reached; here the GPU work runs in
// queue order anyway and only the present is held (present_gate below). The game's FSR 3 frame generation paces its
// presents this way: its pacing thread (0x103a96a3c) sets one event at once for the generated frame and another about
// half a game frame later for the real one (kevent64 EVFILT_TIMER, absolute mach time); without the hold both reached
// the display back to back (log 003213: values set 3-28 ms after the GPU had finished the waiting command buffer).
struct PresentGate {
    static constexpr uint32_t kMax = 4;
    uint32_t n = 0;
    void* event[kMax]{};                       // retained while the gate is held (present_gate::retain / release)
    std::atomic<uint64_t>* value[kMax]{};      // the event's signaled_value
    uint64_t target[kMax]{};
};
struct CbSyncInfo {
    std::vector<void*> completed_handlers;  // heap block copies: void (^)(id<MTLCommandBuffer>)
    std::vector<void*> scheduled_handlers;
    std::vector<EventSignal> signals;
    std::vector<EventWait> waits;  // encodeWaitForEvent:value: (ev_order diagnostics, present gate)
    PresentGate gate;              // filled at commit (ev_order::on_commit) for a presenting buffer, unretained
    std::vector<CypCAMetalDrawable*> presented;  // retained; their presented handlers fire on completion
    std::vector<objc::ObjcObject*> keep;         // retained until the command buffer completed (adopt_cb_transient)
};
std::mutex g_cbsync_mtx;
std::unordered_map<const void*, CbSyncInfo> g_cbsync;  // per command buffer until commit
std::unordered_map<const void*, std::vector<void*>> g_drawable_presented;  // drawable -> void (^)(id<MTLDrawable>)
std::atomic<uint64_t> g_stat_presented_handlers{0};

// --- Lifetime of the objects Metal hands out at +0 --------------------------------------------------------------
// -commandBuffer, the *CommandEncoder methods and -nextDrawable return autoreleased objects: the caller's
// autorelease pool owns the reference (the game's Metal backend brackets its work with NSAutoreleasePool objects),
// and Metal itself keeps a command buffer's encoders alive until the buffer completes. Until 0.1.95 there were no
// pools, so every one of these objects (a render encoder is ~3.8 KiB) stayed for ever.
// Now: the creation reference goes to the caller's pool, and for encoders the command buffer holds a second one
// until the GPU finished it. An encoder therefore outlives every use the runtime makes of it (recording, the
// parallel encoder's list of sub-encoders, pointer comparisons such as raster_owner), whatever the game's pools do.
void* adopt_cb_transient(CypMTLCommandBuffer* cb, objc::ObjcObject* obj, bool returned_to_game = true) {
    if (!obj) return nullptr;
    if (cb && !cb->committed) {
        if (returned_to_game) objc::retain_object(obj);  // internal objects pass their creation reference instead
        // R10: the first kKeepInline objects in the command buffer itself (a slot claimed atomically: parallel
        // sub-encoders are created from several threads), the rest (and all with legacy_record_paths) in g_cbsync.
        if (!legacy_record_paths()) {
            const uint32_t slot = cb->keep_n.fetch_add(1, std::memory_order_relaxed);
            if (slot < CypMTLCommandBuffer::kKeepInline) {
                cb->keep_inline[slot] = obj;
                return returned_to_game ? objc::autorelease_object(obj) : obj;
            }
        }
        std::lock_guard lock(g_cbsync_mtx);
        g_cbsync[cb].keep.push_back(obj);
    }
    return returned_to_game ? objc::autorelease_object(obj) : obj;
}

void release_guest_block(void* raw);

// A command buffer that dies without having been committed: drop what was queued for its completion, so that a
// later command buffer at the same address does not inherit it. (A committed one has handed it to the completion
// thread already.)
void cmd_buffer_dtor(objc::ObjcObject* o) {
    // Phase 2 item 4 state kept in the object itself (all empty for a command buffer that completed: commit dropped its
    // args ring references, trace_submit took its trace, the completion thread released its inline keeps).
    auto* cb = static_cast<CypMTLCommandBuffer*>(o);
    args_release_refs(cb);
    (void)take_cb_trace(cb);
    const uint32_t kept = std::min(cb->keep_n.exchange(0, std::memory_order_acq_rel), CypMTLCommandBuffer::kKeepInline);
    for (uint32_t i = 0; i < kept; ++i) {
        if (objc::ObjcObject* k = cb->keep_inline[i]) {
            cb->keep_inline[i] = nullptr;
            objc::release_object(k);
        }
    }
    CbSyncInfo info;
    {
        std::lock_guard lock(g_cbsync_mtx);
        auto it = g_cbsync.find(o);
        if (it == g_cbsync.end()) return;
        info = std::move(it->second);
        g_cbsync.erase(it);
    }
    for (void* h : info.completed_handlers) release_guest_block(h);
    for (void* h : info.scheduled_handlers) release_guest_block(h);
    for (CypCAMetalDrawable* d : info.presented) objc::release_object(d);
    for (objc::ObjcObject* k : info.keep) objc::release_object(k);
}

void drawable_dtor(objc::ObjcObject* o) {
    std::vector<void*> handlers;
    {
        std::lock_guard lock(g_cbsync_mtx);
        auto it = g_drawable_presented.find(o);
        if (it == g_drawable_presented.end()) return;
        handlers = std::move(it->second);
        g_drawable_presented.erase(it);
    }
    for (void* h : handlers) release_guest_block(h);
}

struct PendingCompletion {
    uint64_t seq = 0;
    VkFence fence = VK_NULL_HANDLE;
    CypMTLCommandBuffer* cb = nullptr;  // retained until the handlers ran
    CbSyncInfo sync;
};
std::mutex g_cq_mtx;
std::condition_variable g_cq_cv;    // new work for the completion thread
std::condition_variable g_done_cv;  // g_completed_seq advanced
std::deque<PendingCompletion> g_cq;
std::atomic<uint64_t> g_completed_seq{0};
// When each of the last kDoneTimes submissions finished on the GPU (mono_now_ns on the completion thread), for
// gpu_done_ns: the pacer reaches a frame later than that when it held the previous one.
struct DoneTime {
    std::atomic<uint64_t> seq{0};
    std::atomic<int64_t> ns{0};
};
constexpr uint64_t kDoneTimes = 512;
DoneTime g_done_times[kDoneTimes];
// The time submission `seq` finished, 0 = not finished or too long ago.
int64_t gpu_done_ns(uint64_t seq) {
    const DoneTime& d = g_done_times[seq % kDoneTimes];
    if (d.seq.load(std::memory_order_acquire) != seq) return 0;
    return d.ns.load(std::memory_order_relaxed);
}
uint64_t g_next_submit_seq CYP_GUARDED_BY(g_submit_mtx) = 0;  // assigned in cb_commit
bool g_cq_thread_started = false;

// Statistics for the periodic "GPU sync" log line.
std::atomic<uint64_t> g_stat_handlers{0}, g_stat_sched_handlers{0}, g_stat_listeners{0}, g_stat_signals{0};
std::atomic<uint64_t> g_stat_wait_completed{0}, g_stat_wait_completed_ns{0};
std::atomic<uint64_t> g_stat_gpu_busy_ns{0}, g_stat_cmdbufs_done{0}, g_stat_max_latency_ns{0};

// Battery saver of the game's frame generation (MetalDebugOptions::mtlfx_fg_eco, the word "eco" in the marker file).
// 0.1.166 (log 084144) held the game back by accident - GPU busy 51-76% instead of 99%, about 20 game fps and 40 shown
// - and the user found it looked like the game without frame generation while the phone did much less work. A fixed
// frame limit cannot do that on a phone: the same scene runs 30 fps cool, 20 after five minutes, 16 when hot. So the
// limit follows the measured GPU load: game frames are 2k display refreshes apart (every shown frame k refreshes, even
// on screen), one level slower when the GPU stays busier than kHigh (it got slower: heat), one level faster when the
// load at the faster level would still stay below kUp (it cooled down, or the scene got lighter).
namespace fg_eco {
constexpr double kHigh = 0.85;
constexpr double kUp = 0.75;
constexpr int kDownWindows = 2;  // seconds above kHigh before slowing down
constexpr int kUpWindows = 4;    // seconds of room before speeding up
constexpr int64_t kWindowNs = 1'000'000'000;
std::mutex g_mtx;
int g_k = 0;  // display refreshes per shown frame, 0 = not started yet
int64_t g_vsync = 0;  // the refresh interval g_k counts in (the display switches its rate while the game runs)
int64_t g_win_start = 0;
uint64_t g_win_busy = 0;
int g_high = 0, g_low = 0;

int64_t game_period_ns(int64_t now) {
    if (!g_on.load(std::memory_order_relaxed)) return 0;
    const int64_t vsync = framegen::display_period_ns();
    if (vsync < 2'000'000 || vsync > 42'000'000) return 0;
    // Shown frames: at most ~60 per second, at least ~30 (fewer look worse than the game without frame generation).
    const int k_min = std::max<int>(1, static_cast<int>((16'000'000 + vsync - 1) / vsync));
    const int k_max = std::max<int>(k_min, static_cast<int>(34'000'000 / vsync));
    auto fps = [&](int k, int per) { return 1e9 / static_cast<double>(per * k * vsync); };
    std::lock_guard lk(g_mtx);
    const uint64_t busy = g_stat_gpu_busy_ns.load(std::memory_order_relaxed);
    if (g_k != 0 && g_vsync != vsync) {
        // Another display rate: the level that keeps the shown-frame interval nearest to what it was (k counts
        // refreshes: 3 at 120 Hz would be 50 ms at 60 Hz).
        const int nk = std::clamp<int>(static_cast<int>((g_k * g_vsync + vsync / 2) / vsync), k_min, k_max);
        CYP_LOGI(kTag, "FG battery saver: display refresh %.2f -> %.2f ms, every %d -> %d refreshes (%.1f game fps, "
                 "levels %d-%d)", static_cast<double>(g_vsync) / 1e6, static_cast<double>(vsync) / 1e6, g_k, nk,
                 fps(nk, 2), k_min, k_max);
        g_k = nk;
        g_high = g_low = 0;
    }
    g_vsync = vsync;
    if (g_k == 0 || now - g_win_start > 4 * kWindowNs) {
        // Frame generation starts (again): the level of the last session (the phone's heat), the middle one at first.
        if (g_k == 0) {
            g_k = std::min(k_min + 1, k_max);
            CYP_LOGI(kTag, "FG battery saver: starts at %.1f game fps (%.1f shown, every %d refreshes of %.2f ms); "
                     "levels %d-%d refreshes, slower above %.0f%% GPU busy, faster when the next level would stay below "
                     "%.0f%%", fps(g_k, 2), fps(g_k, 1), g_k, static_cast<double>(vsync) / 1e6, k_min, k_max,
                     kHigh * 100.0, kUp * 100.0);
        }
        g_win_start = now;
        g_win_busy = busy;
        g_high = g_low = 0;
        return 2 * g_k * vsync;
    }
    if (now - g_win_start >= kWindowNs) {
        const double b = static_cast<double>(busy - g_win_busy) / static_cast<double>(now - g_win_start);
        g_win_start = now;
        g_win_busy = busy;
        // GPU work per game frame stays about the same, so the load scales with the frame rate.
        const double b_up = g_k > k_min ? b * g_k / (g_k - 1) : 1e9;
        g_high = b > kHigh ? g_high + 1 : 0;
        g_low = b_up < kUp ? g_low + 1 : 0;
        int nk = g_k;
        if (g_high >= kDownWindows && g_k < k_max) {
            nk = g_k + 1;
        } else if (g_low >= kUpWindows) {
            nk = g_k - 1;
        }
        if (nk != g_k) {
            CYP_LOGI(kTag, "FG battery saver: %.1f -> %.1f game fps (%.1f shown, every %d refreshes); GPU busy %.0f%% "
                     "over the last second", fps(g_k, 2), fps(nk, 2), fps(nk, 1), nk, b * 100.0);
            g_k = nk;
            g_high = g_low = 0;
        }
    }
    return 2 * g_k * vsync;
}
}  // namespace fg_eco
// Heavy compute dispatches split the VkCommandBuffer (split_cmd_buf_after_heavy_compute_locked) only while command
// buffers actually come close to the per-IB hangcheck: every split costs a vkQueueSubmit and a full barrier, and
// splitting after every >= 1024-group dispatch made ~43 of the ~48 submissions per frame (log 125910), while the
// longest command buffer ran 79 ms.
//   * Armed when a command buffer that holds such a dispatch took longer than kSplitHeavyComputeAfterNs from its
//     last vkQueueSubmit (or the end of the command buffer before it) to its fence. Up to 0.1.117 the clock started
//     at the top of commit and any command buffer armed it: log 232928 armed on the loading screen (1192 ms, with
//     the GPU 8 % busy in the window before and pipelines compiling), and the splitting stayed on for the session.
//   * Disarmed after kSplitHeavyComputeIdleNs without a command buffer with heavy dispatches above
//     kSplitHeavyComputeKeepNs (all its chunks together: the fence is on the last one). A second arming stays for
//     the rest of the run: the load that needs the splitting has then shown that it comes back.
constexpr uint32_t kHeavyDispatchGroups = 1024;
constexpr int64_t kSplitHeavyComputeAfterNs = 1'000'000'000;
constexpr int64_t kSplitHeavyComputeKeepNs = 250'000'000;
constexpr int64_t kSplitHeavyComputeIdleNs = 20'000'000'000;
std::atomic<bool> g_split_heavy_compute{false};

// Completion thread only. `ran_ns`: from the command buffer's last vkQueueSubmit (or the previous completion) to its
// fence; `done_ns`: when the fence signalled.
void split_heavy_compute_update(const CypMTLCommandBuffer* cb, int64_t ran_ns, int64_t done_ns) {
    static int64_t s_last_long_ns = 0;
    static uint32_t s_armings = 0, s_other_logs = 0;
    const bool heavy = cb->heavy_dispatches != 0;
    if (heavy && ran_ns > kSplitHeavyComputeKeepNs) s_last_long_ns = done_ns;
    if (!g_split_heavy_compute.load(std::memory_order_relaxed)) {
        if (ran_ns <= kSplitHeavyComputeAfterNs) return;
        const double commit_ms = static_cast<double>(std::max<int64_t>(0, cb->queued_ns - cb->submit_ns)) * 1e-6;
        const int compiling = g_pipeline_compile_depth.load(std::memory_order_relaxed);
        if (!heavy) {
            // Splitting after heavy dispatches cannot shorten this one: name it instead of arming.
            if (s_other_logs++ < 8) {
                CYP_LOGW(kTag, "Command buffer #%llu took %.0f ms from its submit to its fence without a compute dispatch "
                         "of >= %u groups (commit to submit %.0f ms, swapchain passes %u, pipeline compiles running "
                         "now: %d): heavy-compute splitting stays off",
                         static_cast<unsigned long long>(cb->submit_seq), static_cast<double>(ran_ns) * 1e-6,
                         kHeavyDispatchGroups, commit_ms, cb->swap_passes, compiling);
            }
            return;
        }
        g_split_heavy_compute.store(true, std::memory_order_relaxed);
        ++s_armings;
        CYP_LOGW(kTag, "A command buffer ran %.0f ms on the GPU (kgsl hangcheck ~2 s per IB): heavy compute "
                 "dispatches (>= %u groups) now end their VkCommandBuffer (separate submissions). Command buffer "
                 "#%llu: %u heavy dispatches, commit to submit %.0f ms, swapchain passes %u, pipeline compiles "
                 "running now: %d; arming %u (%s)",
                 static_cast<double>(ran_ns) * 1e-6, kHeavyDispatchGroups,
                 static_cast<unsigned long long>(cb->submit_seq), cb->heavy_dispatches, commit_ms, cb->swap_passes,
                 compiling, s_armings,
                 s_armings < 2 ? "ends after 20 s without a command buffer above 250 ms" : "stays for this run");
        return;
    }
    if (s_armings < 2 && done_ns - s_last_long_ns > kSplitHeavyComputeIdleNs) {
        g_split_heavy_compute.store(false, std::memory_order_relaxed);
        CYP_LOGI(kTag, "No command buffer with heavy compute dispatches above %lld ms for %lld s: heavy compute "
                 "dispatches share their VkCommandBuffer again",
                 static_cast<long long>(kSplitHeavyComputeKeepNs / 1'000'000),
                 static_cast<long long>(kSplitHeavyComputeIdleNs / 1'000'000'000));
    }
}
// MetalFX scaler encodes (temporal / spatial): shows in the pacing log whether the game upscales through MetalFX
// (0 while another upscaler such as FSR, or none, is active).
std::atomic<uint64_t> g_stat_mtlfx_temporal{0}, g_stat_mtlfx_spatial{0};
// MetalFX frame interpolation (metal_runtime_mtlfx.inl): encodes, generated frames written, interpolators created.
std::atomic<uint64_t> g_stat_mtlfx_interp{0}, g_stat_mtlfx_interp_copied{0}, g_stat_mtlfx_interp_created{0},
    g_stat_mtlfx_interp_warped{0};
std::atomic<uint64_t> g_stat_samplers_unique{0}, g_stat_samplers_reused{0};
std::atomic<uint64_t> g_stat_gpu_errors{0};
// R6: a vkQueueSubmit of a command buffer failed (its completion is then queued without a fence, so the completion
// thread passes its number without a wait). Set before that completion is queued.
std::atomic<bool> g_submit_failed{false};
// Whether fences whose submission number the completion thread has passed must still be polled (vkGetFenceStatus):
// after any failed wait (g_stat_gpu_errors, counted before g_completed_seq moves) or failed submission, and with
// legacy_record_paths. Callers load g_completed_seq (acquire) first and this afterwards, so a failure behind a number
// they saw passed is visible here.
bool fence_polls_needed() {
    return legacy_record_paths() || g_submit_failed.load(std::memory_order_acquire) ||
           g_stat_gpu_errors.load(std::memory_order_acquire) != 0;
}

struct EventListener {
    uint64_t value = 0;
    void* block = nullptr;  // void (^)(id<MTLSharedEvent>, uint64_t)
};
std::mutex g_ev_mtx;
std::condition_variable g_ev_cv;  // any MTLSharedEvent value changed
std::unordered_map<const void*, std::vector<EventListener>> g_ev_listeners;

void fire_event_listeners(void* ev, std::atomic<uint64_t>* value) {
    if (!ev || !value) return;
    std::vector<EventListener> ready;
    {
        std::lock_guard lock(g_ev_mtx);
        auto it = g_ev_listeners.find(ev);
        if (it == g_ev_listeners.end()) return;
        const uint64_t now = value->load(std::memory_order_acquire);
        auto& v = it->second;
        for (size_t i = 0; i < v.size();) {
            if (v[i].value <= now) {
                ready.push_back(v[i]);
                v.erase(v.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
        if (v.empty()) g_ev_listeners.erase(it);
    }
    for (const auto& l : ready) {
        auto* b = static_cast<GuestBlockLiteral*>(l.block);
        if (b && b->invoke) {
            reinterpret_cast<void (*)(void*, void*, uint64_t)>(b->invoke)(b, ev, l.value);
        }
        release_guest_block(l.block);
        g_stat_listeners.fetch_add(1, std::memory_order_relaxed);
    }
}

void set_shared_event_value(void* ev, std::atomic<uint64_t>* value, uint64_t v) {
    if (!value) return;
    {
        std::lock_guard lock(g_ev_mtx);
        value->store(v, std::memory_order_release);
    }
    g_ev_cv.notify_all();
    fire_event_listeners(ev, value);
}

void add_event_listener(void* ev, std::atomic<uint64_t>* value, uint64_t at, void* block) {
    if (!ev || !value || !block) return;
    void* copy = darwin_Block_copy(block);
    {
        std::lock_guard lock(g_ev_mtx);
        g_ev_listeners[ev].push_back({at, copy});
    }
    // Already reached: Metal notifies right away.
    fire_event_listeners(ev, value);
}

bool wait_shared_event(std::atomic<uint64_t>* value, uint64_t v, uint64_t timeout_ms) {
    if (!value) return false;
    std::unique_lock lock(g_ev_mtx);
    return g_ev_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                            [&] { return value->load(std::memory_order_acquire) >= v; });
}

// The hold of a gated present (PresentGate above), on the present thread (fg_pacer) after the GPU finished the
// command buffer. The game's pacing holds a real frame at most half of its 100 ms interval cap; kMaxHoldNs only keeps
// a value that never comes (frame generation switched off with a present in flight) from stopping the display.
namespace present_gate {
constexpr int64_t kMaxHoldNs = 200'000'000;
std::atomic<uint64_t> g_held{0}, g_held_ns{0}, g_held_max_ns{0}, g_timeouts{0}, g_not_held{0};
std::atomic<uint32_t> g_logs{0};

void retain(const PresentGate& g) {
    for (uint32_t i = 0; i < g.n; ++i) objc::retain_object(static_cast<objc::ObjcObject*>(g.event[i]));
}
void release(const PresentGate& g) {
    for (uint32_t i = 0; i < g.n; ++i) objc::release_object(static_cast<objc::ObjcObject*>(g.event[i]));
}
bool reached(const PresentGate& g) {
    for (uint32_t i = 0; i < g.n; ++i) {
        if (g.value[i]->load(std::memory_order_acquire) < g.target[i]) return false;
    }
    return true;
}

// Blocks (no lock of the caller held) until every value of `g` is reached or kMaxHoldNs passed, then releases the
// gate's events.
void hold(const PresentGate& g) {
    if (g.n == 0) return;
    const int64_t t0 = mono_now_ns();
    bool ok = reached(g);
    if (!ok) {
        std::unique_lock lock(g_ev_mtx);
        ok = g_ev_cv.wait_for(lock, std::chrono::nanoseconds(kMaxHoldNs), [&g] { return reached(g); });
    }
    const uint64_t ns = static_cast<uint64_t>(mono_now_ns() - t0);
    if (g_held.fetch_add(1, std::memory_order_relaxed) == 0) {
        CYP_LOGI(kTag, "Present gate: a presenting command buffer waits for MTLSharedEvent value %llu that is set later "
                 "(the game's own frame pacing); its present is held until then, as Metal's GPU would (held %.1f ms)",
                 static_cast<unsigned long long>(g.target[0]), static_cast<double>(ns) / 1e6);
    }
    g_held_ns.fetch_add(ns, std::memory_order_relaxed);
    uint64_t mx = g_held_max_ns.load(std::memory_order_relaxed);
    while (ns > mx && !g_held_max_ns.compare_exchange_weak(mx, ns, std::memory_order_relaxed)) {}
    if (!ok) {
        g_timeouts.fetch_add(1, std::memory_order_relaxed);
        if (g_logs.fetch_add(1, std::memory_order_relaxed) < 10) {
            for (uint32_t i = 0; i < g.n; ++i) {
                CYP_LOGW(kTag, "Present gate: event %p still at %llu after %.0f ms, the present waited for %llu; "
                         "presented anyway", g.event[i],
                         static_cast<unsigned long long>(g.value[i]->load(std::memory_order_acquire)),
                         static_cast<double>(kMaxHoldNs) / 1e6, static_cast<unsigned long long>(g.target[i]));
            }
        }
    }
    release(g);
}

// For the "Present" log line: empty while nothing was gated.
std::string take_stats() {
    const uint64_t held = g_held.exchange(0, std::memory_order_relaxed);
    const uint64_t not_held = g_not_held.exchange(0, std::memory_order_relaxed);
    const uint64_t sum = g_held_ns.exchange(0, std::memory_order_relaxed);
    const uint64_t mx = g_held_max_ns.exchange(0, std::memory_order_relaxed);
    const uint64_t tmo = g_timeouts.exchange(0, std::memory_order_relaxed);
    if (held == 0 && not_held == 0) return {};
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  " | held for the game's event waits %llu (avg %.1f max %.1f ms, %llu gave up after %.0f ms), "
                  "not held (paced by the MetalFX frame generation pacer) %llu",
                  static_cast<unsigned long long>(held), held ? static_cast<double>(sum) / 1e6 / static_cast<double>(held) : 0.0,
                  static_cast<double>(mx) / 1e6, static_cast<unsigned long long>(tmo),
                  static_cast<double>(kMaxHoldNs) / 1e6, static_cast<unsigned long long>(not_held));
    return buf;
}
}  // namespace present_gate

void invoke_cb_handlers(std::vector<void*>& handlers, CypMTLCommandBuffer* cb) {
    for (void* h : handlers) {
        auto* b = static_cast<GuestBlockLiteral*>(h);
        if (b && b->invoke) reinterpret_cast<void (*)(void*, void*)>(b->invoke)(b, cb);
        release_guest_block(h);
    }
    handlers.clear();
}

void completion_thread_main() {
    // Its own name: it inherited its creator's (possibly "GameThread", which ADPF's scan counts as a game thread).
    pthread_setname_np(pthread_self(), "cyp-mtl-done");
    cyport::darwin::apply_runtime_thread_policy("completion");  // docs/runtime-audit.md D4
    for (;;) {
        PendingCompletion pc;
        {
            std::unique_lock lock(g_cq_mtx);
            g_cq_cv.wait(lock, [] { return !g_cq.empty(); });
            pc = std::move(g_cq.front());
            g_cq.pop_front();
        }
        // Metal runs the handlers inside an autorelease pool of its own: what they autorelease dies with this
        // iteration.
        objc::AutoreleasePoolScope handler_pool;
        if (pc.cb) pc.cb->status.store(3, std::memory_order_release);  // MTLCommandBufferStatusScheduled
        g_stat_sched_handlers.fetch_add(pc.sync.scheduled_handlers.size(), std::memory_order_relaxed);
        invoke_cb_handlers(pc.sync.scheduled_handlers, pc.cb);

        uint32_t status = 4;  // MTLCommandBufferStatusCompleted
        const int64_t wait_start = mono_now_ns();
        if (pc.fence != VK_NULL_HANDLE && g_vk && g_vk->device() != VK_NULL_HANDLE) {
            bool warned = false;
            for (;;) {
                const VkResult r = vkWaitForFences(g_vk->device(), 1, &pc.fence, VK_TRUE, 100000000ULL);
                if (r == VK_SUCCESS) break;
                if (r == VK_TIMEOUT) {
                    if (!warned && mono_now_ns() - wait_start > 5000000000LL) {
                        warned = true;
                        CYP_LOGW(kTag, "GPU: command buffer #%llu still running after 5 s (GPU hang or very long work)",
                                 static_cast<unsigned long long>(pc.seq));
                        // Name the stuck work now, while its command buffer is still inside the breadcrumb
                        // window (the game keeps submitting until the driver declares DEVICE_LOST).
                        static std::atomic<bool> s_hang_dumped{false};
                        if (!s_hang_dumped.exchange(true)) dump_breadcrumbs(true);
                    }
                    continue;
                }
                status = 5;  // MTLCommandBufferStatusError (DEVICE_LOST)
                if (g_stat_gpu_errors.fetch_add(1, std::memory_order_relaxed) == 0) {
                    CYP_LOGE(kTag, "GPU: waiting for command buffer #%llu failed: VkResult %d",
                             static_cast<unsigned long long>(pc.seq), static_cast<int>(r));
                }
                break;
            }
        }
        const int64_t done_ns = mono_now_ns();
        if (status == 4 && pc.fence != VK_NULL_HANDLE) gpu_timing_collect(pc.seq);
        if (pc.cb) {
            // GPU busy time: from max(submit, previous completion) to this completion.
            static int64_t s_prev_done = 0;
            const int64_t begin = std::max(pc.cb->submit_ns, s_prev_done);
            if (done_ns > begin) g_stat_gpu_busy_ns.fetch_add(static_cast<uint64_t>(done_ns - begin), std::memory_order_relaxed);
            // For the hangcheck guard the clock starts when the driver had the whole command buffer (queued_ns).
            const int64_t ran_ns =
                done_ns - std::max(pc.cb->queued_ns != 0 ? pc.cb->queued_ns : pc.cb->submit_ns, s_prev_done);
            s_prev_done = done_ns;
            stage0::note_cmdbuf_done(pc.cb, done_ns, pc.fence != VK_NULL_HANDLE);
            if (status == 4 && pc.fence != VK_NULL_HANDLE) split_heavy_compute_update(pc.cb, ran_ns, done_ns);
            const uint64_t lat = static_cast<uint64_t>(std::max<int64_t>(0, done_ns - pc.cb->submit_ns));
            uint64_t prev_max = g_stat_max_latency_ns.load(std::memory_order_relaxed);
            while (lat > prev_max && !g_stat_max_latency_ns.compare_exchange_weak(prev_max, lat)) {}
            pc.cb->complete_ns.store(done_ns, std::memory_order_release);
            pc.cb->status.store(status, std::memory_order_release);
        }
        g_stat_cmdbufs_done.fetch_add(1, std::memory_order_relaxed);
        {
            DoneTime& dt = g_done_times[pc.seq % kDoneTimes];
            dt.ns.store(done_ns, std::memory_order_relaxed);
            dt.seq.store(pc.seq, std::memory_order_release);
        }
        {
            std::lock_guard lock(g_cq_mtx);
            g_completed_seq.store(pc.seq, std::memory_order_release);
        }
        g_done_cv.notify_all();

        for (const auto& s : pc.sync.signals) {
            // MTLSharedEvent values only move forward.
            if (s.value && s.value->load(std::memory_order_acquire) < s.target) set_shared_event_value(s.event, s.value, s.target);
            g_stat_signals.fetch_add(1, std::memory_order_relaxed);
        }
        g_stat_handlers.fetch_add(pc.sync.completed_handlers.size(), std::memory_order_relaxed);
        invoke_cb_handlers(pc.sync.completed_handlers, pc.cb);
        for (CypCAMetalDrawable* d : pc.sync.presented) {
            d->presented_time = static_cast<double>(done_ns) * 1e-9;
            std::vector<void*> hs;
            {
                std::lock_guard lock(g_cbsync_mtx);
                auto it = g_drawable_presented.find(d);
                if (it != g_drawable_presented.end()) {
                    hs = std::move(it->second);
                    g_drawable_presented.erase(it);
                }
            }
            g_stat_presented_handlers.fetch_add(hs.size(), std::memory_order_relaxed);
            for (void* h : hs) {
                auto* b = static_cast<GuestBlockLiteral*>(h);
                if (b && b->invoke) reinterpret_cast<void (*)(void*, void*)>(b->invoke)(b, d);
                release_guest_block(h);
            }
            objc::release_object(d);
        }
        // The GPU is done with this command buffer: its encoders (and what else it kept alive) lose the reference
        // the command buffer held (adopt_cb_transient): first those it keeps inline (created first), then the rest.
        if (pc.cb) {
            const uint32_t kept =
                std::min(pc.cb->keep_n.exchange(0, std::memory_order_acq_rel), CypMTLCommandBuffer::kKeepInline);
            for (uint32_t i = 0; i < kept; ++i) {
                if (objc::ObjcObject* k = pc.cb->keep_inline[i]) {
                    pc.cb->keep_inline[i] = nullptr;
                    objc::release_object(k);
                }
            }
        }
        for (objc::ObjcObject* k : pc.sync.keep) objc::release_object(k);
        if (pc.cb) objc::release_object(pc.cb);
    }
}

// Called by cb_commit after vkQueueSubmit (fence may be VK_NULL_HANDLE when the command buffer could not be recorded:
// it then completes immediately). Under g_submit_mtx: the completion queue's order is the submission order.
void enqueue_completion(CypMTLCommandBuffer* cb, VkFence fence) CYP_REQUIRES(g_submit_mtx) {
    PendingCompletion pc;
    pc.seq = cb->submit_seq;
    pc.fence = fence;
    pc.cb = cb;
    objc::retain_object(cb);
    {
        std::lock_guard lock(g_cbsync_mtx);
        auto it = g_cbsync.find(cb);
        if (it != g_cbsync.end()) {
            pc.sync = std::move(it->second);
            g_cbsync.erase(it);
        }
    }
    {
        std::lock_guard lock(g_cq_mtx);
        if (!g_cq_thread_started) {
            g_cq_thread_started = true;
            std::thread(completion_thread_main).detach();
            CYP_LOGI(kTag, "GPU completion thread started (command buffer handlers, status, MTLSharedEvent signals)");
        }
        g_cq.push_back(std::move(pc));
    }
    g_cq_cv.notify_one();
}

void cb_add_completed_handler(CypMTLCommandBuffer* cb, objc::SEL, void* block) {
    if (!cb || !block) return;
    if (cb->status.load(std::memory_order_acquire) >= 4) {
        // Added after completion: run it right away.
        std::vector<void*> one{darwin_Block_copy(block)};
        invoke_cb_handlers(one, cb);
        return;
    }
    if (cb->submit_seq != 0) {
        // Metal forbids adding handlers after commit; the entry was already handed to the completion
        // thread, so this one would never run.
        static std::atomic<uint32_t> s_warn{0};
        if (s_warn.fetch_add(1, std::memory_order_relaxed) < 5) {
            CYP_LOGW(kTag, "addCompletedHandler: called after commit on command buffer #%llu (handler dropped)",
                     static_cast<unsigned long long>(cb->submit_seq));
        }
        return;
    }
    std::lock_guard lock(g_cbsync_mtx);
    g_cbsync[cb].completed_handlers.push_back(darwin_Block_copy(block));
}
void cb_add_scheduled_handler(CypMTLCommandBuffer* cb, objc::SEL, void* block) {
    if (!cb || !block) return;
    if (cb->status.load(std::memory_order_acquire) >= 3) {
        std::vector<void*> one{darwin_Block_copy(block)};
        invoke_cb_handlers(one, cb);
        return;
    }
    std::lock_guard lock(g_cbsync_mtx);
    g_cbsync[cb].scheduled_handlers.push_back(darwin_Block_copy(block));
}
void drawable_add_presented_handler(CypCAMetalDrawable* d, objc::SEL, void* block) {
    if (!d || !block) return;
    void* copy = darwin_Block_copy(block);
    if (d->presented_time > 0.0) {  // already presented
        auto* b = static_cast<GuestBlockLiteral*>(copy);
        if (b && b->invoke) reinterpret_cast<void (*)(void*, void*)>(b->invoke)(b, d);
        release_guest_block(copy);
        return;
    }
    std::lock_guard lock(g_cbsync_mtx);
    g_drawable_presented[d].push_back(copy);
}
void cb_queue_present(CypMTLCommandBuffer* cb, CypCAMetalDrawable* d) {
    if (!cb || !d) return;
    objc::retain_object(d);
    std::lock_guard lock(g_cbsync_mtx);
    g_cbsync[cb].presented.push_back(d);
}
// DIAGNOSTIC (0.1.196, black silhouettes / dotted foliage on Turnip): encodeWaitForEvent: is not a GPU wait here, the
// runtime relies on submission order. This checks that order at every commit: a command buffer that waits for an
// event value no earlier-committed command buffer signals runs on the GPU before the work it waits for. All state
// under g_cbsync_mtx; on_commit is called under g_submit_mtx, so its order is the submission order.
namespace ev_order {
std::unordered_map<const void*, uint64_t> g_committed;  // event -> highest value signalled by a committed buffer
struct Early {
    const void* event;
    uint64_t target;
    uint64_t seq;  // submission of the waiting buffer
    int64_t ns;
};
std::vector<Early> g_early;  // waits submitted before their signal, until the signal is committed
std::atomic<uint64_t> g_waits{0}, g_waits_early{0}, g_plain_waits{0}, g_plain_signals{0};
std::atomic<uint32_t> g_logs{0};

void on_commit(CypMTLCommandBuffer* cb, uint64_t seq) CYP_REQUIRES(g_submit_mtx) {
    std::lock_guard lock(g_cbsync_mtx);
    auto it = g_cbsync.find(cb);
    if (it == g_cbsync.end()) return;
    CbSyncInfo& info = it->second;
    // The game waits for and signals the same value inside one command buffer (log 001133: every wait of the first
    // event is signalled by the buffer that waits); recording keeps one buffer's encoders in order, so those count.
    auto own_signal = [&info](const void* ev) {
        uint64_t v = 0;
        for (const EventSignal& s : info.signals) {
            if (s.event == ev && s.target > v) v = s.target;
        }
        return v;
    };
    for (const EventWait& w : info.waits) {
        g_waits.fetch_add(1, std::memory_order_relaxed);
        auto c = g_committed.find(w.event);
        const uint64_t committed = (c == g_committed.end()) ? 0 : c->second;
        const uint64_t cpu = w.value ? w.value->load(std::memory_order_acquire) : 0;
        if (committed >= w.target || cpu >= w.target || own_signal(w.event) >= w.target) continue;
        g_waits_early.fetch_add(1, std::memory_order_relaxed);
        // A present behind this wait is held until the value is reached (present gate; signals are counted into
        // g_committed only below, so this buffer's own later signals never satisfy its waits here).
        if (cb->pending_present && w.value) {
            PresentGate& g = info.gate;
            if (g.n < PresentGate::kMax) {
                g.event[g.n] = const_cast<void*>(w.event);
                g.value[g.n] = w.value;
                g.target[g.n] = w.target;
                ++g.n;
            }
        }
        if (g_early.size() < 4096) g_early.push_back({w.event, w.target, seq, mono_now_ns()});
        if (g_logs.fetch_add(1, std::memory_order_relaxed) < 30) {
            CYP_LOGW(kTag, "EVENT ORDER: command buffer #%llu committed waiting for event %p value %llu, but no "
                     "committed command buffer signals it yet (committed signals up to %llu, CPU value %llu): the GPU "
                     "runs it BEFORE the work it waits for", static_cast<unsigned long long>(seq), w.event,
                     static_cast<unsigned long long>(w.target), static_cast<unsigned long long>(committed),
                     static_cast<unsigned long long>(cpu));
        }
    }
    for (const EventSignal& s : info.signals) {
        uint64_t& c = g_committed[s.event];
        if (s.target > c) c = s.target;
        for (auto e = g_early.begin(); e != g_early.end();) {
            if (e->event != s.event || e->target > s.target) {
                ++e;
                continue;
            }
            if (g_logs.fetch_add(1, std::memory_order_relaxed) < 60) {
                CYP_LOGW(kTag, "EVENT ORDER: event %p value %llu signalled by command buffer #%llu, %llu submissions "
                         "and %.1f ms after command buffer #%llu that waits for it", s.event,
                         static_cast<unsigned long long>(e->target), static_cast<unsigned long long>(seq),
                         static_cast<unsigned long long>(seq - e->seq),
                         static_cast<double>(mono_now_ns() - e->ns) / 1e6, static_cast<unsigned long long>(e->seq));
            }
            e = g_early.erase(e);
        }
    }
}

// -setSignaledValue: from the CPU. A wait it satisfies that was already submitted ran on the GPU without waiting.
std::atomic<uint64_t> g_cpu_late{0};
void on_cpu_signal(const void* ev, uint64_t v) {
    std::lock_guard lock(g_cbsync_mtx);
    for (auto e = g_early.begin(); e != g_early.end();) {
        if (e->event != ev || e->target > v) {
            ++e;
            continue;
        }
        g_cpu_late.fetch_add(1, std::memory_order_relaxed);
        const uint64_t done = g_completed_seq.load(std::memory_order_acquire);
        if (g_logs.fetch_add(1, std::memory_order_relaxed) < 60) {
            CYP_LOGW(kTag, "EVENT ORDER: event %p value %llu set by the CPU (setSignaledValue) %.1f ms after command "
                     "buffer #%llu that waits for it was submitted; the GPU had %s it (completed up to #%llu)", ev,
                     static_cast<unsigned long long>(e->target), static_cast<double>(mono_now_ns() - e->ns) / 1e6,
                     static_cast<unsigned long long>(e->seq), done >= e->seq ? "already FINISHED" : "not finished",
                     static_cast<unsigned long long>(done));
        }
        e = g_early.erase(e);
    }
}
}  // namespace ev_order

void cb_queue_event_wait(CypMTLCommandBuffer* cb, void* ev, std::atomic<uint64_t>* value, uint64_t v) {
    if (!cb || !ev || !value) return;
    objc::retain_object(static_cast<objc::ObjcObject*>(ev));
    std::lock_guard lock(g_cbsync_mtx);
    CbSyncInfo& info = g_cbsync[cb];
    info.waits.push_back({ev, value, v});
    info.keep.push_back(static_cast<objc::ObjcObject*>(ev));
}

void cb_queue_event_signal(CypMTLCommandBuffer* cb, void* ev, std::atomic<uint64_t>* value, uint64_t v) {
    if (!cb || !ev || !value) return;
    // `value` points into the event object: the command buffer keeps the event alive until the signal was applied
    // (Metal retains it too).
    objc::retain_object(static_cast<objc::ObjcObject*>(ev));
    std::lock_guard lock(g_cbsync_mtx);
    CbSyncInfo& info = g_cbsync[cb];
    info.signals.push_back({value, ev, v});
    info.keep.push_back(static_cast<objc::ObjcObject*>(ev));
}

// Blocks until the command buffer's GPU work finished (no-op for never-committed buffers, which Metal
// would wait on forever).
void cb_wait_completed(CypMTLCommandBuffer* cb, objc::SEL) {
    if (!cb || cb->submit_seq == 0) return;
    if (g_completed_seq.load(std::memory_order_acquire) >= cb->submit_seq) return;
    const int64_t t0 = mono_now_ns();
    {
        std::unique_lock lock(g_cq_mtx);
        g_done_cv.wait(lock, [cb] { return g_completed_seq.load(std::memory_order_acquire) >= cb->submit_seq; });
    }
    g_stat_wait_completed.fetch_add(1, std::memory_order_relaxed);
    g_stat_wait_completed_ns.fetch_add(static_cast<uint64_t>(mono_now_ns() - t0), std::memory_order_relaxed);
}
