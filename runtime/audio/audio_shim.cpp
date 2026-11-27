#include "audio_shim.hpp"

#ifdef __ANDROID__
#include <aaudio/AAudio.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <pthread.h>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "../core/logger.hpp"
#include "../objc/objc_runtime.hpp"

namespace cyport::audio {
namespace {

constexpr const char* kTag = "CYP_AUD";

// Apple AudioToolbox AURenderCallback / AudioBufferList minimal ABI
struct AudioBuffer {
    uint32_t mNumberChannels;
    uint32_t mDataByteSize;
    void* mData;
};

struct AudioBufferList {
    uint32_t mNumberBuffers;
    AudioBuffer mBuffers[1];
};

struct AudioTimeStamp {
    double mSampleTime;
    uint64_t mHostTime;
    double mRateScalar;
    uint64_t mWordClockTime;
    uint8_t mSMPTETime[24];
    uint32_t mFlags;
    uint32_t mReserved;
};

using AURenderCallback = int32_t (*)(
    void* inRefCon,
    uint32_t* ioActionFlags,
    const AudioTimeStamp* inTimeStamp,
    uint32_t inBusNumber,
    uint32_t inNumberFrames,
    AudioBufferList* ioData);

struct AUGraphInstance {
    AURenderCallback callback = nullptr;
    void* refcon = nullptr;
    uint32_t sample_rate = 48000;
    uint32_t channels = 2;
    std::atomic<bool> running{false};
#ifdef __ANDROID__
    AAudioStream* stream = nullptr;
#endif
};

#ifdef __ANDROID__
aaudio_data_callback_result_t aaudio_callback(
    AAudioStream* /*stream*/,
    void* user_data,
    void* audio_data,
    int32_t num_frames) {
    auto* g = static_cast<AUGraphInstance*>(user_data);
    if (!g || !g->callback || !g->running.load(std::memory_order_relaxed)) {
        std::memset(audio_data, 0, static_cast<size_t>(num_frames) * 2 * sizeof(float));
        return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }

    uint32_t flags = 0;
    AudioTimeStamp ts{};
    AudioBufferList abl{};
    abl.mNumberBuffers = 1;
    abl.mBuffers[0].mNumberChannels = g->channels;
    abl.mBuffers[0].mDataByteSize = static_cast<uint32_t>(num_frames) * g->channels * sizeof(float);
    abl.mBuffers[0].mData = audio_data;

    int32_t err = g->callback(g->refcon, &flags, &ts, 0, static_cast<uint32_t>(num_frames), &abl);
    if (err != 0) {
        std::memset(audio_data, 0, abl.mBuffers[0].mDataByteSize);
    }
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}
#endif

int32_t new_au_graph(AUGraphInstance** out_graph) {
    if (out_graph) *out_graph = new AUGraphInstance();
    return 0;
}
int32_t dispose_au_graph(AUGraphInstance* g) {
    if (!g) return 0;
#ifdef __ANDROID__
    if (g->stream) {
        AAudioStream_requestStop(g->stream);
        AAudioStream_close(g->stream);
        g->stream = nullptr;
    }
#endif
    delete g;
    return 0;
}
int32_t au_graph_open(AUGraphInstance*) { return 0; }
int32_t au_graph_close(AUGraphInstance*) { return 0; }
int32_t au_graph_init(AUGraphInstance*) { return 0; }
int32_t au_graph_add_node(AUGraphInstance*, const void*, int32_t* out_node) {
    static std::atomic<int32_t> s_node{1};
    if (out_node) *out_node = s_node.fetch_add(1);
    return 0;
}
int32_t au_graph_node_info(AUGraphInstance* g, int32_t /*node*/, void*, void** out_unit) {
    if (out_unit) *out_unit = g;
    return 0;
}
int32_t au_graph_connect(AUGraphInstance*, int32_t, uint32_t, int32_t, uint32_t) { return 0; }
int32_t au_graph_set_input_cb(AUGraphInstance* g, int32_t /*node*/, uint32_t /*bus*/, const void* cb_struct) {
    if (g && cb_struct) {
        struct AURenderCallbackStruct {
            AURenderCallback inputProc;
            void* inputProcRefCon;
        };
        const auto* s = static_cast<const AURenderCallbackStruct*>(cb_struct);
        g->callback = s->inputProc;
        g->refcon = s->inputProcRefCon;
        CYP_LOGI(kTag, "AUGraphSetNodeInputCallback registered: proc=%p", reinterpret_cast<void*>(g->callback));
    }
    return 0;
}
int32_t au_graph_start(AUGraphInstance* g) {
    if (!g) return -50;
    g->running.store(true);
#ifdef __ANDROID__
    if (!g->stream) {
        AAudioStreamBuilder* builder = nullptr;
        if (AAudio_createStreamBuilder(&builder) == AAUDIO_OK && builder) {
            AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_OUTPUT);
            AAudioStreamBuilder_setSampleRate(builder, static_cast<int32_t>(g->sample_rate));
            AAudioStreamBuilder_setChannelCount(builder, static_cast<int32_t>(g->channels));
            AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_FLOAT);
            AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
            AAudioStreamBuilder_setDataCallback(builder, aaudio_callback, g);
            if (AAudioStreamBuilder_openStream(builder, &g->stream) == AAUDIO_OK && g->stream) {
                AAudioStream_requestStart(g->stream);
                CYP_LOGI(kTag, "AAudio stream started (%u Hz, %u ch)", g->sample_rate, g->channels);
            }
            AAudioStreamBuilder_delete(builder);
        }
    }
#endif
    return 0;
}
int32_t au_graph_stop(AUGraphInstance* g) {
    if (g) g->running.store(false);
    return 0;
}

// --- CoreAudio HAL (AudioObject*) ---
// One system object (kAudioObjectSystemObject = 1) and one output device: the AAudio stream (stereo
// float32 @ 48 kHz). Answers follow the CoreAudio property contract (type and size per selector); an
// unknown selector returns kAudioHardwareUnknownPropertyError and is logged once. The previous stub
// wrote u32 1 for every property: kAudioDevicePropertyMute read as "muted", VolumeScalar (float) as
// 1.4e-45, and ASBD / AudioBufferList / channel-layout replies were 4 bytes of a larger struct.
struct AudioObjectPropertyAddress {
    uint32_t mSelector;
    uint32_t mScope;
    uint32_t mElement;
};

constexpr uint32_t fourcc(const char (&s)[5]) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(s[0])) << 24) | (static_cast<uint32_t>(static_cast<uint8_t>(s[1])) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(s[2])) << 8) | static_cast<uint32_t>(static_cast<uint8_t>(s[3]));
}

constexpr uint32_t kHalSystemObject = 1;
constexpr uint32_t kHalOutputDevice = 2;
constexpr uint32_t kHalOutputStream = 3;
constexpr uint32_t kHalScopeInput = fourcc("inpt");
constexpr int32_t kHalUnknownPropertyError = static_cast<int32_t>(fourcc("who?"));
constexpr int32_t kHalBadObjectError = 560947818;  // '!obj'
constexpr uint32_t kHalChannels = 2;
constexpr double kHalSampleRate = 48000.0;

std::string fourcc_str(uint32_t v) {
    std::string s;
    for (int sh = 24; sh >= 0; sh -= 8) {
        char c = static_cast<char>((v >> sh) & 0xFF);
        s.push_back((c >= 32 && c < 127) ? c : '?');
    }
    return s;
}

// Fills `out` with the property value; false = unknown property for that object.
bool hal_property(uint32_t obj, const AudioObjectPropertyAddress& a, std::vector<uint8_t>& out) {
    auto put = [&out](const auto& v) {
        out.resize(sizeof(v));
        std::memcpy(out.data(), &v, sizeof(v));
    };
    const bool input = a.mScope == kHalScopeInput;
    const uint32_t sel = a.mSelector;
    if (obj == kHalSystemObject) {
        if (sel == fourcc("dOut") || sel == fourcc("sOut")) { put(kHalOutputDevice); return true; }
        if (sel == fourcc("dIn ")) { put(uint32_t{0}); return true; }  // no input device (kAudioObjectUnknown)
        if (sel == fourcc("dev#")) { put(kHalOutputDevice); return true; }
        return false;
    }
    if (obj != kHalOutputDevice && obj != kHalOutputStream) return false;
    if (sel == fourcc("name")) {                                                     // DeviceName: C string
        static constexpr char kName[] = "Built-in Output";
        out.assign(kName, kName + sizeof(kName));
        return true;
    }
    if (sel == fourcc("nsrt")) { put(kHalSampleRate); return true; }                // NominalSampleRate (Float64)
    if (sel == fourcc("fsiz")) { put(uint32_t{512}); return true; }                 // BufferFrameSize
    if (sel == fourcc("livn") || sel == fourcc("goin") || sel == fourcc("gone")) { put(uint32_t{1}); return true; }
    if (sel == fourcc("mute")) { put(uint32_t{0}); return true; }
    if (sel == fourcc("volm") || sel == fourcc("vmvc")) { put(1.0f); return true; }  // VolumeScalar / VirtualMainVolume
    if (sel == fourcc("tran")) { put(fourcc("bltn")); return true; }                // TransportType: built-in
    if (sel == fourcc("ssrc")) { put(fourcc("ispk")); return true; }                // DataSource: internal speaker
    if (sel == fourcc("ltnc") || sel == fourcc("saft")) { put(uint32_t{0}); return true; }
    if (sel == fourcc("stm#")) {
        if (input) { out.clear(); return true; }
        put(kHalOutputStream);
        return true;
    }
    if (sel == fourcc("dch2")) { put(std::array<uint32_t, 2>{1, 2}); return true; }  // PreferredChannelsForStereo
    if (sel == fourcc("slay")) {                                                     // StreamConfiguration
        struct { uint32_t n; uint32_t pad; uint32_t ch; uint32_t bytes; void* data; } abl{};
        abl.n = input ? 0 : 1;
        abl.ch = input ? 0 : kHalChannels;
        if (input) { put(uint32_t{0}); out.resize(8); } else { put(abl); }
        return true;
    }
    if (sel == fourcc("srnd")) {                                                     // PreferredChannelLayout
        struct { uint32_t tag; uint32_t bitmap; uint32_t ndesc; uint8_t desc[20]; } lay{};
        lay.tag = (101U << 16) | 2U;  // kAudioChannelLayoutTag_Stereo
        put(lay);
        return true;
    }
    if (sel == fourcc("sfmt") || sel == fourcc("pft ")) {                           // Stream (virtual/physical) format
        struct { double sr; uint32_t id, flags, bpp, fpp, bpf, cpf, bpc, res; } asbd{
            kHalSampleRate, fourcc("lpcm"), 0x9U /* float | packed */, 4 * kHalChannels, 1, 4 * kHalChannels,
            kHalChannels, 32, 0};
        put(asbd);
        return true;
    }
    return false;
}

// Logs a property the HAL shim does not implement, once per (call, object, selector, scope).
void log_hal_query(const char* what, uint32_t obj, const AudioObjectPropertyAddress* a, bool known) {
    if (known || !a) return;
    static std::mutex mtx;
    static std::vector<uint64_t> seen;
    const uint64_t key = (static_cast<uint64_t>(a->mSelector) << 32) ^ (static_cast<uint64_t>(a->mScope) << 8) ^ obj ^
                         (std::string_view(what).size() << 60);
    {
        std::lock_guard lock(mtx);
        if (std::find(seen.begin(), seen.end(), key) != seen.end()) return;
        seen.push_back(key);
    }
    CYP_LOGW(kTag, "%s(obj=%u, '%s' scope='%s' elem=%u): property not implemented -> 'who?'", what, obj,
             fourcc_str(a->mSelector).c_str(), fourcc_str(a->mScope).c_str(), a->mElement);
}

int32_t audio_object_get_size(uint32_t obj, const AudioObjectPropertyAddress* a, uint32_t, const void*, uint32_t* out_size) {
    if (!a || !out_size) return kHalUnknownPropertyError;
    std::vector<uint8_t> v;
    const bool known = hal_property(obj, *a, v);
    log_hal_query("AudioObjectGetPropertyDataSize", obj, a, known);
    if (!known) return (obj == kHalSystemObject || obj == kHalOutputDevice || obj == kHalOutputStream) ? kHalUnknownPropertyError : kHalBadObjectError;
    *out_size = static_cast<uint32_t>(v.size());
    return 0;
}
int32_t audio_object_get_data(uint32_t obj, const AudioObjectPropertyAddress* a, uint32_t, const void*, uint32_t* io_size, void* out_data) {
    if (!a || !io_size) return kHalUnknownPropertyError;
    std::vector<uint8_t> v;
    const bool known = hal_property(obj, *a, v);
    log_hal_query("AudioObjectGetPropertyData", obj, a, known);
    if (!known) return (obj == kHalSystemObject || obj == kHalOutputDevice || obj == kHalOutputStream) ? kHalUnknownPropertyError : kHalBadObjectError;
    const uint32_t n = std::min<uint32_t>(*io_size, static_cast<uint32_t>(v.size()));
    if (out_data && n) std::memcpy(out_data, v.data(), n);
    *io_size = n;
    return 0;
}
int32_t audio_object_set_data(uint32_t obj, const AudioObjectPropertyAddress* a, uint32_t, const void*, uint32_t size, const void*) {
    if (a) {
        CYP_LOGI(kTag, "AudioObjectSetPropertyData(obj=%u, '%s' scope='%s' elem=%u, %u bytes): accepted, not applied", obj,
                 fourcc_str(a->mSelector).c_str(), fourcc_str(a->mScope).c_str(), a->mElement, size);
    }
    return 0;
}

struct AVBlockLiteral {
    void* isa;
    int flags;
    int reserved;
    int32_t (*invoke)(void* block, uint8_t* is_silence, const void* ts, uint32_t frame_count, void* output_data);
    void* descriptor;
};

struct CoreAudioTimeStamp {
    double mSampleTime = 0.0;
    uint64_t mHostTime = 0;
    double mRateScalar = 1.0;
    uint64_t mWordClockTime = 0;
    uint32_t mSMPTETime[6]{};
    uint32_t mFlags = 0x7;  // SampleTimeValid | HostTimeValid | RateScalarValid
    uint32_t mReserved = 0;
};

struct CoreAudioBuffer {
    uint32_t mNumberChannels = 1;
    uint32_t mDataByteSize = 0;
    void* mData = nullptr;
};

// Largest channel count of a source node. Wwise's ambisonic main mix is HOA_ACN_SN3D with (order+1)^2 channels:
// the game's default config 0x224 is 5th order = 36 channels; 64 covers 7th order (Atmos 9.1.6 is only 16).
constexpr uint32_t kAvMaxChannels = 64;
constexpr uint32_t kAvOutChannels = 2;  // the AAudio stream is stereo float32

struct CoreAudioBufferListN {
    uint32_t mNumberBuffers = 0;
    CoreAudioBuffer mBuffers[kAvMaxChannels]{};
};

struct AVSourceEntry {
    void* node = nullptr;     // AVAudioSourceNode instance
    void* engine = nullptr;   // AVAudioEngine it is attached to
    AVBlockLiteral* block = nullptr;
    uint32_t sample_rate = 48000;
    uint32_t channels = 2;
    uint32_t layout_tag = 0;
    bool interleaved = false;
    bool connected = false;
    bool positioned = false;
    float pos[3]{};
    float volume = 1.0f;
    std::array<uint32_t, kAvMaxChannels> labels{};
    // Stereo downmix of every source channel (layout labels, AVAudio3DMixing position for mono, volume).
    std::array<float, kAvMaxChannels> gain_l{};
    std::array<float, kAvMaxChannels> gain_r{};
};

struct AVEngineEntry {
    void* engine = nullptr;
    bool running = false;
};

// The AAudio data callback runs on a real-time thread and shares AVAudioState::mtx with ordinary game threads
// (every -setPosition: / -setVolume: of a voice takes it). With a plain mutex a game thread that is preempted while
// holding it stalls the callback until the scheduler gets back to that thread (priority inversion: an audible
// dropout under CPU load). A priority-inheriting mutex lends the holder the callback's priority for that moment.
class PiMutex {
public:
    PiMutex() {
        pthread_mutexattr_t attr;
        pthread_mutexattr_init(&attr);
        pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
        pthread_mutex_init(&m_, &attr);
        pthread_mutexattr_destroy(&attr);
    }
    ~PiMutex() { pthread_mutex_destroy(&m_); }
    PiMutex(const PiMutex&) = delete;
    PiMutex& operator=(const PiMutex&) = delete;
    void lock() { pthread_mutex_lock(&m_); }
    void unlock() { pthread_mutex_unlock(&m_); }

private:
    pthread_mutex_t m_;
};

struct AVAudioState {
    // Held by the AAudio callback for the whole mix: once a graph mutator (stop, disconnect, node/engine dealloc)
    // returns, no render block it removed is still running.
    PiMutex mtx;
    std::vector<AVSourceEntry> sources;
    std::vector<AVEngineEntry> engines;
    uint32_t sample_rate = 48000;
    std::atomic<uint64_t> sample_cursor{0};
    std::vector<float> scratch;  // kAvMaxChannels planes of kMaxChunk frames (also used interleaved)
#ifdef __ANDROID__
    AAudioStream* stream = nullptr;
#endif
};

AVAudioState& av_audio_state() {
    static AVAudioState s;
    return s;
}

// --- AudioQueue (output) ------------------------------------------------------------------------------------
// Used by libBink2MacArm64 for movie sound (its only audio import). Apple semantics implemented: buffers are
// played in enqueue order once AudioQueueStart was called; every buffer that finished playing (or was discarded
// by AudioQueueReset) is handed back through the output callback, on a queue-owned thread (Bink passes no run
// loop). Bink paces playback by these returned buffers, so a queue that never returns them stalls the movie.
struct AQStreamDesc {  // AudioStreamBasicDescription
    double mSampleRate;
    uint32_t mFormatID;
    uint32_t mFormatFlags;
    uint32_t mBytesPerPacket;
    uint32_t mFramesPerPacket;
    uint32_t mBytesPerFrame;
    uint32_t mChannelsPerFrame;
    uint32_t mBitsPerChannel;
    uint32_t mReserved;
};
struct AQBuffer {  // AudioQueueBuffer (LP64 layout)
    uint32_t mAudioDataBytesCapacity;
    void* mAudioData;
    uint32_t mAudioDataByteSize;
    void* mUserData;
    uint32_t mPacketDescriptionCapacity;
    void* mPacketDescriptions;
    uint32_t mPacketDescriptionCount;
};
static_assert(sizeof(AQBuffer) == 56, "AudioQueueBuffer layout");
static_assert(offsetof(AQBuffer, mAudioDataByteSize) == 16, "AudioQueueBuffer layout");
using AQOutputCallback = void (*)(void* user, void* queue, AQBuffer* buffer);

constexpr uint32_t kFmtLinearPCM = 0x6C70636D;  // 'lpcm'
constexpr uint32_t kFmtFlagFloat = 1u << 0;
constexpr uint32_t kFmtFlagSignedInt = 1u << 2;
constexpr uint32_t kFmtFlagNonInterleaved = 1u << 5;

struct AudioQueueObj {
    AQStreamDesc fmt{};
    AQOutputCallback cb = nullptr;
    void* user = nullptr;
    uint32_t id = 0;
    enum class Sample { Unsupported, F32, S16, S32 } sample = Sample::Unsupported;
    uint32_t channels = 2;
    uint32_t bytes_per_frame = 0;

    std::mutex mtx;
    std::condition_variable cv;
    std::deque<AQBuffer*> queued;  // playing order; front is partially consumed up to front_off bytes
    uint32_t front_off = 0;
    std::deque<AQBuffer*> done;    // to hand back through cb
    std::vector<AQBuffer*> owned;
    bool started = false;
    bool quit = false;
    std::thread worker;
    std::thread::id worker_id;
    uint64_t frames_played = 0;
    uint64_t underrun_frames = 0;
    uint64_t enqueued = 0;
    uint64_t returned = 0;
#ifdef __ANDROID__
    AAudioStream* stream = nullptr;
#endif
};

std::atomic<uint32_t> g_aq_ids{0};

float aq_sample(const AudioQueueObj& q, const uint8_t* frame, uint32_t ch) {
    switch (q.sample) {
        case AudioQueueObj::Sample::F32: {
            float v;
            std::memcpy(&v, frame + ch * 4, 4);
            return v;
        }
        case AudioQueueObj::Sample::S16: {
            int16_t v;
            std::memcpy(&v, frame + ch * 2, 2);
            return static_cast<float>(v) * (1.0f / 32768.0f);
        }
        case AudioQueueObj::Sample::S32: {
            int32_t v;
            std::memcpy(&v, frame + ch * 4, 4);
            return static_cast<float>(v) * (1.0f / 2147483648.0f);
        }
        default:
            return 0.0f;
    }
}

#ifdef __ANDROID__
aaudio_data_callback_result_t aq_aaudio_callback(AAudioStream*, void* user, void* audio_data, int32_t num_frames) {
    auto* q = static_cast<AudioQueueObj*>(user);
    float* out = static_cast<float*>(audio_data);
    const uint32_t ch = q->channels;
    uint32_t written = 0;
    bool returned_any = false;
    {
        std::lock_guard lock(q->mtx);
        while (written < static_cast<uint32_t>(num_frames) && q->started && !q->queued.empty()) {
            AQBuffer* b = q->queued.front();
            const uint32_t size = std::min(b->mAudioDataByteSize, b->mAudioDataBytesCapacity);
            const uint32_t avail_frames = q->bytes_per_frame ? (size - std::min(size, q->front_off)) / q->bytes_per_frame : 0;
            const uint32_t n = std::min(avail_frames, static_cast<uint32_t>(num_frames) - written);
            const auto* src = static_cast<const uint8_t*>(b->mAudioData) + q->front_off;
            for (uint32_t f = 0; f < n; ++f) {
                for (uint32_t c = 0; c < ch; ++c) out[(written + f) * ch + c] = aq_sample(*q, src + f * q->bytes_per_frame, c);
            }
            written += n;
            q->front_off += n * q->bytes_per_frame;
            if (avail_frames == n) {  // buffer drained (or empty / partial trailing frame)
                q->queued.pop_front();
                q->front_off = 0;
                q->done.push_back(b);
                returned_any = true;
            }
        }
        q->frames_played += written;
        if (q->started) q->underrun_frames += static_cast<uint32_t>(num_frames) - written;
    }
    if (written < static_cast<uint32_t>(num_frames)) {
        std::memset(out + written * ch, 0, (static_cast<size_t>(num_frames) - written) * ch * sizeof(float));
    }
    if (returned_any) q->cv.notify_one();
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}
#endif

void aq_worker(AudioQueueObj* q) {
    std::unique_lock lock(q->mtx);
    while (true) {
        q->cv.wait(lock, [&] { return q->quit || !q->done.empty(); });
        if (q->quit) break;
        AQBuffer* b = q->done.front();
        q->done.pop_front();
        ++q->returned;
        lock.unlock();
        if (q->cb) q->cb(q->user, q, b);
        lock.lock();
    }
}

int32_t aq_new_output(const AQStreamDesc* fmt, AQOutputCallback cb, void* user, void* run_loop, void* run_loop_mode,
                      uint32_t flags, void** out) {
    if (!fmt || !out) return -50;  // kAudio_ParamError
    auto* q = new AudioQueueObj();
    q->fmt = *fmt;
    q->cb = cb;
    q->user = user;
    q->id = g_aq_ids.fetch_add(1) + 1;
    q->channels = std::clamp(fmt->mChannelsPerFrame, 1u, 8u);
    q->bytes_per_frame = fmt->mBytesPerFrame;
    if (fmt->mFormatID == kFmtLinearPCM && !(fmt->mFormatFlags & kFmtFlagNonInterleaved)) {
        if ((fmt->mFormatFlags & kFmtFlagFloat) && fmt->mBitsPerChannel == 32) q->sample = AudioQueueObj::Sample::F32;
        else if ((fmt->mFormatFlags & kFmtFlagSignedInt) && fmt->mBitsPerChannel == 16) q->sample = AudioQueueObj::Sample::S16;
        else if ((fmt->mFormatFlags & kFmtFlagSignedInt) && fmt->mBitsPerChannel == 32) q->sample = AudioQueueObj::Sample::S32;
    }
    if (q->bytes_per_frame == 0) q->bytes_per_frame = q->channels * std::max(1u, fmt->mBitsPerChannel / 8);
    CYP_LOGI(kTag, "AudioQueueNewOutput #%u: %.0f Hz fmt='%c%c%c%c' flags=0x%x %u ch %u bits %u B/frame cb=%p user=%p "
             "runloop=%p mode=%p qflags=0x%x -> %s", q->id, fmt->mSampleRate, (fmt->mFormatID >> 24) & 0xFF,
             (fmt->mFormatID >> 16) & 0xFF, (fmt->mFormatID >> 8) & 0xFF, fmt->mFormatID & 0xFF, fmt->mFormatFlags,
             fmt->mChannelsPerFrame, fmt->mBitsPerChannel, fmt->mBytesPerFrame, reinterpret_cast<void*>(cb), user,
             run_loop, run_loop_mode, flags,
             q->sample == AudioQueueObj::Sample::Unsupported ? "UNSUPPORTED sample format (plays silence)" : "ok");
    if (run_loop) {
        CYP_LOGW(kTag, "AudioQueue #%u: callback run loop %p requested; callbacks run on the queue thread instead",
                 q->id, run_loop);
    }
    q->worker = std::thread(aq_worker, q);
    q->worker_id = q->worker.get_id();
    *out = q;
    return 0;
}

int32_t aq_allocate_buffer(void* aq, uint32_t size, AQBuffer** out) {
    auto* q = static_cast<AudioQueueObj*>(aq);
    if (!q || !out) return -50;
    auto* b = static_cast<AQBuffer*>(std::calloc(1, sizeof(AQBuffer)));
    b->mAudioDataBytesCapacity = size;
    b->mAudioData = std::calloc(1, std::max<uint32_t>(size, 16));
    {
        std::lock_guard lock(q->mtx);
        q->owned.push_back(b);
    }
    *out = b;
    return 0;
}

int32_t aq_enqueue_buffer(void* aq, AQBuffer* b, uint32_t, const void*) {
    auto* q = static_cast<AudioQueueObj*>(aq);
    if (!q || !b) return -50;
    std::lock_guard lock(q->mtx);
    q->queued.push_back(b);
    ++q->enqueued;
    return 0;
}

int32_t aq_start(void* aq, const void*) {
    auto* q = static_cast<AudioQueueObj*>(aq);
    if (!q) return -50;
#ifdef __ANDROID__
    if (!q->stream) {
        AAudioStreamBuilder* builder = nullptr;
        if (AAudio_createStreamBuilder(&builder) == AAUDIO_OK && builder) {
            AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_OUTPUT);
            AAudioStreamBuilder_setSampleRate(builder, static_cast<int32_t>(q->fmt.mSampleRate));
            AAudioStreamBuilder_setChannelCount(builder, static_cast<int32_t>(q->channels));
            AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_FLOAT);
            AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
            AAudioStreamBuilder_setDataCallback(builder, aq_aaudio_callback, q);
            const aaudio_result_t r = AAudioStreamBuilder_openStream(builder, &q->stream);
            if (r != AAUDIO_OK) {
                CYP_LOGW(kTag, "AudioQueue #%u: AAudio openStream failed (%d)", q->id, r);
                q->stream = nullptr;
            }
            AAudioStreamBuilder_delete(builder);
        }
    }
#endif
    {
        std::lock_guard lock(q->mtx);
        q->started = true;
    }
#ifdef __ANDROID__
    if (q->stream) {
        AAudioStream_requestStart(q->stream);
        CYP_LOGI(kTag, "AudioQueueStart #%u: AAudio %d Hz %d ch, %zu buffers queued", q->id,
                 AAudioStream_getSampleRate(q->stream), AAudioStream_getChannelCount(q->stream), q->queued.size());
    }
#endif
    return 0;
}

// Discards the queued buffers; each goes back through the output callback (Apple: the callback is invoked for
// every buffer the reset removed).
int32_t aq_reset(void* aq) {
    auto* q = static_cast<AudioQueueObj*>(aq);
    if (!q) return -50;
    size_t n;
    {
        std::lock_guard lock(q->mtx);
        n = q->queued.size();
        while (!q->queued.empty()) {
            q->done.push_back(q->queued.front());
            q->queued.pop_front();
        }
        q->front_off = 0;
    }
    q->cv.notify_one();
    CYP_LOGI(kTag, "AudioQueueReset #%u: %zu queued buffers returned", q->id, n);
    return 0;
}

int32_t aq_dispose(void* aq, bool /*immediate*/) {
    auto* q = static_cast<AudioQueueObj*>(aq);
    if (!q) return -50;
#ifdef __ANDROID__
    if (q->stream) {
        AAudioStream_requestStop(q->stream);
        AAudioStream_close(q->stream);  // waits for a running data callback
        q->stream = nullptr;
    }
#endif
    {
        std::lock_guard lock(q->mtx);
        q->quit = true;
        q->started = false;
    }
    q->cv.notify_one();
    CYP_LOGI(kTag, "AudioQueueDispose #%u: %llu enqueued, %llu returned, %llu frames played, %llu underrun", q->id,
             static_cast<unsigned long long>(q->enqueued), static_cast<unsigned long long>(q->returned),
             static_cast<unsigned long long>(q->frames_played), static_cast<unsigned long long>(q->underrun_frames));
    if (std::this_thread::get_id() == q->worker_id) {
        // Disposed from inside its own output callback: the worker exits after the callback returns. Leak the
        // queue object (tiny) instead of freeing memory the running worker still uses.
        q->worker.detach();
        return 0;
    }
    if (q->worker.joinable()) q->worker.join();
    for (AQBuffer* b : q->owned) {
        std::free(b->mAudioData);
        std::free(b);
    }
    delete q;
    return 0;
}

constexpr int32_t kAvFramesPerCallback = 512;

// --- AudioChannelLayout -> labels -> stereo downmix ---------------------------------------------------------------
// kAudioChannelLabel_* (CoreAudioBaseTypes.h)
enum : uint32_t {
    kLblUnknown = 0xFFFFFFFFu,
    kLblLeft = 1, kLblRight = 2, kLblCenter = 3, kLblLFE = 4, kLblLeftSurround = 5, kLblRightSurround = 6,
    kLblLeftCenter = 7, kLblRightCenter = 8, kLblCenterSurround = 9, kLblLeftSurroundDirect = 10,
    kLblRightSurroundDirect = 11, kLblTopCenterSurround = 12, kLblVerticalHeightLeft = 13,
    kLblVerticalHeightCenter = 14, kLblVerticalHeightRight = 15, kLblTopBackLeft = 16, kLblTopBackCenter = 17,
    kLblTopBackRight = 18, kLblRearSurroundLeft = 33, kLblRearSurroundRight = 34, kLblLeftWide = 35,
    kLblRightWide = 36, kLblLFE2 = 37, kLblLeftTotal = 38, kLblRightTotal = 39, kLblMono = 42,
    kLblLeftTopMiddle = 49, kLblRightTopMiddle = 51, kLblLeftTopRear = 52, kLblCenterTopRear = 53,
    kLblRightTopRear = 54, kLblAmbisonicW = 200, kLblAmbisonicX = 201, kLblAmbisonicY = 202,
    kLblAmbisonicZ = 203, kLblHeadphonesLeft = 301, kLblHeadphonesRight = 302,
    kLblHoaAcn0 = 2u << 16,  // kAudioChannelLabel_HOA_ACN_0 (| ACN index)
};
constexpr uint32_t kTagUseChannelDescriptions = 0;
constexpr uint32_t kTagUseChannelBitmap = 1u << 16;
constexpr uint32_t kTagHoaAcnSn3d = 190u << 16;
constexpr uint32_t kTagHoaAcnN3d = 191u << 16;

struct TagLabels {
    uint32_t tag_hi;  // tag >> 16
    std::vector<uint32_t> labels;
};

// Channel order of the fixed-layout tags (CoreAudioBaseTypes.h). The game's AkAVAudioEngineSink maps Wwise channel
// configs to Mono, Stereo, StereoHeadphones, DVD_4, MPEG_3_0_A, ITU_2_2, MPEG_5_1_A, WAVE_7_1, Atmos_5_1_2,
// Atmos_7_1_2, Atmos_7_1_4 (its table at 0x107ef6648) and otherwise to UseChannelBitmap or HOA_ACN_SN3D.
const std::vector<TagLabels>& tag_label_table() {
    constexpr uint32_t L = kLblLeft, R = kLblRight, C = kLblCenter, LFE = kLblLFE, Ls = kLblLeftSurround,
                       Rs = kLblRightSurround, Lc = kLblLeftCenter, Rc = kLblRightCenter, Cs = kLblCenterSurround,
                       Rls = kLblRearSurroundLeft, Rrs = kLblRearSurroundRight, Lw = kLblLeftWide, Rw = kLblRightWide,
                       Vhl = kLblVerticalHeightLeft, Vhr = kLblVerticalHeightRight, Ltm = kLblLeftTopMiddle,
                       Rtm = kLblRightTopMiddle, Ltr = kLblLeftTopRear, Rtr = kLblRightTopRear;
    static const std::vector<TagLabels> table = {
        {100, {kLblMono}},
        {101, {L, R}},
        {102, {kLblHeadphonesLeft, kLblHeadphonesRight}},
        {103, {kLblLeftTotal, kLblRightTotal}},
        {106, {L, R}},  // Binaural
        {107, {kLblAmbisonicW, kLblAmbisonicX, kLblAmbisonicY, kLblAmbisonicZ}},
        {108, {L, R, Ls, Rs}},
        {109, {L, R, Rls, Rrs, C}},
        {110, {L, R, Rls, Rrs, C, Cs}},
        {113, {L, R, C}},
        {114, {C, L, R}},
        {115, {L, R, C, Cs}},
        {116, {C, L, R, Cs}},
        {117, {L, R, C, Ls, Rs}},
        {118, {L, R, Ls, Rs, C}},
        {119, {L, C, R, Ls, Rs}},
        {120, {C, L, R, Ls, Rs}},
        {121, {L, R, C, LFE, Ls, Rs}},
        {122, {L, R, Ls, Rs, C, LFE}},
        {123, {L, C, R, Ls, Rs, LFE}},
        {124, {C, L, R, Ls, Rs, LFE}},
        {125, {L, R, C, LFE, Ls, Rs, Cs}},
        {126, {L, R, C, LFE, Ls, Rs, Lc, Rc}},
        {127, {C, Lc, Rc, L, R, Ls, Rs, LFE}},
        {128, {L, R, C, LFE, Ls, Rs, Rls, Rrs}},
        {131, {L, R, Cs}},
        {132, {L, R, Ls, Rs}},
        {133, {L, R, LFE}},
        {185, {L, R, Rls, Rrs}},
        {186, {L, R, C, Rls, Rrs}},
        {187, {L, R, C, LFE, Rls, Rrs}},
        {188, {L, R, C, LFE, Cs, Ls, Rs}},
        {189, {L, R, C, LFE, Rls, Rrs, Ls, Rs}},
        {192, {L, R, C, LFE, Ls, Rs, Rls, Rrs, Vhl, Vhr, Ltr, Rtr}},
        {193, {L, R, C, LFE, Ls, Rs, Rls, Rrs, Lw, Rw, Vhl, Vhr, Ltm, Rtm, Ltr, Rtr}},
        {194, {L, R, C, LFE, Ls, Rs, Ltm, Rtm}},
        {195, {L, R, C, LFE, Ls, Rs, Vhl, Vhr, Ltr, Rtr}},
        {196, {L, R, C, LFE, Ls, Rs, Rls, Rrs, Ltm, Rtm}},
    };
    return table;
}

void warn_unknown_layout_once(const char* what, uint32_t value) {
    static std::mutex mtx;
    static std::vector<std::pair<const char*, uint32_t>> seen;
    const std::pair<const char*, uint32_t> key{what, value};
    {
        std::lock_guard lock(mtx);
        if (std::find(seen.begin(), seen.end(), key) != seen.end()) return;
        seen.push_back(key);
    }
    CYP_LOGW(kTag, "AudioChannelLayout: %s 0x%08x not decoded; its channels are mixed to the centre", what, value);
}

// Stereo downmix of one labelled channel: front channels at unity on their side, centre / surround / rear / height
// channels at -3 dB, LFE dropped (the AVAudioEngine mixer's downmix of a multichannel bed to a stereo device).
void label_gains(uint32_t label, uint32_t tag, float& gl, float& gr) {
    constexpr float k = 0.70710678f;
    switch (label) {
        case kLblLeft: case kLblLeftCenter: case kLblLeftWide: case kLblLeftTotal: case kLblHeadphonesLeft:
            gl = 1.0f; gr = 0.0f; return;
        case kLblRight: case kLblRightCenter: case kLblRightWide: case kLblRightTotal: case kLblHeadphonesRight:
            gl = 0.0f; gr = 1.0f; return;
        case kLblLeftSurround: case kLblLeftSurroundDirect: case kLblRearSurroundLeft: case kLblVerticalHeightLeft:
        case kLblTopBackLeft: case kLblLeftTopMiddle: case kLblLeftTopRear:
            gl = k; gr = 0.0f; return;
        case kLblRightSurround: case kLblRightSurroundDirect: case kLblRearSurroundRight: case kLblVerticalHeightRight:
        case kLblTopBackRight: case kLblRightTopMiddle: case kLblRightTopRear:
            gl = 0.0f; gr = k; return;
        case kLblCenter: case kLblCenterSurround: case kLblTopCenterSurround: case kLblVerticalHeightCenter:
        case kLblTopBackCenter: case kLblCenterTopRear: case kLblMono:
            gl = k; gr = k; return;
        case kLblLFE: case kLblLFE2:
            gl = 0.0f; gr = 0.0f; return;
        // First-order B-format (FuMa: W carries -3 dB, so it gets +3 dB here to match the ACN/SN3D decode below).
        case kLblAmbisonicW: gl = 1.0f; gr = 1.0f; return;
        case kLblAmbisonicY: gl = 0.5f; gr = -0.5f; return;
        case kLblAmbisonicX: case kLblAmbisonicZ: gl = 0.0f; gr = 0.0f; return;
        default: break;
    }
    // Higher-order ambisonics, ACN channel order (Wwise ambisonic bed: AmbiX = ACN + SN3D). Stereo decode from the
    // first-order components: L/R = 0.707*W +- 0.5*Y (Y, ACN 1, points left). A source straight ahead lands at
    // -3 dB per side like a centre channel, a source at 90 degrees mostly on its side. Orders >= 2 only sharpen the
    // image on a speaker array; a two-channel decode does not use them. N3D scales order 1 by sqrt(3).
    if ((label & 0xFFFF0000u) == kLblHoaAcn0) {
        const uint32_t acn = label & 0xFFFFu;
        const float y_scale = (tag & 0xFFFF0000u) == kTagHoaAcnN3d ? 0.57735027f : 1.0f;
        if (acn == 0) { gl = k; gr = k; return; }
        if (acn == 1) { gl = 0.5f * y_scale; gr = -0.5f * y_scale; return; }
        gl = 0.0f; gr = 0.0f;
        return;
    }
    gl = k; gr = k;
}

// Equal-power pan of a mono AVAudio3DMixing point source. AVAudioEnvironmentNode coordinates: listener at the
// origin facing -Z, +X to the right. The sink sets rolloffFactor 0 (Wwise applies distance attenuation itself),
// so only the direction matters; sources behind the listener fold to the front.
void pan_gains(const float pos[3], float& gl, float& gr) {
    const float x = pos[0], z = pos[2];
    float pan = 0.0f;
    const float r = std::sqrt(x * x + z * z);
    if (r > 1e-6f) pan = std::clamp(x / r, -1.0f, 1.0f);
    const float theta = (pan + 1.0f) * 0.78539816f;  // 0 .. pi/2
    gl = std::cos(theta);
    gr = std::sin(theta);
}

void recompute_gains(AVSourceEntry& e) {
    e.gain_l.fill(0.0f);
    e.gain_r.fill(0.0f);
    if (e.channels == 1) {
        float gl = 0.70710678f, gr = 0.70710678f;
        if (e.positioned) pan_gains(e.pos, gl, gr);
        e.gain_l[0] = gl * e.volume;
        e.gain_r[0] = gr * e.volume;
        return;
    }
    for (uint32_t c = 0; c < e.channels && c < kAvMaxChannels; ++c) {
        float gl, gr;
        label_gains(e.labels[c], e.layout_tag, gl, gr);
        e.gain_l[c] = gl * e.volume;
        e.gain_r[c] = gr * e.volume;
    }
}

AVSourceEntry* find_source(AVAudioState& st, void* node) {
    for (auto& e : st.sources) {
        if (e.node == node) return &e;
    }
    return nullptr;
}

AVEngineEntry& engine_entry(AVAudioState& st, void* engine) {
    for (auto& e : st.engines) {
        if (e.engine == engine) return e;
    }
    st.engines.push_back({engine, false});
    return st.engines.back();
}

bool engine_running(const AVAudioState& st, void* engine) {
    for (const auto& e : st.engines) {
        if (e.engine == engine) return e.running;
    }
    return false;
}

bool source_live(const AVAudioState& st, const AVSourceEntry& e) {
    return e.connected && e.block && e.block->invoke && engine_running(st, e.engine);
}

#ifdef __ANDROID__
constexpr uint32_t kMaxChunk = 2048;

aaudio_data_callback_result_t av_aaudio_callback(
    AAudioStream*,
    void*,
    void* audio_data,
    int32_t num_frames) {
    auto& st = av_audio_state();
    float* out = static_cast<float*>(audio_data);
    if (num_frames <= 0) return AAUDIO_CALLBACK_RESULT_CONTINUE;
    std::memset(out, 0, static_cast<size_t>(num_frames) * kAvOutChannels * sizeof(float));

    std::lock_guard lock(st.mtx);
    float* scratch = st.scratch.data();

    uint32_t remaining = static_cast<uint32_t>(num_frames);
    uint32_t offset = 0;
    while (remaining > 0) {
        const uint32_t chunk = std::min(remaining, kMaxChunk);
        float* dst = out + offset * kAvOutChannels;

        CoreAudioTimeStamp ts{};
        const uint64_t cur = st.sample_cursor.fetch_add(chunk, std::memory_order_relaxed);
        ts.mSampleTime = static_cast<double>(cur);
        ts.mHostTime = cur * 1000000000ULL / std::max(1u, st.sample_rate);

        for (const auto& src : st.sources) {
            if (!source_live(st, src)) continue;
            const uint32_t sch = std::clamp(src.channels, 1u, kAvMaxChannels);
            uint8_t is_silence = 0;
            CoreAudioBufferListN abl{};
            if (src.interleaved) {
                std::memset(scratch, 0, static_cast<size_t>(chunk) * sch * sizeof(float));
                abl.mNumberBuffers = 1;
                abl.mBuffers[0].mNumberChannels = sch;
                abl.mBuffers[0].mDataByteSize = chunk * sch * sizeof(float);
                abl.mBuffers[0].mData = scratch;
            } else {
                abl.mNumberBuffers = sch;
                for (uint32_t c = 0; c < sch; ++c) {
                    float* plane = scratch + static_cast<size_t>(c) * kMaxChunk;
                    std::memset(plane, 0, static_cast<size_t>(chunk) * sizeof(float));
                    abl.mBuffers[c].mNumberChannels = 1;
                    abl.mBuffers[c].mDataByteSize = chunk * sizeof(float);
                    abl.mBuffers[c].mData = plane;
                }
            }
            const int32_t rc = src.block->invoke(src.block, &is_silence, &ts, chunk, &abl);
            if (rc != 0 || is_silence) continue;
            for (uint32_t c = 0; c < sch; ++c) {
                const float gl = src.gain_l[c], gr = src.gain_r[c];
                if (gl == 0.0f && gr == 0.0f) continue;
                const float* in = src.interleaved ? scratch + c : scratch + static_cast<size_t>(c) * kMaxChunk;
                const size_t stride = src.interleaved ? sch : 1;
                for (uint32_t f = 0; f < chunk; ++f) {
                    const float s = in[f * stride];
                    dst[f * 2] += s * gl;
                    dst[f * 2 + 1] += s * gr;
                }
            }
        }
        offset += chunk;
        remaining -= chunk;
    }
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}

void open_av_stream_locked(AVAudioState& st);

// AAudio reports a dead stream here (AAUDIO_ERROR_DISCONNECTED when the output device changes: headphones plugged
// or pulled, Bluetooth connecting, ...). Until 0.1.95 no error callback was set, so the game went silent until the
// next launch. The stream must not be closed from this callback: a worker closes it and opens a new one on the
// current default device.
std::atomic<bool> g_av_restart_pending{false};

void av_stream_restart_worker() {
    auto& st = av_audio_state();
    AAudioStream* old = nullptr;
    {
        std::lock_guard lock(st.mtx);
        old = st.stream;
        st.stream = nullptr;
    }
    if (old) {
        // Outside the lock: close waits for a running data callback, and the callback takes st.mtx.
        AAudioStream_requestStop(old);
        AAudioStream_close(old);
    }
    {
        std::lock_guard lock(st.mtx);
        bool any_running = false;
        for (const auto& e : st.engines) any_running = any_running || e.running;
        if (any_running) open_av_stream_locked(st);
        CYP_LOGI(kTag, "AVAudioEngine AAudio stream reopened after an error: %s",
                 st.stream ? "ok" : (any_running ? "FAILED (silent until the next engine start)" : "no engine running"));
    }
    g_av_restart_pending.store(false, std::memory_order_release);
}

void av_aaudio_error_callback(AAudioStream* /*stream*/, void* /*user*/, aaudio_result_t error) {
    CYP_LOGW(kTag, "AVAudioEngine AAudio stream error %d (%s): reopening the stream", static_cast<int>(error),
             AAudio_convertResultToText(error));
    if (g_av_restart_pending.exchange(true, std::memory_order_acq_rel)) return;
    std::thread(av_stream_restart_worker).detach();
}

void open_av_stream_locked(AVAudioState& st) {
    if (st.stream) return;
    st.scratch.assign(static_cast<size_t>(kAvMaxChannels) * kMaxChunk, 0.0f);
    AAudioStreamBuilder* builder = nullptr;
    if (AAudio_createStreamBuilder(&builder) != AAUDIO_OK || !builder) {
        CYP_LOGW(kTag, "AVAudioEngine: AAudio_createStreamBuilder failed");
        return;
    }
    AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_OUTPUT);
    AAudioStreamBuilder_setSampleRate(builder, static_cast<int32_t>(st.sample_rate));
    AAudioStreamBuilder_setChannelCount(builder, static_cast<int32_t>(kAvOutChannels));
    AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_FLOAT);
    AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
    // Pull 512 frames per callback like a default macOS IO buffer (the device burst is 192 frames).
    AAudioStreamBuilder_setFramesPerDataCallback(builder, kAvFramesPerCallback);
    AAudioStreamBuilder_setDataCallback(builder, av_aaudio_callback, nullptr);
    AAudioStreamBuilder_setErrorCallback(builder, av_aaudio_error_callback, nullptr);
    if (AAudioStreamBuilder_openStream(builder, &st.stream) == AAUDIO_OK && st.stream) {
        AAudioStream_requestStart(st.stream);
        CYP_LOGI(kTag, "AVAudioEngine AAudio stream started (%u Hz, %u ch, sources=%zu, %d frames/callback, burst %d)",
                 st.sample_rate, kAvOutChannels, st.sources.size(), AAudioStream_getFramesPerDataCallback(st.stream),
                 AAudioStream_getFramesPerBurst(st.stream));
    } else {
        st.stream = nullptr;
        CYP_LOGW(kTag, "AVAudioEngine AAudio openStream failed");
    }
    AAudioStreamBuilder_delete(builder);
}
#endif

}  // namespace

ChannelLayoutDesc describe_channel_layout_tag(uint32_t tag) {
    ChannelLayoutDesc d;
    d.tag = tag;
    const uint32_t hi = tag >> 16;
    if (tag == kTagUseChannelDescriptions || tag == kTagUseChannelBitmap) return d;  // need the full struct
    if ((tag & 0xFFFF0000u) == kTagHoaAcnSn3d || (tag & 0xFFFF0000u) == kTagHoaAcnN3d) {
        d.channels = tag & 0xFFFFu;
        for (uint32_t i = 0; i < d.channels; ++i) d.labels.push_back(kLblHoaAcn0 | i);
        d.known = true;
        return d;
    }
    for (const auto& t : tag_label_table()) {
        if (t.tag_hi == hi && t.labels.size() == (tag & 0xFFFFu)) {
            d.labels.assign(t.labels.begin(), t.labels.end());
            d.channels = static_cast<uint32_t>(d.labels.size());
            d.known = true;
            return d;
        }
    }
    d.channels = tag & 0xFFFFu;
    d.labels.assign(d.channels, kLblUnknown);
    warn_unknown_layout_once("tag", tag);
    return d;
}

ChannelLayoutDesc describe_channel_layout(const void* acl) {
    if (!acl) return {};
    const auto* p = static_cast<const uint8_t*>(acl);
    uint32_t tag, bitmap, ndesc;
    std::memcpy(&tag, p, 4);
    std::memcpy(&bitmap, p + 4, 4);
    std::memcpy(&ndesc, p + 8, 4);
    if (tag == kTagUseChannelBitmap) {
        ChannelLayoutDesc d;
        d.tag = tag;
        for (uint32_t bit = 0; bit < 18; ++bit) {
            if (bitmap & (1u << bit)) d.labels.push_back(bit + 1);  // kAudioChannelBit_X == 1 << (label X - 1)
        }
        if (bitmap >> 18) warn_unknown_layout_once("channel bitmap", bitmap);
        d.channels = static_cast<uint32_t>(d.labels.size());
        d.known = d.channels > 0;
        return d;
    }
    if (tag == kTagUseChannelDescriptions) {
        ChannelLayoutDesc d;
        d.tag = tag;
        d.known = true;
        for (uint32_t i = 0; i < ndesc && i < 64; ++i) {  // AudioChannelDescription: label, flags, coordinates[3]
            uint32_t label;
            std::memcpy(&label, p + 12 + static_cast<size_t>(i) * 20, 4);
            if (label == 0 || label == kLblUnknown) {
                d.known = false;
                warn_unknown_layout_once("channel description label", label);
            }
            d.labels.push_back(label);
        }
        d.channels = static_cast<uint32_t>(d.labels.size());
        return d;
    }
    return describe_channel_layout_tag(tag);
}

ChannelLayoutDesc default_channel_layout(uint32_t channels) {
    if (channels == 1) return describe_channel_layout_tag((100u << 16) | 1);
    if (channels == 2) return describe_channel_layout_tag((101u << 16) | 2);
    ChannelLayoutDesc d;
    d.tag = (147u << 16) | channels;  // kAudioChannelLayoutTag_DiscreteInOrder
    d.channels = channels;
    d.labels.assign(channels, kLblUnknown);
    return d;
}

extern "C" void* darwin_Block_copy(void* blk);

void av_source_register(void* node, void* render_block, double sample_rate, const ChannelLayoutDesc& layout,
                        bool interleaved) {
    auto& st = av_audio_state();
    AVBlockLiteral* copied = render_block ? static_cast<AVBlockLiteral*>(darwin_Block_copy(render_block)) : nullptr;
    if (!copied || !copied->invoke) {
        CYP_LOGW(kTag, "AVAudioSourceNode %p: render block %p has no invoke; node stays silent", node, render_block);
        return;
    }
    const uint32_t channels = layout.channels;
    if (channels < 1 || channels > kAvMaxChannels) {
        CYP_LOGW(kTag, "AVAudioSourceNode %p: %u channels (layout tag 0x%08x) not supported (max %u); node stays silent",
                 node, channels, layout.tag, kAvMaxChannels);
        return;
    }
    std::lock_guard lock(st.mtx);
    if (sample_rate >= 8000.0 && sample_rate <= 192000.0) st.sample_rate = static_cast<uint32_t>(sample_rate);
    AVSourceEntry* e = find_source(st, node);
    if (!e) {
        st.sources.push_back({});
        e = &st.sources.back();
        e->node = node;
    }
    e->block = copied;
    e->sample_rate = st.sample_rate;
    e->channels = channels;
    e->layout_tag = layout.tag;
    e->interleaved = interleaved;
    e->connected = false;
    e->labels.fill(kLblUnknown);
    for (uint32_t c = 0; c < channels && c < layout.labels.size(); ++c) e->labels[c] = layout.labels[c];
    recompute_gains(*e);

    if (channels >= 2) {  // the bus nodes (main mix, passthrough); mono object voices come by the hundred
        CYP_LOGI(kTag, "AVAudioSourceNode %p: %u Hz, %u ch, layout tag 0x%08x%s", node, e->sample_rate, channels,
                 layout.tag, layout.known ? "" : " (channel labels not decoded)");
    }
}

void av_source_forget(void* node) {
    auto& st = av_audio_state();
    std::lock_guard lock(st.mtx);
    st.sources.erase(std::remove_if(st.sources.begin(), st.sources.end(), [&](const AVSourceEntry& e) { return e.node == node; }),
                     st.sources.end());
}

void av_source_set_position(void* node, float x, float y, float z) {
    auto& st = av_audio_state();
    std::lock_guard lock(st.mtx);
    if (AVSourceEntry* e = find_source(st, node)) {
        e->pos[0] = x;
        e->pos[1] = y;
        e->pos[2] = z;
        e->positioned = true;
        recompute_gains(*e);
    }
}

void av_source_get_position(void* node, float* x, float* y, float* z) {
    auto& st = av_audio_state();
    std::lock_guard lock(st.mtx);
    const AVSourceEntry* e = find_source(st, node);
    *x = e ? e->pos[0] : 0.0f;
    *y = e ? e->pos[1] : 0.0f;
    *z = e ? e->pos[2] : 0.0f;
}

void av_source_set_volume(void* node, float volume) {
    auto& st = av_audio_state();
    std::lock_guard lock(st.mtx);
    if (AVSourceEntry* e = find_source(st, node)) {
        e->volume = volume;
        recompute_gains(*e);
    }
}

float av_source_volume(void* node) {
    auto& st = av_audio_state();
    std::lock_guard lock(st.mtx);
    const AVSourceEntry* e = find_source(st, node);
    return e ? e->volume : 1.0f;
}

void av_engine_attach(void* engine, void* node) {
    auto& st = av_audio_state();
    std::lock_guard lock(st.mtx);
    engine_entry(st, engine);
    if (AVSourceEntry* e = find_source(st, node)) e->engine = engine;
}

void av_engine_detach(void* engine, void* node) {
    auto& st = av_audio_state();
    std::lock_guard lock(st.mtx);
    if (AVSourceEntry* e = find_source(st, node); e && e->engine == engine) {
        e->engine = nullptr;
        e->connected = false;
    }
}

void av_engine_set_connected(void* engine, void* node, bool connected) {
    auto& st = av_audio_state();
    std::lock_guard lock(st.mtx);
    AVSourceEntry* e = find_source(st, node);
    if (!e) return;  // not a source node (environment / mixer node)
    if (connected && !e->engine) e->engine = engine;
    e->connected = connected;
}

void av_engine_start(void* engine) {
    auto& st = av_audio_state();
    std::lock_guard lock(st.mtx);
    AVEngineEntry& en = engine_entry(st, engine);
    if (!en.running) {
        size_t attached = 0, connected = 0;
        for (const auto& s : st.sources) {
            if (s.engine != engine) continue;
            ++attached;
            if (s.connected) ++connected;
        }
        CYP_LOGI(kTag, "AVAudioEngine %p start: %zu source nodes attached, %zu connected", engine, attached, connected);
    }
    en.running = true;
#ifdef __ANDROID__
    open_av_stream_locked(st);
#endif
}

void av_engine_stop(void* engine) {
    auto& st = av_audio_state();
    std::lock_guard lock(st.mtx);
    engine_entry(st, engine).running = false;
    CYP_LOGI(kTag, "AVAudioEngine %p stop", engine);
}

void av_engine_forget(void* engine) {
    auto& st = av_audio_state();
    std::lock_guard lock(st.mtx);
    for (auto& s : st.sources) {
        if (s.engine == engine) {
            s.engine = nullptr;
            s.connected = false;
        }
    }
    st.engines.erase(std::remove_if(st.engines.begin(), st.engines.end(), [&](const AVEngineEntry& e) { return e.engine == engine; }),
                     st.engines.end());
}

bool av_engine_is_running(void* engine) {
    auto& st = av_audio_state();
    std::lock_guard lock(st.mtx);
    return engine_running(st, engine);
}


void register_audio_shims(loader::SymbolResolver& resolver) {
    auto reg_at = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("AudioToolbox", name, reinterpret_cast<void*>(ptr));
    };
    reg_at("_NewAUGraph", &new_au_graph);
    reg_at("_DisposeAUGraph", &dispose_au_graph);
    reg_at("_AUGraphOpen", &au_graph_open);
    reg_at("_AUGraphClose", &au_graph_close);
    reg_at("_AUGraphInitialize", &au_graph_init);
    reg_at("_AUGraphAddNode", &au_graph_add_node);
    reg_at("_AUGraphNodeInfo", &au_graph_node_info);
    reg_at("_AUGraphConnectNodeInput", &au_graph_connect);
    reg_at("_AUGraphSetNodeInputCallback", &au_graph_set_input_cb);
    reg_at("_AUGraphStart", &au_graph_start);
    reg_at("_AUGraphStop", &au_graph_stop);
    reg_at("_AudioUnitSetProperty", +[](void*, uint32_t, uint32_t, uint32_t, const void*, uint32_t) -> int32_t { return 0; });
    reg_at("_AudioUnitGetProperty", +[](void*, uint32_t, uint32_t, uint32_t, void* out_data, uint32_t* io_size) -> int32_t {
        if (out_data && io_size && *io_size > 0) {
            std::memset(out_data, 0, *io_size);
        }
        return 0;
    });
    reg_at("_AudioUnitInitialize", +[](void*) -> int32_t { return 0; });
    reg_at("_AudioUnitSetParameter", +[](void*, uint32_t, uint32_t, uint32_t, float, uint32_t) -> int32_t { return 0; });
    reg_at("_AudioUnitUninitialize", +[](void*) -> int32_t { return 0; });
    reg_at("_AudioOutputUnitStart", +[](void*) -> int32_t { return 0; });
    reg_at("_AudioOutputUnitStop", +[](void*) -> int32_t { return 0; });
    reg_at("_AudioComponentFindNext", +[](void*, const void*) -> void* { return reinterpret_cast<void*>(1); });
    reg_at("_AudioComponentInstanceNew", +[](void*, void** out_unit) -> int32_t {
        if (out_unit) *out_unit = new AUGraphInstance();
        return 0;
    });
    reg_at("_AudioComponentInstanceDispose", +[](void* unit) -> int32_t {
        delete static_cast<AUGraphInstance*>(unit);
        return 0;
    });
    reg_at("_AudioQueueNewOutput", &aq_new_output);
    reg_at("_AudioQueueAllocateBuffer", &aq_allocate_buffer);
    reg_at("_AudioQueueEnqueueBuffer", &aq_enqueue_buffer);
    reg_at("_AudioQueueStart", &aq_start);
    reg_at("_AudioQueueReset", &aq_reset);
    reg_at("_AudioQueueDispose", &aq_dispose);

    auto reg_ca = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("CoreAudio", name, reinterpret_cast<void*>(ptr));
    };
    reg_ca("_AudioObjectGetPropertyDataSize", &audio_object_get_size);
    reg_ca("_AudioObjectGetPropertyData", &audio_object_get_data);
    reg_ca("_AudioObjectSetPropertyData", &audio_object_set_data);

    // NSString constant (Apple CFConstantString layout; isa = NSString). It was a nil pointer: an observer
    // registered for it with name:nil would receive every notification posted.
    struct ConstStr {
        void* isa;
        uint64_t flags;
        const char* str;
        uint64_t len;
    };
    static constexpr char kCfgChange[] = "AVAudioEngineConfigurationChangeNotification";
    static ConstStr s_cfg_change{objc::lookup_class("NSString"), 0x7c8, kCfgChange, sizeof(kCfgChange) - 1};
    static void* s_cfg_change_ptr = &s_cfg_change;
    resolver.register_host_library_symbol("AVFAudio", "_AVAudioEngineConfigurationChangeNotification", &s_cfg_change_ptr);
}

}  // namespace cyport::audio
