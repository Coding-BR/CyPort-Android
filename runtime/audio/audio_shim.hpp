#pragma once

#include <cstdint>
#include <vector>

#include "../loader/symbol_resolver.hpp"

namespace cyport::audio {

// Registers CoreAudio, AudioToolbox (AUGraph / AudioQueue / AudioUnit), and AVFAudio
// shims backed by Android AAudio when an output unit/graph starts.
void register_audio_shims(loader::SymbolResolver& resolver);

// CoreAudio AudioChannelLayout decoded into per-channel labels (kAudioChannelLabel_* values, in buffer order).
// `known` is false when the tag / labels could not be decoded (logged once per tag by the decoder).
struct ChannelLayoutDesc {
    uint32_t tag = 0;       // mChannelLayoutTag as given (UseChannelDescriptions / UseChannelBitmap included)
    uint32_t channels = 0;  // channel count the layout describes
    std::vector<uint32_t> labels;
    bool known = false;
};
ChannelLayoutDesc describe_channel_layout_tag(uint32_t tag);
// `acl` points to an AudioChannelLayout (tag, bitmap, number of descriptions, descriptions[]).
ChannelLayoutDesc describe_channel_layout(const void* acl);
// Default layout for a plain channel count (mono, stereo, else unlabelled discrete channels).
ChannelLayoutDesc default_channel_layout(uint32_t channels);

// AVFAudio AVAudioEngine graph, mixed into one stereo AAudio stream. A source node is pulled only while it is
// connected (connect:to:format: .. disconnectNodeOutput:) in an engine that is running, like AVAudioEngine.
void av_source_register(void* node, void* render_block, double sample_rate, const ChannelLayoutDesc& layout,
                        bool interleaved);
void av_source_forget(void* node);  // node deallocated
void av_source_set_position(void* node, float x, float y, float z);
void av_source_get_position(void* node, float* x, float* y, float* z);
void av_source_set_volume(void* node, float volume);
float av_source_volume(void* node);
void av_engine_attach(void* engine, void* node);
void av_engine_detach(void* engine, void* node);
void av_engine_set_connected(void* engine, void* node, bool connected);
void av_engine_start(void* engine);
void av_engine_stop(void* engine);
void av_engine_forget(void* engine);  // engine deallocated
bool av_engine_is_running(void* engine);

}  // namespace cyport::audio
