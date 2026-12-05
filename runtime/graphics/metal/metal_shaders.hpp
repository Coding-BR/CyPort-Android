#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cyport::gfx::metal {

enum class ShaderStage : uint8_t {
    Vertex = 0,
    Fragment = 1,
    Compute = 2,
    Mesh = 4,
    Visible = 6,
    Unknown = 255,
};

struct MetallibFunction {
    std::string name;
    ShaderStage stage = ShaderStage::Unknown;
    std::array<uint8_t, 32> hash{};
    std::vector<uint8_t> bitcode;  // raw LLVM bitcode (0x0B17C0DE wrapper or BC\xc0\xde)
};

struct ParsedMetallib {
    std::vector<MetallibFunction> functions;
};

struct BitcodeSummary {
    uint32_t block_count = 0;
    uint32_t record_count = 0;
    uint32_t function_blocks = 0;
    std::string target_triple;
    std::vector<std::string> symbol_names;
};

// Parses an Apple MTLB (.metallib) binary into individual functions and their LLVM bitcode slices.
bool parse_metallib(const uint8_t* data, size_t size, ParsedMetallib& out, std::string& out_error);

// Parses an LLVM Bitcode stream (0x0B17C0DE wrapper or raw BC\xc0\xde) and extracts
// structural summary + value symbol table names (used by AIR->SPIR-V pipeline).
bool inspect_llvm_bitcode(const uint8_t* data, size_t size, BitcodeSummary& out, std::string& out_error);

// Outcome of a single translate_air_to_spirv() call.
struct ShaderTranslateInfo {
    bool passthrough = false;  // input was already SPIR-V (synthesized/known functions)
    bool fallback = false;     // AIR lowering failed; out_spirv holds a constant-output stub
    std::string reason;        // lowering error when fallback == true
    std::string cache_path;    // SPIR-V disk cache entry that holds out_spirv ("" = it is not on disk)
    // out_spirv is no longer what the cache entry holds: RelaxedPrecision decorations were added after the entry was
    // read / stored (maybe_relax_precision). Such a module cannot be rebuilt from the entry alone.
    bool post_processed = false;
};

// Reads the SPIR-V words of a disk cache entry (ShaderTranslateInfo::cache_path) back, e.g. for a shader dump of a
// function that no longer keeps them in memory. Checks the entry's magic, version and SPIR-V hash.
bool read_cached_spirv(const std::string& path, std::vector<uint32_t>& out_spirv);

// Whether the Vulkan device has clustered subgroup operations (VK_SUBGROUP_FEATURE_CLUSTERED_BIT). Mesa Turnip
// does; Qualcomm's proprietary driver does not, and its shader compiler crashes on one (0.1.106: SIGSEGV in
// libllvm-qgl.so on OpGroupNonUniformBitwiseOr ... ClusteredReduce 32 of fs:c56b14babcab). Without them Metal's
// 32-lane SIMD-group reductions are computed with two whole-subgroup reductions (air_lower_builtins.cpp, air.simd_or
// and friends). Set once after the device is created and before the first translation; default = supported.
void set_subgroup_clustered_supported(bool supported);
bool subgroup_clustered_supported();

// Whether the driver's compiler handles OpBitcast u64 -> uvec2 correctly (the address guard splits every pointer it
// checks that way). Qualcomm's does not: for a value loaded from a push constant or from memory the low word comes
// back with its upper 16 bits cleared, so guarded addresses pointed elsewhere and the GPU faulted (DEVICE_LOST in
// the first frames, 0.1.106-0.1.119). metal_runtime's driver self-test measures it at start-up; when it is broken
// the translator splits with OpUConvert and a 32-bit shift. Like the flag above it selects a cache variant.
void set_u64_split_by_bitcast_ok(bool ok);
bool u64_split_by_bitcast_ok();

// Whether a subgroup broadcast may name a lane that is not running. Reading the first lane of each 32-lane half of
// the wave (air.simd_broadcast_first / simd_shuffle of ctz(ballot) in the light-list "waterfall" loops) does that
// for a half that has already left the loop; the value is unused and Turnip returns something, but Qualcomm's
// driver never finishes the dispatch. Cannot be measured at start-up (the test would lose the device), so the
// runtime sets it for every driver other than Turnip. A third cache variant.
void set_subgroup_inactive_source_unsafe(bool unsafe);
bool subgroup_inactive_source_unsafe();

// EXP bit kExpQcomUboCbuffers (0.1.272, docs/dxvk-vkd3d-review.md item 3; Qualcomm's driver only): a `constant`
// [[buffer(0..7)]] parameter whose loads sit at constant offsets below kUboWords words is read through a uniform buffer
// (set kUboSet, binding = slot, fragment slots + kUboFragmentBindingBase) instead of its device address. The runtime
// binds the buffer at its address rounded down to kUboAlign; the shader adds the rest ((address & 255) / 4 words).
// Loads with a dynamic index or a larger offset stay device-address loads. Ray tracing kernels are left alone. A cache
// variant of its own (_q16).
constexpr uint32_t kUboSet = 2;
constexpr uint32_t kUboAlign = 256;
constexpr uint32_t kUboWords = 16384;  // 64 KiB bound per slot
constexpr uint32_t kUboFragmentBindingBase = 8;
void set_ubo_cbuffers(bool on);
bool ubo_cbuffers();
// Driver without shaderClipDistance (Mali): [[clip_distance]] is emulated with a varying at kClipEmulLocation and a
// fragment demote (air_lower.hpp). Every vertex and fragment shader changes, so a cache variant of its own (_q32).
// Must be set before the first shader is translated.
void set_clip_distance_emulated(bool on);
bool clip_distance_emulated();
// The kUboSet bindings a module declares (bit b = binding b).
uint32_t spirv_ubo_binding_mask(const std::vector<uint32_t>& words);

// Developer environment switches that change the translator's output, read once: 1 = CYP_NO_CONST_HOIST (no
// constant-load hoisting). Bit 2 was CYP_NO_CFG_STRUCT until 0.1.231: the CFG structurizer is now the only path
// for control flow the block order cannot express. A nonzero mask selects its own disk cache variant ("_e<mask>"),
// so a run with a switch neither reads nor overwrites the SPIR-V of a run without it.
uint32_t translator_env_switches();

// Translates an AIR function (or raw SPIR-V passthrough if magic == 0x07230203) into SPIR-V words.
// When lowering fails, a minimal stub module is produced (vertex: degenerate position,
// fragment: magenta, compute: empty) and the call still returns true; out_info->fallback reports it.
bool translate_air_to_spirv(
    const MetallibFunction& fn,
    std::vector<uint32_t>& out_spirv,
    std::string& out_error,
    ShaderTranslateInfo* out_info = nullptr);

// Version of everything that is persisted between runs: translated SPIR-V modules and the
// VkPipelineCache. BUMP THIS whenever the translator (air_*.cpp) / the bindless layout / StageArgs / pipeline
// state translation changes: the cache then lives in a new <root>/v<N>/ folder and older
// version folders are deleted at startup, so every shader and pipeline is rebuilt once.
// v6: unguarded StageArgs loads, 32-bit bindless slot math.
// v7: compute shaders with barriers keep out-of-grid threads alive (writes sunk) instead of returning early.
// v8: flattened-CFG barrier scheduling parks only at barrier blocks (v7 serialized divergent paths: 70-700 ms
//     dispatches). The GPU-fault list is carried over from the previous version.
// v9: simdgroup_barrier -> OpMemoryBarrier (it sits in divergent loops); simdgroup barriers no longer park.
// v10: pointer guard also redirects wild addresses (>= 1 TiB, e.g. 0x492492490000) into the null buffer.
// v11: structured CFG lowering (air_cfg_struct.cpp) replaces the flattened dispatch loop for every reducible CFG
//      (450 of 937 corpus shaders were flattened).
// v12: bitcode forward references (pushValueAndType type field) parsed; 4 compute shaders that fell back to
//      stubs translate now (light-list builders among them).
// v13: no translator change; bumped to drop the v12 GPU-fault list (see kGpuFaultCarryFromVersion).
// v14: compute built-in parameters other than thread/threadgroup position (thread_index_in_threadgroup,
//      thread_index_in_simdgroup, simdgroup_index_in_threadgroup, threads_per_*) were dropped by the metadata
//      parser and read as 0 in 309+ corpus shaders.
// v15: vertex stage-in ([[attribute(n)]], air.vertex_input) becomes Location inputs fed by MTLVertexDescriptor
//      vertex buffers, and air.front_facing reads gl_FrontFacing; both read as 0 before (2411 warnings in the
//      0.1.14 log: geometry collapsed to the origin, the black screen after the intro).
// v16: CST_CODE_DATA constants (ConstantDataVector/Array such as `<4 x i32> <i32 0, i32 1, i32 1, i32 0>` or
//      `<4 x float> <...>`) were materialized as zero. cs:3dfe's light-list counter reset wrote (0,0,0) instead of
//      (0,1,1) indirect args, so the froxel light lists were never consumed and cs:9e8b overran them.
// v17: bindless texture table 8192 -> 65536 slots (slot mask in every shader); 0.1.37 overflowed it in the open world.
// v18: CONSTANTS_BLOCK_ID ConstantExprs (CE_GEP/CE_INBOUNDS_GEP/CE_CAST/CE_BINOP + poison undef) and GLSL.std.450
//      SMin/UMin/SMax/UMax opcode swap; fixes cs:aa95aea3ad5d prefixSum2[0] uninit + UMax(~4e9) instanceCount.
// v19: Clamp dynamic Function/Private/Workgroup array/vector OpAccessChain indices to [0, count-1]; fixes
//      speculative -1 PVTMEM indexing in cs:53f4e96f7f11 CalcSurfelShadow (and cs:aa95, cs:8bb1).
// v20: sample_compare_depth_2d* reads a Depth=1 image from bindless binding 6 (depth-compare views, D32 fallback)
//      through a compareEnable sampler from binding 7, with Grad (0,0) instead of Lod 0 (cs:53f4e96f7f11 SMMU
//      read-invalid faults); the structurizer moves loop exits out of the loop body (cs:a5598497d616 barriers
//      + return ended up inside a loop: 30 s ir3 hang). Bindless set layout grew to 8 bindings.
// v21: air.simd_{or,and,xor,min,max,sum} in vertex functions lower as a one-lane SIMD-group (the value itself)
//      instead of failing translation (vs:087fa3ce9f79 / vs:6b4f3350ece4 ran as stubs: missing meshes).
// v22: phi/select of pointers into different local arrays lower to a candidate index + shared indices,
//      expanded per root at each load/store (fs:6da953332021 emitted `OpPhi %ulong` of Function pointers:
//      invalid SPIR-V that segfaulted Turnip's compiler and read garbage via the device-address path).
// v23: guard BDA base pointers once at pointer load / dynamic GEP and share the guarded base across
//      constant-offset GEPs (<= 256 KiB), folding consecutive GEP constant offsets so Mesa Turnip can
//      vectorize contiguous scalar loads into 128-bit ldgb.4 instructions.
// v24: the BDA pointer guard works on the 32-bit halves of the address (no 64-bit sub/compare/add/select);
//      needs the runtime's 1 MiB-aligned null buffer.
// v25-v27: root-relative loads (OpPtrAccessChain on the guarded root), a 32-bit GEP experiment and its revert.
// v28: dynamic GEPs off a guarded root add a masked u32 word index (root mask: ~0 or 64 KiB in the null buffer)
//      instead of a 64-bit add + a second full guard; loads index the root with it (ldg base + register offset).
// v29: dual-source blending ([[color(0), index(1)]] -> Location 0 Index 1); dynamic GEP words taken as unsigned
//      only for provably non-negative indices (others: sign-extended 64-bit add); stores/atomics through a
//      redirected (nil / wild) pointer go to the write sink instead of the null buffer's zero region.
// v30: uniform constant-buffer loads (constant offset from a uniform `constant` root) hoisted into the entry block,
//      so Turnip's preamble keeps them in the constant file instead of per-fiber registers.
// v31: air.sample_texture_* honour level(x) / bias(x) (implicit LOD in fragment shaders), gradient(dPdx, dPdy) and
//      constant texel offsets; every sample used to read mip 0 with the offset dropped.
// v32: Metal SIMD-groups modelled as 32-lane clusters of the 64-wide wave (ballot/shuffle/reduce/first-lane),
//      simd_is_helper_thread and irconverter_discard via demote-to-helper; varyings linked by [[user(name)]]
//      instead of position, integer varyings flat and bit-exact, [[flat]]/[[centroid]]/[[no_perspective]]
//      honoured, [[clip_distance]] -> BuiltIn ClipDistance.
// v33: SIMD reads whose source lane is uniform per 32-lane cluster (broadcast_first, read-first-lane shuffles,
//      constant-lane shuffles) use two wave-uniform OpGroupNonUniformBroadcast + select, shuffle_up/down use relative
//      shuffles: v32's absolute shuffles with a per-cluster index became read-invocation loops in Turnip (cs:9e8b
//      3 -> 31-40 ms).
// v34: simd_broadcast_first heading a waterfall loop (compare with its own argument, non-matching lanes retry with
//      unchanged state) uses the wave-wide OpGroupNonUniformBroadcastFirst again: the per-SIMD-group select made
//      the loop body divergent (cs:9e8b 32 -> 48 regs, spills, 15.8 ms per frame in 0.1.78).
// v35: structured CFG lowers the join of a plain if/else as its OpSelectionMerge instead of a single-iteration
//      loop (cfg::PlanItem::sel); the 32-bit word of a simd_ballot is picked with two extracts + select instead
//      of OpVectorExtractDynamic.
// v36: loads from `constant` memory go through a PhysicalStorageBuffer Block whose member is NonWritable, so Turnip
//      may reorder them and move them into the preamble even in shaders that write buffers / images. The v34 note
//      was wrong about cs:9e8b: its 48 registers and spills date from v30 (0.1.75), whose hoisted constant loads
//      could not reach the preamble of a writing compute shader and stayed live from its top.
// v37: uniform constant-load chains (argument-buffer pointer chasing) are moved to the top of the entry block in
//      load-level order (hoist_uniform_constant_loads), so the per-draw preamble issues every addressable load per
//      memory round: fs:ebb0b26502a1 has 3 load levels but its preamble waited 12 rounds.
// v38: [[buffer(0..7)]] addresses come from push constants (kPcInlineBufs below) instead of the StageArgs table:
//      the first preamble round (table -> argument buffer address) is gone; IR3 of 0.1.92 still showed FS 7 / VS 6
//      memory rounds, the first being that table load.
// v39: [[early_fragment_tests]] (a string after the inputs node of !air.fragment) -> OpExecutionMode
//      EarlyFragmentTests. It was ignored: fragment functions that write buffers / textures ran, and wrote, for
//      fragments the depth / stencil test rejects, and ones that discard wrote depth only for kept fragments.
// v40: read_write UAV textures (access::read_write == 3 or read+written/fenced/atomically modified in the same
//      shader) read through binding 2/5 via OpImageRead (StorageImageReadWithoutFormat, Coherent) instead of
//      OpImageFetch on binding 0 (Adreno TP L1 sampled-image cache is not coherent with storage writes in one
//      dispatch, breaking FSR SPD luminance pyramid / RMW passes); air.fence_texture orders Device scope.
// v41: the compute grid clip (return for threads outside a dispatchThreads grid / extra workgroups) is placed after
//      the uniform constant-load chains at the top of the entry block instead of before them: behind the return the
//      chains were non-uniform control flow, so Turnip's preamble could not take them and every wave of a compute
//      shader chased its argument-buffer pointers and guarded them (IR3: 3-19 guards and 11-66 ldg per hot CS).
// v42: the same for compute shaders whose structured plan opens a loop-once wrapper (non-selection BlockBegin) before
//      the entry block's code: v41 stopped at that plan item and kept the clip on top (145 of 825 corpus CS, among
//      them the hot cs:2fc5a7958747 / cs:65a277fea359 of log 194215); the chain run now moves in front of it.
// v43: decorate the OpAccessChain, OpLoad, and OpSampledImage results of bindless texture/sampler accesses with
//      NonUniform (in addition to the slot index tid32/sid32), as required by SPV_EXT_descriptor_indexing and Mesa
//      Turnip's vtn_handle_texture (which checks SpvDecorationNonUniform on the loaded image/sampler/OpSampledImage
//      rather than the OpAccessChain index; without it Turnip left texture_non_uniform=0 and emitted .uniform samgq
//      for per-layer textures inside the 32-lane ClusteredReduce 32 multilayer G-buffer loop of fs:9f78cd2f40f3,
//      fs:51a44a809b0e, and fs:8b3c157a5d12, causing flickering 8x4/4x2 fragment rectangles across tile borders).
// v44: correctness round of the translator audit (docs/runtime-audit.md, phase 1):
//      * aggregate layout per the AIR DataLayout (arrays aligned like their element, structs like their most aligned
//        field): every ray generation kernel read IRDispatchRaysArgument past the miss table (hit group table,
//        dispatch size, resource heaps) at wrong offsets; no vertex / fragment / plain compute GEP changes
//        (tests/test_shaders/gep_layout_diff.cpp);
//      * LOAD / STORE carry the alignment the AIR record states instead of min(16, size);
//      * fcmp false / ord / uno / true, icmp eq / ne on i1, every i1 binary operator, trunc to i1 = bit 0 (also for
//        vectors), zext / sext of <N x i1> lane-wise; unknown predicates / operators fail the translation;
//      * unknown value-defining function records and unknown metadata records fail the translation (they shifted
//        value / metadata ids silently); DISTINCT_NODE is metadata code 5 (12 is GENERIC_DEBUG), and every
//        id-defining metadata record keeps a placeholder;
//      * pointer arithmetic on local pointers (a nonzero / dynamic first GEP index) is added to the base's array
//        index (clamped) or fails, instead of becoming a further access-chain index;
//      * sample_compare with an offset / bias / level above 0 / min_lod, a min_lod_clamp on any sample, a texture
//        write to a mip level above 0 fail instead of being ignored; [[position, invariant]] -> Invariant, other
//        unknown output attributes are logged.
// v45: the flattened-CFG ("dispatch loop") path and its workgroup barrier scheduler are gone (docs/runtime-audit.md,
//      S16): no shader of the game's two caches took it since the structurizer (v11). Compute shaders with
//      threadgroup barriers lose the unused Workgroup uint[3] it declared (319 of 825 corpus CS, 13 words each);
//      every other module is byte-identical to v44.
// v46: GPU round of the runtime audit (docs/runtime-audit.md, phase 4, measured with tools/qgl_probe/shader_stats.py):
//      * S11: sample_compare samples with an explicit Lod 0 instead of Grad (0,0),(0,0) (Turnip: same code; Qualcomm:
//        -0.2..-0.4 % instructions).
//      * S12: a store / atomic through a pointer the read path already guarded reuses that guarded root and its
//        mask (store_addr_of) instead of guarding the address again (Turnip: CS -4 %, the 254 changed FS -32 %
//        instructions; Qualcomm: -1 % / -5.7 %).
//      * S14: a merge construct whose body ends in one Switch, or is one loop left to the merge, is lowered without
//        the single-iteration loop around it, like the plain if/else join since v35 (PlanItem::sel).
constexpr uint32_t kShaderCacheVersion = 46;

// Push-constant layout shared by the translator and metal_runtime's PushConstantsData: 5 u64 members (StageArgs
// table addresses of VS / FS / CS, null buffer, texture-buffer table), then kPcInlineBufs u64 buffer addresses of
// the vertex or compute stage (member kPcFirstInlineBuf..) and kPcInlineBufs of the fragment stage.
constexpr uint32_t kPcFirstInlineBuf = 5;
constexpr uint32_t kPcInlineBufs = 8;
// GPU-fault deny lists are carried over from cache versions >= this one. Raise it to kShaderCacheVersion when a
// translator fix may cure shaders on the list, so they are retried once (v9 retried v8's: 85e8 hung on
// simdgroup barriers; v10 retries 704 / 7249, whose wild pointer reads the wild-address guard now catches;
// v11 retries 9e8b / 85e8 / 7249, which faulted or hung in flattened form; v12 retries 9e8b, whose loop over a
// light list never ended while the list builders ran as stubs, and 0cbe, blamed for a hang older than the
// breadcrumb window; v13 retries 85e8 / 9e8b / 704f / 6f86 / 28ef, blamed one per launch in a cascade under
// 0.1.12 while blits into texture buffers -- the light-list counters among them -- were silently dropped);
// v14 retries 704f / 85e8 / 5a84: the real cause was thread_index_in_threadgroup == 0 in every thread, so cs:9e8b
// appended each tile once per thread and ran its tile list over into the indirect-dispatch args);
// v16 retries everything: vector constants read as zero in every shader before it (light-list counter reset).
// v17 retries everything again: 0.1.37's cs:53f4 fault followed the bindless-table overflow.
// v18 retries fs:321008e15d34 and vs:8ff2864ab299 now that cs:aa95aea3ad5d initializes prefixSum2[0] and uses SMax.
// v19 retries cs:53f4e96f7f11 with clamped local array OpAccessChain indices and split heavy-dispatch submissions.
// v20 retries cs:53f4e96f7f11 (depth-compare sampling fixed) and cs:a5598497d616 (barriers out of the loop).
constexpr uint32_t kGpuFaultCarryFromVersion = 20;
// Retry without a cache version bump: deny-list lines are stamped "e<epoch>" when recorded, and lines older than
// this epoch (unstamped lines count as epoch 0) are dropped at load, so their shaders run for real once more.
// Epoch 1 (0.1.25): retries cs:9e8b, blamed in 0.1.24 when real depth buffers arrived (light-list counter
// investigation, docs/workarounds.md section 2).
// Epoch 2 (0.1.31): retries cs:9e8b again (faulted in 0.1.29: its counter is never reset); the run logs who
// writes the counter (BUFUTIL / LLMEM) before the fault.
// Epoch 3 (0.1.34): same retry; 0.1.31 confirmed the fault (frame 837, counter overflow).
// Epoch 4 (0.1.37): root cause fixed in 0.1.36 (compute PSOs now retain their MTLFunction, so the engine's
// ClearBufferCompute / CopyBufferCompute counter resets run); cs:9e8b gets its real code back.
// Epoch 5 (0.1.51): retries cs:53f4e96f7f11 (still faulting in 0.1.50 with v20 depth-compare sampling) with
// 53F4DIAG/53F4SLOT logging which shadow-map texture and sampler slot each dispatch references.
// Epoch 6 (0.1.120): entries blamed on Qualcomm's driver before the u64 split fix.
// Epoch 7 (0.1.122): cs:cb1171c82ba1 (light lists) retried on that driver with maximal reconvergence requested
// (no effect, withdrawn). Epoch 8 (0.1.124): retried with broadcasts that never name a lane that is not running.
// From 0.1.123 an entry also names its driver and applies only there.
// Epoch 9 (0.1.190): cs:9e8b1960c266 -- the volumetric fog -- was blamed once on Turnip (2026-11-26, between 19:50 and
// 20:41; the log of that run is lost) and ran as a stub there from then on: no volumetric fog, lighting wrong, and the
// fog volume never written, so distant geometry showed as black silhouettes (colourful garbage with heap aliasing)
// on Turnip only. Hours of race hunting followed before the stub was noticed (docs/optimization-audit-4.md, P6).
// Epoch 10 (cache v44): every entry retried after the translator correctness round (layout, alignment, decoder);
// a fault the old translation caused should not keep its shader a stub.
constexpr uint32_t kGpuFaultRetryEpoch = 10;
// A shader runs as a stub only after this many DEVICE_LOSTs blamed on it on one driver within the current epoch.
// The breadcrumb blame is a guess (the first unfinished unit; the heaviest shaders are the likeliest to be caught in
// flight), and one wrong guess disabled the fog for good. A shader that really faults costs one more crash.
constexpr uint32_t kGpuFaultStrikes = 2;

// Enables the on-disk SPIR-V cache used by translate_air_to_spirv(). Creates <root_dir>/v<N>/,
// removes stale v* siblings and returns the versioned directory ("" = cache disabled).
// Also loads <dir>/gpu_faults.txt: shaders listed there kGpuFaultStrikes times for `driver_tag` (the Vulkan driver of
// this run: "system" or the custom driver's library name) are translated as stubs; entries recorded on another driver
// stay in the file and do not apply.
std::string init_shader_disk_cache(const std::string& root_dir, const std::string& driver_tag = "system");
void get_shader_disk_cache_stats(uint64_t& hits, uint64_t& stores);

// Ahead-of-time translation (0.1.292): every vertex, fragment and compute function of the metallibs embedded in
// `files` (the game's shader cache files, read only) is translated into the SPIR-V disk cache unless its entry is
// already there, so the first newFunctionWithName of a shader the game has not used yet finds it on disk. Each file
// is done once per cache variant: <cache dir>/pretranslated.txt remembers path, size, mtime and the variant suffix.
// `stop` (may be null) ends the walk early. Call from a background thread; the cache must be initialised.
struct PretranslateStats {
    uint32_t files_done = 0, files_skipped = 0;  // walked now / already done in an earlier run
    uint64_t libs = 0, functions = 0, cached = 0, translated = 0, fallbacks = 0, failed = 0, other_stages = 0;
    uint64_t spirv_bytes = 0;
    double seconds = 0;
};
PretranslateStats pretranslate_metallib_files(const std::vector<std::string>& files, const std::atomic<bool>* stop);
// Shaders this run translates as stubs because of gpu_faults.txt (the game's picture is incomplete): shown in the
// in-game overlay; the launcher lists the file and can reset it.
uint32_t gpu_fault_stub_count();

// Appends a shader tag ("cs:<12 hex>", as in shader_stage_tag + shader_hash_hex(fn, 6)) that GPU forensics blamed
// for a DEVICE_LOST to gpu_faults.txt. Returns how many faults are now blamed on it with this driver (it runs as a
// stub from the next launch once that reaches kGpuFaultStrikes), or 0 when nothing was recorded.
uint32_t record_gpu_fault_shader(const std::string& tag, const std::string& context);

// Minimal valid stage module: vertex = degenerate position, fragment = magenta, compute = empty.
std::vector<uint32_t> build_stub_spirv(ShaderStage stage);

// Real implementations of the engine's runtime-compiled buffer helpers (CopyBufferCompute,
// CopyBufferRender, ClearBufferCompute, ClearBufferRender). Empty for any other name.
std::vector<uint32_t> build_buffer_util_spirv(const std::string& name);

// Global AIR->SPIR-V translation counters (process lifetime).
struct ShaderTranslationStats {
    // Index: 0 = vertex, 1 = fragment, 2 = compute, 3 = other stages.
    uint64_t translated[4]{};
    uint64_t fallback[4]{};
    uint64_t passthrough = 0;
    // Fallback reasons sorted by descending count (truncated to the requested size).
    std::vector<std::pair<std::string, uint64_t>> top_reasons;
};
void get_shader_translation_stats(ShaderTranslationStats& out, size_t max_reasons = 10);
uint64_t shader_translation_total();

// Short stage tag ("vs", "fs", "cs", "other") for logs and dump file names.
const char* shader_stage_tag(ShaderStage stage);
// Lowercase hex of the first `bytes` bytes of the metallib function hash.
std::string shader_hash_hex(const MetallibFunction& fn, size_t bytes = 8);

// Debug vertex stub: emits a fullscreen triangle from VertexIndex (vid 0..2), position only.
std::vector<uint32_t> build_debug_fullscreen_vs_spirv();

struct BitcodeRecord {
    enum class Kind { EnterSubblock, EndBlock, Record };
    Kind kind = Kind::Record;
    uint32_t block_id = 0;      // For EnterSubblock: subblock id; for Record/EndBlock: current block id
    uint32_t rec_code = 0;
    const std::vector<uint64_t>* ops = nullptr;
    const std::vector<uint8_t>* blob = nullptr;
};

// Shared LLVM Bitcode bitstream walker used by both summary inspection and AIR->SPIR-V lowering.
bool walk_llvm_bitcode(
    const uint8_t* data,
    size_t size,
    const std::function<void(const BitcodeRecord&)>& visitor,
    std::string& out_error);

// Full LLVM 15+ AIR bitcode IR -> SPIR-V 1.5 lowering (air_lower.hpp, air_lower*.cpp).
// `linked`: for a ray-generation kernel, the functions of its pipeline's MTLLinkedFunctions, in that order. They
// are built into the kernel's module; a function's index + 1 is the id by which visible / intersection function
// tables name it (0 = no function). See docs/raytracing.md, section 5.
// `linked_uses` (optional): per linked function, the number of call sites that got a copy of its body; 0 means no
// call of the kernel can reach it (wrong signature or another payload struct).
bool lower_air_bitcode_to_spirv(
    const MetallibFunction& fn,
    std::vector<uint32_t>& out_spirv,
    std::string& out_error,
    const std::vector<const MetallibFunction*>* linked = nullptr,
    std::vector<uint32_t>* linked_uses = nullptr);

// Ray tracing ABI shared by the translator and the runtime (docs/raytracing.md, section 5).
// Top-level acceleration structures: a descriptor array indexed by the low bits of the structure's gpuResourceID
// (Qualcomm's compiler rejects OpConvertUToAccelerationStructureKHR, so it cannot be an address). It is a set of
// its own, bound only for ray tracing pipelines: the shared set 0 and every other pipeline stay as they are.
constexpr uint32_t kRtAccelSet = 1;
constexpr uint32_t kRtAccelBinding = 0;
constexpr uint32_t kRtAccelSlots = 16;  // power of two
// A visible / intersection function table's gpuResourceID is the address of
//   { u32 count; u32 function_id[count]; u32 zero; }
// (the trailing zero is what an out-of-range index reads).

// Minimal SPIR-V 1.3/1.5 binary builder for Metal->Vulkan shader generation & tests.
class SpirvBuilder {
public:
    explicit SpirvBuilder(uint32_t addressing_model = 0 /* Logical */, uint32_t version = 0x00010300u);

    uint32_t alloc_id() { return next_id_++; }
    void add_capability(uint32_t cap);
    void add_extension(const char* ext);
    uint32_t import_ext_inst(const char* name);
    void set_memory_model(uint32_t addr_model, uint32_t mem_model);
    void add_entry_point(uint32_t exec_model, uint32_t fn_id, const char* name, const std::vector<uint32_t>& iface);
    void add_execution_mode(uint32_t fn_id, uint32_t mode, const std::vector<uint32_t>& params = {});
    void add_decorate(uint32_t target, uint32_t decoration, const std::vector<uint32_t>& params = {});
    void add_member_decorate(uint32_t struct_type, uint32_t member, uint32_t decoration, const std::vector<uint32_t>& params = {});

    uint32_t type_void();
    uint32_t type_bool();
    uint32_t type_int(uint32_t width, uint32_t signedness);
    uint32_t type_float(uint32_t width);
    uint32_t type_vector(uint32_t comp_type, uint32_t count);
    // Total bit width of an existing int/float scalar or vector type (0 = not one); creates nothing.
    uint32_t numeric_type_bits(uint32_t type_id) const;
    uint32_t type_array(uint32_t elem_type, uint32_t len_const_id);
    uint32_t type_runtime_array(uint32_t elem_type);
    uint32_t type_struct(const std::vector<uint32_t>& members);
    // A new struct type that is never returned by type_struct (for structs that get their own decorations).
    uint32_t type_struct_unique(const std::vector<uint32_t>& members);
    uint32_t type_pointer(uint32_t storage_class, uint32_t pointee);
    uint32_t type_function(uint32_t ret_type, const std::vector<uint32_t>& params);
    uint32_t type_image(uint32_t sampled_type, uint32_t dim, uint32_t depth, uint32_t arrayed, uint32_t ms, uint32_t sampled, uint32_t format);
    uint32_t type_sampler();
    // A type declared by its opcode alone: OpTypeAccelerationStructureKHR (5341), OpTypeRayQueryKHR (4472).
    uint32_t type_plain(uint16_t opcode);
    uint32_t type_sampled_image(uint32_t img_type);

    uint32_t const_bool(bool v);
    uint32_t const_u8(uint8_t v);
    uint32_t const_u16(uint16_t v);
    uint32_t const_u32(uint32_t v);
    uint32_t const_i32(int32_t v);
    uint32_t const_u64(uint64_t v);
    uint32_t const_i64(int64_t v);
    uint32_t const_f32(float v);
    uint32_t const_f16_bits(uint16_t bits);
    uint32_t const_null(uint32_t type_id);
    uint32_t const_undef(uint32_t type_id);
    uint32_t const_composite(uint32_t type_id, const std::vector<uint32_t>& constituents);
    // OpSpecConstant (32-bit scalar) decorated with SpecId; never deduplicated.
    uint32_t spec_const_u32(uint32_t type_id, uint32_t default_value, uint32_t spec_id);
    uint32_t spec_const_composite(uint32_t type_id, const std::vector<uint32_t>& constituents);
    uint32_t add_variable(uint32_t ptr_type_id, uint32_t storage_class, uint32_t initializer = 0);

    void begin_function(uint32_t ret_type_id, uint32_t fn_id, uint32_t fn_type_id);
    uint32_t add_label();
    void add_label_id(uint32_t id);
    void emit_op(uint16_t opcode, const std::vector<uint32_t>& operands);
    size_t emit_placeholder_op(uint16_t opcode, size_t operand_count);
    void patch_function_word(size_t idx, uint32_t val);
    void end_function();
    // Current size (in words) of the function section; used as an insertion mark.
    size_t function_words() const { return functions_.size(); }
    // Inserts raw instruction words into the function section at `pos` (e.g. late OpVariables at the
    // top of the entry block). Invalidates placeholder indices located after `pos`.
    void insert_function_words(size_t pos, const std::vector<uint32_t>& words);
    // Result type of an id produced by emit_op() (0 when unknown, e.g. constants and globals).
    uint32_t result_type_of(uint32_t id) const;

    std::vector<uint32_t> finalize() const;

private:
    static void push_word(std::vector<uint32_t>& out, uint16_t opcode, const std::vector<uint32_t>& words);
    static void push_str(std::vector<uint32_t>& out, const char* s);

    uint32_t next_id_ = 1;
    uint32_t version_ = 0x00010300u;
    uint32_t addr_model_ = 0;
    uint32_t mem_model_ = 1;  // GLSL450
    std::vector<uint32_t> caps_;
    std::vector<uint32_t> exts_;
    std::vector<uint32_t> ext_imports_;
    std::vector<uint32_t> entry_points_;
    std::vector<uint32_t> exec_modes_;
    std::vector<uint32_t> annotations_;
    std::vector<uint32_t> types_consts_;
    std::vector<uint32_t> functions_;
    std::unordered_map<uint32_t, uint32_t> fn_result_types_;

    std::unordered_set<uint32_t> cap_set_;
    std::unordered_set<std::string> ext_set_;
    uint32_t t_void_ = 0;
    uint32_t t_bool_ = 0;
    uint32_t t_sampler_ = 0;
    std::unordered_map<uint32_t, uint32_t> t_plain_;
    std::unordered_map<uint64_t, uint32_t> t_ints_;
    std::unordered_map<uint32_t, uint32_t> t_floats_;
    std::unordered_map<uint64_t, uint32_t> t_vecs_;
    std::unordered_map<uint64_t, uint32_t> t_arrays_;
    std::unordered_map<uint32_t, uint32_t> t_rarrays_;
    std::unordered_map<uint64_t, uint32_t> t_ptrs_;
    std::unordered_map<uint32_t, uint32_t> t_sampled_imgs_;
    std::unordered_map<std::string, uint32_t> t_structs_;
    std::unordered_map<std::string, uint32_t> t_funcs_;
    std::unordered_map<std::string, uint32_t> t_imgs_;
    uint32_t c_true_ = 0;
    uint32_t c_false_ = 0;
    std::unordered_map<uint32_t, uint32_t> c_u32_;
    std::unordered_map<int32_t, uint32_t> c_i32_;
    std::unordered_map<uint64_t, uint32_t> c_u64_;
    std::unordered_map<uint32_t, uint32_t> c_f32_;
    std::unordered_map<uint16_t, uint32_t> c_f16_;
    std::unordered_map<uint32_t, uint32_t> c_null_;
    std::unordered_map<uint32_t, uint32_t> c_undef_;
};

}  // namespace cyport::gfx::metal
