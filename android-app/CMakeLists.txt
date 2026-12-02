cmake_minimum_required(VERSION 3.22.1)
project(cyport LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(RUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../runtime")

# CPU baseline of every library below, the same as ARCH_FLAGS in tools/build_apk.py (docs/runtime-audit.md, 3.8): LSE
# atomics (ldadd / cas / swp) and LDAPR inline instead of the NDK's ARMv8.0 outline helpers (__aarch64_ldadd8_acq_rel
# ...). The game binary itself needs ARMv8.5. add_compile_options reaches C, C++ and asm of the targets declared after it.
add_compile_options(-march=armv8.2-a+lse+rcpc)

# The source lists of the two add_library() calls below are the single description of what goes into the native
# libraries: tools/build_apk.py (the build that produces every APK) reads them from this file. Keep one source per
# line, either "${RUNTIME_DIR}/<path>" or a path relative to android-app/.
add_library(cyport SHARED
    src/main/cpp/jni_bridge.cpp
    "${RUNTIME_DIR}/core/logger.cpp"
    "${RUNTIME_DIR}/core/device_info.cpp"
    "${RUNTIME_DIR}/core/trampoline_pool.cpp"
    "${RUNTIME_DIR}/loader/macho_parser.cpp"
    "${RUNTIME_DIR}/loader/symbol_resolver.cpp"
    "${RUNTIME_DIR}/loader/tls_manager.cpp"
    "${RUNTIME_DIR}/loader/macho_mapper.cpp"
    "${RUNTIME_DIR}/loader/macho_unwind.cpp"
    "${RUNTIME_DIR}/loader/dyld_compat.cpp"
    "${RUNTIME_DIR}/darwin/darwin_errno_fs.cpp"
    "${RUNTIME_DIR}/darwin/darwin_memory.cpp"
    "${RUNTIME_DIR}/darwin/darwin_threads.cpp"
    "${RUNTIME_DIR}/darwin/darwin_sync.cpp"
    "${RUNTIME_DIR}/darwin/darwin_dispatch.cpp"
    "${RUNTIME_DIR}/darwin/darwin_sysctl_env.cpp"
    "${RUNTIME_DIR}/darwin/darwin_signals.cpp"
    "${RUNTIME_DIR}/darwin/darwin_crt.cpp"
    "${RUNTIME_DIR}/darwin/libcxx_bridge.cpp"
    "${RUNTIME_DIR}/objc/objc_runtime.cpp"
    "${RUNTIME_DIR}/frameworks/frameworks_core.cpp"
    "${RUNTIME_DIR}/frameworks/frameworks_ext.cpp"
    "${RUNTIME_DIR}/audio/audio_shim.cpp"
    "${RUNTIME_DIR}/graphics/vulkan/vk_context.cpp"
    "${RUNTIME_DIR}/graphics/vulkan/gpu_allocator.cpp"
    "${RUNTIME_DIR}/graphics/vulkan/vk_dispatch.cpp"
    "${RUNTIME_DIR}/graphics/vulkan/vk_driver_loader.cpp"
    "${RUNTIME_DIR}/graphics/vulkan/gpu_turbo.cpp"
    "${RUNTIME_DIR}/graphics/vulkan/perf_hint.cpp"
    "${RUNTIME_DIR}/graphics/framegen/lsfg_host.cpp"
    "${RUNTIME_DIR}/graphics/metal/metal_shaders.cpp"
    "${RUNTIME_DIR}/graphics/metal/air_decode.cpp"
    "${RUNTIME_DIR}/graphics/metal/air_layout.cpp"
    "${RUNTIME_DIR}/graphics/metal/air_const_hoist.cpp"
    "${RUNTIME_DIR}/graphics/metal/air_rt_link.cpp"
    "${RUNTIME_DIR}/graphics/metal/air_lower.cpp"
    "${RUNTIME_DIR}/graphics/metal/air_lower_interface.cpp"
    "${RUNTIME_DIR}/graphics/metal/air_lower_memory.cpp"
    "${RUNTIME_DIR}/graphics/metal/air_lower_cfg.cpp"
    "${RUNTIME_DIR}/graphics/metal/air_lower_ops.cpp"
    "${RUNTIME_DIR}/graphics/metal/air_lower_textures.cpp"
    "${RUNTIME_DIR}/graphics/metal/air_lower_builtins.cpp"
    "${RUNTIME_DIR}/graphics/metal/spirv_relaxed.cpp"
    "${RUNTIME_DIR}/graphics/metal/air_cfg_struct.cpp"
    "${RUNTIME_DIR}/graphics/metal/metal_runtime.cpp"
    "${RUNTIME_DIR}/game/cp2077_runner.cpp"
    "${RUNTIME_DIR}/game/cp2077_markers.cpp"
    "${RUNTIME_DIR}/game/bink_trace.cpp"
    "${RUNTIME_DIR}/game/cp2077_cvars.cpp"
    "${RUNTIME_DIR}/game/cp2077_memory_budget.cpp"
)

target_include_directories(cyport PRIVATE "${RUNTIME_DIR}")
# Nothing interposes the runtime's exported symbols (the guest binds through SymbolResolver, not ELF lookup), so
# calls between them may be direct and inlined. No (Thin)LTO: top-level asm (objc_msgSend) references
# cyp_objc_imp_cache / cyp_objc_lookup_imp by name, and LTO may internalize and rename such symbols.
target_compile_options(cyport PRIVATE -fno-semantic-interposition)
# Lock discipline checked at build time (runtime/core/thread_annotations.hpp).
target_compile_options(cyport PRIVATE -Wthread-safety -D_LIBCPP_ENABLE_THREAD_SAFETY_ANNOTATIONS)
# No vulkan: entry points are loaded at run time (runtime/graphics/vulkan/vk_dispatch.hpp).
target_link_libraries(cyport PRIVATE android dl aaudio log)

# Custom Vulkan driver hook (see docs/custom_drivers.md): -z global, no libc++.
add_library(cyp_vkhook SHARED "${RUNTIME_DIR}/graphics/vulkan/vk_driver_hook.cpp")
target_include_directories(cyp_vkhook PRIVATE "${RUNTIME_DIR}")
target_compile_options(cyp_vkhook PRIVATE -fno-exceptions -fno-rtti -fvisibility=hidden -fvisibility-inlines-hidden)
target_link_options(cyp_vkhook PRIVATE -nostdlib++ -Wl,-z,global)
target_link_libraries(cyp_vkhook PRIVATE dl log)

# LSFG frame generation, a library of its own (runtime/third_party/README.md): Bannerlator's port of the Lossless
# Scaling 3.1 shader chain (GPL-3.0) and DXVK's DXBC -> SPIR-V translator (zlib) that turns the shaders of the player's
# own Lossless.dll into Vulkan shaders. libcyport.so does not link it: graphics/framegen/lsfg_host.cpp opens it with
# dlopen only when the launcher passed a Lossless.dll, and talks to it through the C functions of lsfg_bridge.h.
add_library(cyp_lsfg SHARED
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_alpha.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_beta.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_bridge.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_chain.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_common.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_delta.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_dll.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_dxbc.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_engine.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_gamma.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_generate.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_governor.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_mipmaps.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_pacer.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_probe.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_shaders.cpp"
    "${RUNTIME_DIR}/third_party/lsfg/lsfg_vkd.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/dxbc/dxbc_analysis.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/dxbc/dxbc_chunk_isgn.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/dxbc/dxbc_chunk_shex.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/dxbc/dxbc_common.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/dxbc/dxbc_compiler.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/dxbc/dxbc_decoder.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/dxbc/dxbc_defs.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/dxbc/dxbc_header.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/dxbc/dxbc_module.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/dxbc/dxbc_names.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/dxbc/dxbc_reader.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/dxbc/dxbc_util.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/spirv/spirv_code_buffer.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/spirv/spirv_module.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/util/util_log.cpp"
    "${RUNTIME_DIR}/third_party/dxbc/src/util/util_string.cpp"
)
set_target_properties(cyp_lsfg PROPERTIES CXX_STANDARD 17)
target_include_directories(cyp_lsfg PRIVATE
    "${RUNTIME_DIR}/third_party/lsfg"
    "${RUNTIME_DIR}/third_party/dxbc/include/dxbc"
    "${RUNTIME_DIR}/third_party/dxbc/include/spirv"
    "${RUNTIME_DIR}/third_party/dxbc/include/util"
    "${RUNTIME_DIR}/third_party/dxbc/include/dxvk")
# Third-party code as it came (-w); only the lsfgb_* functions are exported. The engine's logcat lines are redirected
# into the runtime's log by lsfg_log_redirect.h.
target_compile_options(cyp_lsfg PRIVATE -fexceptions -frtti -fvisibility=hidden -w -DNDEBUG -DVK_NO_PROTOTYPES=1
    -DVK_USE_PLATFORM_ANDROID_KHR -include "${RUNTIME_DIR}/third_party/lsfg/lsfg_log_redirect.h")
target_link_libraries(cyp_lsfg PRIVATE log)
