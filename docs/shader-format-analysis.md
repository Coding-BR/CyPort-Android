# Анализ формата шейдеров Cyberpunk 2077 (macOS ARM64) — закрытие Gate 3

Проверено на реальных файлах игры из распакованной директории `engine/`:
- `staticshadermsl.metallib` (32,400 байт) — 1 контейнер `MTLB`, 2 модуля LLVM bitcode (`BC\xc0\xde`).
- `staticshadermetal_final.cache` (19,367,544 байт) — **1,277** встроенных контейнеров `MTLB`, каждый содержит LLVM bitcode.
- `shadermetal_final.cache` (~268 MiB) — основной кэш шейдеров.

## Формат шейдеров
Дизассемблирование извлечённого bitcode через `llvm-dis` показало:
- **Контейнер**: Apple `MTLB` (`.metallib`) с таблицей функций (`NAME`, `TYPE`, `HASH`, `OFFT`, `VERS`, `MDSZ`, `RFLT`).
- **Полезная нагрузка**: стандартный **LLVM Bitcode** (`de c0 17 0b ...`) с target triple `air64-apple-macosx15.0.0` (Apple Intermediate Representation, сгенерированный из DXIL через `metal-shaderconverter`, о чём также свидетельствуют типы `%dx.types.CBufRet.i32` и `irconverter.*`).
- **Привязка ресурсов**: `addrspace(1)` (device / textures / buffers), `addrspace(2)` (constant / descriptor tables `%struct__desc`), `addrspace(3)` (threadgroup shared memory), интринсики `@air.*` (`read_texture_*`, `write_texture_*`, `wg.barrier`, `simdgroup.barrier`, `quad_shuffle_*`, `atomic.*`), метаданные `!air.version`, `!air.language_version`, `!air.kernel` / `!air.vertex` / `!air.fragment`.

## Выбранный путь трансляции в Vulkan (без тяжёлых сторонних прослоек)
1. **Чтение контейнера**: компактный собственный парсер `MTLB` на C++20 (извлекает имена функций, типы стадий, бинарный bitcode).
2. **Декодирование LLVM Bitcode → SPIR-V**:
   - Минимальный собственный парсер LLVM Bitcode / IR-транслятор (AIR → SPIR-V), ориентированный строго на реально используемое подмножество `@air.*` интринсиков и адресных пространств игры.
   - На Adreno 825 подтверждены ключевые расширения Vulkan (`VK_KHR_buffer_device_address`, `VK_EXT_scalar_block_layout`, `VK_EXT_descriptor_indexing`, `VK_EXT_depth_clip_control`), что позволяет маппить 64-битные descriptor tables (`%struct__desc`) и zero-to-one Z напрямую без сложных эмуляций.
   - Кэширование скомпилированных SPIR-V модулей и `VkPipeline` на диск по `HASH` из `MTLB`.
