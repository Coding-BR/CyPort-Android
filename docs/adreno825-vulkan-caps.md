# Отчёт Gate 3: Возможности Vulkan на Adreno 825 (OPPO K13 Turbo Pro, Android 16)

Снято приложением `probes/device_probe` (`com.cyport.android.probe`) напрямую на устройстве `PLE110`.

## GPU и драйвер
- **GPU**: `Adreno (TM) 825` (`vendorID=0x5143`, `deviceID=0x44030000`)
- **Instance API**: `1.4.0`
- **Device API**: `1.3.284`
- **Драйвер**: Qualcomm Technologies Inc. Adreno Vulkan Driver (`06/11/26`, Compiler `E031.47.18.56`, `driverVersion=0x8032004d`)

## Память и ключевые лимиты
- **Memory Heaps**:
  - `Heap[0]`: **11,170 MiB** (`DEVICE_LOCAL`)
  - `Heap[1]`: **4,095 MiB** (`DEVICE_LOCAL`)
- **Лимиты**:
  - `maxImageDimension2D = 16384`
  - `maxBoundDescriptorSets = 7`
  - `maxPerStageDescriptorSampledImages = 16,777,216` (поддержка bindless)
  - `maxDescriptorSetSampledImages = 16,777,216`
  - `maxPushConstantsSize = 256` байт
  - `maxComputeWorkGroupInvocations = 1024`
  - `maxSamplerAnisotropy = 16`
  - `timestampPeriod = 52.0833 ns`

## Ключевые аппаратные фичи
- `textureCompressionBC = 1` (нативная поддержка BC1, BC3, BC4, BC5, BC6H, BC7!)
- `textureCompressionASTC_LDR = 1`
- `descriptorIndexing = 1`
- `timelineSemaphore = 1`
- `bufferDeviceAddress = 1`
- `scalarBlockLayout = 1`
- `dynamicRendering = 1`
- `synchronization2 = 1`
- `multiDrawIndirect = 1`
- `samplerAnisotropy = 1`

## Ключевые расширения (из 165 доступных)
- `VK_KHR_dynamic_rendering`, `VK_KHR_dynamic_rendering_local_read`
- `VK_KHR_synchronization2`, `VK_KHR_timeline_semaphore`
- `VK_EXT_descriptor_indexing`, `VK_EXT_descriptor_buffer`, `VK_KHR_push_descriptor`, `VK_EXT_mutable_descriptor_type`
- `VK_KHR_buffer_device_address`, `VK_EXT_scalar_block_layout`
- `VK_EXT_depth_clip_control`, `VK_EXT_depth_clamp_zero_one` (критично для согласования Z `[0..1]` Metal → Vulkan)
- `VK_EXT_robustness2`, `VK_EXT_custom_border_color`, `VK_EXT_pipeline_creation_cache_control`
- `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`

## Поддержка форматов текстур и рендер-таргетов
Все ключевые форматы `sampled=1`:
- Color / HDR attachments (`sampled=1, attachment=1`): `R8G8B8A8_UNORM/SRGB`, `B8G8R8A8_UNORM/SRGB`, `R16G16B16A16_SFLOAT`, `B10G11R11_UFLOAT_PACK32`, `A2B10G10R10_UNORM_PACK32`, `R32_SFLOAT`
- Depth / Stencil (`sampled=1, attachment=1`): `D32_SFLOAT`, `D24_UNORM_S8_UINT`, `D32_SFLOAT_S8_UINT`
- Compressed (`sampled=1`): `BC1`, `BC3`, `BC4`, `BC5`, `BC6H`, `BC7`, `ASTC_4x4`, `ETC2`

## Базовый рендер-тест
- `[Triangle Render Test]`: **PASS** (`frames=60`, `extent=2362x1080`, `total_ms=701.952`, `avg_ms=11.6992` ms/кадр).
