# Кастомные Vulkan-драйверы (adrenotools-style), GPU Turbo, TU_DEBUG

Начиная с 0.1.51 рантайм не линкуется с `-lvulkan`: все Vulkan entry points берутся из загрузчика,
выбранного во время запуска. Это позволяет подставить пользовательский драйвер (Mesa Turnip, сборки
Qualcomm) вместо вендорского `vulkan.adreno.so` без root.

Подход взят из libadrenotools / liblinkernsbypass (bylaws, BSD-2-Clause) только как источник идеи.
Реализация в `runtime/graphics/vulkan/` написана с нуля.

## Файлы

| Файл | Роль |
|---|---|
| `vk_dispatch.hpp/.cpp` | X-macro список из 108 функций; hidden `PFN_vkX vkX`-глобалы; загрузка через `dlsym`, недостающие — через `vkGetInstanceProcAddr` (каждая неразрешённая пишется в лог) |
| `vk_context.cpp` `create_instance()` | сначала кастомный загрузчик, при любой ошибке — явный лог и системный `libvulkan.so` |
| `vk_driver_loader.cpp` | обход ограничений linker namespace, загрузка хука и приватной копии libvulkan |
| `vk_driver_hook.cpp` → `libcyp_vkhook.so` | хук `android_load_sphal_library` / `android_dlopen_ext` (`-z global`, без libc++) |
| `vk_unique_dlopen.hpp` | копия .so в memfd с пропатченным `DT_SONAME` (байты сверяются до записи) |
| `vk_driver_hook_abi.hpp` | контракт между рантаймом и хуком |
| `gpu_turbo.cpp` | KGSL `PWRCTRL` ioctl |
| `android-app/.../DriverStore.kt` | установка .zip-пакетов в `filesDir/drivers/<id>/` |
| `android-app/.../TuDebugFlags.kt` | список флагов TU_DEBUG |

## Цепочка загрузки

1. `libdl dlopen()` = `mov x2, x30; bl __loader_dlopen@plt`. На устройстве (OPPO PLE110, SDK 36):
   `d503233f a9bf7bfd 910003fd d50320ff aa1e03e2 9400009a`. Инструкции перед BL сверяются.
   Затем PLT-заглушка (`adrp x16 / ldr x17,[x16,#off] / add x16 / br x17`) декодируется до слота GOT.
   PLT не вызывается: libdl защищён BTI, а в PLT нет `bti c`.
2. `__loader_dlopen("ld-android.so" / "libdl_android.so", RTLD_NOW, caller=&dlopen)` открывает символы
   `__loader_android_create_namespace`, `..._get_exported_namespace`, `..._link_namespaces`,
   `..._link_namespaces_all_libs`.
3. Создаётся `cyp-vk-loader`: SHARED-клон default namespace, путь поиска — каталог нативных библиотек APK.
   Он связывается со всеми библиотеками `cyp-default-copy`. Связать с null нельзя: на SDK 36 это даёт
   ошибку «namespace_to is null».
4. В `cyp-vk-loader` загружаются `libcyp_vkhook.so` (с `RTLD_GLOBAL`) и копия `/system/lib64/libvulkan.so`
   из memfd. В копии soname `libvulkan.so` меняется на `000vulkan.so`, имя загрузки — `cyp_vk_NNN.so`.
   Импорты копии `android_load_sphal_library` и `android_dlopen_ext` связываются с хуком.
5. На `vkCreateInstance` загрузчик запрашивает `vulkan.adreno.so`. Хук создаёт namespace
   `cyp-vk-driver`: SHARED, родитель — `sphal`, путь поиска — каталог драйвера. В него из memfd грузится
   выбранный HAL с уникальным soname: HWUI мог уже загрузить вендорский драйвер в sphal.
6. Рантайм читает `cyp_vkhook_status()`. Если инстанс создан, но кастомный HAL не загружен, инстанс
   уничтожается и используется системный драйвер. Это тоже пишется в лог.

Проверено на устройстве (0.1.53, лог `mac2droid_20261124_042157.log`):
`Driver [custom:libvulkan_freedreno.so]: id=18 name='turnip Mesa driver' info='Mesa 27.0.0-devel'`
на `Adreno (TM) 825 (api 1.4.368)`.

## Пакеты драйверов

Формат проверен на реальных архивах из `/sdcard/Download`:

- `meta.json` и `.so` в корне архива: Turnip v27, qcom-800.64, 891.11, 8Elite2-842.6;
- платформенные подкаталоги, например `android/meta.json` и `android/libvulkan_freedreno.so` рядом с
  `linux/…` (DD-Turnip). Каталог `linux/` игнорируется.

Файл драйвера берётся из поля `libraryName` в `meta.json`. Если `meta.json` нет, берётся первый `.so`,
в имени которого есть `vulkan`.

Перед установкой проверяется:
- что файл — ELF64 для AArch64;
- что пути в архиве не выходят за каталог установки (защита от path traversal).

Пакеты Qualcomm переименовывают зависимости (`notgsl.so`, `vkbgsl.so` …), поэтому они ищутся в
каталоге драйвера. Рантайм выставляет его как `ld_library_path` namespace драйвера.

## GPU Turbo

`open("/dev/kgsl-3d0")` (на устройстве узел имеет права `crw-rw-rw-`), затем
`IOCTL_KGSL_SETPROPERTY`: `_IOW(0x09, 0x32, kgsl_device_getproperty)`, `type = KGSL_PROP_PWRCTRL (0xE)`,
значение 0 (turbo) или 1 (обычный режим). fd остаётся открытым до конца процесса. Результат и errno
пишутся в лог (`CYP_TURBO`). Выполняется ли ioctl в обход SELinux на этой прошивке, на устройстве ещё
не проверено.

## TU_DEBUG

`setenv("TU_DEBUG", …)` вызывается до загрузки драйвера. Turnip читает переменную через
`os_get_option` при первом `vkCreateInstance`.

Флаги взяты из `tu_debug_options[]` в Mesa main (`src/freedreno/vulkan/tu_util.cc`). Ещё два флага,
`noconform` и `deck_emu`, взяты из списка Bannerlator (`EnvVarsEditor.kt`): в Mesa main их уже нет,
поэтому их понимают только сборки на старой базе Mesa. Пресет Bannerlator: `noconform,sysmem`
(их `Container.DEFAULT_ENV_VARS`). Проприетарные драйверы Qualcomm эту переменную игнорируют.
