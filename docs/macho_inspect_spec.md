# Спецификация Этапа 0–1: `macho_inspect`, `vulkan_probe` и `macho_test`

Этот документ определяет точный объём работ для первого практического шага: извлечь реальные факты из бинарника Cyberpunk 2077 (macOS ARM64) и целевого устройства OPPO K13 Turbo Pro до написания основного runtime.

---

## 1. Предварительный шаг (Этап 0): Безопасное извлечение бинарника из `game/`

В [game/](../game/) сейчас находятся инсталляторы `.pkg` и split-тома `GameData_*` версии 2.5 macOS.

### Правила:
1. Папка `game/` (junction на `C:\Users\user\Documents\Ports\CyPort-Android\game`) открывается **только на чтение**.
2. Скрипт извлечения (например, `tools/extract_binary.py`) читает `.pkg` (XAR/cpio/pbzx) или нужный том и извлекает **только**:
   - главный исполняемый Mach-O файл Cyberpunk 2077 (`Contents/MacOS/Cyberpunk2077`),
   - вложенные `.dylib` / `.framework` из `Contents/Frameworks/` (если есть),
   - списки/манифесты шейдеров и `Info.plist` (для точного определения версии игры и SDK).
3. Результат извлечения складывается строго в `work/cp2077_bin/` (игнорируется `.gitignore`). Полная распаковка десятков гигабайт игровых архивов на данном этапе не требуется.

---

## 2. Модуль 1: `tools/macho_inspect`

**Язык**: Python 3 (чистый стандартный бинарный парсер `struct` без тяжёлых зависимостей; при желании сверка с `llvm-objdump`/`llvm-readobj`).

### 2.1. Какие структуры Mach-O читать
1. **Заголовок (`mach_header_64`)**:
   - проверка magic (`0xFEEDFACF` / fat header `0xCAFEBABE` / `0xCAFEBABF` с извлечением `CPU_TYPE_ARM64` / `arm64e`),
   - `cpusubtype`, `filetype` (`MH_EXECUTE`, `MH_DYLIB`), `ncmds`, `sizeofcmds`, `flags` (`MH_PIE`, `MH_TWOLEVEL`, `MH_DYLDLINK`, `MH_HAS_TLV_DESCRIPTORS` и др.).
2. **Load Commands**:
   - `LC_SEGMENT_64` и `section_64`: имена сегментов/секций (`__TEXT`, `__DATA`, `__DATA_CONST`, `__LINKEDIT`), виртуальные адреса (`vmaddr`, `vmsize`), смещения (`fileoff`, `filesize`), флаги прав (`initprot`, `maxprot`), особенно:
     - `__TEXT.__text`, `__TEXT.__stubs`, `__TEXT.__stub_helper`,
     - `__TEXT.__unwind_info`, `__TEXT.__eh_frame`,
     - `__DATA.__thread_vars`, `__DATA.__thread_data`, `__DATA.__thread_bss` (TLS!),
     - `__DATA.__objc_*` и `__DATA_CONST.__objc_*` (`classlist`, `catlist`, `protolist`, `selrefs`, `classrefs`, `superrefs`, `msgrefs`),
     - `__TEXT.__objc_methname`, `__TEXT.__objc_classname`, `__TEXT.__objc_methtype`.
   - `LC_LOAD_DYLIB`, `LC_LOAD_WEAK_DYLIB`, `LC_REEXPORT_DYLIB`, `LC_LOAD_UPWARD_DYLIB`, `LC_LAZY_LOAD_DYLIB`: имена, версии, пути (`@rpath`, `@executable_path`, `/System/Library/Frameworks/...`, `/usr/lib/...`).
   - `LC_RPATH`.
   - `LC_MAIN` (точка входа `entryoff`, `stacksize`) и/или `LC_UNIXTHREAD`.
   - `LC_SYMTAB` и `LC_DYSYMTAB` (таблица символов, string table, indirect symbols для stubs/GOT).
   - `LC_DYLD_INFO` / `LC_DYLD_INFO_ONLY` (rebase, bind, weak_bind, lazy_bind, export trie).
   - `LC_DYLD_CHAINED_FIXUPS` и `LC_DYLD_EXPORTS_TRIE` (современный формат fixups в macOS 12+ / ARM64!).
   - `LC_BUILD_VERSION` / `LC_VERSION_MIN_MACOSX` (версия SDK и минимальная macOS).
   - `LC_UUID`, `LC_FUNCTION_STARTS`, `LC_DATA_IN_CODE`, `LC_CODE_SIGNATURE`.
3. **Поиск сведений о Metal и шейдерах**:
   - Все импортируемые символы из `Metal.framework`, `MetalKit`, `QuartzCore` (`CAMetalLayer`), `CoreGraphics`, `Foundation`, `AppKit`, `IOKit`, `CoreAudio`, `GameController`.
   - Все ObjC-селекторы и ссылки на классы, относящиеся к `MTL*` / `MTK*` / `CAMetal*` / `NS*` / `IO*` / `GC*`.
   - Поиск сигнатур встроенных библиотек шейдеров (`MTLB` magic в секциях бинарника или строковых литералов путей к `.metallib` / `.metal` / `newLibraryWithData:` / `newFunctionWithName:` / `newLibraryWithSource:`).

### 2.2. Какие отчёты генерировать
`macho_inspect` должен создавать читаемые Markdown-отчёты в `docs/` и машиночитаемый JSON-индекс в `work/inspect_report.json`:

1. [docs/dependencies.md](dependencies.md):
   - базовая сводка по бинарнику (архитектура, entry point, flags, `LC_BUILD_VERSION`, размер сегментов),
   - полный перечень `LC_LOAD_*DYLIB` с группировкой (системные Apple vs поставляемые игрой),
   - карта секций (особенно TLS, unwind, ObjC).
2. [docs/required-symbols.md](required-symbols.md):
   - все внешние импорты, сгруппированные по библиотеке/фреймворку (`libSystem.B.dylib`, `libc++.1.dylib`, `libobjc.A.dylib`, `Foundation`, `AppKit`, `IOKit`, `CoreAudio`, `Metal`, и т.д.),
   - статистика по категориям POSIX/Mach/dyld/pthread/dispatch/math для оценки объёма `runtime/darwin/`.
3. [docs/objc-metadata.md](objc-metadata.md):
   - список внешних и внутренних ObjC-классов, используемых селекторов (`__objc_selrefs`), протоколов.
4. [docs/metal-api-usage.md](metal-api-usage.md):
   - точный перечень Metal-функций, ObjC-классов/селекторов Metal и найденных упоминаний шейдерных библиотек (`MTLB` / `.metallib` / компиляция в runtime).

### 2.3. Как отчёты используются дальше
- `required-symbols.md` → чеклист реализации для `runtime/darwin/` и `tools/android_retarget.py`.
- `objc-metadata.md` → точный контракт для `runtime/objc/` и `runtime/frameworks/` (в паре с `CyPort/shim/MacShim.m`).
- `dependencies.md` → входные данные для `Mach-O Loader` (формат fixups: классический `dyld_info` или `chained_fixups`, размер TLS, наличие `eh_frame`/`unwind_info`).
- `metal-api-usage.md` → основа архитектуры `Metal → Vulkan` и шейдерного транслятора.

---

## 3. Модуль 2: `vulkan_probe` (Этап 1, Gate 3)

Небольшой Android APK (Kotlin + C++20/JNI + Vulkan), запускаемый на OPPO K13 Turbo Pro:
- Выводит в лог/экран и сохраняет в отчёт `docs/adreno825-vulkan-caps.md`:
  - `VkPhysicalDeviceProperties` (имя GPU, `apiVersion`, `driverVersion`, лимиты дескрипторов/push constants/compute workgroups),
  - список `VkExtensionProperties` (в частности `VK_KHR_dynamic_rendering`, `VK_EXT_descriptor_indexing`, `VK_KHR_synchronization2`, `VK_KHR_timeline_semaphore`, `VK_EXT_robustness2`, `VK_EXT_custom_border_color`, и т.д.),
  - `VkPhysicalDeviceMemoryProperties` (heaps и memory types),
  - поддержку форматов текстур (BC1–BC7, ASTC, depth/stencil форматы, sRGB),
  - результат базового теста: создание `VkSwapchainKHR` на `ANativeWindow` + рендер цветного треугольника.

---

## 4. Модуль 3: `macho_test` (Этап 1, Gate 1)

Минимальный тестовый стенд для проверки исполняемости загружаемого ARM64 Mach-O кода на Android 16 без root:
- Небольшой эталонный ARM64 Mach-O объект/бинарник (собранный отдельно или сгенерированный минимальным скриптом), экспортирующий тестовую функцию.
- Минимальный прототип C++ загрузчика в Android-тесте проверяет:
  1. `mmap` с `PROT_READ | PROT_WRITE` (анонимный и, при необходимости, `memfd_create` / file-backed),
  2. копирование тестового ARM64-машинного кода,
  3. переключение на `PROT_READ | PROT_EXEC` через `mprotect` + `__builtin___clear_cache`,
  4. вызов функции с передачей callback-указателя на C++ функцию (эмуляция импорта),
  5. работу внутри `pthread` (проверка, что дочерние потоки также могут исполнять отображённый код).
- **Цель**: получить однозначный ответ «да / какие ограничения» по политике W^X и SELinux на целевом Android 16 устройстве до написания полного `Mach-O Loader`.
