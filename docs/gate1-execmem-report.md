# Отчёт Gate 1: ExecMem / W^X / Mach-O Mapping (OPPO K13 Turbo Pro, Android 16)

Проверено внутри реального Android APK (`com.cyport.android.probe`) без root-прав на устройстве `PLE110`.

## Окружение
- **UID / SELinux**: `uid=10041`, `selinux_context=u:r:untrusted_app:s0:c41,c256,c512,c768`
- **Размер страницы**: `4096` байт (4 KB — совпадает с традиционным выравниванием, но при маппинге учитываем `16384` границы сегментов Apple ARM64)
- **Ядро / Архитектура**: `6.6.118-android15-8-g9bc34d5b0c79-abogki537459655-4k` (`aarch64`)

## Результаты проверок
1. **`[Test A]` Анонимный `mmap(RW)` → запись ARM64 кода → `mprotect(RX)` → `__builtin___clear_cache`**:
   - **PASS** (`direct=42, pthread=42`) — Android 16 в `untrusted_app` разрешает перевод анонимных страниц в `PROT_READ | PROT_EXEC` и исполнение как в основном потоке, так и в дочерних `pthread`.
2. **`[Test B]` `memfd_create` dual-map (`RW` + `RX`)**:
   - **PASS** (`ret=84`) — резервный вариант W^X через разделяемое отображение также работает.
3. **`[Test C]` Резервация по адресу `0x100000000` (предпочитаемый `vmaddr` `__TEXT` Cyberpunk 2077)**:
   - **EXACT MATCH** (`0x100000000` получен для 64 MiB тестовой области без релокации).
4. **`[Test D]` Загрузка реального слинкованного ARM64 Mach-O (`guest.dylib`)**:
   - Парсинг `mach_header_64`, `LC_SEGMENT_64`, `LC_SYMTAB`, поэтапный `mmap`/`mprotect` (`__TEXT` → `RX`, `__DATA` → `RW`), вызов host-callback из гостевого кода и запуск функции в `std::thread`:
   - **PASS** (`result=174, expected=174, span=49152`).

## Вывод
**Gate 1 полностью пройден.** Нативный ARM64 Mach-O загрузчик может работать на Android 16 в обычном user-space без root и без CPU-эмуляции.
