# Зависимости и структура Mach-O Cyberpunk 2077 (macOS ARM64)

- **Файл**: `work\cp2077_bin\payload\Cyberpunk2077.app\Contents\MacOS\Cyberpunk2077`
- **Архитектура / Тип**: `MH_EXECUTE`, `cputype=0x100000c`, `cpusubtype=0x0`, `flags=0xa18085`
- **UUID**: `1DFA005C-ED12-306F-B349-67BE555F2F72`
- **Размер slice**: `164,383,488` байт
- **Точка входа (`LC_MAIN`)**: `{'entryoff': 205696, 'stacksize': 0}`
- **Fixups**: `LC_DYLD_CHAINED_FIXUPS` (pointer_format=6)
- **SDK / OS (`LC_BUILD_VERSION`)**: platform=`macOS`, minos=`15.5.0`, sdk=`26.5.0`
- **Info.plist**: `CFBundleIdentifier=com.cdprojektred.cyberpunk.gog`, `CFBundleShortVersionString=2.5.0`, `LSMinimumSystemVersion=15.5`

## RPATHs

- `@executable_path/../Frameworks`

## Динамические библиотеки (`LC_LOAD_*DYLIB`)

| # | Тип | Путь | Current | Compat |
| ---: | :--- | :--- | :--- | :--- |
| 1 | `LC_LOAD_DYLIB` | `/usr/lib/libbz2.1.0.dylib` | 1.0.8 | 1.0.0 |
| 2 | `LC_LOAD_DYLIB` | `/usr/lib/libcurl.4.dylib` | 9.0.0 | 7.0.0 |
| 3 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/Cocoa.framework/Versions/A/Cocoa` | 24.0.0 | 1.0.0 |
| 4 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/MetalFX.framework/Versions/A/MetalFX` | 1.0.0 | 1.0.0 |
| 5 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/AudioToolbox.framework/Versions/A/AudioToolbox` | 1000.0.0 | 1.0.0 |
| 6 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/CoreAudio.framework/Versions/A/CoreAudio` | 1.0.0 | 1.0.0 |
| 7 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/GameController.framework/Versions/A/GameController` | 13.5.1 | 1.0.0 |
| 8 | `LC_LOAD_WEAK_DYLIB` | `/System/Library/Frameworks/CoreHaptics.framework/Versions/A/CoreHaptics` | 1.0.0 | 1.0.0 |
| 9 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/AVFAudio.framework/Versions/A/AVFAudio` | 1.0.0 | 1.0.0 |
| 10 | `LC_LOAD_DYLIB` | `@executable_path/../Frameworks/libBink2MacArm64.dylib` | 0.0.0 | 0.0.0 |
| 11 | `LC_LOAD_DYLIB` | `@rpath/libREDGalaxy64.dylib` | 0.0.0 | 0.0.0 |
| 12 | `LC_LOAD_DYLIB` | `@executable_path/../Frameworks/libGameServicesGOG.dylib` | 1.0.0 | 1.0.0 |
| 13 | `LC_LOAD_DYLIB` | `@rpath/libGalaxy.dylib` | 0.0.0 | 0.0.0 |
| 14 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/IOKit.framework/Versions/A/IOKit` | 275.0.0 | 1.0.0 |
| 15 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/MetricKit.framework/Versions/A/MetricKit` | 1.0.0 | 1.0.0 |
| 16 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/SystemConfiguration.framework/Versions/A/SystemConfiguration` | 1405.120.5 | 1.0.0 |
| 17 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation` | 5026.5.4 | 300.0.0 |
| 18 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/Metal.framework/Versions/A/Metal` | 373.2.0 | 1.0.0 |
| 19 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/QuartzCore.framework/Versions/A/QuartzCore` | 1195.14.4 | 1.2.0 |
| 20 | `LC_LOAD_DYLIB` | `/usr/lib/libobjc.A.dylib` | 228.0.0 | 1.0.0 |
| 21 | `LC_LOAD_DYLIB` | `/usr/lib/libc++.1.dylib` | 2100.43.0 | 1.0.0 |
| 22 | `LC_LOAD_DYLIB` | `/usr/lib/libSystem.B.dylib` | 1356.0.0 | 1.0.0 |
| 23 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/AppKit.framework/Versions/C/AppKit` | 2685.60.104 | 45.0.0 |
| 24 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation` | 5026.5.4 | 150.0.0 |
| 25 | `LC_LOAD_DYLIB` | `/System/Library/Frameworks/CoreGraphics.framework/Versions/A/CoreGraphics` | 1965.5.1 | 64.0.0 |

## Сегменты и ключевые секции

| Сегмент | VMAddr | VMSize | FileOff | FileSize | Prot (init/max) | Секций |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| `__PAGEZERO` | `0x0` | 4,294,967,296 | 0 | 0 | `---/---` | 0 |
| `__TEXT` | `0x100000000` | 125,157,376 | 0 | 125,157,376 | `r-x/r-x` | 14 |
| `__DATA_CONST` | `0x10775c000` | 6,127,616 | 125,157,376 | 6,127,616 | `rw-/rw-` | 8 |
| `__DATA` | `0x107d34000` | 33,521,664 | 131,284,992 | 1,589,248 | `rw-/rw-` | 10 |
| `__LINKEDIT` | `0x109d2c000` | 31,522,816 | 132,874,240 | 31,509,248 | `r--/r--` | 0 |

### Критичные секции для Loader / ObjC / Unwind / TLS

- `__TEXT.__text`: addr=`0x100001580`, size=`86,648,432`, offset=`5,504`
- `__TEXT.__stubs`: addr=`0x1052a3bf0`, size=`24,024`, offset=`86,653,936`
- `__TEXT.__unwind_info`: addr=`0x107724d7c`, size=`211,368`, offset=`124,931,452`
- `__TEXT.__eh_frame`: addr=`0x107758728`, size=`992`, offset=`125,142,824`
- `__DATA.__thread_vars`: addr=`0x107eb57c0`, size=`6,144`, offset=`132,863,936`
- `__DATA.__thread_data`: addr=`0x107eb6fc0`, size=`156`, offset=`132,870,080`
- `__DATA.__thread_bss`: addr=`0x107eb7060`, size=`3,624`, offset=`0`
- `__DATA.__objc_selrefs`: addr=`0x107d36508`, size=`6,248`, offset=`131,294,472`
- `__DATA_CONST.__objc_classlist`: addr=`0x107d33ab8`, size=`88`, offset=`131,283,640`
- `__DATA_CONST.__objc_protolist`: addr=`0x107d33b10`, size=`104`, offset=`131,283,728`
