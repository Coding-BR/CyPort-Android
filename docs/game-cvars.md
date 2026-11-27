# Config-переменные движка (cvar) и пресеты графики

Источник: `tools/cvar_scan.py` по бинарнику игры 2.5 для macOS ARM64 (чтение, без изменений) и дизассемблирование
перечисленных ниже функций. Полная таблица: `py -3 tools/cvar_scan.py <бинарник> --out work/cvars.tsv`
(1586 вызовов конструктора, 1585 разобрано, 256 групп).

## Как устроена переменная

Каждая переменная — статический объект образа игры, который строит статический инициализатор:

| Смещение | Поле |
| --- | --- |
| `+0x00` | vtable (тип) |
| `+0x08` | имя (`VolumetricFog`) |
| `+0x10` | группа (`Developer/FeatureToggles`) |
| `+0x18`, `+0x20` | нули после конструктора |
| `+0x28` | флаги (байт) |
| `+0x29` | значение `bool`; `+0x2C` — значение по умолчанию `bool` |
| `+0x2C` | значение `int` / `float`; `+0x30` минимум, `+0x34` максимум, `+0x38` значение по умолчанию |
| `+0x3C` | 1 = у переменной есть диапазон (сеттер зажимает значение) |

| Адрес | Что это |
| --- | --- |
| `0x1012be4a4` | базовый конструктор (vtable, имя, группа, флаги) |
| `0x1012be4fc` | регистрация: берёт значение из ini (`0x1012c32e0`), вызывает `vtable[4]` «задать из строки», добавляет в реестр |
| `0x1012bf114` | вставка в реестр: хеш-таблица в `система настроек + 0x10`, ключ — FNV-1a 32 бита по группе, затем имени |
| `0x1012c2468` | получение системы настроек (глобальный указатель через слот `0x1077a6a08`) |
| `0x1012be61c` | оповещение слушателей об изменении (глобальный список `0x109a0a9c0`) |
| `0x10781ce78` / `0x10781cdf8` / `0x1078278c8` | vtable `bool` (382 шт.) / `float` (644) / `int` (206) |
| `0x100f9654c` / `0x100f9163c` / `0x10104e490` | сеттеры «из строки» этих типов |

У 294 переменных vtable статически не определена (берётся через слот GOT с привязкой): рантайм определяет их тип по
сеттеру `vtable[4]`, а если и он другой — по типу из описания пресета.

## Что есть для графики

- `Developer/FeatureToggles` (45, все `bool`): `Antialiasing`, `Bloom`, `CascadeShadows`, `LocalShadows`,
  `DistantShadows`, `ContactShadows`, `SSAO`, `GlobalIllumination`, `DistantGI`, `ScreenSpaceReflection`,
  `ScreenSpacePlanarReflection`, `VolumetricFog`, `DistantVolFog`, `VolumetricClouds`, `DistantFog`, `Hair`,
  `DynamicDecals`, `RainMap`, `Weather`, `DepthOfField`, `MotionBlur`, `ChromaticAberration`, `FilmGrain`, `Vignette`,
  `ImageBasedFlares`, `Distortion`, `ScreenSpaceHeatHaze`, `ScreenSpaceRain`, `ScreenSpaceUnderwater`,
  `CharacterSubsurfaceScattering`, `CharacterRimEnhancement`, `CharacterLightBlockers`,
  `ConstrastAdaptiveSharpening`, `MacUseUnfilteredShadows`, `Tonemapping`, `EyeAdaptation`,
  `RuntimeTangentUpdate`, `LessFrequentOffscreenRenders` и лучевые (`PathTracing`, `RTXDI`, `DLSSD`).
- `Rendering/Shadows` (45): дальности каскадов `CascadeRange0..3` и `CascadeRangeAtNight0..3`, пороги
  `CascadesHeuristicMinMeshSizeInCascade0..3` (минимальный размер меша, дающего тень в каскаде),
  `…MinMeshAutohideDistInCascade0..3`, смещения и размеры фильтра.
- `LevelOfDetail`: `DecalsHideDistance` (40), `DynamicDecalsHideDistance` (20). `Crowd`: `EnablePedestrians`,
  `EnableVehicles`. `Rendering/VariableRateShading/Enable`. `DRS/*` (17, динамическое разрешение). `FSR2/*`,
  `FSR3/*`, `XESS/*`, `DLSS/*`, `DLAA/*`. `Editor/MipBias/*`, `Streaming/*`, `World/Streaming/PersistencyCache/*`.
- Нет среди cvar: разрешение карт теней, качество SSR / объёмного тумана / облаков. Это настройки меню игры
  (`UserSettings.json`), их меняет само меню.

## Что в оверлее (с 0.1.127)

В 0.1.121 пользователь после проверки на телефоне оставил три вещи: группы «Тени» и «Сглаживание» и ползунок
«Население». В 0.1.127 по его просьбе вернулись «Туман и облака», «Освещение», «Постобработка», «Отражения» и
«Детали мира», теперь с уровнями по замеру (ниже). Вкладки «ТЕСТ» и кнопки замера групп нет; любую переменную можно
менять через файл команд.

## Пресеты (`GameGraphics.kt`)

Последний уровень каждой группы — «УЛЬТРА»: рантайм ничего не переопределяет. Уровень ниже переопределяет
перечисленные в нём переменные и возвращает игре остальные переменные группы.

| Группа | Уровни | Что выключает уровень |
| --- | --- | --- |
| Тени | ВЫКЛ, НИЗКО, СРЕДНЕ, ВЫСОКО, УЛЬТРА | `CascadeShadows`, `LocalShadows`, `DistantShadows`, `ContactShadows`, `MacUseUnfilteredShadows`; дальности каскадов ×0.5 / ×0.75; порог размера меша ×3 / ×2 |
| Сглаживание | ВЫКЛ, TAA БЕЗ CAS, TAA | `Antialiasing`, `ConstrastAdaptiveSharpening`. Другого режима среди переменных нет: в бинарнике есть узел рендера `CRenderNode_ApplyFXAA`, но переменной, которая его выбирает, не найдено. Уровень «TAA без CAS» был убран в 0.1.111 и возвращён в 0.1.125; тогда же «ВЫКЛ» стал выключать и CAS |
| Туман и облака | ВЫКЛ, НИЗКО, СРЕДНЕ, УЛЬТРА | ВЫКЛ: все четыре переменные; НИЗКО: `VolumetricFog`, `DistantVolFog`, `VolumetricClouds` (остаётся `DistantFog`); СРЕДНЕ: `VolumetricFog` |
| Освещение | ВЫКЛ, НИЗКО, СРЕДНЕ, УЛЬТРА | ВЫКЛ: `SSAO`, `DistantGI`, `GlobalIllumination`; НИЗКО: `SSAO`, `DistantGI`; СРЕДНЕ: `SSAO` |
| Постобработка | ВЫКЛ, УЛЬТРА | `Bloom`, `DepthOfField`, `MotionBlur`, `ChromaticAberration`, `FilmGrain`, `Vignette`, `ImageBasedFlares`, `Distortion`, `ScreenSpaceHeatHaze`, `ScreenSpaceRain` |
| Отражения | ВЫКЛ, УЛЬТРА | `ScreenSpaceReflection`, `ScreenSpacePlanarReflection` |
| Детали мира | ВЫКЛ, УЛЬТРА | `Hair`, `DynamicDecals`, `RainMap`, `Weather`, `RuntimeTangentUpdate` |
| Население | ползунок 0–100 % | `Crowd/EnablePedestrians`, `Crowd/EnableVehicles`, `BaseParkedCarProbability`, `SpawnLimit` (влияет на игру) |

### Замер на телефоне (2026-11-25, 0.1.126, лог `084847`)

Обычный пакет, системный драйвер Qualcomm, 1280×720 без апскейлера, неподвижная дневная сцена в городе
(~3180 draw на кадр), тени «ВЫКЛ», население 0. Каждое состояние держалось 20 секунд, значение — второе окно
профиля из двух. Исходное время GPU на кадр 60,9–61,0 мс (16,4 fps), GPU занят на 100 %.

| Что выключено | GPU, мс на кадр | Разница | Compute, мс (dispatch) |
| --- | --- | --- | --- |
| ничего | 61,0 | — | 15,2–16,2 (167–175) |
| группа «Туман и облака» | 54,3 | −6,7 | 10,2 (160) |
| — только `VolumetricFog` | 56,6 | −4,3 | 11,6 |
| — только `VolumetricClouds` | 59,0 | −1,9 | 14,7 |
| — только `DistantVolFog` | 60,6 | −0,3 | 15,3 |
| — только `DistantFog` | 60,9 | 0 | 16,1 |
| `SSAO`, `DistantGI`, `GlobalIllumination` | 56,3 | −4,7 | 12,0 (147) |
| — только `SSAO` | 58,2 | −2,7 | 13,5 |
| — только `GlobalIllumination` | 59,0 | −1,9 | 15,1 (153) |
| — только `DistantGI` | 60,4 | −0,5 | 14,8 |
| группа «Постобработка» | 59,8 | −1,2 | 14,6 (144) |
| группа «Отражения» | 59,9 | −1,0 | 14,6 (160) |
| группа «Детали мира» | 60,1 | −0,9 | 16,1 |
| эффекты кожи персонажей (3 переменные) | 61,9 | +0,9 | 16,4 |
| TAA и CAS включены (уровень «TAA») | 61,6–61,7 | +0,7 к «ВЫКЛ» | — |
| TAA без CAS | 61,2–61,5 | +0,4 к «ВЫКЛ» | — |

Выводы. Запись в память на ходу действует для всех проверенных переключателей: предположение, что туман и
освещение читаются только при запуске, не подтвердилось. Тяжёлые — объёмный туман, SSAO, облака и GI; эффекты кожи
в уровни не включены (выигрыша нет). Сглаживание даёт 0,7 мс, как и по логам Turnip. Замер сделан в одной сцене на
одном драйвере: ночью, в дождь, в помещении и на Turnip доли будут другими. Во время замера температурный статус
дошёл до `severe`, и через минуту после него то же место шло уже на 11 fps (89 мс на кадр).

## Сглаживание: что читает флаги (разбор бинарника, 2026-11-25)

Найдено поиском обращений к полю значения (`+0x29`) объектов переменных; бинарник только читался.

| Адрес | Что это |
| --- | --- |
| `0x1047d5364` | «сглаживание включено»: `Antialiasing && !AntialiasingSuppressed` (объекты `0x109d1d400`, `0x109d1d430`). Других чтений этих двух переменных в коде нет |
| `0x1046116b8` | функция, собирающая маску возможностей кадра; все 6 вызовов `0x1047d5364` — в ней |
| `0x104614530` | там же: единственное чтение `ConstrastAdaptiveSharpening` (`0x109d1d3d0`). Бит `0x10` маски ставится, если флаг включён, режим в `[sp+0x30]` не равен `0x37` и `w27 <= 1` (что это за два условия, не разобрано). От флага сглаживания этот бит не зависит |
| `0x1046271ac` | mip bias кадра: `Editor/MipBias/ForceCustomMipBias`, если включён `EnableCustomMipBias`; иначе `log2(ширина рендера / ширина вывода) − 1` при активном апскейлере игры (объекты по `+0x7670`, `+0x7678`, `+0x7680`), зажатый в `[−3, 0]`; иначе 0. Флаг сглаживания сюда не входит |

От флага сглаживания в маске зависят: биты апскейлеров игры `0x100`, `0x200`, `0x4000` (нужен ещё размер рендера
меньше размера вывода), бит `0x8` и бит `0x100000`. Какие проходы включает каждый из двух последних, не разобрано:
по логам с включённым флагом появляется проход TAA `fs:9b1f8c8f6980`.

Вывод для пресетов: оба флага читаются при сборке каждого кадра, запись в память действует без перезапуска (для
`Antialiasing` это видно на телефоне). Сглаживание не меняет mip bias текстур.

Цена по логам с профилем (`docs/optimization-audit-3.md`): TAA 0,38 мс и CAS 0,31 мс на кадр при 1280×720.

## Апскейлер MetalFX: пресеты и нативное разрешение (разбор бинарника, 2026-11-26)

В меню Mac у MetalFX пресеты Auto / Quality / Balanced / Performance / Ultra Performance / Dynamic
(`r6/config/settings/platform/mac/options.json`); «Native AA» есть только у FSR 3, которого в списке масштабирования
Mac нет. Бинарник только читался.

| Адрес | Что это |
| --- | --- |
| `0x107488b30` | таблица делителей `[1.5, 1.7, 2.0, 3.0]` (уровни 1–4: Quality, Balanced, Performance, Ultra Performance); ею же пользуются менеджеры FSR 2 и FSR 3 |
| `0x10458b738` | `MapMFXQualityPresetIdx(preset, height)`: 2–4 как есть; Auto (0) — по высоте вывода: > 2159 → 3, > 1439 → 2, иначе 1; остальное → 1. Уровень 0 из меню не получить |
| `0x10439c8dc` | `GetScaleFactor` менеджера MetalFX: 1.0, если байт `+0x47` (нативный масштаб для фоторежима, `0x10439c974`); иначе уровень = `MFX/Quality`, если `MFX/OverrideEnable` ≠ 0, иначе уровень менеджера (`+0x0`); уровень вне 1–4 → **масштаб 1.0** |
| `0x104602f90` | масштаб рендера кадра: FSR 2 (`+0x7670`), FSR 3 (`+0x7678`), иначе MetalFX (`+0x7680`) — `GetScaleFactor` выше |

Отсюда нативное разрешение с апскейлером MetalFX (сглаживание его временным проходом, рантайм: `mtlfx::encode`)
без правки бинарника — в меню выбрать масштабирование MetalFX (любой пресет) и в файле команд:

```
set MFX/OverrideEnable 1 i
set MFX/Quality 0 i
```

Заодно интерполятор кадров игры получает апскейлер (`setScaler:`), а с ним — настоящие векторы движения
(`docs/metalfx_frame_interpolation.md`). На телефоне не проверено.

## Файл команд (с 0.1.113)

`/sdcard/cyport/cyport_cvars.txt`, по одной команде в строке; читается, когда игра создала систему настроек, и
заново при каждом изменении файла. Ответы — в логе с тегом `CYP_CVAR`.

```
set   Group/Sub/Name value [b|i|f]    значение как есть
scale Group/Sub/Name factor [b|i|f]   значение игры × factor
reset Group/Sub/Name                  вернуть значение игры
get   Group/Sub/Name [b|i|f]          напечатать значение
```

Буква в конце — тип для переменной неизвестного класса. Файл остаётся в силе и при следующих запусках, пока его не
удалить: это и способ попробовать переменную через adb, и место для переопределений, которых нет в пресетах.

## Значения и опыты на телефоне (0.1.112–0.1.113, 2026-11-25)

Значения, которые выставила сама игра (строка лога `Graphics variables as the game set them`):
`Streaming/DistanceBoost` 0, `MaxStreamingDistance` 23170.25, `MinStreamingDistance` 1, `PrecacheDistance` 0,
`Editor/Streaming/ForceAutoHideDistanceMax` 16384, `Rendering/RoughCullingRejectionRange` 60,
`Occlusion/MaxDistance` 2000, `Rendering/Shadows/CascadeRange0..3` 6 / 20 / 50 / 100, `Crowd/SpawnLimit` 1,
`Crowd/BaseParkedCarProbability` 0.8, `Crowd/ZCutoff` 20.

Статичная сцена, 3100.7 отрисовок на кадр, GPU 40.0 мс на кадр, по одному окну в 10 секунд на опыт:

| Команда | Отрисовок на кадр | GPU, мс на кадр | Вывод |
| --- | --- | --- | --- |
| `set Editor/Streaming/ForceAutoHideDistanceMax 50` | 3100.7 | 40.0 | на уже загруженную сцену не действует |
| `set Occlusion/MaxDistance 150` | 3435.6 | 41.8 | хуже: это дальность проверки перекрытия, а не прорисовки |

`Rendering/RoughCullingRejectionRange` и `Streaming/DistanceBoost` не измерены (серия остановлена по просьбе
пользователя). Что делает `Crowd/SpawnLimit`, не проверено — от этого зависит ползунок населения.

## LOD геометрии и аргументы командной строки игры (разбор бинарника, 2026-11-25)

Повод: замер G-buffer (`docs/optimization-audit-2.md`, G5) — ~52 % его времени занимают вершины, не меньше 4,7 млн за кадр
при 640×360, горячий VS — скиннинг по 4 костям, трансляция в нём почти ничего не добавляет.

- **Меню уже на минимуме.** В `UserSettings.json` на телефоне `/graphics/advanced/LODPreset = "Low"` (варианты
  Low / Medium / High), остальное в advanced тоже Low / Off, FSR2 «Performance» (отсюда 640×360). `LODPreset` читает
  `worldRuntimeSystemEntityVisualController` (статический инициализатор у `0x102d9c234`) вместе с
  `engine\systems\visual_controller_lod_distances.json` (пресеты `entDistanceLODsPresets`: `m_regularDistanceLODs`,
  `m_consoleDistanceLODs`, `m_vehicleDistanceLODs`, …) — дальности смены LOD сущностей. Код меню у `0x1047e6e64`
  ограничивает число вариантов по классу устройства.
- **Переменной движка для LOD мешей нет** (среди 1586: только `Rendering/UseSkinningLOD` = 1, `LevelOfDetail/Decals*`,
  дальности стриминга и отсечения).
- **Аргументы командной строки** (разбор у `0x103c3b5fc`…`0x103c3ba18`, ключи сравниваются по хешу):
  `renderPreset`, `forceLowSettings`, `Raytracing`, `RTX`, `texQualityLevel`, `meshQualityLevel`, `pvdDumpToFile`,
  `scriptsBlobPath`, `tweakdbBlobPath` и др.
  - `meshQualityLevel` → `Config::MeshQualityLevel` (регистрация у `0x1047d7e84`): `Default` = 0, `Console` = 1,
    `Console_XboxSeriesS` = 2 (разбор имени — `0x1047d4f80`). У мешей есть отдельные консольные LOD
    (`ConsoleLOD`, `MCF_ConsoleLOD0`, `MapConsoleToBaseLODIndex`), уровень применяется через
    `SettingsForMeshQualityLevel(…, GlobalMeshSettings&)`.
  - `texQualityLevel` → `Config::TextureQualityLevel` (`0x1047d7cec`): `Console` 0, `ConsoleSafe` 1, `Low` 2,
    `Medium` 3, `High` 4, `SafeMode` 5, `Auto` 6.
  - `renderPreset` → `Config::GraphicsQualityLevel`: … `RaytracingLow` … `PlayStation4`, `PlayStation5_Performance`,
    `XboxSeriesS_Performance`, `XboxSeriesS_Quality`, `Emporium_Docked`, `Emporium_Handheld`, `SteamDeck`, `SafeMode`,
    `GeForceNow` … (первые значения в бинарнике слиты с одноимёнными строками, полный список не выписан).
- **Формат** (`main` у `0x100032380` → `0x100f7b728` → на каждый `argv[i]` `0x100f7ad34`, таблицы символов
  `0x1073c0930..990`): аргумент начинается с `-` или `/`, имя из `[-0-9A-Za-z_]`, значение — после `=` или `:` в том же
  аргументе либо следующим аргументом без префикса.
- **С 0.1.143** раннер добавляет игре аргументы из `/sdcard/cyport/cyport_game_args.txt` (по одному в строке,
  `#` — комментарий; в логе `Game argument from …`). До этого игра получала только `argv[0]`.

**Замер 2026-11-27: `meshQualityLevel` на macOS-сборке ничего не меняет.** 0.1.197, Turnip v27, 1080p, `severe`.
Три запуска подряд из одного сохранения (дорога у границы Догтауна), камеру не трогали. Аргумент дошёл до игры (строка
`Game argument … -meshQualityLevel=…`). Счётчик `Skinning 10.0s`, 10 окон по 10 с в каждом запуске:

| Аргумент | Лог | Статичные вершины G-buffer, k/кадр (мин–макс) | На draw | Depth-only статичные | Скиннинг G-buffer | draw/кадр |
| --- | --- | --- | --- | --- | --- | --- |
| нет | `004117` | 1376 (1084–1635) | 640 | 479k | 831k | 2149 |
| `Console` | `004458` | 1416 (1091–1831) | 643 | 486k | 837k | 2203 |
| `Console_XboxSeriesS` | `005126` | 1484 (1129–1674) | 633 | 492k | 881k | 2343 |

Разброс между окнами — проезжающий трафик. В окнах с одинаковым числом draw вершин столько же (~1650 draw:
1084k / 1091k / 1129k), вершин на draw одинаково. Вероятно, консольные LOD есть только в консольных сборках мешей, а
в архивах Mac-версии их нет. Тема закрыта. Логи — `work/phone_logs_lod/`.

## Не проверено

- Скоростной эффект групп на Turnip и в других сценах (замер 2026-11-25 выше — одна сцена, системный драйвер);
  вклад отдельных переменных внутри «Постобработки», «Отражений» и «Деталей мира».
- Масштабирование дальностей каскадов (`Scale`): переменные `CascadeRange1..3` — элементы массива с vtable через GOT.
- Поведение при смене настроек в меню игры (должен отработать сторож, см. `docs/workarounds.md`, п. 18).
