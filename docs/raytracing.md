# Трассировка лучей (RT / Path Tracing): проверенные факты и план

Статус на 2026-11-25: реализации нет, рантайм отвечает `supportsRaytracing` = NO. Ниже — что проверено по файлам игры
и на телефоне, и этапы работы. Документ вырос из наброска плана пользователя; расхождения с наброском собраны в
последнем разделе.

## 1. Шейдеры (проверено по `work/air_corpus/ll`, 1277 модулей статического кэша)

- В `shadermetal_final.cache` (20109 контейнеров) RT-шейдеров нет. Все они в `staticshadermetal_final.cache`: из 1277
  модулей транслятор сейчас переводит 941, оставшиеся 336 — ровно RT-набор.
- 84 ядра генерации лучей (`!air.kernel`): `rgs_reference_main` 46, `rgs_shadow_main` 13,
  `rgs_restirgi_{initial_temporal,spatiotemporal,spatial}` по 4, по 2 — `rgs_reflection_opaque_main`,
  `rgs_diffuse_main`, `rgs_importance_main`, `rgs_reference_wavefront_shade`, по 1 — `rgs_shadow_transparent_main`,
  `rgs_reflection_transparent_main`, `rgs_restirgi_spatiotemporal_epilogue`, `rgs_reference_wavefront_trace`,
  `rgs_reference_wavefront_lightid_prefetch`.
- 252 вызываемые функции: 136 miss (`ms_empty` 53, `ms_reflection` 53, `ms_shadow` 26, `ms_importance` 2,
  `ms_diffuse` 2), 24 closest-hit (`chs_main` 3, `chs_main_0..18`, `chs_simple_main` 2), 5 any-hit (`ahs_main` 4,
  `ahs_light_volume_main` 1), 87 обёрток `irconverter.wrapper.intersection.function.triangle`.
- Каждое ядро — тонкая обёртка `@rgs_x` и `internal fastcc @rgs_x.internal`.
- Трассировка: один интринсик, `air.intersect.instancing.triangle_data.world_space_data` (78 модулей, только ядра:
  0–7 вызовов на ядро). `intersection_query` не используется.
- Косвенные вызовы: `air.get_function_pointer_visible_function_table` + `air.get_size_visible_function_table` в 165
  модулях = 78 ядер + 87 обёрток. В miss / closest-hit / any-hit функциях нет ни трассировки, ни косвенных вызовов,
  то есть рекурсии лучей нет.
- Это стандартная модель Metal Shader Converter: `%struct.IRDispatchRaysArgument` (таблицы hit group / miss /
  callable как адрес + шаг, кучи ресурсов и сэмплеров, visible function table, intersection function table). Обёртка
  пересечения считает `hit_group_index = instance_contribution + geometry_id * multiplier + ray_contribution`, читает
  из записи таблицы 64-битный индекс функции, берёт указатель из visible function table и вызывает any-hit.
- Function constants в RT-шейдерах не используются.

## 2. Какие вызовы Metal игра делает на самом деле (`tools/metal_sel_scan.py`)

Игра ходит в Metal через metal-cpp: строки всех 2038 селекторов обёртки лежат в `__cstring` независимо от
использования, поэтому наличие строки ничего не доказывает. Сканер считает загрузки слота селектора в коде: реально
используются 383. Из них к RT относятся (число — количество мест вызова):

- Допуск: `supportsRaytracing` (1).
- Размеры и создание: `accelerationStructureSizesWithDescriptor:` (2),
  `heapAccelerationStructureSizeAndAlignWithSize:` (2), `newAccelerationStructureWithSize:` (4), `gpuResourceID` (9).
- Дескрипторы: `MTLPrimitiveAccelerationStructureDescriptor` (`setGeometryDescriptors:`, `setUsage:`),
  `MTLAccelerationStructureTriangleGeometryDescriptor` (`setVertexBuffer:`, `setVertexBufferOffset:`,
  `setVertexStride:`, `setVertexFormat:`, `setIndexBuffer:`, `setIndexBufferOffset:`, `setIndexType:`,
  `setTriangleCount:`, `setOpaque:`, `setTransformationMatrixBuffer:`, `setTransformationMatrixBufferOffset:`,
  `setTransformationMatrixLayout:`), `MTLInstanceAccelerationStructureDescriptor` (`setInstanceCount:`,
  `setInstanceDescriptorBuffer:`, `setInstanceDescriptorType:`, `setInstanceTransformationMatrixLayout:`).
  `setInstancedAccelerationStructures:` не вызывается: инстансы ссылаются на BLAS через `gpuResourceID`.
- Энкодер: `accelerationStructureCommandEncoder` (2),
  `buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:` (2),
  `refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:` (1),
  `writeCompactedAccelerationStructureSize:toBuffer:offset:sizeDataType:` (1),
  `copyAndCompactAccelerationStructure:toAccelerationStructure:` (1).
- Функции и таблицы: `MTLFunctionDescriptor` + `newFunctionWithDescriptor:error:` (4), `MTLLinkedFunctions`
  (`setFunctions:`), `setLinkedFunctions:` (3), `setMaxCallStackDepth:` (2), `functionHandleWithFunction:` (5),
  `newVisibleFunctionTableWithDescriptor:` (1), `newIntersectionFunctionTableWithDescriptor:` (4),
  `setFunctionCount:`, `setFunction:atIndex:` (5), `setOpaqueTriangleIntersectionFunctionWithSignature:atIndex:` (2),
  `setIntersectionFunctionTable:atBufferIndex:` (1).
- Не вызываются: bounding box / curve / motion геометрия, `setAccelerationStructure:atBufferIndex:`,
  `setVisibleFunctionTable:atBufferIndex:`, `copyAccelerationStructure:`, `binaryFunctions`, `groups`, варианты
  `newAccelerationStructureWithDescriptor:`.
- Рядом, но отдельно: `MTLFXTemporalDenoisedScalerDescriptor` / `newTemporalDenoisedScalerWithDevice:` (шумоподавитель
  MetalFX) и mesh-шейдеры. В бинарнике есть и собственный шумоподавитель (`RayTracingCustomData::NrdAllocate`). Какой
  из них игра выбирает и по какому условию — не разобрано.

Константы в местах вызова (дизассемблер, `metal_sel_scan.py --sites`):

- `setInstanceDescriptorType: 3` — Indirect: `MTLIndirectAccelerationStructureInstanceDescriptor`, 72 байта
  (матрица 48, options, mask, intersectionFunctionTableOffset, userID, 64-битный id структуры);
- `setInstanceTransformationMatrixLayout: 1` и `setTransformationMatrixLayout: 1` — RowMajor, то есть матрица
  3×4 по строкам, побайтно как `VkTransformMatrixKHR`;
- `writeCompactedAccelerationStructureSize:…sizeDataType: 0x55` — `MTLDataTypeULong`, 64 бита;
- формат вершин, шаг, тип индексов, непрозрачность и usage — переменные.

Биты `options` инстанса Metal (1 без отсечения, 2 лицевая сторона против часовой, 4 opaque, 8 non-opaque) совпадают
по значению с флагами инстанса Vulkan. Перевод инстанса — перекладывание 72 байт в 64.

Metal создаёт структуру только по размеру, вид (primitive / instance) становится известен при первой сборке;
в Vulkan это `VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR`. На драйвере Qualcomm проверено пробой
(`rt_probe generic=1`): те же попадания и то же время, что с явным видом.

Полная таблица: `py -3 tools/metal_sel_scan.py <бинарник> --out work/metal_selectors.tsv`; `--runtime runtime`
печатает используемые игрой селекторы, которых нет в рантайме (сейчас 104).

## 3. Условия допуска RT в игре (дизассемблер, `0x103a71c04`–`0x103a71d5c`)

Флаг возможностей устройства (`+0x4`) равен 1, только если выполнено всё сразу:

1. устройство отвечает на `supportsRaytracing` (`respondsToSelector:` либо `methodSignatureForSelector:`) и возвращает YES;
2. в `[device name]` нет подстрок `M1` и `M2`;
3. `recommendedMaxWorkingSetSize` > `0x1800FFFFF` (около 6 ГиБ);
4. старшая версия macOS больше 14.

Сейчас рантайм называет устройство `Apple M2 (CyPort-Android Adreno 825)`, то есть условие 2 не выполняется. Версия ОС
(15.5) проходит. Функций с именами `GetHardwareRayTracingSupport`, `ProcessRayTracingTabVisibility`,
`OnRayTracingToggleValidation` и вызовов `supportsRaytracingFromRender` / `supportsFamily:` в бинарнике нет.
Что игра делает с пресетом графики по умолчанию, когда флаг равен 1, не проверено.

## 4. Драйверы (`tools/qgl_probe/rt_probe`, Adreno 825, 2026-11-25)

`VK_KHR_ray_tracing_pipeline` нет ни у одного драйвера; есть `VK_KHR_acceleration_structure` и `VK_KHR_ray_query`.

- **Системный драйвер Qualcomm: работает.** 1280×720, медиана из 20, сцена из коробок, телефон холодный:

  | Сцена | Первичные | + теневые | + рассеянные |
  | --- | --- | --- | --- |
  | 4 BLAS × 200 тыс., 1024 инстанса | 4,0 мс | +1,2 | +3,9 |
  | то же, `opaque=0` (any-hit на каждом кандидате) | 5,0 | +1,9 | +7,6 |
  | 16 BLAS × 20 тыс., 20 000 инстансов | 3,5 | +1,0 | +3,8 |
  | 8 BLAS × 1 млн, 4096 инстансов | 8,4 | +2,4 | +10,6 |

  BLAS: 79 МиБ на миллион треугольников, 55 МиБ после сжатия, 153 МиБ scratch, сборка 167 мс. Полная пересборка
  TLAS: 1,4 мс при 4096 инстансах, 3,9 мс при 20 000.
- **Turnip (v27.0.0-20261123 A8xx): работает в пределах 8192 листьев на структуру и с одним объектом запроса на
  шейдер** (прогон 2026-11-25 вечером, `tools/qgl_probe/turnip_rt_checks.py` и ключи `rt_probe` ниже).
  - Сцена в этих пределах (4 BLAS × 8162 треугольника, 8000 инстансов, один объект запроса, 1280×720) даёт те же
    доли попаданий, что системный драйвер, и почти ту же цену:

    | | Первичные | + теневые | + рассеянные |
    | --- | --- | --- | --- |
    | Qualcomm | 3,47 мс | +1,14 | +3,89 |
    | Turnip | 4,15 мс | +1,16 | +4,67 |
    | Qualcomm, `opaque=0` | 5,07 | +1,96 | +6,59 |
    | Turnip, `opaque=0` | 5,72 | +1,90 | +9,58 |

  - **Два объекта `rayQueryEXT` в одном шейдере** — `VK_ERROR_DEVICE_LOST` при первом же выполнении второго
    (любой второй луч, в том числе тот же самый и без расхождения потока управления). **Один объект, который
    инициализируется заново** (`run_rt_probe.py --q-mode 1`, так пишет транслятор: одна переменная `var_rt_query`),
    работает: теневой, рассеянный и повторный луч совпадают с системным драйвером. Луч с началом внутри сцены
    (`eyeh=20`) тоже работает.
  - **Сборка структуры больше 8192 листьев виснет**: и BLAS (8162, 8186 треугольников проходят, 8402 нет), и TLAS
    (8000 инстансов проходят, 9000 нет), и в обычном режиме (PLOC), и в быстром (LBVH). Дамп служебного буфера
    сборки (`rt_probe dump=1`) показывает, где: в шейдере сортировки `morton_sort.comp` группы берут задания
    (`ready[0]` = 9, для 19994 треугольников 16), но ни одна не заканчивает даже первый шаг — локальную сортировку
    своих 1024 ключей (`done[0]` = 0, в выходной буфер записаны единицы элементов, построитель дерева не
    стартовал). В этом шаге группы друг от друга не зависят. Девятая группа по 512 потоков — это первый поток сверх
    4096 (`fibers_per_sp` в таблице устройств).
  - Что проверено и причиной не является (`rt_probe wgtest=...`, шейдер `wg_probe.comp`): GPU держит одновременно
    ровно 8192 потока (16 групп × 512, 8 × 1024, 128 × 64; группа сверх этого не стартует, пока остальные ждут) —
    сортировка в это укладывается; значения потоков сверх регистров (272 живых значения, `--wg-live`) и общая
    память групп (8212 байт на группу, как у сортировки, `--wg-shared 2053`) целы при 9–64 группах; ожидание одной
    группы другими в цикле при работе через `barrier()` (`wgspin=1`) не мешает. Не помогают
    `tu_restrict_subgroup_size_64=true`, `TU_DEBUG=computeroundrobin`, `IR3_SHADER_DEBUG=thread64`. Драйвер сообщает
    размер подгруппы 64 (выбираемый 32..64).
  - **DD-Turnip v0.9.1** (`github.com/Droid-Deck/Drivers`, Mesa main `0c418c5054` от 2026-11-20, свой набор патчей
    A8xx и своя запись A825: общая память compute 32 КиБ вместо 64, подгруппа 64..64) **строит большие структуры**:
    8400 треугольников в обычном и быстром режиме и 9000 инстансов проходят тот же набор проверок с теми же долями
    попаданий, что системный драйвер. Два объекта запроса в шейдере теряют устройство и на нём, один объект
    работает. Большие сцены (один объект запроса, 1280×720, медиана из 10) проходят без зависаний, доли попаданий
    те же, что у системного драйвера:

    | Сцена | Первичные | + теневые | + рассеянные | Сборка BLAS | Пересборка TLAS |
    | --- | --- | --- | --- | --- | --- |
    | 4 × 200 тыс., 1024 инстанса, DD-Turnip | 7,15 мс | +2,88 | +11,78 | 152–332 мс | 2,0 мс |
    | то же, Qualcomm (тот же прогон) | 3,87 | +1,30 | +5,10 | 32 мс | 1,3 мс |
    | 16 × 20 тыс., 20 000 инстансов, DD-Turnip | 4,13 | +1,09 | +5,75 | 17 мс | 17,4 мс |
    | 8 × 1 млн, 4096 инстансов, DD-Turnip | 6,69 | +3,37 | +10,03 | 692 мс | 3,0 мс |

    То есть на крупных BLAS лучи на DD-Turnip примерно вдвое дороже, чем на системном драйвере, сборка BLAS в
    4–10 раз медленнее, полная пересборка TLAS на 20 000 инстансов — 17 мс против 3,9 мс; BLAS занимает 25,9 МиБ
    на 200 тыс. треугольников (17,8 после сжатия) против 15,9 (11,0).
  - Вывод: сам ray query на Turnip пригоден при одном объекте запроса; зависание сборок — свойство конкретной
    сборки драйвера, а не Turnip вообще. Со сборкой, которая виснет, рантайм должен был бы не давать драйверу
    структур больше 8192 листьев (делить BLAS на части и трассировать несколько TLAS); с DD-Turnip v0.9.1 это не
    нужно. Рантайм отличить сборки не может, поэтому RT на Turnip включается только словом `turnip` в файле-метке
    `cyport_ray_tracing` (`VkContext::init`). Какие размеры структур просит игра, пишет строка лога `RT structures 10.0s` (добавлена 2026-11-25
    после 0.1.145; на телефоне ещё не запускалась).

  Что известно из исходников:
  - Драйвер собран из Mesa main на коммите `dd7dc906ff` (2026-11-05) плюс патчи для A8xx из
    `whitebelyash/mesa-unified`, ветка `turnip/gen8` (A825 там: `a8xx_gen1`, `cs_shared_mem_size` 64 КиБ,
    `fibers_per_sp = 128*2*16`; в этой ветке у a8xx `supports_double_threadsize = True`, в основной Mesa `False`).
  - Сборка структуры сортирует листья шейдером `src/vulkan/runtime/bvh/morton_sort.comp`: один dispatch из
    `ceil(листья / 1024)` рабочих групп по 512 потоков, группы разбирают работу через атомарные счётчики и ждут
    друг друга в цикле без выхода. 8 групп проходят (2402, 6002, 7202, 8162 треугольника = 3, 6, 8, 8 групп),
    9 групп (8402) виснут.
  - Ray query раскрывается в цикл обхода вокруг аппаратной инструкции пересечения
    (`tu_nir_lower_ray_query.cc`, `ray_intersection_ir3`); состояние одного запроса — около 70 слов и стек на
    8 записей.
  - Этапы сборки: листья → `morton_sort.comp` → PLOC (`ploc_internal.comp`, группы по 1024 потока; для TLAS
    всегда, для BLAS без `PREFER_FAST_BUILD` и без `ALLOW_UPDATE`) либо LBVH → `encode.comp` самого Turnip.
    Служебный буфер: `vk_ir_header` (27 слов), два буфера ключей по 8 байт на лист, счётчики проходов сортировки.
  - Набор проверок: `py -3 tools\qgl_probe\turnip_rt_checks.py <libvulkan_freedreno.so>` (порог по группам
    сортировки, TLAS на 8000 / 9000 инстансов, варианты второго запроса). При запущенной игре он не стартует.
- **Как TLAS попадает в шейдер** (`run_rt_probe.py --as-mode N`, драйвер Qualcomm):

  | Способ | Результат |
  | --- | --- |
  | 0: один дескриптор | работает; первичные 4,06 мс, + теневые 1,09, + рассеянные 3,86 |
  | 1, 3: из 64-битного адреса (`OpConvertUToAccelerationStructureKHR`, с bitcast и без) | `vkCreateComputePipelines` -> `VK_ERROR_UNKNOWN` |
  | 4: массив из 4 дескрипторов с индексом во время выполнения | работает, те же попадания; 4,2–4,3 мс, +1,5–1,9, +4,8–5,0 |

  Значит, на этом драйвере `gpuResourceID` структуры нельзя превратить в структуру прямо в шейдере: TLAS
  привязывается дескриптором (один или массив с индексом из идентификатора).

## 5. Транслятор: состояние и схема (`air_to_spirv.cpp`)

Проверка: `py -3 tests/test_shaders/run_air_corpus.py work\shaders\staticshadermetal_final.cache`.

**Сделано.** Хвостовой вызов `rgs_x.internal` декодируется на месте вызова (`decode_air_module`, «tail-call splice»):
тело вызываемой функции продолжает последний блок обёртки, её параметры становятся аргументами вызова. Было 941
перевод и 336 отказов; стало 947 (все проходят `spirv-val`), 78 ядер останавливаются на
`air.intersect.instancing.triangle_data.world_space_data`, 252 функции — на «Unsupported shader stage».

**Вызов трассировки** (338 вызовов в 78 ядрах, одна сигнатура):
`(origin, direction, min, max, accel, mask, intersection_function_table, payload, i64 размер payload, i32 ×9, i1 ×2)`.
Сверка с флагами DXR, которые ядро кладёт в заголовок payload перед вызовом:

| Аргумент | Значения | Смысл | Флаг ray query |
| --- | --- | --- | --- |
| 2-й `i32` | 0 / 2 | отсечение треугольников: нет / задние (при флаге DXR 16) | `CullBackFacingTriangles` |
| 5-й `i32` | 0 / 2 | принудительная непрозрачность: нет / non-opaque (при флаге DXR 2) | `NoOpaque` |
| последний `i1` | false / true / переменная | принять первое попадание (при флаге DXR 4) | `TerminateOnFirstHit` |
| остальные | 0, 2 (3-й), 3 (6-й), false | одинаковы во всех 338 вызовах; смысл не установлен | транслятор должен отказывать при других значениях |

Из результата (`%struct.IntersectRet`) ядра читают поля 0 (тип попадания), 1 (расстояние), 2 (примитив),
3 (геометрия), 5 (инстанс), 6 (пользовательский id инстанса), 7 (барицентрики), 8 (лицевая сторона). Матрицы
(поля 9–16) и поле 4 не читает ни одно ядро.

**Вызываемые функции.** Miss: `(ptr payload, i32)`, 2–10 КБ IR. Closest-hit: 19–20 аргументов, от 4 до 501 КБ
(медиана 41). Any-hit: `{i1, i1} (…21 аргумент…)`, 5–26 КБ. Обёртка пересечения: 18 параметров с семантикой из
метаданных `!air.intersection` (`air.origin`, `air.direction`, `air.min_distance`, `air.geometry_id`,
`air.primitive_id`, `air.instance_id`, `air.user_instance_id`, смещения в таблице, `air.world_space_origin`,
`air.world_space_direction`, две матрицы, `air.payload`, `air.barycentric_coord`, `air.front_facing`,
`air.distance`), возвращает `{air.accept_intersection, air.continue_search}`. Указатель на функцию ядро получает
как `air.get_function_pointer_visible_function_table(таблица, индекс)`, сравнивает с null и вызывает косвенно.

**Трассировка и таблицы функций (сделано, `air_rt_link.inl`).** Ядро собирается в одну функцию на уровне AIR, до
генерации SPIR-V (`rt_link`, вызывается из `lower_air_bitcode_to_spirv` для compute-шейдеров; новый параметр
`linked` — функции `MTLLinkedFunctions` конвейера в их порядке):

1. модули слинкованных функций вливаются в модуль ядра (`rt_import`: типы сопоставляются по структуре, объявления
   `air.*` — по имени, остальное добавляется);
2. `air.intersect` разворачивается в цикл служебных вызовов `cyp.rq.*`, которые транслятор переводит в
   `OpRayQuery*` один к одному (`rt_expand_intersect`): `init` -> пока `proceed` -> для кандидата номер функции
   пересечения из таблицы (`cand_fn`), её тело, по вердикту `confirm` / `terminate` -> после цикла `hit` и `result`;
3. косвенный вызов заменяется на `switch` по номеру функции с прямым вызовом каждого подходящего кандидата
   (`rt_expand_indirect`), а прямой вызов слинкованной функции — на копию её тела (`rt_inline`).

Кандидат подходит месту вызова, если совпадают число и типы параметров (указатель принимает любой аргумент) и
**совпадает структура payload**: у каждой функции она своя (`{float}` у теневого луча, `{float3, float, int}` у
рассеянного, `{int, int, float, float}` у отражения), а сигнатура miss-функций одна и та же `(ptr, i32)`.
Сравнивается тип, которым функция адресует параметр в своих GEP, с типом `alloca` ядра.

Соглашения с рантаймом (`metal_shaders.hpp`):

- номер функции = её индекс в `linked` + 1, 0 = нет функции;
- `gpuResourceID` visible / intersection function table = адрес буфера `{u32 count; u32 id[count]; u32 0}`;
- `gpuResourceID` TLAS: младшие биты — индекс в массиве дескрипторов `set kRtAccelSet (1), binding
  kRtAccelBinding (0)`, `kRtAccelSlots` (16) элементов. Набор отдельный и привязывается только для RT-конвейеров:
  общий набор 0 и раскладка остальных конвейеров не меняются;
- смещение инстанса в intersection function table передаётся через
  `instanceShaderBindingTableRecordOffset` инстанса Vulkan, пользовательский id — через `instanceCustomIndex`
  (24 бита; хватает ли их игре — не проверено).

Почему встраивание, а не функции SPIR-V: payload передаётся указателем на локальную переменную ядра, и встроенное
тело работает с ней существующим механизмом локальных указателей, без соглашения о вызове и без сборщика
модулей; компиляторы драйверов всё равно встраивают функции. Цена — тело кандидата повторяется на каждом месте вызова.

Проверка на ПК. Стенд подключает к каждому ядру все visible-функции (ядро встраивает только подходящие по
payload) и одну-две обёртки пересечения по кругу:

| | Было | После этапа 1 | После этапа 2 |
| --- | --- | --- | --- |
| Переведено модулей статического кэша | 941 | 947 | 1025 (все ядра) |
| Проходят `spirv-val --target-env vulkan1.2` | 941 | 947 | 1025 |
| Функций из 252 встроено хотя бы в одно ядро | 0 | 0 | 245 |
| Основной кэш (20109) | 20109 | 20109 | 20109 |

Оставшиеся 7 функций — копии обёрток пересечения: 87 обёрток в кэше — это три разных тела (54, 27 и 6 копий), и
каждое из трёх проверено. Размер ядра со всеми подходящими функциями: в среднем 0,66 МиБ SPIR-V, самое большое
1,48 МиБ. Что не закрыто:

- режим `CYP_CORPUS_RT_LINK_ALL=1` (все 87 обёрток в каждое ядро: 823 МиБ SPIR-V, до 17 МиБ на модуль) переводится,
  но его проверка `spirv-val` не доведена до конца (слишком долго) и остановлена;
- 14 вариантов `rgs_reference_main` вызывают closest-hit с одним параметром `(float2)` и miss с одним `(ptr)`;
  функций с такой сигнатурой в кэше нет, слинковать эти ядра игра не может;
- на устройстве ничего из этого не запускалось: это проверка формы SPIR-V, не результата трассировки.

## 6. Этапы

Каждый этап заканчивается проверяемым результатом. Этапы 1 и 2 не требуют телефона.

| Этап | Содержание | Готово, когда |
| --- | --- | --- |
| 1. Транслятор: обёртки (**сделано**) | Встраивание `rgs_x.internal` в `rgs_x` | 6 ядер без трассировки проходят `spirv-val`; ошибок «unsupported call *.internal» нет |
| 2. Транслятор: лучи и таблицы (**сделано, на устройстве не проверено**) | По схеме раздела 5: вливание модулей функций, `air.intersect` -> цикл `OpRayQuery*`, косвенные вызовы -> `switch` со встроенными телами | Все 84 ядра со слинкованными функциями проходят `spirv-val --target-env vulkan1.2` на ПК |
| 3. Ускоряющие структуры (**код написан, не запускался**) | Vulkan: расширения, фичи и функции (`VkContext::set_ray_query_requested`, `supports_ray_query`, `CYP_VK_RT_FUNCTIONS`), включаются только файлом-маркером `cyport_ray_tracing` рядом с папкой игры; строка `Ray query: ...` в логе пишется всегда. Metal (`metal_runtime_raytracing.inl`): дескрипторы треугольной геометрии, primitive и instance; `accelerationStructureSizesWithDescriptor:`; `newAccelerationStructureWithSize:` (устройство и куча); энкодер с build / refit / размером после сжатия / copy-and-compact; перевод инстансов на CPU при кодировании сборки | Проверено только компиляцией (NDK clang, `-fsyntax-only`). В игре: BLAS / TLAS строятся без потери устройства и утечек |
| 4. Таблицы функций и конвейеры (**код написан, не запускался**) | `metal_runtime_raytracing.inl`: функции по дескриптору и с константами (`newFunctionWithDescriptor:error:`, `newFunctionWithName:constantValues:error:`), visible / intersection функции как объекты без модуля (`rt_callable`), `MTLLinkedFunctions`, `rt::new_pipeline_state` (повторная трансляция ядра со слинкованными функциями, раскладка [общий набор 0, набор TLAS]), `functionHandleWithFunction:`, таблицы функций в памяти GPU, асинхронное создание compute-конвейера, привязка набора TLAS при dispatch (`rt::bind_top_level_locked`) | Проверено только компиляцией. `metal_sel_scan.py --runtime runtime`: из используемых игрой селекторов раздела 2 в рантайме названы все (не названо 55 прочих: mesh-шейдеры, константы функций, шумоподавитель MetalFX). В игре: создаются все RT-конвейеры |
| 5. Включение (**сделано в 0.1.179; самопроверка работает с 0.1.185, не запускалось**) | `supportsRaytracing` = наличие ray query, имя устройства `Apple M3 …`, патч порога памяти `rt_working_set_gate`. С 0.1.199 включено всегда, на любом драйвере и без самопроверки (решение пользователя: включать ли RT, решает игрок настройкой игры; риск — Turnip v27 A8xx виснет на больших структурах, раздел 4). В 0.1.179–0.1.198 включалось, если драйвер прошёл самопроверку при старте (`vk_rt_selftest.cpp`: отдельный процесс `:rtselftest` с 0.1.185 — в 0.1.179–0.1.184 `fork()`, ребёнок всегда падал в libbinder и RT не включался ни на одном драйвере; BLAS 9248 треугольников, TLAS 9000 инстансов, 18000 лучей, сроки на шаг, вердикт на драйвер в `rt_selftest.txt`; `docs/workarounds.md`, п. 23) вместо исключения Turnip по имени. Маркеры `cyport_no_ray_tracing` / `cyport_ray_tracing` убраны в 0.1.198 (только пишутся в лог как игнорируемые). Не сделано: переключатель в лаунчере; что игра делает с пресетом по умолчанию | На драйвере Qualcomm в меню появляются пункты RT; тени от солнца дают верную картинку; на Turnip меню не меняется |
| 6. Остальные эффекты | Отражения, освещение, ReSTIR GI, path tracing; шумоподавление | Каждый эффект проверен на телефоне отдельно, с замером кадра |

## 7. Отличия от исходного наброска

- Опора на Turnip заменена на системный драйвер Qualcomm: на Turnip ray query сейчас сломан (раздел 4).
- Список Metal API сокращён до реально вызываемого (раздел 2).
- Условия допуска записаны по дизассемблеру; названных в наброске функций игры в бинарнике нет (раздел 3).
- Рекурсии лучей нет, поэтому «мегашейдер» — это ядро + его miss / closest-hit / any-hit, без развёртки по глубине.
- TLAS привязывается дескриптором (адресом на драйвере Qualcomm нельзя, раздел 4); в какой набор и биндинг —
  решается на этапе 3, общая раскладка используется всеми конвейерами.
- Слинкованные функции встраиваются на уровне AIR, а не собираются как функции SPIR-V (раздел 5).
- Перевод буфера инстансов compute-шейдером не принят заранее: игра пишет дескрипторы инстансов в обычный буфер,
  сначала нужно посмотреть, хватит ли перевода на CPU при сборке TLAS.
- Трансляторные этапы поставлены первыми: они проверяются на ПК и не зависят от телефона.
