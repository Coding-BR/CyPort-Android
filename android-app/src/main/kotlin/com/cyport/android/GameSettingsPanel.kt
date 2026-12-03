package com.cyport.android

import android.app.Activity
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast

/**
 * In-game settings panel (opened by the gear of VirtualGamepadView): the values that can change while the game runs.
 * It sits inside GameActivity's own view tree (no Dialog: the window keeps its immersive mode and focus), on the right
 * side of the screen, so the picture stays visible on the left while the upscaler and its sharpness are tried out.
 *
 * Every change goes to the runtime at once (CyPortJni.nativeSet*) and into LiveSettings, which the launcher reads
 * when it comes back to the front.
 */
class GameSettingsPanel(
    private val activity: Activity,
    private val live: LiveSettings,
    /**
     * Switches the upscaler (0 = off: the surface gets the render size and the phone scales; 1 / 2: the surface gets
     * the output size and the runtime upscales). False = not possible (the render size is not below the screen's).
     */
    private val onUpscaler: (Int) -> Boolean,
    /** Switches the widescreen render (the screen's own aspect ratio). False = the screen is not wider than 16:9. */
    private val onWidescreen: (Boolean) -> Boolean,
    /** Frame generation (LSFG) can run in this run: the launcher passed a Lossless.dll and this is not the shader
     *  warm-up run. */
    private val frameGenLaunched: Boolean,
    private val onPadChanged: () -> Unit,
    /** Opens the on-screen layout editor of the scheme in use (the panel closes). */
    private val onEditLayout: () -> Unit,
    private val onHudChanged: () -> Unit,
    private val onExit: () -> Unit,
    private val onClosed: () -> Unit,
) {
    private val ui = CyberFactory(activity)
    private val handler = Handler(Looper.getMainLooper())
    private val presentState = IntArray(6)

    // The game's graphics groups page. Declared before `init`: the page is built there, and a property initialised
    // further down the class body would still be null at that point (0.1.107 crashed at launch on exactly that).
    private lateinit var gfxStatus: TextView
    private val gfxHints = HashMap<String, TextView>()
    private val gfxSelectors = HashMap<String, (Int) -> Unit>()

    private lateinit var upscalerStatus: TextView
    private lateinit var mtlfxStatus: TextView
    private val mtlfxState = IntArray(6)
    private lateinit var sharpBox: LinearLayout
    private lateinit var sharpBar: SeekBar
    private lateinit var fgStatus: TextView
    private lateinit var gameFgStatus: TextView
    private lateinit var exitBtn: Button
    private var exitArmedMs = 0L

    val root: FrameLayout = FrameLayout(activity).apply {
        visibility = View.GONE
        // Scrim: a touch outside the panel closes it (and never reaches the controller underneath).
        isClickable = true
        setOnClickListener { hide() }
    }

    val isShown: Boolean get() = root.visibility == View.VISIBLE

    private fun dp(v: Int): Int = (v * activity.resources.displayMetrics.density).toInt()

    // ---------------------------------------------------------------- sections

    private fun buildTitle(): View = LinearLayout(activity).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        addView(TextView(activity).apply {
            text = tr("SETTINGS", "НАСТРОЙКИ")
            setTextColor(Cyber.YELLOW)
            textSize = 18f
            typeface = Cyber.SANS_COND
            letterSpacing = 0.08f
        })
        addView(TextView(activity).apply {
            text = tr("// IN GAME", "  // В ИГРЕ")
            setTextColor(Cyber.RED)
            textSize = 11f
            typeface = Cyber.MONO_BOLD
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        addView(TextView(activity).apply {
            text = "✕"
            setTextColor(Cyber.TEXT)
            textSize = 20f
            gravity = Gravity.CENTER
            setPadding(dp(14), dp(4), dp(4), dp(4))
            setOnClickListener { hide() }
        })
    }

    private fun section(parent: LinearLayout, title: String) {
        parent.addView(ui.divider())
        parent.addView(ui.label(title, Cyber.CYAN, 11f, top = 4))
    }

    private fun sharpTitle(): String = when (live.upscaler) {
        1 -> tr("FSR 1 sharpness (RCAS)", "Резкость FSR 1 (RCAS)")
        2 -> tr("SGSR 1 sharpness", "Резкость SGSR 1")
        else -> tr("Sharpness", "Резкость")
    }

    private fun buildUpscaler(parent: LinearLayout) {
        section(parent, tr("Output upscaler", "Апскейлер вывода"))
        upscalerStatus = ui.body("", Cyber.MUTED, 11f)
        parent.addView(upscalerStatus)
        var select: (Int) -> Unit = {}
        val (seg, setSelected) = ui.segmented(listOf(tr("OFF", "ВЫКЛ"), "FSR 1", "SGSR 1"), live.upscaler, Cyber.CYAN) { i ->
            if (onUpscaler(i)) {
                live.upscaler = i
                live.save(activity)
                syncSharpness()
            } else {
                select(live.upscaler)  // refused: the selection goes back
            }
            refreshStatus()
        }
        select = setSelected
        parent.addView(seg, ui.full(seg, 8))
        sharpBox = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }
        parent.addView(sharpBox)
        syncSharpness()
    }

    /** The slider belongs to the selected upscaler (each keeps its own value); bilinear has none. */
    private fun syncSharpness() {
        sharpBox.removeAllViews()
        val mode = live.upscaler
        if (mode == 0) {
            sharpBox.addView(ui.body(tr("Off: the game draws straight into a surface of the render size and the phone stretches it (soft, " +
                "but costs no GPU time). FSR 1 / SGSR 1 take effect at once: the output is rebuilt in a fraction " +
                "of a second.",
                "Выкл: игра рисует прямо в поверхность размера рендера, растягивает телефон " +
                "(мягко, но без затрат GPU). FSR 1 / SGSR 1 включаются сразу: вывод перестроится за долю секунды."),
                Cyber.DIM, 11f))
            return
        }
        val (box, bar) = ui.slider(sharpTitle(), 0, 100, live.sharpness(mode), { "$it %" },
            onChange = { v ->
                live.setSharpness(mode, v)
                CyPortJni.nativeSetPresentSharpness(mode, v / 100f)
            },
            onDone = { live.save(activity) },
            step = 5,
        )
        sharpBar = bar
        sharpBox.addView(box)
        sharpBox.addView(ui.body(
            if (mode == 1) tr("Default 90 % (0.2 RCAS stops). 100 % is the maximum; halos are possible.",
                "По умолчанию 90 % (0,2 ступени RCAS). 100 % — максимум, возможны ореолы.")
            else tr("Default 100 % (Qualcomm's reference value). Lower gives softer edges.",
                "По умолчанию 100 % (эталонное значение Qualcomm). Меньше — мягче края."),
            Cyber.DIM, 10.5f,
        ))
    }

    /** The game's own MetalFX upscaler: which implementation runs it (0.1.237). */
    private fun buildMtlfxUpscaler(parent: LinearLayout) {
        section(parent, tr("MetalFX upscaler (game)", "Апскейлер MetalFX (игры)"))
        mtlfxStatus = ui.body("", Cyber.MUTED, 11f)
        parent.addView(mtlfxStatus)
        val (seg, _) = ui.segmented(LiveSettings.MTLFX_LABELS, live.mtlfxUpscaler, Cyber.CYAN) { i ->
            live.mtlfxUpscaler = i
            CyPortJni.nativeSetMtlfxUpscaler(i)
            live.save(activity)
            refreshStatus()
        }
        parent.addView(seg, ui.full(seg, 8))
        parent.addView(ui.body(tr("Works when MetalFX is the upscaler chosen in the game's graphics menu. OURS: the port's " +
            "temporal upscaler with sharpening. SGSR 2: Snapdragon Game Super Resolution 2 (Qualcomm), built for " +
            "phone GPUs, no sharpening. Switches at once; the picture settles over a few frames. Compare the " +
            "\"MetalFX temporal upscale\" rows of the GPU profile in the log.",
            "Работает, когда в графическом меню игры выбран апскейлер MetalFX. НАШ — временной апскейлер " +
            "порта с резкостью. SGSR 2 — Snapdragon Game Super Resolution 2 (Qualcomm), сделан для GPU телефонов, " +
            "без резкости. Переключается сразу; картинка устаканивается за несколько кадров. Сравнить цену — строки " +
            "«MetalFX temporal upscale» в GPU-профиле лога."), Cyber.DIM, 10.5f))
    }

    private fun buildWidescreen(parent: LinearLayout) {
        section(parent, tr("Widescreen", "Широкий экран"))
        lateinit var sw: Switch
        val (row, s) = ui.toggle(tr("Use the full screen width", "На всю ширину экрана"),
            tr("The game gets a screen with the phone's proportions (wider view, no black bars). If the picture " +
                "has not changed after a couple of seconds, the game did not pick the change up on the fly; the " +
                "setting is saved and applies at the next start.",
                "Игра получает экран с пропорциями телефона (шире обзор, без чёрных полос). Если за пару секунд картинка " +
                "не изменилась — игра не подхватила смену на лету; настройка сохранена и сработает при следующем запуске."),
            live.widescreen) { on ->
            if (onWidescreen(on)) {
                live.widescreen = on
                live.save(activity)
            } else if (sw.isChecked != live.widescreen) {
                sw.isChecked = live.widescreen
            }
        }
        sw = s
        parent.addView(row)
    }

    private fun buildFpsLimit(parent: LinearLayout) {
        section(parent, tr("FPS limit", "Лимит FPS"))
        parent.addView(ui.slider(tr("Game frames per second", "Кадров игры в секунду"), LiveSettings.FPS_SLIDER_OFF, LiveSettings.FPS_LIMIT_MAX,
            LiveSettings.fpsToSlider(live.fpsLimit), { LiveSettings.fpsSliderText(it) },
            onChange = { pos ->
                live.fpsLimit = LiveSettings.fpsFromSlider(pos)
                CyPortJni.nativeSetFpsLimit(live.fpsLimit)
            },
            onDone = { live.save(activity) },
            step = LiveSettings.FPS_STEP,
        ).first)
        parent.addView(ui.body(tr("An even frame pace: less heat and stutter. With frame generation, set the limit slightly below " +
            "what the game holds steadily: the generated frames double or triple exactly that.",
            "Ровный темп кадров: меньше нагрев и рывки. С генерацией кадров ставьте лимит чуть " +
            "ниже того, что игра держит стабильно, — вставные кадры удвоят или утроят именно его."), Cyber.DIM, 10.5f))
    }

    private fun buildFrameGen(parent: LinearLayout) {
        section(parent, tr("Frame generation", "Генерация кадров"))
        fgStatus = ui.body("", Cyber.MUTED, 11f)
        parent.addView(fgStatus)
        if (!frameGenLaunched) {
            fgStatus.text = tr("Unavailable in this run: LSFG needs a Lossless.dll chosen in the launcher before the " +
                "game starts (the shader warm-up run shows no game).",
                "Недоступна в этом запуске: LSFG нужен Lossless.dll, выбранный в лаунчере до запуска игры (прогрев " +
                "шейдеров игру не показывает).")
            return
        }
        fun apply() {
            CyPortJni.nativeSetFrameGen(live.frameGen, live.fgFlow, live.fgPerformance)
            live.save(activity)
        }
        parent.addView(ui.label(tr("Frame multiplier", "Множитель кадров"), top = 4))
        val (mult, _) = ui.segmented(LiveSettings.FRAME_GEN_LABELS,
            LiveSettings.FRAME_GEN_VALUES.indexOf(live.frameGen).coerceAtLeast(0), Cyber.CYAN) { i ->
            live.frameGen = LiveSettings.FRAME_GEN_VALUES[i]
            apply()
        }
        parent.addView(mult, ui.full(mult, 8))
        parent.addView(ui.label(tr("Motion field resolution (Flow Scale, LSFG)", "Разрешение поля движения (Flow Scale, LSFG)"), top = 10))
        val (flow, _) = ui.segmented(LiveSettings.FG_FLOW_VALUES.map { "$it %" },
            LiveSettings.FG_FLOW_VALUES.indexOf(live.fgFlow).coerceAtLeast(0)) { i ->
            live.fgFlow = LiveSettings.FG_FLOW_VALUES[i]
            apply()
        }
        parent.addView(flow)
        parent.addView(ui.label(tr("Mode", "Режим"), top = 10))
        val (perf, _) = ui.segmented(listOf("PERFORMANCE", "QUALITY"), if (live.fgPerformance) 0 else 1) { i ->
            live.fgPerformance = i == 0
            apply()
        }
        parent.addView(perf)
        parent.addView(ui.body(tr("Generated frames are built between two real ones: smoother motion, but the response comes one " +
            "game frame later, and the generation itself takes GPU time. Mode: LSFG's performance or quality chain.",
            "Вставные кадры строятся между двумя настоящими: картинка плавнее, но отклик " +
            "позже на один кадр игры, а сама генерация занимает время GPU. Режим: цепочка производительности или " +
            "качества LSFG."), Cyber.DIM, 10.5f))
    }

    /** The game's own frame generation (its "Frame Generation: MetalFX" setting): the generator. */
    private fun buildGameFg(parent: LinearLayout) {
        section(parent, tr("Game frame generation (MetalFX)", "Генерация кадров игры (MetalFX)"))
        gameFgStatus = ui.body("", Cyber.MUTED, 11f)
        parent.addView(gameFgStatus)
        val (seg, _) = ui.segmented(LiveSettings.GAME_FG_LABELS, LiveSettings.gameFgIndex(live.gameFgEngine),
            Cyber.CYAN) { i ->
            live.gameFgEngine = LiveSettings.GAME_FG_CHOICES[i]
            CyPortJni.nativeSetGameFg(live.gameFgEngine)
            live.save(activity)
            refreshStatus()
        }
        parent.addView(seg, ui.full(seg, 8))
        parent.addView(ui.body(tr("Turned on in the game's menu: Graphics → Frame Generation → MetalFX. The frame without the " +
            "interface is built here, between two real ones and shown before the new one (as MetalFX does); the " +
            "game draws the interface itself. METALFX: as the game intends, from the game's motion vectors (when " +
            "the MetalFX upscaler is on) and depth, from the camera without them. CAMERA: from camera motion only " +
            "(moving objects stand still). LSFG: on the frame without the interface (needs a Lossless.dll chosen in " +
            "the launcher). Changes at once.",
            "Включается в меню игры: Графика → Генерация кадров → MetalFX. Кадр без интерфейса " +
            "строится здесь — между двумя настоящими, показывается перед новым (как в MetalFX); интерфейс игра " +
            "рисует сама. METALFX — как задумано в игре: по векторам движения игры (когда включён апскейлер MetalFX) " +
            "и глубине, без них по камере. КАМЕРА — только по движению камеры (движущиеся объекты стоят на месте). " +
            "LSFG — на кадре без интерфейса (нужен Lossless.dll, выбранный в лаунчере). Меняется сразу."), Cyber.DIM, 10.5f))
    }

    private fun buildGpu(parent: LinearLayout) {
        section(parent, "GPU Turbo (Adreno)")
        lateinit var select: (Int) -> Unit
        val (seg, sel) = ui.segmented(LiveSettings.TURBO_LABELS, live.gpuTurbo, Cyber.RED) { i ->
            if (CyPortJni.nativeSetGpuTurbo(i)) {
                live.gpuTurbo = i
                live.save(activity)
            } else {
                Toast.makeText(activity, tr("The kernel refused the GPU Turbo request (see the log)", "Ядро отклонило запрос GPU Turbo (см. лог)"), Toast.LENGTH_SHORT).show()
                // What is in effect after a refusal (gpu_turbo.cpp): a refused AWAKE leaves the previous mode, a refused
                // MAX CLOCK leaves the GPU without a request.
                if (i == LiveSettings.TURBO_MAX_CLOCK) {
                    live.gpuTurbo = LiveSettings.TURBO_OFF
                    live.save(activity)
                }
                select(live.gpuTurbo)
            }
        }
        select = sel
        parent.addView(seg, ui.full(seg, 8))
        parent.addView(ui.body(tr("MAX CLOCK: the GPU stays at the highest clock heat and battery still allow while frames " +
            "are shown; the memory clock keeps adapting. AWAKE: the GPU never powers down and frequency control is off " +
            "(the old GPU Turbo; slower in some tests). Both add heat. Takes effect at once.",
            "МАКС. ЧАСТОТА: пока идут кадры, GPU держит самую высокую частоту, какую ещё позволяют нагрев и батарея; " +
            "частота памяти подстраивается как обычно. НЕ СПАТЬ: GPU не выключается, управление частотой отключено " +
            "(старый GPU Turbo; в части тестов медленнее). Оба режима греют сильнее. Работает сразу."), Cyber.DIM, 10.5f))
    }

    private fun buildLowLatency(parent: LinearLayout) {
        section(parent, tr("Latency", "Задержка"))
        val (row, _) = ui.toggle(tr("Low latency", "Низкая задержка (Low latency)"),
            tr("Without frame generation, the game's next frame starts only when the GPU is ready to take it: " +
                "faster response. When GPU-bound it costs ~6 fps. Takes effect at once.",
                "Без генерации кадров следующий кадр игры начинается, только когда GPU готов его взять: отклик быстрее. " +
                "Когда упор в GPU, стоит ~6 fps. Работает сразу."),
            live.lowLatency) { on ->
            live.lowLatency = on
            CyPortJni.nativeSetLowLatency(on)
            live.save(activity)
        }
        parent.addView(row)
    }

    private fun buildAdpf(parent: LinearLayout) {
        section(parent, tr("ADPF (Android performance hints)", "ADPF (подсказки Android)"))
        val (seg, _) = ui.segmented(LiveSettings.ADPF_LABELS, live.adpf, Cyber.CYAN) { i ->
            live.adpf = i
            CyPortJni.nativeSetAdpf(i)
            live.save(activity)
        }
        parent.addView(seg, ui.full(seg, 8))
        parent.addView(ui.body(tr("Android learns how much of the frame time the CPU needs and can lower core clocks while the CPU " +
            "keeps up with the GPU: less heat. \"Eco\" also asks Android to save power (Android 15+). Takes " +
            "effect at once; see the \"ADPF\" lines in the log.",
            "Android узнаёт, сколько времени кадра нужно CPU, и может снижать частоты ядер, пока " +
            "CPU успевает за GPU: меньше нагрев. «Эконом» — ещё и просьба беречь энергию (Android 15+). " +
            "Работает сразу; в логе строки «ADPF»."), Cyber.DIM, 10.5f))
    }

    private fun buildCpu(parent: LinearLayout) {
        section(parent, tr("CPU cores for the game", "Ядра CPU для игры"))
        val status = ui.body("", Cyber.MUTED, 11f)
        fun apply() {
            val refused = CyPortJni.nativeSetCpuAffinity(live.effectiveCpuMask())
            live.save(activity)
            status.text = when {
                refused > 0 -> tr("Cores: ${live.cpuSummary()} — the system refused some requests ($refused threads, see the log)",
                    "Ядра: ${live.cpuSummary()} — система отклонила часть запросов ($refused потоков, см. лог)")
                else -> tr("Cores available to the game: ${live.cpuSummary()}", "Игре доступны ядра: ${live.cpuSummary()}")
            }
            status.setTextColor(if (refused > 0) Cyber.YELLOW else Cyber.MUTED)
        }
        status.text = tr("Cores available to the game: ${live.cpuSummary()}", "Игре доступны ядра: ${live.cpuSummary()}")
        parent.addView(status)
        var repaint: () -> Unit = {}
        val (grid, paint) = ui.chips(LiveSettings.coreLabels(), 4, isOn = { live.coreEnabled(it) }) { i ->
            if (live.toggleCore(i)) apply()
            else Toast.makeText(activity, tr("At least one core must stay on", "Должно остаться хотя бы одно ядро"), Toast.LENGTH_SHORT).show()
        }
        repaint = paint
        parent.addView(grid, ui.full(grid, 8))
        parent.addView(ui.ghost(tr("All cores", "Все ядра"), Cyber.CYAN) {
            live.cpuMask = 0L
            apply()
            repaint()
        }, ui.full(grid, 8))
        parent.addView(ui.body(tr("The clock shown is the core's maximum (big cores are faster and hotter). Applies to all game " +
            "threads at once.",
            "Частота — максимум ядра (большие ядра быстрее и горячее). Действует сразу на все " +
            "потоки игры."), Cyber.DIM, 10.5f))
    }

    private fun buildPad(parent: LinearLayout) {
        section(parent, tr("Touch controls", "Сенсорное управление"))
        parent.addView(ui.label(tr("Scheme", "Схема"), top = 4))
        val schemeHint = ui.body("", Cyber.MUTED, 11f)
        fun hint() {
            schemeHint.text = if (live.controlScheme == LiveSettings.SCHEME_TOUCH)
                tr("Touches act as mouse and keyboard: stick = WASD, swipe = look, in menus a tap clicks.",
                    "Касания работают как мышь и клавиатура: стик = WASD, свайп = обзор, в меню касание = щелчок.")
            else tr("A virtual Xbox controller.", "Виртуальный геймпад Xbox.")
        }
        hint()
        val (scheme, _) = ui.segmented(LiveSettings.SCHEME_LABELS, live.controlScheme) { i ->
            live.controlScheme = i
            live.save(activity)
            hint()
            onPadChanged()
        }
        parent.addView(scheme)
        parent.addView(schemeHint)
        parent.addView(ui.slider(tr("Look sensitivity (touch)", "Чувствительность обзора (касания)"),
            LiveSettings.LOOK_SENS_MIN, LiveSettings.LOOK_SENS_MAX, live.lookSens, { "$it %" },
            onChange = { v ->
                live.lookSens = v
                onPadChanged()
            },
            onDone = { live.save(activity) },
            step = 10,
        ).first)
        parent.addView(ui.ghost(tr("Edit layout", "Изменить раскладку"), Cyber.YELLOW) { onEditLayout() },
            ui.full(View(activity), top = 8))
        parent.addView(ui.toggle(tr("Show", "Показывать"), tr("Off: only the gear button stays on screen.", "Выкл — на экране остаётся только шестерёнка."), live.padEnabled) { on ->
            live.padEnabled = on
            live.save(activity)
            onPadChanged()
        }.first)
        parent.addView(ui.label(tr("Auto-hide when not touched", "Автоскрытие без касаний"), top = 6))
        val (hide, _) = ui.segmented(LiveSettings.AUTO_HIDE_LABELS,
            LiveSettings.AUTO_HIDE_SECONDS.indexOf(live.padAutoHideSec).coerceAtLeast(0)) { i ->
            live.padAutoHideSec = LiveSettings.AUTO_HIDE_SECONDS[i]
            live.save(activity)
            onPadChanged()
        }
        parent.addView(hide)
        parent.addView(ui.slider(tr("Opacity", "Непрозрачность"), 20, 100, live.padOpacity, { "$it %" },
            onChange = { v ->
                live.padOpacity = v
                onPadChanged()
            },
            onDone = { live.save(activity) },
            step = 5,
        ).first)
    }

    private fun buildHud(parent: LinearLayout) {
        section(parent, tr("HUD over the game", "HUD поверх игры"))
        val (seg, _) = ui.segmented(LiveSettings.HUD_LABELS, live.hudMode) { i ->
            live.hudMode = i
            live.save(activity)
            onHudChanged()
        }
        parent.addView(seg, ui.full(seg, 8))
    }

    // ---------------------------------------------------------------- the game's graphics groups

    private fun buildGraphics(parent: LinearLayout) {
        gfxStatus = ui.body("", Cyber.MUTED, 11f)
        parent.addView(gfxStatus)
        parent.addView(ui.body(tr("The game engine's own switches; they change on the fly and are remembered.",
            "Переключатели самого движка игры, меняются на лету и запоминаются."),
            Cyber.DIM, 10.5f))
        for (g in GameGraphics.groups) {
            section(parent, g.title)
            val hint = ui.body("", Cyber.MUTED, 10.5f)
            val (seg, select) = ui.segmented(g.levels.map { it.label }, live.gfxLevel(g), Cyber.CYAN) { i ->
                live.setGfxLevel(g, i)
                live.save(activity)
                applyGroup(g)
            }
            gfxSelectors[g.id] = select
            gfxHints[g.id] = hint
            parent.addView(seg, ui.full(seg, 6))
            parent.addView(hint)
        }
        section(parent, tr("Crowds and traffic", "Толпа и транспорт"))
        parent.addView(ui.slider(tr("Population", "Население"), 0, 100, live.population, { if (it == 0) tr("off", "выкл") else "$it %" },
            onChange = { v -> live.population = v },
            onDone = {
                live.save(activity)
                GameGraphics.applyPopulation(live.population)
            },
            step = 5,
        ).first)
        parent.addView(ui.body(tr("0 %: no pedestrians or cars; 100 %: as the game set it. In between, the share of parked cars and " +
            "the spawn limit shrink; how noticeable the limit is has not been checked. Affects people and " +
            "cars that spawn anew, not those already there.",
            "0 % — прохожих и машин нет; 100 % — как задала игра. Между ними уменьшается доля " +
            "припаркованных машин и лимит появления; насколько лимит заметен, не проверено. Действует на тех, кто " +
            "появляется заново, а не на уже стоящих."), Cyber.DIM, 10.5f))
    }

    private fun applyGroup(g: GameGraphics.Group) {
        val level = live.gfxLevel(g)
        val missing = GameGraphics.apply(g, level)
        val lv = g.levels[level]
        gfxHints[g.id]?.apply {
            text = when {
                missing < 0 -> tr("${lv.hint} — applies once the game has loaded", "${lv.hint} — применится, когда игра загрузится")
                missing > 0 -> tr("${lv.hint} — the game did not let $missing variable(s) change (see the log)",
                    "${lv.hint} — $missing перем. игра не дала изменить (см. лог)")
                else -> lv.hint
            }
            setTextColor(if (missing > 0) Cyber.RED else Cyber.MUTED)
        }
    }

    private fun refreshGraphics() {
        val ready = CyPortJni.nativeGameVarsReady()
        gfxStatus.text = if (ready) tr("Game ready: changes apply at once", "Игра доступна: изменения применяются сразу")
        else tr("The game has not created its settings yet: the choice applies after loading",
            "Игра ещё не создала свои настройки — выбор применится после загрузки")
        gfxStatus.setTextColor(if (ready) Cyber.GREEN else Cyber.MUTED)
        for (g in GameGraphics.groups) {
            gfxSelectors[g.id]?.invoke(live.gfxLevel(g))
            gfxHints[g.id]?.text = g.levels[live.gfxLevel(g)].hint
        }
    }

    private fun buildActions(parent: LinearLayout) {
        parent.addView(ui.divider())
        exitBtn = ui.ghost(tr("Quit to launcher", "Выйти в лаунчер"), Cyber.RED) {
            // Two taps within 3 s: the game is not saved by this.
            val now = SystemClock.elapsedRealtime()
            if (now - exitArmedMs < 3000L) {
                onExit()
            } else {
                exitArmedMs = now
                exitBtn.text = tr("PRESS AGAIN — THE GAME WILL CLOSE", "НАЖМИТЕ ЕЩЁ РАЗ — ИГРА ЗАКРОЕТСЯ")
                handler.postDelayed({ exitBtn.text = tr("QUIT TO LAUNCHER", "ВЫЙТИ В ЛАУНЧЕР") }, 3000L)
            }
        }
        parent.addView(ui.row(ui.ghost(tr("Continue", "Продолжить"), Cyber.CYAN) { hide() }, exitBtn))
        parent.addView(ui.body(tr("Quitting saves the shader cache and the log. The game saves your progress itself: save in its " +
            "menu first.",
            "Выход сохраняет кэш шейдеров и лог. Прогресс игры сохраняет сама игра — " +
            "сначала сохранитесь в её меню."), Cyber.DIM, 10.5f))
    }

    // ---------------------------------------------------------------- state

    private val statusUpdater = object : Runnable {
        override fun run() {
            if (!isShown) return
            refreshStatus()
            handler.postDelayed(this, 500L)
        }
    }

    private fun refreshStatus() {
        CyPortJni.nativeGetPresentState(presentState)
        val (active, _, sw, sh, dw, dh) = presentState
        upscalerStatus.text = when {
            live.upscaler == 0 -> tr("Now: the phone stretches the game's frame", "Сейчас: кадр игры растягивает телефон")
            active == 1 -> tr("Now: game frame $sw×$sh → $dw×$dh on screen", "Сейчас: кадр игры $sw×$sh → $dw×$dh на экране")
            sw == 0 -> tr("Rebuilding the output…", "Вывод перестраивается…")
            else -> tr("Game frame $sw×$sh is not smaller than the output area $dw×$dh: nothing to upscale",
                "Кадр игры $sw×$sh не меньше области вывода $dw×$dh: растягивать нечего")
        }
        upscalerStatus.setTextColor(if (live.upscaler != 0 && active == 1) Cyber.GREEN else Cyber.MUTED)
        CyPortJni.nativeGetMtlfxState(mtlfxState)
        val (mActive, mImpl, mw, mh, mow, moh) = mtlfxState
        val implName = LiveSettings.MTLFX_LABELS[if (mImpl == LiveSettings.MTLFX_SGSR2) 1 else 0]
        mtlfxStatus.text = when {
            mActive == 0 -> tr("Not in use: the game does not upscale with MetalFX right now",
                "Не используется: игра сейчас не масштабирует через MetalFX")
            mImpl != live.mtlfxUpscaler -> tr("Now: $implName (SGSR 2 is not possible here, see the log), $mw×$mh → $mow×$moh",
                "Сейчас: $implName (SGSR 2 здесь невозможен, см. лог), $mw×$mh → $mow×$moh")
            else -> tr("Now: $implName, $mw×$mh → $mow×$moh", "Сейчас: $implName, $mw×$mh → $mow×$moh")
        }
        mtlfxStatus.setTextColor(when {
            mActive == 0 -> Cyber.MUTED
            mImpl != live.mtlfxUpscaler -> Cyber.YELLOW
            else -> Cyber.GREEN
        })
        if (frameGenLaunched) {
            val st = CyPortJni.nativeGetFrameGenStatus()
            fgStatus.text = st
            fgStatus.setTextColor(if (st.startsWith("!")) Cyber.RED else Cyber.MUTED)
        }
        val gst = CyPortJni.nativeGetGameFgStatus()
        gameFgStatus.text = gst.ifEmpty { tr("Not active in this run (off in the game, or MetalFX not chosen there)",
            "Не работала в этом запуске (в игре выключена или не выбрана MetalFX)") }
        // ". <engine>: <why>" = the chosen engine made no frame (game_fg_status_text, metal_runtime_mtlfx.inl).
        val fgWhy = gst.contains("LSFG:")
        gameFgStatus.setTextColor(if (gst.isEmpty()) Cyber.MUTED else if (fgWhy) Cyber.YELLOW else Cyber.GREEN)
    }

    fun show() {
        if (isShown) return
        root.visibility = View.VISIBLE
        root.bringToFront()
        refreshStatus()
        handler.postDelayed(statusUpdater, 500L)
    }

    fun hide() {
        if (!isShown) return
        root.visibility = View.GONE
        handler.removeCallbacks(statusUpdater)
        onClosed()
    }

    // The initializer block is the last thing in the class on purpose: Kotlin runs property initializers and init
    // blocks in the order they are written, so a page built here may use any property declared above. Twice
    // (0.1.107 and 0.1.114) a map declared below this block was still null when a page was built, and the game
    // activity crashed at launch.
    init {
        val content = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(12), dp(16), dp(16))
        }
        content.addView(buildTitle())
        // Two pages: the port's own settings and the game's graphics groups.
        val portPage = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }
        val gfxPage = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL; visibility = View.GONE }
        val (tabs, _) = ui.segmented(listOf(tr("PORT", "ПОРТ"), tr("GRAPHICS", "ГРАФИКА")), 0, Cyber.YELLOW) { i ->
            portPage.visibility = if (i == 0) View.VISIBLE else View.GONE
            gfxPage.visibility = if (i == 1) View.VISIBLE else View.GONE
            if (i == 1) refreshGraphics()
        }
        content.addView(tabs, ui.full(tabs, 8))
        buildUpscaler(portPage)
        buildMtlfxUpscaler(portPage)
        buildWidescreen(portPage)
        buildFpsLimit(portPage)
        buildLowLatency(portPage)
        buildFrameGen(portPage)
        buildGameFg(portPage)
        buildGpu(portPage)
        buildAdpf(portPage)
        buildCpu(portPage)
        buildPad(portPage)
        buildHud(portPage)
        buildGraphics(gfxPage)
        content.addView(portPage)
        content.addView(gfxPage)
        buildActions(content)

        val scroll = ScrollView(activity).apply {
            isFillViewport = true
            isVerticalScrollBarEnabled = false
            setBackgroundColor(0xF00B0E14.toInt())
            // Swallow touches on the panel's own empty areas (they must not close it through the scrim).
            isClickable = true
            addView(content)
        }
        val screenW = activity.resources.displayMetrics.widthPixels
        val width = minOf(dp(400), (screenW * 0.48f).toInt()).coerceAtLeast(dp(260))
        root.addView(View(activity).apply { setBackgroundColor(Cyber.YELLOW) },
            FrameLayout.LayoutParams(dp(2), FrameLayout.LayoutParams.MATCH_PARENT, Gravity.END).apply {
                rightMargin = width
            })
        root.addView(scroll, FrameLayout.LayoutParams(width, FrameLayout.LayoutParams.MATCH_PARENT, Gravity.END))
    }
}

private operator fun IntArray.component6(): Int = this[5]
