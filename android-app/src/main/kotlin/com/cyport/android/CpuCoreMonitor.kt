package com.cyport.android

import java.io.File
import java.util.Locale

/**
 * Load and current frequency of every CPU core, for the in-game HUD.
 *
 * Apps cannot read /proc/stat since Android 8, but /sys/devices/system/cpu (label sysfs_devices_system_cpu) stays
 * readable: cpufreq/scaling_cur_freq is the core's clock, and cpuidle/stateN/time is the time (us) the core spent in
 * each idle state. Load over a window = 1 - idle time / wall time. The kernel adds an idle period to `time` when the
 * core leaves it, so a core that neither entered nor left idle during the window (usage unchanged) was either busy
 * the whole time or asleep the whole time: it counts as idle when it sits at its lowest clock, busy otherwise.
 * Everything that cannot be read is left out of the line instead of shown as a wrong number.
 */
class CpuCoreMonitor {
    private class Core(index: Int) {
        val dir = File("/sys/devices/system/cpu/cpu$index")
        val online = File(dir, "online")  // absent for cpu0 (never offline)
        val curFreq = File(dir, "cpufreq/scaling_cur_freq")
        val idleTime: List<File>
        val idleUsage: List<File>
        val minKhz: Long
        var lastIdleUs = -1L
        var lastUsage = -1L
        var loadPct = -1  // -1 = unknown
        var khz = -1L
        var isOnline = true

        init {
            val states = File(dir, "cpuidle").listFiles()?.filter { it.name.startsWith("state") }?.sortedBy { it.name }
                ?: emptyList()
            idleTime = states.map { File(it, "time") }.filter { readLong(it) != null }
            idleUsage = states.map { File(it, "usage") }.filter { readLong(it) != null }
            minKhz = readLong(File(dir, "cpufreq/cpuinfo_min_freq")) ?: 0L
        }
    }

    private val cores: List<Core> = possibleCores().map { Core(it) }
    private var lastSampleMs = 0L

    /** Reads every core once; call about once a second (load is the average since the previous call). */
    fun sample(nowMs: Long) {
        val dtUs = (nowMs - lastSampleMs) * 1000L
        for (c in cores) {
            c.isOnline = !c.online.exists() || readLong(c.online) != 0L
            c.khz = if (c.isOnline) readLong(c.curFreq) ?: -1L else -1L
            if (!c.isOnline || c.idleTime.isEmpty()) {
                c.loadPct = -1
                c.lastIdleUs = -1L
                continue
            }
            val idle = c.idleTime.sumOf { readLong(it) ?: 0L }
            val usage = c.idleUsage.sumOf { readLong(it) ?: 0L }
            c.loadPct = if (c.lastIdleUs >= 0L && lastSampleMs != 0L && dtUs > 0L) {
                if (usage == c.lastUsage && c.idleUsage.isNotEmpty()) {
                    if (c.khz in 1..c.minKhz) 0 else 100
                } else {
                    (100L - (idle - c.lastIdleUs) * 100L / dtUs).coerceIn(0L, 100L).toInt()
                }
            } else -1
            c.lastIdleUs = idle
            c.lastUsage = usage
        }
        lastSampleMs = nowMs
    }

    /** "0 12% 2.0  1 8% 0.9 ..." (load, GHz); null when neither load nor clock of any core is readable. */
    fun line(): String? {
        if (cores.none { it.khz > 0 || it.loadPct >= 0 }) return null
        val sb = StringBuilder()
        for ((i, c) in cores.withIndex()) {
            if (i > 0) sb.append("  ")
            sb.append(i).append(' ')
            if (!c.isOnline) {
                sb.append(tr("off", "выкл"))
                continue
            }
            if (c.loadPct >= 0) sb.append(c.loadPct).append("% ")
            if (c.khz > 0) sb.append(String.format(Locale.US, "%.1f", c.khz / 1_000_000.0))
        }
        return sb.toString()
    }

    private companion object {
        fun readLong(f: File): Long? = try {
            f.readText().trim().toLongOrNull()
        } catch (_: Exception) {
            null
        }

        /** Core numbers from /sys/devices/system/cpu/possible ("0-7", "0-3,6"), or 0 until the processor count. */
        fun possibleCores(): List<Int> {
            val text = try {
                File("/sys/devices/system/cpu/possible").readText().trim()
            } catch (_: Exception) {
                ""
            }
            val out = ArrayList<Int>()
            for (part in text.split(',')) {
                val ends = part.split('-').mapNotNull { it.trim().toIntOrNull() }
                when (ends.size) {
                    1 -> out.add(ends[0])
                    2 -> for (n in ends[0]..ends[1]) out.add(n)
                }
            }
            if (out.isEmpty()) for (n in 0 until Runtime.getRuntime().availableProcessors()) out.add(n)
            return out.filter { it in 0..63 }.distinct().sorted()
        }
    }
}
