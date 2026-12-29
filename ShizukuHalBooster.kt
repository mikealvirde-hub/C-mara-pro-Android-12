package com.mike.camara

import android.content.pm.PackageManager
import android.os.Build
import android.os.Process
import rikka.shizuku.Shizuku
import java.io.BufferedReader
import java.io.InputStreamReader

object ShizukuHalBooster {

    data class BoostStatus(
        val connected: Boolean,
        val halUnlocked: Boolean,
        val message: String
    )

    fun isAvailable(): Boolean {
        return try {
            Shizuku.pingBinder()
        } catch (_: Throwable) {
            false
        }
    }

    fun hasPermission(): Boolean {
        if (!isAvailable()) return false
        return try {
            if (Shizuku.isPreV11()) false
            else Shizuku.checkSelfPermission() == PackageManager.PERMISSION_GRANTED
        } catch (_: Throwable) {
            false
        }
    }

    fun requestPermission(requestCode: Int = 7400) {
        try {
            if (isAvailable() && !hasPermission()) {
                Shizuku.requestPermission(requestCode)
            }
        } catch (_: Throwable) {
        }
    }

    fun applyDimensity7400Boost(unlockLimits: Boolean): BoostStatus {
        val deviceTag = Build.MODEL?.take(16) ?: "Android 12"
        if (!hasPermission()) {
            return BoostStatus(
                connected = isAvailable(),
                halUnlocked = false,
                message = "Estándar Camera2 • $deviceTag"
            )
        }

        return try {
            val myPid = Process.myPid()
            // Prioriza procesos de cámara tanto en Qualcomm/Samsung (A02s) como en MediaTek
            val halPriorityCmd =
                "for p in \$(pidof cameraserver) \$(pidof camerahalserver) \$(pidof android.hardware.camera.provider@2.4-service) \$(pidof vendor.qti.camera.provider@2.7-service_64) \$(pidof mm-qcamera-daemon) \$(pidof android.hardware.camera.provider@2.6-service-mediatek); do renice -n -12 -p \$p 2>/dev/null; done"
            val cmd = buildString {
                append("renice -n -14 -p ")
                append(myPid)
                append("; ")
                append(halPriorityCmd)
            }
            execShell(cmd)
            BoostStatus(
                connected = true,
                halUnlocked = unlockLimits,
                message = if (unlockLimits) "Shizuku HAL+ • $deviceTag" else "Shizuku conectado • Stock"
            )
        } catch (_: Throwable) {
            BoostStatus(
                connected = true,
                halUnlocked = false,
                message = "Shizuku activo (Modo seguro)"
            )
        }
    }

    private fun execShell(command: String): String {
        val method = Shizuku::class.java.getDeclaredMethod(
            "newProcess",
            Array<String>::class.java,
            Array<String>::class.java,
            String::class.java
        )
        method.isAccessible = true
        val process = method.invoke(null, arrayOf("sh", "-c", command), null, null) as java.lang.Process
        val reader = BufferedReader(InputStreamReader(process.inputStream))
        val output = reader.readText()
        process.waitFor()
        return output
    }
}
