package com.facefusion.mobile

import android.content.ClipData
import android.content.Context
import android.content.Intent
import androidx.core.content.FileProvider
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** Persistent, bounded copy of the app's run log. */
object RunLogFile {
    private const val DIRECTORY = "logs"
    private const val FILE_NAME = "facefusion-mobile.log"
    private const val MAX_BYTES = 2 * 1024 * 1024
    private val lock = Any()

    private fun file(context: Context): File =
        File(File(context.filesDir, DIRECTORY), FILE_NAME)

    fun path(context: Context): String {
        val target = file(context.applicationContext)
        target.parentFile?.mkdirs()
        if (!target.exists()) target.createNewFile()
        return target.absolutePath
    }

    fun append(context: Context, line: String) {
        synchronized(lock) {
            runCatching {
                val target = file(context.applicationContext)
                target.parentFile?.mkdirs()
                FileOutputStream(target, true).bufferedWriter(Charsets.UTF_8).use { writer ->
                    val time = SimpleDateFormat(
                        "yyyy-MM-dd HH:mm:ss.SSS", Locale.US
                    ).format(Date())
                    writer.append(time).append("  ").append(line).append('\n')
                }
                if (target.length() > MAX_BYTES) {
                    val text = target.readText(Charsets.UTF_8)
                    val start = (text.length - MAX_BYTES / 2).coerceAtLeast(0)
                    val boundary = text.indexOf('\n', start)
                    val kept = text.substring(if (boundary >= 0) boundary + 1 else start)
                    target.writeText("[older log entries trimmed]\n$kept", Charsets.UTF_8)
                }
            }
        }
    }

    fun read(context: Context): String =
        synchronized(lock) { runCatching { file(context).readText(Charsets.UTF_8) }.getOrDefault("") }

    /** Share the private log file through the app's narrowly scoped FileProvider. */
    fun share(context: Context): String? {
        return try {
            val log = file(context)
            log.parentFile?.mkdirs()
            if (!log.exists()) log.createNewFile()
            val uri = FileProvider.getUriForFile(
                context, "${context.packageName}.fileprovider", log
            )
            val send = Intent(Intent.ACTION_SEND).apply {
                type = "text/plain"
                putExtra(Intent.EXTRA_STREAM, uri)
                clipData = ClipData.newUri(context.contentResolver, FILE_NAME, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            context.startActivity(Intent.createChooser(send, "Export log file"))
            null
        } catch (error: Throwable) {
            error.message ?: error.javaClass.simpleName
        }
    }
}
