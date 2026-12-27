package com.volla.vollaboard.downloader

import android.content.Context
import android.util.Log
import androidx.lifecycle.Observer
import com.volla.vollaboard.BuildConfig
import com.volla.vollaboard.Constants
import com.volla.vollaboard.Tools.deleteRecursive
import com.volla.vollaboard.data.InstalledModelReference
import com.volla.vollaboard.data.ModelLink
import com.volla.vollaboard.data.ModelType
import org.json.JSONException
import org.json.JSONObject
import java.io.*
import java.util.Locale
import java.util.regex.Pattern
import java.util.zip.ZipEntry
import java.util.zip.ZipFile

object ZipTools {
    private const val TAG = "ZipTools"

    /**
     * Written into every model folder at install time. Its absence marks a model
     * installed by an older build, which for Whisper means it predates the
     * KV-cache decoder and has to be replaced. It also records which published
     * version is installed (see [isUpdateAvailable]). Safe to put here: the providers
     * only ever look at directories, so this file is never mistaken for a model.
     */
    const val MODEL_META_FILE = ".model-meta.json"

    /** Bumped when a model layout change makes previously installed models unusable. */
    private const val MODEL_META_SCHEMA = 1
    private val localePattern: Pattern =
        Pattern.compile("vosk-model-(small-)?(\\w\\w(-\\w\\w)?)-(\\w+-)?v?\\d\\.?\\d*.*")

    @Throws(IOException::class)
    fun unzip(
        archive: File,
//        tempUnzipLocation: File,
//        unzipFinalDestination: File,
        definedLocale: Locale = Constants.UndefinedLocale,
        context: Context,
        errorObserver: Observer<String>? = null,
        // The server's Last-Modified for the archive; 0 for an imported file.
        serverModifiedAt: Long = 0L,
        progressObserver: Observer<Double>
    ) {
        var locale = definedLocale
        val tempUnzipLocation = Constants.getTemporaryUnzipLocation(context)

        if (!tempUnzipLocation.parentFile!!.exists()) {
            tempUnzipLocation.parentFile!!.mkdirs()
        }

        if (tempUnzipLocation.exists()) {
            deleteRecursive(tempUnzipLocation)
        }
        val zipfile = ZipFile(archive)
        val e = zipfile.entries()
        val size = zipfile.size().toDouble()

        var foundAmFinalMDL = false
        var foundWhisperModel = false
        var foundTinyAsrModel = false
        var i = 0
        while (e.hasMoreElements()) {
            progressObserver.onChanged(i / size)
            val entry = e.nextElement() as ZipEntry
            if (locale == Constants.UndefinedLocale) {
                Log.d(TAG, "Trying to detect locale: ${entry.name}")
                val matcher = localePattern.matcher(entry.name)
                if (matcher.matches()) {
                    locale = Locale.forLanguageTag(matcher.group(2)!!)
                    Log.d(TAG, "Locale detected: ${locale.toLanguageTag()}")
                }
            }

            // Vosk model signature
            if (!foundAmFinalMDL && entry.name.endsWith("/am/final.mdl")) {
                foundAmFinalMDL = true
            }
            if (!foundAmFinalMDL && entry.name.endsWith("/final.mdl")) {
                foundAmFinalMDL = true
            }

            // Whisper split model signature
            if (!foundWhisperModel && entry.name.endsWith("whisper_encoder.tflite")) {
                foundWhisperModel = true
            }

            // tinyasr model signature
            if (!foundTinyAsrModel && entry.name.endsWith(".tzf")) {
                foundTinyAsrModel = true
            }

            unzipEntry(zipfile, entry, tempUnzipLocation.absolutePath)
            i++
        }

        if (!foundAmFinalMDL && !foundWhisperModel && !foundTinyAsrModel) {
            Log.e(TAG, "Not a recognised model zip: ${archive.absolutePath}")
            errorObserver?.onChanged("Zip is not a Vosk model!")
            deleteRecursive(tempUnzipLocation)
            return
        }

        val unzipFinalDestination = Constants.getDirectoryForModel(
            context, locale
        )
        unzipFinalDestination.parentFile!!.mkdirs()

        Log.d(TAG, "Unzipping finished. Moving to ${unzipFinalDestination.absolutePath}")

        // Re-downloading a model must replace the installed one. renameTo() only
        // succeeds onto a missing or empty directory, so move any existing model out
        // of the way first - and keep it until the new one is in place, so a failure
        // never leaves the user with no model at all. The holding folder lives outside
        // Models/ because the providers treat every directory in there as installed.
        val replacedLocation = File(tempUnzipLocation.parentFile, "Replaced")
        if (replacedLocation.exists()) deleteRecursive(replacedLocation)

        val hadPreviousModel = unzipFinalDestination.exists()
        if (hadPreviousModel && !unzipFinalDestination.renameTo(replacedLocation)) {
            Log.e(TAG, "Could not move aside existing model at ${unzipFinalDestination.absolutePath}")
            errorObserver?.onChanged("Could not replace the installed model")
            deleteRecursive(tempUnzipLocation)
            return
        }

        val moveSuccess = tempUnzipLocation.renameTo(unzipFinalDestination)
        if (!moveSuccess) {
            Log.e(TAG, "Could not install model to ${unzipFinalDestination.absolutePath}")
            errorObserver?.onChanged("Could not install the model")
            deleteRecursive(tempUnzipLocation)
            if (hadPreviousModel) replacedLocation.renameTo(unzipFinalDestination)
            return
        }

        if (hadPreviousModel) {
            Log.d(TAG, "Replaced the previously installed model")
            deleteRecursive(replacedLocation)
        }

        writeModelMeta(unzipFinalDestination, serverModifiedAt)
    }

    private fun writeModelMeta(modelDir: File, serverModifiedAt: Long) {
        try {
            File(modelDir, MODEL_META_FILE).writeText(
                """{"schema":$MODEL_META_SCHEMA,""" +
                        """"installedAt":${System.currentTimeMillis()},""" +
                        (if (serverModifiedAt > 0) """"serverModifiedAt":$serverModifiedAt,""" else "") +
                        """"appVersionCode":${BuildConfig.VERSION_CODE}}"""
            )
        } catch (e: IOException) {
            // Not fatal: the model itself installed fine. The worst case is that
            // the model is reported as needing an update when it does not.
            Log.w(TAG, "Could not write $MODEL_META_FILE to ${modelDir.absolutePath}", e)
        }
    }

    /**
     * A Whisper model with no meta file was installed by a build that predates the
     * KV-cache decoder, so this app cannot run it. Vosk models are untouched by
     * that change and are never flagged.
     */
    fun isOutdated(model: InstalledModelReference): Boolean =
        model.type == ModelType.WHISPER && !File(model.path, MODEL_META_FILE).exists()

    /**
     * A newer version of [model] has been published than the one installed.
     * Decided from local files only, never the network: the publish date is
     * compiled into [ModelLink].
     */
    fun isUpdateAvailable(model: InstalledModelReference): Boolean {
        val link = ModelLink.forInstalledModel(model) ?: return false
        // The language's download is now another kind of model (German: Whisper -> tinyasr).
        if (link.modelType != model.type) return true
        val publishedAt = link.publishedAt ?: return false
        val installedVersion = installedVersion(File(model.path)) ?: return false
        return installedVersion < publishedAt
    }

    /**
     * The published version of the model in [modelDir]: the server's Last-Modified
     * captured at download. Meta files written before that was recorded only have
     * the install time, which is never earlier than the publish date it stands in
     * for unless the device clock was wrong, and re-downloading records the real
     * date. Null when there is no readable meta file.
     */
    private fun installedVersion(modelDir: File): Long? {
        return try {
            val meta = JSONObject(File(modelDir, MODEL_META_FILE).readText())
            meta.optLong("serverModifiedAt").takeIf { it > 0 }
                ?: meta.optLong("installedAt").takeIf { it > 0 }
        } catch (e: IOException) {
            null
        } catch (e: JSONException) {
            null
        }
    }

    @Throws(IOException::class)
    private fun unzipEntry(zipfile: ZipFile, entry: ZipEntry, outputDir: String) {
        if (entry.isDirectory) {
            createDir(File(outputDir, entry.name))
            return
        }
        val outputFile = File(outputDir, entry.name)
        if (!outputFile.parentFile!!.exists()) {
            createDir(outputFile.parentFile!!)
        }
        Log.v("ZIP E", "Extracting: $entry")
        zipfile.getInputStream(entry).use { zin ->
            BufferedInputStream(zin).use { inputStream ->
                BufferedOutputStream(
                    FileOutputStream(outputFile)
                ).use { outputStream ->
                    val b = ByteArray(1024)
                    var n: Int
                    while (inputStream.read(b, 0, 1024).also { n = it } >= 0) {
                        outputStream.write(b, 0, n)
                    }
                }
            }
        }
    }

    private fun createDir(dir: File) {
        if (dir.exists()) {
            return
        }
        Log.v("ZIP E", "Creating dir " + dir.name)
        if (!dir.mkdirs()) {
            throw RuntimeException("Can not create dir $dir")
        }
    }
}