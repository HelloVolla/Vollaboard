package com.volla.vollaboard.recognition.recognizers.providers

import android.content.Context
import com.volla.vollaboard.Constants
import com.volla.vollaboard.data.InstalledModelReference
import com.volla.vollaboard.data.ModelType
import com.volla.vollaboard.recognition.recognizers.RecognizerSource
import com.volla.vollaboard.recognition.recognizers.sources.TinyAsrLocal
import java.io.File
import java.util.Locale

/**
 * tinyasr models: a folder in Models/ named after its locale (e.g. "de"),
 * holding a *.tzf file and silero_vad.onnx.
 */
class TinyAsrLocalProvider(private val context: Context) : RecognizerSourceProvider {

    override fun getInstalledModels(): List<InstalledModelReference> {
        val modelsDir = Constants.getModelsDirectory(context)
        return modelsDir.listFiles()
            .orEmpty()
            .filter { isTinyAsrModel(it) }
            .map { folder ->
                InstalledModelReference(
                    folder.absolutePath,
                    TinyAsrLocal.displayName(Locale.forLanguageTag(folder.name)),
                    ModelType.TINYASR
                )
            }
    }

    override fun recognizerSourceForModel(localModel: InstalledModelReference): RecognizerSource {
        return TinyAsrLocal(localModel.path, Locale.forLanguageTag(File(localModel.path).name))
    }

    private fun isTinyAsrModel(folder: File): Boolean =
        folder.isDirectory &&
            File(folder, TinyAsrLocal.VAD_FILE).exists() &&
            folder.listFiles().orEmpty().any { it.name.endsWith(".tzf") }
}
