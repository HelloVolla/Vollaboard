package com.volla.vollaboard.recognition.recognizers.sources

import android.os.Handler
import android.os.Looper
import android.util.Log
import androidx.lifecycle.LiveData
import androidx.lifecycle.MutableLiveData
import androidx.lifecycle.Observer
import com.volla.vollaboard.recognition.recognizers.Recognizer
import com.volla.vollaboard.recognition.recognizers.RecognizerSource
import com.volla.vollaboard.recognition.recognizers.RecognizerState
import java.io.File
import java.util.Locale
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * Streaming recognition with tinyasr (Zipformer transducer, Silero VAD).
 *
 * The model folder holds one recognizer file (*.tzf) and silero_vad.onnx.
 * tinyasr reports final words (typed at once) and the words not final yet
 * (shown as grey composing text), so text appears while the user speaks.
 */
class TinyAsrLocal(
    private val modelDir: String,
    override val locale: Locale
) : RecognizerSource {

    private val stateMLD = MutableLiveData(RecognizerState.NONE)
    override val stateLD: LiveData<RecognizerState> get() = stateMLD

    // Every native call runs on this one thread, in order. The mic thread only
    // hands audio over, so it never waits for recognition and never drops audio.
    private val worker = Executors.newSingleThreadExecutor()

    @Volatile
    private var handle = 0L

    private val tinyRecognizer = TinyRecognizer()
    override val recognizer: Recognizer get() = tinyRecognizer
    override val closed: Boolean get() = handle == 0L
    override val addSpaces: Boolean get() = true
    override val errorMessage: Int get() = 0
    override val name: String get() = displayName(locale)

    override fun initialize(executor: Executor, onLoaded: Observer<RecognizerSource?>) {
        stateMLD.postValue(RecognizerState.LOADING)
        worker.execute {
            val asr = File(modelDir).listFiles()?.firstOrNull { it.name.endsWith(".tzf") }
            val vad = File(modelDir, VAD_FILE)
            if (handle == 0L && asr != null && vad.exists()) {
                handle = TinyAsrNative.nativeOpen(asr.path, vad.path, locale.language, THREADS)
            }
            val ok = handle != 0L
            if (!ok) Log.e(TAG, "Could not load tinyasr model from $modelDir")
            stateMLD.postValue(if (ok) RecognizerState.READY else RecognizerState.ERROR)
            Handler(Looper.getMainLooper()).post { onLoaded.onChanged(if (ok) this else null) }
        }
    }

    override fun close(freeRAM: Boolean) {
        if (!freeRAM) return
        worker.execute {
            if (handle != 0L) {
                TinyAsrNative.nativeClose(handle)
                handle = 0L
            }
        }
    }

    private inner class TinyRecognizer : Recognizer {
        override val sampleRate: Float = 16000f
        override val locale: Locale get() = this@TinyAsrLocal.locale

        // Filled by the worker, read by the mic thread. Guarded by `this`.
        private val committed = StringBuilder()
        private var partial: String? = null

        override fun acceptWaveForm(buffer: ShortArray?, nread: Int): Boolean {
            if (buffer != null && nread > 0) {
                val pcm = buffer.copyOf(nread)
                worker.execute { push(pcm) }
            }
            return synchronized(this) { committed.isNotEmpty() }
        }

        /** Runs on the worker. */
        private fun push(pcm: ShortArray) {
            if (handle == 0L) return
            TinyAsrNative.nativePush(handle, pcm, pcm.size)
            collect()
        }

        /** Runs on the worker: moves new results from tinyasr into the fields above. */
        private fun collect() {
            val newCommitted = TinyAsrNative.nativeCommitted(handle)
            val newPartial = TinyAsrNative.nativePartial(handle)
            synchronized(this) {
                if (newCommitted.isNotEmpty()) {
                    if (committed.isNotEmpty()) committed.append(' ')
                    committed.append(newCommitted)
                }
                if (newPartial != null) partial = newPartial
            }
        }

        override fun getResult(): String = synchronized(this) {
            committed.toString().also { committed.clear() }
        }

        // "" means "no change": the keyboard keeps showing the last partial text.
        override fun getPartialResult(): String = synchronized(this) {
            partial.also { partial = null } ?: ""
        }

        override fun getFinalResult(): String {
            // The mic has stopped: let tinyasr finish the open sentence, then hand over everything.
            val done = worker.submit {
                if (handle != 0L) {
                    TinyAsrNative.nativeFinish(handle)
                    collect()
                }
            }
            try {
                done.get(FINISH_TIMEOUT_SECONDS, TimeUnit.SECONDS)
            } catch (e: Exception) {
                Log.w(TAG, "finish did not complete", e)
            }
            synchronized(this) { partial = null }
            return getResult()
        }

        override fun reset() {
            worker.execute { if (handle != 0L) TinyAsrNative.nativeReset(handle) }
            synchronized(this) {
                committed.clear()
                partial = null
            }
        }
    }

    companion object {
        private const val TAG = "TinyAsrLocal"
        const val VAD_FILE = "silero_vad.onnx"
        private const val THREADS = 4
        private const val FINISH_TIMEOUT_SECONDS = 10L

        /** "Deutsch (tinyasr)": tells it apart from a Whisper or Vosk model of the same language. */
        fun displayName(locale: Locale): String = "${Locale(locale.language).displayName} (tinyasr)"
    }
}
