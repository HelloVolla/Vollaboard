package com.volla.vollaboard.recognition.recognizers.sources

import android.os.Handler
import android.os.Looper
import android.util.Log
import androidx.lifecycle.LiveData
import androidx.lifecycle.MutableLiveData
import androidx.lifecycle.Observer
import com.volla.vollaboard.BuildConfig
import com.volla.vollaboard.recognition.recognizers.Recognizer
import com.volla.vollaboard.recognition.recognizers.RecognizerSource
import com.volla.vollaboard.recognition.recognizers.RecognizerState
import com.volla.vollaboard.whisper.WhisperSplitEngine
import java.io.File
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

class WhisperLocal(
    private val modelDir: String,
    override val locale: Locale
) : RecognizerSource {

    private val stateMLD = MutableLiveData(RecognizerState.NONE)
    override val stateLD: LiveData<RecognizerState> get() = stateMLD

    private val engine = WhisperSplitEngine().apply {
        // Debug builds only: keep each transcribed chunk as a WAV in the app's
        // files dir (models live in <files>/Models/<locale>), so a
        // misrecognition can be replayed through whisper_replay.py.
        if (BuildConfig.DEBUG) {
            setDebugAudioDir(File(modelDir).parentFile?.parentFile?.let { File(it, "DebugAudio") })
        }
    }
    private val whisperRecognizer = WhisperRecognizer(engine, locale)

    override val recognizer: Recognizer get() = whisperRecognizer
    override val closed: Boolean get() = !engine.isInitialized()
    override val addSpaces: Boolean get() = true
    override val errorMessage: Int get() = 0
    override val name: String get() = locale.displayName

    override fun initialize(executor: Executor, onLoaded: Observer<RecognizerSource?>) {
        stateMLD.postValue(RecognizerState.LOADING)
        executor.execute {
            try {
                engine.initialize(modelDir, locale.language)
                stateMLD.postValue(RecognizerState.READY)
                Handler(Looper.getMainLooper()).post { onLoaded.onChanged(this) }
            } catch (e: WhisperSplitEngine.OutdatedModelException) {
                Log.e(TAG, "Model at $modelDir is outdated and must be re-downloaded", e)
                stateMLD.postValue(RecognizerState.MODEL_OUTDATED)
                Handler(Looper.getMainLooper()).post { onLoaded.onChanged(null) }
            } catch (e: Exception) {
                Log.e(TAG, "Failed to initialise Whisper engine at $modelDir", e)
                stateMLD.postValue(RecognizerState.ERROR)
                Handler(Looper.getMainLooper()).post { onLoaded.onChanged(null) }
            }
        }
    }

    override fun close(freeRAM: Boolean) {
        if (freeRAM) engine.deinitialize()
    }

    // -------------------------------------------------------------------------
    /**
     * Buffers 16 kHz PCM audio from MySpeechService using energy-based
     * voice-activity detection (VAD) and transcribes it with Whisper. An
     * utterance is accumulated from just before its onset (see
     * [PRE_ROLL_SAMPLES]), quiet stretches inside it included, with only a
     * short tail of the pause that ends it.
     *
     * MySpeechService reads the microphone and calls acceptWaveForm on a
     * single thread in a tight loop; if that call blocks for as long as
     * Whisper inference takes (measured ~1-2.5s on device), the native
     * AudioRecord buffer — sized for only ~0.2s — silently drops everything
     * spoken during the stall. So transcription runs on a dedicated
     * background executor: acceptWaveForm only ever does cheap VAD
     * bookkeeping and returns immediately.
     *
     * Every run encodes the audio from the beginning, not just the newest
     * part, so the model always hears the whole context. Tokens already typed
     * are passed to the engine as a forced prefix, and only the text after
     * them is generated.
     *
     * Typed text can't be revised, so while the user is still speaking only
     * the words two consecutive runs agree on are committed (LocalAgreement);
     * the rest is shown as composing text. At a pause everything is
     * committed. The audio is kept as context until the window ([maxSamples])
     * fills; then only the last [keepSamples] are kept, and a long pause
     * clears everything.
     */
    private class WhisperRecognizer(
        private val engine: WhisperSplitEngine,
        override val locale: Locale?
    ) : Recognizer {

        override val sampleRate: Float = WhisperSplitEngine.SAMPLE_RATE.toFloat()

        // Runs every engine.transcribeBuffer() call, off the capture thread.
        private val executor = Executors.newSingleThreadExecutor()

        // The model's window, read from the loaded mel extractor. Resolved
        // lazily: capture only starts after engine.initialize() has completed.
        private val maxSamples: Int by lazy { engine.getMelInputSamples() }

        // All audio since the last reset (float [-1, 1]). Capture thread only.
        private val buffer: FloatArray by lazy { FloatArray(maxSamples) }

        // Audio kept as context when the window fills: 10s on the 30s model,
        // capped at a third of the window so a smaller model still frees room.
        private val keepSamples: Int by lazy {
            minOf(KEEP_SECONDS * WhisperSplitEngine.SAMPLE_RATE, maxSamples / 3)
        }
        private var bufferPos = 0
        // End of the audio already committed at a pause. Noise after it that
        // turns out too short to be speech is dropped back to here.
        private var committedPos = 0
        private var inSpeech = false
        private var silenceRun = 0          // consecutive silent samples since the last speech
        // Buffered samples of the current utterance loud enough to count as
        // speech. Decides whether it was a word at all or just a click
        // (MIN_SPEECH_SAMPLES).
        private var speechSamples = 0
        // Speech appended since the last in-speech update run.
        private var sinceUpdate = 0
        // Buffer position where the current utterance's speech begins, just
        // after its pre-roll. With speechEnd, how long it has lasted so far.
        private var speechStart = 0
        // Buffer position just past the last speech frame. Everything after it
        // is pause, kept only up to TRAILING_SILENCE_SAMPLES (see pause()).
        private var speechEnd = 0
        // Ring of the most recent audio heard outside an utterance, prepended
        // when speech starts. Capture thread only.
        private val preRoll = FloatArray(PRE_ROLL_SAMPLES)
        private var preRollPos = 0
        private var preRollLen = 0
        // The room's background level, followed continuously by trackNoise().
        // The speech limits are multiples of it, so they suit a quiet room and
        // a noisy one alike. Starts where the old fixed limit sat, until the
        // first frames have been measured.
        private var noiseFloor = INITIAL_NOISE_RMS
        private val recentRms = FloatArray(NOISE_WINDOW_FRAMES) { INITIAL_NOISE_RMS }
        private var recentPos = 0
        // Consecutive samples inside an utterance that are above the continue
        // limit but below the onset one, with no silent frame in between: the
        // signature of a room that got louder mid-sentence (a fan, say), whose
        // noise never drops under the continue limit for a pause to end it.
        private var noisyRun = 0
        // The background and continue limit as they were when the current
        // utterance began. The live estimate creeps up during a long sentence
        // that never falls fully silent, and following it cut off the quiet
        // end of one ("...im Englischen Garten spazieren" lost its last word),
        // so the continue limit stays put for the utterance; a room that really
        // got louder is caught by the steady-noise check instead.
        private var utteranceNoise = INITIAL_NOISE_RMS
        private var utteranceContinueRms = MIN_CONTINUE_RMS
        private var lastResult = ""

        // Set while an update run is queued or running, so updates don't pile
        // up behind each other when a run is slower than UPDATE_SAMPLES.
        private val updateBusy = AtomicBoolean(false)

        // Cancel flag of the newest update run. A commit submitted after it
        // covers the same audio and more, so it sets this flag: the update is
        // skipped if it hasn't started, or its decoding stops if it has.
        // Capture thread only (the job keeps its own reference).
        private var updateCancel = AtomicBoolean(false)

        // Executor-only: tokens already typed for the audio in the buffer, and
        // the tentative tokens of the previous update run.
        private var committedTokens = IntArray(0)
        private var tentative = IntArray(0)

        // Text of [tentative], shown as composing (replaceable) text until
        // it is committed. Written by the executor, read by the capture thread.
        @Volatile
        private var partialText = ""

        // Committed text waiting to be fetched by the capture thread.
        private val readyLock = Any()
        private var readyResult: String? = null

        override fun acceptWaveForm(buffer: ShortArray?, nread: Int): Boolean {
            if (buffer != null && engine.isInitialized()) {
                // Energy (RMS) of this incoming frame decides speech vs silence.
                var sumSq = 0.0
                for (i in 0 until nread) {
                    val v = buffer[i] / 32767f
                    sumSq += v.toDouble() * v
                }
                val frameRms = sqrt(sumSq / maxOf(1, nread)).toFloat()
                trackNoise(frameRms)
                val onsetRms = onsetLimit()
                val continueRms = if (inSpeech) utteranceContinueRms else continueLimit()
                // Starting an utterance takes the higher limit, so room noise
                // can't; once it has started, the lower one keeps its quiet
                // syllables part of it, so only real silence counts as a pause.
                val isSpeech = frameRms >= if (inSpeech) continueRms else onsetRms
                // Debug builds only, and only when LOG_VAD_FRAMES is switched on:
                // every frame's level, for tuning the speech limits against a
                // real room and voice. Numbers only.
                if (BuildConfig.DEBUG && LOG_VAD_FRAMES) {
                    Log.d(TAG, "VAD frame: rms=${fmt(frameRms)} noise=${fmt(noiseFloor)}" +
                        " onset=${fmt(onsetRms)} continue=${fmt(continueRms)}" +
                        " speech=$isSpeech inUtterance=$inSpeech")
                }

                if (isSpeech) {
                    if (!inSpeech) {
                        Log.d(TAG, "VAD: speech started (frameRms=${fmt(frameRms)}" +
                            " onsetRms=${fmt(onsetRms)} noiseRms=${fmt(noiseFloor)}" +
                            " preRollSeconds=${preRollLen.toSeconds()}" +
                            " contextSeconds=${committedPos.toSeconds()})")
                        drainPreRoll()
                        speechStart = bufferPos
                        utteranceNoise = noiseFloor
                        utteranceContinueRms = continueRms
                    }
                    inSpeech = true
                    silenceRun = 0
                    noisyRun = if (frameRms >= onsetRms) 0 else noisyRun + nread
                    // Window full: commit everything and keep only the last
                    // keepSamples as context, before appending, so the frame
                    // isn't cut in half.
                    if (bufferPos + nread > maxSamples) trim()
                    val before = bufferPos
                    appendFrame(buffer, nread)
                    speechSamples += bufferPos - before
                    sinceUpdate += bufferPos - before
                    speechEnd = bufferPos

                    // With committed context, a run with little new speech
                    // just ends right after the forced prefix, so it waits
                    // for more speech before the first update.
                    val minSpeech = if (committedPos > 0) UPDATE_AFTER_COMMIT_SAMPLES else MIN_UTTERANCE_SAMPLES
                    if (sinceUpdate >= UPDATE_SAMPLES && speechSamples >= minSpeech
                        && updateBusy.compareAndSet(false, true)
                    ) {
                        sinceUpdate = 0
                        submit(Mode.UPDATE)
                    }

                    // Steady sound between the two limits with no silence at all
                    // for STEADY_NOISE_SAMPLES, while the background has risen
                    // well above where it was when the utterance began: the room
                    // has got louder, not the speaker, so end the utterance.
                    if (noisyRun >= STEADY_NOISE_SAMPLES &&
                        noiseFloor >= utteranceNoise * NOISE_RISE_FACTOR
                    ) {
                        pause("steady-noise")
                    }
                } else if (inSpeech) {
                    // Keep the whole utterance, quiet stretches included: soft
                    // syllables can fall below even the continue limit, and
                    // cutting them out handed the model a sentence with holes in
                    // it (measured: a 0.8s cap on such stretches turned "einen
                    // Tisch" into "-isch"). No stretch inside an utterance
                    // outlasts the pause that ends it, and pause() trims what
                    // follows the last speech; a full window just stops taking in
                    // silence.
                    appendFrame(buffer, nread)
                    silenceRun += nread
                    noisyRun = 0

                    // A pause only ends the utterance once it has lasted long
                    // enough, first speech to last, quiet stretches included;
                    // below that the model has too little to go on. A much
                    // longer silence ends it regardless, so a genuinely short
                    // one-word utterance still gets committed.
                    val enoughSpeech = speechEnd - speechStart >= MIN_UTTERANCE_SAMPLES
                    if (enoughSpeech && silenceRun >= PAUSE_SAMPLES) {
                        pause("pause")
                    } else if (silenceRun >= LONG_PAUSE_SAMPLES) {
                        pause("long-pause")
                    }
                } else {
                    // Not in an utterance: remember the audio in case speech
                    // starts next, since its first syllable is often too soft
                    // to trigger the VAD.
                    rememberPreRoll(buffer, nread)
                    if (bufferPos > 0) {
                        // Silence after a pause, with audio still kept as
                        // context. A long pause means a new topic: drop all
                        // buffers so the next speech starts fresh.
                        silenceRun += nread
                        if (silenceRun >= LONG_PAUSE_SAMPLES) {
                            Log.d(TAG, "long pause — resetting all buffers")
                            resetState()
                            executor.execute {
                                committedTokens = IntArray(0)
                                tentative = IntArray(0)
                                partialText = ""
                            }
                        }
                    }
                }
            }
            // Deliver whatever text was committed in the background since the
            // last call, if any.
            return pollReady()
        }

        private fun pollReady(): Boolean {
            val r = synchronized(readyLock) {
                readyResult.also { readyResult = null }
            } ?: return false
            lastResult = r
            return true
        }

        /** Copies up to the remaining capacity of [buffer] into the speech buffer. */
        private fun appendFrame(src: ShortArray, nread: Int) {
            var i = 0
            while (i < nread && bufferPos < maxSamples) {
                buffer[bufferPos++] = src[i] / 32767f
                i++
            }
        }

        /**
         * Follows the room's background level: the quietest frame of the last
         * NOISE_WINDOW_FRAMES, smoothed. Speech dips between phrases, so the
         * quietest recent frame stays near the background while someone talks,
         * yet rises within seconds when the room itself gets louder. Falls fast
         * and rises slowly, so a single loud stretch can't drag it up.
         */
        private fun trackNoise(frameRms: Float) {
            recentRms[recentPos] = frameRms
            recentPos = (recentPos + 1) % NOISE_WINDOW_FRAMES
            val quietest = recentRms.min()
            val rate = if (quietest < noiseFloor) NOISE_FALL_RATE else NOISE_RISE_RATE
            noiseFloor += rate * (quietest - noiseFloor)
        }

        /** Level a frame must reach to start an utterance, from the room's background. */
        private fun onsetLimit(): Float = maxOf(MIN_ONSET_RMS, noiseFloor * ONSET_FACTOR)

        /** Level that keeps a started utterance going, from the room's background. */
        private fun continueLimit(): Float =
            minOf(onsetLimit(), maxOf(MIN_CONTINUE_RMS, noiseFloor * CONTINUE_FACTOR))

        /** Keeps the most recent [PRE_ROLL_SAMPLES] of audio heard outside an utterance. */
        private fun rememberPreRoll(src: ShortArray, nread: Int) {
            for (i in 0 until nread) {
                preRoll[preRollPos] = src[i] / 32767f
                preRollPos = (preRollPos + 1) % PRE_ROLL_SAMPLES
            }
            preRollLen = minOf(PRE_ROLL_SAMPLES, preRollLen + nread)
        }

        /** Moves the remembered pre-speech audio, oldest first, into the speech buffer. */
        private fun drainPreRoll() {
            var i = (preRollPos - preRollLen + PRE_ROLL_SAMPLES) % PRE_ROLL_SAMPLES
            repeat(preRollLen) {
                if (bufferPos < maxSamples) buffer[bufferPos++] = preRoll[i]
                i = (i + 1) % PRE_ROLL_SAMPLES
            }
            preRollLen = 0
        }

        /** A pause ended the utterance: commit all of it, keep the audio as context. */
        private fun pause(reason: String) {
            // Keep the utterance plus a short tail of the pause that ended it;
            // the rest of the pause was buffered only in case speech resumed.
            bufferPos = minOf(bufferPos, speechEnd + TRAILING_SILENCE_SAMPLES)
            Log.d(
                TAG, "pause($reason): speechSeconds=${speechSamples.toSeconds()}" +
                    " spanSeconds=${(speechEnd - speechStart).toSeconds()}" +
                    " bufferSeconds=${bufferPos.toSeconds()}" +
                    " contextSeconds=${committedPos.toSeconds()}" +
                    " silenceSeconds=${silenceRun.toSeconds()}"
            )
            // Judge "too short to be a word" on real speech, not on a buffer
            // that may be mostly context and trailing silence.
            if (speechSamples < MIN_SPEECH_SAMPLES) {
                Log.d(TAG, "pause($reason): discarded, too little speech")
                bufferPos = committedPos
            } else {
                submit(Mode.COMMIT)
                committedPos = bufferPos
            }
            inSpeech = false
            // silenceRun keeps counting, so a long pause is measured from the
            // end of speech, not from this commit.
            speechSamples = 0
            sinceUpdate = 0
            noisyRun = 0
        }

        /** Window full: commit everything, keep only the last keepSamples as context. */
        private fun trim() {
            Log.d(
                TAG, "window full (${maxSamples.toSeconds()}s) — committing," +
                    " keeping the last ${keepSamples.toSeconds()}s"
            )
            submit(Mode.TRIM)
            val dropped = bufferPos - keepSamples
            buffer.copyInto(buffer, 0, dropped, bufferPos)
            bufferPos = keepSamples
            committedPos = keepSamples
            speechSamples = 0
            sinceUpdate = 0
            // The kept audio is prior speech, the context the utterance
            // continues from.
            speechStart = 0
            speechEnd = maxOf(0, speechEnd - dropped)
            // A whole window without a pause: measure the room afresh, so noise
            // that rose too little for the steady-noise check still can't keep
            // the utterance going indefinitely.
            utteranceNoise = noiseFloor
            utteranceContinueRms = continueLimit()
            // inSpeech stays true — we're mid-utterance, not at a real pause.
        }

        private enum class Mode {
            UPDATE,  // still speaking: commit only the agreed words
            COMMIT,  // pause: commit everything, keep the audio as context
            TRIM,    // window full: commit everything, keep the last keepSamples as context
            RESET    // end: commit everything, then drop the context
        }

        /** Snapshots the buffer and transcribes it from the start on the executor. */
        private fun submit(mode: Mode) {
            val chunk = buffer.copyOf(bufferPos)
            val cancel = if (mode == Mode.UPDATE) {
                AtomicBoolean(false).also { updateCancel = it }
            } else {
                updateCancel.set(true)
                null
            }
            val submittedAt = System.currentTimeMillis()
            executor.execute {
                val startedAt = System.currentTimeMillis()
                try {
                    if (cancel?.get() == true) {
                        Log.d(TAG, "UPDATE skipped: a commit came after it")
                        return@execute
                    }
                    // Show every token as the decoder produces it. All of it
                    // is after committedTokens, so all of it is still tentative.
                    val result = engine.transcribeBuffer(chunk, committedTokens, cancel) { generated ->
                        partialText = engine.tokensToText(generated)
                    }
                    // Stopped mid-run: its tokens are incomplete, and the
                    // commit queued behind it commits everything anyway.
                    if (cancel?.get() == true) {
                        Log.d(TAG, "UPDATE stopped: a commit came after it")
                        return@execute
                    }
                    val hyp = result.tokens
                    val n = if (mode == Mode.UPDATE) agreedLength(tentative, hyp) else hyp.size
                    if (n > 0) {
                        val newTokens = hyp.copyOf(n)
                        committedTokens += newTokens
                        emit(engine.tokensToText(newTokens))
                    }
                    tentative = if (mode == Mode.UPDATE) hyp.copyOfRange(n, hyp.size) else IntArray(0)
                    partialText = engine.tokensToText(tentative)
                    if (mode == Mode.RESET) committedTokens = IntArray(0)
                    if (mode == Mode.TRIM) {
                        // There are no timestamps to tell which committed
                        // tokens belong to the kept audio, so transcribe it
                        // alone and use that as the new prefix. Not typed —
                        // its text was already committed above.
                        val kept = chunk.copyOfRange(chunk.size - keepSamples, chunk.size)
                        committedTokens = engine.transcribeBuffer(kept, IntArray(0)).tokens
                    }
                } finally {
                    if (mode == Mode.UPDATE) updateBusy.set(false)
                }
                Log.d(
                    TAG, "$mode job done: queueWait=${startedAt - submittedAt}ms" +
                        " work=${System.currentTimeMillis() - startedAt}ms" +
                        " committedTokens=${committedTokens.size} tentative=${tentative.size}"
                )
            }
        }

        /**
         * Length of the shared token prefix of [prev] and [next], cut back to
         * a word boundary so a word is never typed in two halves.
         */
        private fun agreedLength(prev: IntArray, next: IntArray): Int {
            var n = 0
            while (n < prev.size && n < next.size && prev[n] == next[n]) n++
            while (n > 0 && (n >= next.size || !engine.isWordStart(next[n]))) n--
            return n
        }

        /** Appends committed text to [readyResult] for the capture thread. */
        private fun emit(text: String) {
            if (text.isEmpty()) return
            synchronized(readyLock) {
                readyResult = readyResult?.let { "$it $text" } ?: text
            }
        }

        private fun resetState() {
            bufferPos = 0
            committedPos = 0
            inSpeech = false
            silenceRun = 0
            speechSamples = 0
            sinceUpdate = 0
            speechStart = 0
            speechEnd = 0
            noisyRun = 0
        }

        /** Sample count as seconds, for logging. */
        private fun Int.toSeconds(): Float = this.toFloat() / WhisperSplitEngine.SAMPLE_RATE

        /** A level for logging, with a dot whatever the device locale. */
        private fun fmt(v: Float): String = String.format(Locale.ROOT, "%.4f", v)

        override fun getResult(): String {
            val r = lastResult
            lastResult = ""
            return r
        }

        // Held back while a commit is waiting: the commit replaces the
        // composing text, so showing the newer partial first would flicker.
        override fun getPartialResult(): String =
            if (synchronized(readyLock) { readyResult } != null) "" else partialText

        override fun getFinalResult(): String {
            // Commit any buffered speech when recognition ends. Capture has
            // already stopped at this point, so blocking here to drain the
            // executor is safe and bounded by awaitDrain()'s timeout. Judged on
            // real speech, as in pause(): with the pre-roll and the tail, a
            // lone click is long enough to pass a check on the buffer's length,
            // and the model then invents a word for it.
            if (inSpeech && speechSamples >= MIN_SPEECH_SAMPLES) {
                bufferPos = minOf(bufferPos, speechEnd + TRAILING_SILENCE_SAMPLES)
                submit(Mode.RESET)
            } else {
                executor.execute { committedTokens = IntArray(0); tentative = IntArray(0); partialText = "" }
            }
            resetState()
            preRollLen = 0
            awaitDrain()

            return synchronized(readyLock) {
                readyResult.also { readyResult = null }
            } ?: ""
        }

        /** Blocks until every job queued on [executor] so far has completed. */
        private fun awaitDrain() {
            val latch = CountDownLatch(1)
            executor.execute { latch.countDown() }
            try {
                latch.await(DRAIN_TIMEOUT_MS, TimeUnit.MILLISECONDS)
            } catch (e: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }

        override fun reset() {
            resetState()
            preRollLen = 0
            lastResult = ""
            synchronized(readyLock) { readyResult = null }
            executor.execute {
                committedTokens = IntArray(0)
                tentative = IntArray(0)
                partialText = ""
                synchronized(readyLock) { readyResult = null }
            }
        }

        companion object {
            // Ignore utterances shorter than 0.25 s (stray clicks/noise).
            private const val MIN_SPEECH_SAMPLES = WhisperSplitEngine.SAMPLE_RATE / 4
            // ~0.8 s of silence ends an utterance, but only once it has lasted
            // MIN_UTTERANCE_SAMPLES. Was 0.4 s, which fired on ordinary
            // mid-sentence gaps and chopped one spoken sentence into seven
            // fragments — four of them 0.6 s, which the model transcribes as
            // gibberish. See the measurements in WHISPER_INTEGRATION_JOURNEY.md.
            private const val PAUSE_SAMPLES = WhisperSplitEngine.SAMPLE_RATE * 4 / 5
            // A pause only ends an utterance once it has lasted ~1.2 s, first
            // speech to last; below that the model has too little context and
            // hallucinates. Measured: chunks >= 1.0 s transcribed sensibly,
            // 0.6 s chunks produced garbage.
            private const val MIN_UTTERANCE_SAMPLES = WhisperSplitEngine.SAMPLE_RATE * 6 / 5
            // ...but a long enough silence ends the utterance regardless of how
            // little speech there is, so a genuine one-word reply still commits.
            private const val LONG_PAUSE_SAMPLES = WhisperSplitEngine.SAMPLE_RATE * 2
            // How long steady sound between the continue and onset limits, with
            // no silent frame, must last before it counts as room noise and ends
            // the utterance. Quiet speech can sit between the limits for over 2s
            // (measured: "ein, zwei, drei" was cut off at 2s and "zwei" lost),
            // but it always dips into silence somewhere; a fan never does.
            private const val STEADY_NOISE_SAMPLES = WhisperSplitEngine.SAMPLE_RATE * 3
            // ...and only once the background has risen this many times over
            // since the utterance began: a long quiet sentence lifts the estimate
            // too (measured 1.5x), a fan or a noisy street far more.
            private const val NOISE_RISE_FACTOR = 2f
            // How much of the pause after the last speech is sent with an
            // utterance (pause() trims the rest of a long pause). A word that
            // trails off can fall below the continue limit and count as the
            // start of the pause: at 0.3s the end of "...einen Tisch
            // reservieren" was cut off, at 0.6s the final "trinken" of a long
            // sentence. So the whole short pause is sent, everything up to the
            // moment it was judged over; only a long pause is trimmed, as
            // Whisper tends to invent words on long trailing silence.
            private const val TRAILING_SILENCE_SAMPLES = WhisperSplitEngine.SAMPLE_RATE * 4 / 5
            // Audio kept from just before the VAD notices speech. A soft sentence
            // start doesn't trigger it: without this, "Ich werde heute Abend..."
            // lost its first words and came out as "Der heute Abend...".
            private const val PRE_ROLL_SAMPLES = WhisperSplitEngine.SAMPLE_RATE / 2
            // Speech limits, as multiples of the room's background (noiseFloor).
            // This was one fixed limit, 0.018, tuned for a room at ~0.011. In a
            // quieter room (measured: background 0.005, speech at a hand's width
            // 0.012-0.018) it sat above most of a quiet speaker's voice and threw
            // whole sentences away. Starting an utterance takes ONSET_FACTOR x
            // the background, continuing it CONTINUE_FACTOR x; the minimums keep
            // a near-silent room from treating breathing as speech.
            private const val ONSET_FACTOR = 2.5f
            private const val CONTINUE_FACTOR = 1.6f
            private const val MIN_ONSET_RMS = 0.008f
            private const val MIN_CONTINUE_RMS = 0.006f
            // Background assumed before anything is measured: puts the first
            // onset limit at the old fixed 0.018.
            private const val INITIAL_NOISE_RMS = 0.0072f
            // Background = quietest frame of the last 3s (MySpeechService reads
            // 0.2s frames), falling fast and rising slowly.
            private const val NOISE_WINDOW_FRAMES = 15
            private const val NOISE_FALL_RATE = 0.3f
            private const val NOISE_RISE_RATE = 0.05f
            // New speech between in-speech update runs. A run takes ~1.5-2 s,
            // and updateBusy skips any that would queue behind a running one.
            private const val UPDATE_SAMPLES = WhisperSplitEngine.SAMPLE_RATE
            private const val UPDATE_AFTER_COMMIT_SAMPLES = WhisperSplitEngine.SAMPLE_RATE * 1
            // Context kept when the window fills (the rest is freed).
            private const val KEEP_SECONDS = 10
            // Safety bound for getFinalResult()'s drain wait. A larger model
            // window means more mel frames/encoder tokens per inference call,
            // so this is generous rather than tuned tightly to the 1s model's
            // observed ~3s/chunk — just a backstop against hanging forever.
            private const val DRAIN_TIMEOUT_MS = 30_000L
            // Per-frame level logging (debug builds). Off by default: at five
            // lines a second it fills the device's log buffer within minutes
            // and pushes everything else out. Switch on to tune the limits.
            private const val LOG_VAD_FRAMES = false
        }
    }

    companion object {
        private const val TAG = "WhisperLocal"
    }
}
