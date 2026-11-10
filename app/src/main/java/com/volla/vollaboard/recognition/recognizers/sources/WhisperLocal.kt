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
     * Buffers 16 kHz PCM audio from MySpeechService using simple energy-based
     * voice-activity detection (VAD): the utterance is accumulated from just
     * before its onset (see [PRE_ROLL_SAMPLES]), quiet stretches inside it
     * included, and transcribed when the speaker pauses, with only a short
     * tail of that pause.
     *
     * MySpeechService reads the microphone and calls acceptWaveForm on a
     * single thread in a tight loop; if that call blocks for as long as
     * Whisper inference takes (measured ~1-2.5s on device), the native
     * AudioRecord buffer — sized for only ~0.2s — silently drops everything
     * spoken during the stall. So transcription runs on a dedicated
     * background executor: acceptWaveForm only ever does cheap VAD
     * bookkeeping and returns immediately, keeping the capture loop reading
     * the microphone continuously.
     *
     * The model itself only ever sees a fixed window at a time (the mel
     * extractor's input length, read from the loaded model — [maxSamples]).
     * For utterances longer than that, each window is transcribed as soon as
     * the buffer fills, but the result is held rather than committed
     * immediately: MySpeechService types
     * whatever acceptWaveForm's "true" return causes it to fetch, and that
     * type is irreversible, so we can't fix up text after the fact the way a
     * redrawable streaming display could. Instead, consecutive windows overlap
     * by [OVERLAP_SECONDS] of raw audio — capped at half the window, so 2.5s
     * carried and a 2.5s stride on the 5s model — and each chunk's text is
     * merged onto the held text with aggregate(), only emitting the combined
     * result once a real pause ends the utterance.
     */
    private class WhisperRecognizer(
        private val engine: WhisperSplitEngine,
        override val locale: Locale?
    ) : Recognizer {

        override val sampleRate: Float = WhisperSplitEngine.SAMPLE_RATE.toFloat()

        // Runs every engine.transcribeBuffer() call, off the capture thread.
        // Single-threaded so chunks are transcribed and merged in order.
        private val executor = Executors.newSingleThreadExecutor()

        // The model's actual window size, read from the loaded .tflite file
        // rather than assumed — a re-exported model with a longer window
        // (e.g. 5s) is picked up automatically. Resolved lazily on first use
        // (the mic capture loop that calls acceptWaveForm only ever starts
        // after engine.initialize() has already completed).
        private val maxSamples: Int by lazy { engine.getMelInputSamples() }

        // Speech is accumulated here (float [-1, 1]); capped at the model's window.
        // Owned by the capture thread only.
        private val buffer: FloatArray by lazy { FloatArray(maxSamples) }

        // Audio carried from one window into the next on a split. Capped at
        // half the window so a smaller model (e.g. 1s) still advances.
        private val overlapSamples: Int by lazy {
            minOf(OVERLAP_SECONDS * WhisperSplitEngine.SAMPLE_RATE, maxSamples / 2)
        }
        private var bufferPos = 0
        private var inSpeech = false
        private var silenceRun = 0          // consecutive silent samples while in speech
        // Buffered samples loud enough to count as speech. Decides whether an
        // utterance was a word at all or just a click (MIN_SPEECH_SAMPLES).
        private var speechSamples = 0
        // Buffer position where the current utterance's speech begins, just
        // after its pre-roll. With speechEnd, how long it has lasted so far.
        private var speechStart = 0
        // Buffer position just past the last speech frame. Everything after it
        // is pause, sent only up to TRAILING_SILENCE_SAMPLES (see flush()).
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

        // Text held across a mid-utterance buffer split, not yet committed.
        // Touched only inside executor jobs — never from the capture thread.
        private var pendingText = ""

        // Cross-thread handoff for a finished, ready-to-commit utterance.
        // Single writer (executor), single reader (capture thread via
        // pollReady); a one-tick (~0.2s) delivery delay is harmless.
        @Volatile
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
                            " preRollSeconds=${preRollLen.toSeconds()})")
                        drainPreRoll()
                        speechStart = bufferPos
                        utteranceNoise = noiseFloor
                        utteranceContinueRms = continueRms
                    }
                    inSpeech = true
                    silenceRun = 0
                    noisyRun = if (frameRms >= onsetRms) 0 else noisyRun + nread
                    // Window full and speech still going: hand this window off
                    // before appending, so the frame isn't cut in half. Only
                    // speech triggers a split; a pause simply stops being
                    // buffered once the window is full.
                    if (bufferPos + nread > maxSamples) splitFlush()
                    val before = bufferPos
                    appendFrame(buffer, nread)
                    speechSamples += bufferPos - before
                    speechEnd = bufferPos
                    // Steady sound between the two limits with no silence at all
                    // for STEADY_NOISE_SAMPLES, while the background has risen
                    // well above where it was when the utterance began: the room
                    // has got louder, not the speaker, so end the utterance.
                    if (noisyRun >= STEADY_NOISE_SAMPLES &&
                        noiseFloor >= utteranceNoise * NOISE_RISE_FACTOR
                    ) {
                        flush("steady-noise")
                    }
                } else if (inSpeech) {
                    // Keep the whole utterance, quiet stretches included: soft
                    // syllables can fall below even the continue limit, and
                    // cutting them out handed the model a sentence with holes in
                    // it (measured: a 0.8s cap on such stretches turned "einen
                    // Tisch" into "-isch"). No stretch inside an utterance
                    // outlasts the pause that ends it, and flush() trims what
                    // follows the last speech; a full window just stops taking in
                    // silence.
                    appendFrame(buffer, nread)
                    silenceRun += nread
                    noisyRun = 0

                    // A pause only ends the utterance once it has lasted long
                    // enough, first speech to last, quiet stretches included.
                    // Natural mid-sentence gaps are frequently longer than
                    // PAUSE_SAMPLES, and committing there chops a sentence into
                    // sub-second fragments that the model cannot transcribe (it
                    // hallucinates on them). Counting only the loud frames made
                    // quiet speakers wait for LONG_PAUSE_SAMPLES every time: a
                    // 1.8s sentence with 1.0s loud enough took 4.3s to appear.
                    // A much longer silence ends the utterance regardless, so a
                    // genuinely short one-word utterance still gets committed.
                    val enoughSpeech = speechEnd - speechStart >= MIN_UTTERANCE_SAMPLES
                    if (enoughSpeech && silenceRun >= PAUSE_SAMPLES) {
                        flush("pause")
                    } else if (silenceRun >= LONG_PAUSE_SAMPLES) {
                        flush("long-pause")
                    }
                } else {
                    // Not in an utterance: remember the audio in case speech
                    // starts next, since its first syllable is often too soft
                    // to trigger the VAD.
                    rememberPreRoll(buffer, nread)
                }
            }
            // Deliver whatever utterance finished transcribing in the
            // background since the last call, if any.
            return pollReady()
        }

        private fun pollReady(): Boolean {
            val r = readyResult ?: return false
            readyResult = null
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

        /**
         * A real pause ended the utterance: snapshot whatever's left and
         * hand it to the background executor, which transcribes it, merges
         * it onto any text held from earlier splits, and makes the combined
         * result available via [readyResult]. Full VAD reset here on the
         * capture thread — this is a genuine boundary — but the transcript
         * itself isn't ready until the executor job runs.
         */
        private fun flush(reason: String) {
            // Send the utterance plus a short tail of the pause that ended it;
            // the rest of the pause was buffered only in case speech resumed.
            val len = minOf(bufferPos, speechEnd + TRAILING_SILENCE_SAMPLES)
            val speech = speechSamples
            Log.d(
                TAG, "flush($reason): speechSeconds=${speech.toSeconds()}" +
                    " spanSeconds=${(speechEnd - speechStart).toSeconds()}" +
                    " bufferSeconds=${len.toSeconds()} silenceSeconds=${silenceRun.toSeconds()}"
            )
            resetState()
            // Judge "too short to be a word" on real speech, not on a buffer
            // that may be mostly trailing silence.
            val chunk = if (speech < MIN_SPEECH_SAMPLES) null else buffer.copyOf(len)
            if (chunk == null) Log.d(TAG, "flush($reason): discarded, too little speech")

            val submittedAt = System.currentTimeMillis()
            executor.execute {
                val startedAt = System.currentTimeMillis()
                val text = if (chunk != null) engine.transcribeBuffer(chunk) else ""
                val combined = aggregate(pendingText, text)
                pendingText = ""
                if (combined.isNotEmpty()) readyResult = combined
                Log.d(
                    TAG, "flush($reason) job done: queueWait=${startedAt - submittedAt}ms" +
                        " work=${System.currentTimeMillis() - startedAt}ms" +
                        " sinceSubmit=${System.currentTimeMillis() - submittedAt}ms"
                )
            }
        }

        /**
         * The model's window filled but speech is still ongoing (no pause
         * yet): hand this window to the background executor and hold its
         * text rather than committing it, since MySpeechService types a
         * committed result immediately and it can't be revised afterwards.
         * Carry the trailing overlap of raw audio into the next window so the
         * words at this split sit well inside the next window too, and
         * aggregate the two chunks' text once the next one arrives.
         */
        private fun splitFlush() {
            Log.d(
                TAG, "splitFlush: window full (${maxSamples.toSeconds()}s) with no pause —" +
                    " holding text to aggregate with the next window"
            )
            val chunk = buffer.copyOf(bufferPos)
            val tail = chunk.copyOfRange(chunk.size - overlapSamples, chunk.size)
            tail.copyInto(buffer)
            bufferPos = overlapSamples
            // The carried-over overlap is prior speech, so it counts toward the
            // next window's speech total.
            speechSamples = overlapSamples
            speechStart = 0
            speechEnd = overlapSamples
            silenceRun = 0
            // A whole window without a pause: measure the room afresh, so noise
            // that rose too little for the steady-noise check still can't keep
            // the utterance going indefinitely.
            utteranceNoise = noiseFloor
            utteranceContinueRms = continueLimit()
            // inSpeech stays true — we're mid-utterance, not at a real pause.

            val submittedAt = System.currentTimeMillis()
            executor.execute {
                val startedAt = System.currentTimeMillis()
                val text = engine.transcribeBuffer(chunk)
                pendingText = aggregate(pendingText, text)
                Log.d(
                    TAG, "splitFlush job done: queueWait=${startedAt - submittedAt}ms" +
                        " work=${System.currentTimeMillis() - startedAt}ms" +
                        " sinceSubmit=${System.currentTimeMillis() - submittedAt}ms"
                )
            }
        }

        /**
         * Merges the text of two consecutive, overlapping windows
         *
         * The last word of [prev] and the first word of [next] sit right on
         * a window boundary and may be truncated mid-word, so both are left
         * out of the shared-word search and dropped from the result; with a
         * [OVERLAP_SECONDS] overlap, each of them lies well inside the other
         * window and is transcribed whole there. The longest run of words
         * shared between the rest of [prev]'s tail and [next]'s head
         * (compared ignoring case/punctuation) is kept only once.
         */
        private fun aggregate(prev: String, next: String): String {
            val words = splitWords(prev)
            val newWords = splitWords(next)
            if (words.isEmpty() || newWords.isEmpty()) return (words + newWords).joinToString(" ")

            val tail = words.dropLast(1).map { normalizeWord(it) }
            val head = newWords.drop(1).map { normalizeWord(it) }

            var numShared = 0
            for (k in minOf(tail.size, head.size) downTo 1) {
                if (tail.takeLast(k) == head.take(k)) {
                    numShared = k
                    break
                }
            }

            // No shared run found — the windows didn't transcribe their common
            // audio the same way. Dropping the boundary words is only safe when
            // a match proves each of them was captured whole in the other
            // window; without that proof, dropping them deletes real content
            // silently. Keep everything and concatenate instead: a duplicated
            // word at the seam is visible and recoverable, a missing one isn't.
            if (numShared == 0) return (words + newWords).joinToString(" ")

            return (words.dropLast(1) + newWords.drop(numShared + 1)).joinToString(" ")
        }

        private fun splitWords(text: String): List<String> =
            text.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }

        private fun normalizeWord(word: String): String =
            word.lowercase(Locale.ROOT).filter { it.isLetterOrDigit() || it == '_' }

        private fun resetState() {
            bufferPos = 0
            inSpeech = false
            silenceRun = 0
            speechSamples = 0
            speechStart = 0
            speechEnd = 0
            noisyRun = 0
            preRollLen = 0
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

        override fun getPartialResult(): String = ""

        override fun getFinalResult(): String {
            // Flush any buffered speech when recognition ends. Capture has
            // already stopped at this point, so blocking here to drain the
            // executor is safe and bounded by awaitDrain()'s timeout.
            val len = minOf(bufferPos, speechEnd + TRAILING_SILENCE_SAMPLES)
            val speech = speechSamples
            resetState()
            // Judged on real speech, as in flush(): with the pre-roll and the
            // tail, a lone click is long enough to pass a check on the buffer's
            // length, and the model then invents a word for it.
            val chunk = if (speech < MIN_SPEECH_SAMPLES) null else buffer.copyOf(len)

            executor.execute {
                val text = if (chunk != null) engine.transcribeBuffer(chunk) else ""
                var combined = aggregate(pendingText, text)
                pendingText = ""
                // Fold in a not-yet-polled result too, in case a prior
                // flush()'s job finished after the last acceptWaveForm poll.
                // That's a separate utterance with no shared audio, so plain
                // concatenation — aggregate() would drop its boundary words.
                val existingReady = readyResult
                readyResult = null
                if (existingReady != null) {
                    combined = listOf(existingReady, combined).filter { it.isNotEmpty() }.joinToString(" ")
                }
                readyResult = combined.ifEmpty { null }
            }
            awaitDrain()

            val r = readyResult
            readyResult = null
            return r ?: ""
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
            lastResult = ""
            readyResult = null
            executor.execute {
                pendingText = ""
                readyResult = null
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
            // utterance (flush() trims the rest of a long pause). A word that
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
            // Trailing audio carried across a mid-utterance window split, so
            // the boundary words aggregate() drops from one window are
            // transcribed whole in the other. Requested value is clamped to
            // half the window (see overlapSamples), so on the 5 s model this
            // is 2.5 s carried → 2.5 s stride.
            //
            // This was briefly lowered to 2 s when an extra chunk cost ~4.8 s
            // and chunks were backing up 2-3 s behind each other. The KV-cache
            // decoder cut a chunk to ~1.9 s and removed the backlog entirely,
            // so the extra chunk a longer overlap costs is now affordable and
            // is worth spending on more reliable boundary merging.
            private const val OVERLAP_SECONDS = 3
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
