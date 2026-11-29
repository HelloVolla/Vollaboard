package com.volla.vollaboard.whisper;

import android.util.Log;

import com.volla.vollaboard.BuildConfig;

import org.tensorflow.lite.Interpreter;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Date;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Whisper inference engine for the split-model TFLite format:
 *   whisper_mel_extractor.tflite — raw audio → log-mel spectrogram
 *   whisper_encoder.tflite       — log-mel → encoder hidden states
 *   whisper_decoder.tflite       — KV-cached decoder with two signatures
 *
 * The decoder (extract_decoder_cache.py) exposes:
 *   prefill: input_ids [1, 4] + encoder_hidden_states [1, 1500, 384]
 *            → logits [1, vocab], self_k/self_v [4, 1, 6, 4, 64],
 *              cross_k/cross_v [4, 1, 6, 1500, 64]
 *   step:    input_ids [1, 1] + encoder_hidden_states + self_k/self_v
 *            [4, 1, 6, T, 64] + cross_k/cross_v
 *            → logits [1, vocab], self_k/self_v [4, 1, 6, T+1, 64]
 *
 * Decoding runs prefill once on the prompt, then feeds only the latest token
 * to step, carrying the self K/V caches forward (cross K/V stay fixed per
 * chunk). The next token is the argmax of the returned logits.
 */
public class WhisperSplitEngine {
    private static final String TAG = "WhisperSplitEngine";

    /**
     * The installed model predates the KV-cache decoder export and cannot be run
     * by this build. Distinct from a generic failure so the UI can tell the user
     * to re-download rather than showing an unexplained error.
     */
    public static class OutdatedModelException extends IllegalStateException {
        public OutdatedModelException(String message) {
            super(message);
        }
    }

    public static final int SAMPLE_RATE = 16000;

    // Intra-op thread count for the TFLite interpreters. Measured on an
    // 8-core device, 2 threads matches 4: encoder 1392ms vs 1353ms (within
    // noise) and decode was slightly faster (211 vs 229 ms/token, likely less
    // thread-coordination overhead on the decoder's many small invocations).
    // That means the workload is memory-bandwidth-bound, not compute-bound —
    // so 2 leaves two cores free for the rest of the system at no cost in
    // speed. Thread count does not affect transcription quality, only how the
    // same work is spread across cores.
    private static final int NUM_THREADS = 2;

    // Audio level handling. Whisper hallucinates non-speech tags ("[Musik]")
    // when fed quiet/noisy audio, so we gate out low-energy chunks. The gate is
    // only a backstop: the recognizer's VAD adapts to the room and sends nothing
    // that isn't well above its background. It sits at the VAD's own minimum
    // rather than the 0.015 it had when rooms were assumed at ~0.011, because a
    // quiet speaker in a quiet room measured 0.012-0.018.
    //
    // Audio reaches the model at the level it was recorded. It used to be
    // normalised (loudest sample to 0.40, up to 6x), but Whisper's log-mel
    // input depends on absolute level: replaying recorded chunks through the
    // same models (whisper_replay.py), the boost never helped and twice made
    // things worse ("Dort obst" became "Dort umst", and "Markst du blauere,
    // grüne oder gelbe Bananen" became "Max-Toblaue, Grüne oder Gelbebananen").
    private static final float SILENCE_RMS  = 0.008f;  // below this → treat as silence

    // The silence gate measures the loudest stretch of this length rather than
    // the whole chunk: the recognizer sends quiet audio around the speech on
    // purpose (the lead-in before speech is detected, soft syllables, a short
    // tail), and averaging that in would push quiet but real sentences under
    // SILENCE_RMS.
    private static final int GATE_WINDOW_SAMPLES = SAMPLE_RATE / 2;

    private Interpreter melExtractor;
    private Interpreter encoder;
    private Interpreter decoder;
    private WhisperVocabJson vocab;

    // Tokens produced by the most recent greedyDecode, for the timing log.
    private int lastGeneratedTokens = 0;

    // Number of PCM samples the mel extractor consumes per call (read at init).
    private int melInputSamples = SAMPLE_RATE;

    private static final String SIG_PREFILL = "prefill";
    private static final String SIG_STEP    = "step";

    // Cap on prompt + generated tokens per chunk. Hitting this truncates the
    // chunk mid-sentence and silently drops the rest of its audio, so it wants
    // headroom: measured chunks have reached 18, and this was 32 only because
    // the pre-KV-cache decoder's input_ids window was baked at that size. The
    // 'step' signature takes a dynamic length, so the ceiling is now ours to
    // choose, and at ~28ms per generated token the headroom is nearly free.
    // 224 is half the decoder's 448 positions, the same per-segment cap
    // OpenAI's Whisper uses, and sized for the 30s mel window: 128 was enough
    // for 5s chunks but would cut off a long utterance in a 30s one.
    private static final int MAX_TOKENS = 224;

    // Generated-token cap per chunk, scaled to its audio. German speech has
    // measured 3-5 tokens per second, so 10/s plus a margin never cuts real
    // speech short, but it stops a hallucination loop early: one 3.4s chunk
    // that looped ran to MAX_TOKENS and spent 10.8s decoding repeated text.
    private static final int TOKENS_PER_SECOND = 10;
    private static final int TOKEN_MARGIN      = 10;

    // Decoder dimensions, read from the prefill signature at init.
    private int kvLayers  = 0;
    private int kvHeads   = 0;
    private int kvHeadDim = 0;
    private int vocabSize = 0;
    // True for a decoder exported with a dynamic prompt length: prefill then
    // takes the prompt plus a forced prefix in one call.
    private boolean dynamicPrefill = false;

    // Cross-attention K/V from prefill, reused by every step of the chunk.
    private ByteBuffer crossK;
    private ByteBuffer crossV;

    private boolean initialized = false;

    // Debug builds only: where each transcribed chunk is saved as a WAV, so a
    // misrecognition can be replayed through whisper_replay.py. Null = not
    // saved. Only the newest MAX_DEBUG_WAVS are kept (each is 0.1-1 MB).
    private File debugAudioDir;
    private static final int MAX_DEBUG_WAVS = 50;

    public void setDebugAudioDir(File dir) { debugAudioDir = dir; }

    public int  getMelInputSamples() { return melInputSamples; }
    public boolean isInitialized()   { return initialized; }

    // =========================================================================
    // Lifecycle
    // =========================================================================

    public boolean initialize(String modelDir, String langCode) throws IOException {
        vocab = new WhisperVocabJson();
        vocab.load(modelDir, langCode);

        int cores = Runtime.getRuntime().availableProcessors();
        int threads = Math.min(NUM_THREADS, cores);
        Log.d(TAG, "Interpreter threads=" + threads + " (device cores=" + cores + ")");

        Interpreter.Options opts = new Interpreter.Options();
        opts.setNumThreads(threads);
        opts.setUseXNNPACK(true);

        melExtractor = loadInterpreter(new File(modelDir, "whisper_mel_extractor.tflite"), opts);
        encoder      = loadInterpreter(new File(modelDir, "whisper_encoder.tflite"),       opts);
        decoder      = loadInterpreter(new File(modelDir, "whisper_decoder.tflite"),       opts);

        melInputSamples = elemCount(melExtractor.getInputTensor(0).shape());

        detectDecoderLayout();
        initialized = true;
        return true;
    }

    public void deinitialize() {
        if (melExtractor != null) { melExtractor.close(); melExtractor = null; }
        if (encoder      != null) { encoder.close();      encoder      = null; }
        if (decoder      != null) { decoder.close();      decoder      = null; }
        crossK = null;
        crossV = null;
        initialized = false;
    }

    // =========================================================================
    // Public entry point
    // =========================================================================

    /** Text and text tokens generated by one transcribeBuffer call. */
    public static class Result {
        public static final Result EMPTY = new Result("", new int[0]);
        public final String text;
        public final int[] tokens;

        Result(String text, int[] tokens) {
            this.text = text;
            this.tokens = tokens;
        }
    }

    /** Receives the text tokens generated so far, after every new token. */
    public interface TokenListener {
        void onTokens(int[] generated);
    }

    /**
     * Transcribes [samples]. [prefix] holds tokens already committed for the
     * start of this audio: they are forced through the decoder (rebuilding
     * the self K/V cache against the new encoder output) and only the text
     * generated after them is returned.
     */
    public Result transcribeBuffer(float[] samples, int[] prefix) {
        return transcribeBuffer(samples, prefix, null, null);
    }

    /**
     * As above, reporting each generated token to [listener] as it comes.
     * Setting [cancel] stops the run after the encoder or between decoder
     * steps; the encoder itself can't be interrupted.
     */
    public Result transcribeBuffer(float[] samples, int[] prefix, AtomicBoolean cancel,
                                   TokenListener listener) {
        if (!initialized) return Result.EMPTY;

        long tStart = System.currentTimeMillis();
        int validLen = Math.min(samples.length, melInputSamples);

        // Measure level on the valid (non-padding) portion.
        float rms = loudestWindowRms(samples, validLen, GATE_WINDOW_SAMPLES);

        // Gate out near-silent chunks — feeding them produces "[Musik]" etc.
        if (rms < SILENCE_RMS) {
            Log.d(TAG, "transcribeBuffer: dropped as silence (rms=" + rms
                    + " chunkSeconds=" + ((float) validLen / SAMPLE_RATE) + ")");
            return Result.EMPTY;
        }

        float[] padded = new float[melInputSamples];
        System.arraycopy(samples, 0, padded, 0, validLen);

        // Pairs with the greedyDecode log below: tells us whether a chunk that
        // exhausted the token budget was a full window or a short tail chunk.
        Log.d(TAG, "transcribeBuffer: chunkSeconds=" + ((float) validLen / SAMPLE_RATE)
                + " (window=" + ((float) melInputSamples / SAMPLE_RATE) + "s)");

        // Stage timings. mel+encoder is a flat cost (the buffer is padded to the
        // full window regardless of how much real speech it holds), while decode
        // scales with tokens generated — so this shows which half any latency
        // work has to target.
        long t0 = System.currentTimeMillis();
        float[] mel = runMelExtractor(padded);
        if (mel == null) return Result.EMPTY;
        long t1 = System.currentTimeMillis();

        float[] encoderOut = runEncoder(mel);
        if (encoderOut == null) return Result.EMPTY;
        long t2 = System.currentTimeMillis();
        if (cancel != null && cancel.get()) {
            Log.d(TAG, "transcribeBuffer: cancelled after encoder=" + (t2 - t1) + "ms");
            return Result.EMPTY;
        }

        // Covers the whole chunk, forced prefix included: the prefix is the
        // text of its first part.
        int maxGenerated = (int) Math.ceil((double) validLen / SAMPLE_RATE * TOKENS_PER_SECOND)
                + TOKEN_MARGIN;
        Result result = greedyDecode(encoderOut, maxGenerated, prefix, cancel, listener);
        long t3 = System.currentTimeMillis();

        long decodeMs = t3 - t2;
        String perToken = lastGeneratedTokens > 0
                ? " (" + lastGeneratedTokens + " tokens, " + (decodeMs / lastGeneratedTokens) + "ms/token)"
                : "";
        Log.d(TAG, "timing: prep=" + (t0 - tStart) + "ms"
                + " mel=" + (t1 - t0) + "ms"
                + " encoder=" + (t2 - t1) + "ms"
                + " decode=" + decodeMs + "ms" + perToken
                + " TOTAL=" + (t3 - tStart) + "ms");
        // Debug builds only, for on-device testing: the transcript is what the
        // user said, so a release build never writes it to the log. The audio
        // goes to a WAV that whisper_replay.py can replay through the same models.
        if (BuildConfig.DEBUG) {
            String audio = saveDebugWav(samples, validLen);
            Log.d(TAG, "transcribeBuffer: text=\"" + result.text + "\""
                    + (audio != null ? " audio=" + audio : ""));
        }
        return result;
    }

    /** RMS of the loudest [window]-sample stretch of samples[0, len), or of all of it if shorter. */
    private static float loudestWindowRms(float[] samples, int len, int window) {
        int w = Math.min(window, len);
        if (w <= 0) return 0f;
        double sumSq = 0;
        for (int i = 0; i < w; i++) sumSq += (double) samples[i] * samples[i];
        double best = sumSq;
        for (int i = w; i < len; i++) {
            sumSq += (double) samples[i] * samples[i] - (double) samples[i - w] * samples[i - w];
            if (sumSq > best) best = sumSq;
        }
        return (float) Math.sqrt(Math.max(0, best) / w);
    }

    /**
     * Writes samples[0, len) — the audio exactly as the model gets it — into
     * debugAudioDir as a 16 kHz 16-bit mono WAV. Returns its file name, or null
     * when there's nowhere to write.
     */
    private String saveDebugWav(float[] samples, int len) {
        if (debugAudioDir == null || (!debugAudioDir.isDirectory() && !debugAudioDir.mkdirs())) {
            return null;
        }
        String name = new SimpleDateFormat("'chunk-'HHmmss-SSS'.wav'", Locale.ROOT).format(new Date());
        ByteBuffer wav = ByteBuffer.allocate(44 + len * 2).order(ByteOrder.LITTLE_ENDIAN);
        wav.put("RIFF".getBytes(StandardCharsets.US_ASCII)).putInt(36 + len * 2)
                .put("WAVE".getBytes(StandardCharsets.US_ASCII))
                .put("fmt ".getBytes(StandardCharsets.US_ASCII)).putInt(16)
                .putShort((short) 1).putShort((short) 1)                // PCM, mono
                .putInt(SAMPLE_RATE).putInt(SAMPLE_RATE * 2)            // sample rate, byte rate
                .putShort((short) 2).putShort((short) 16)               // block align, bits
                .put("data".getBytes(StandardCharsets.US_ASCII)).putInt(len * 2);
        for (int i = 0; i < len; i++) {
            wav.putShort((short) Math.round(Math.max(-1f, Math.min(1f, samples[i])) * 32767f));
        }
        File file = new File(debugAudioDir, name);
        try (FileOutputStream out = new FileOutputStream(file)) {
            out.write(wav.array());
        } catch (IOException e) {
            Log.w(TAG, "Could not save debug audio to " + file, e);
            return null;
        }
        // Keep only the newest MAX_DEBUG_WAVS, so a test phone doesn't fill up.
        // By date, not name: the names restart every day.
        File[] wavs = debugAudioDir.listFiles((dir, n) -> n.startsWith("chunk-") && n.endsWith(".wav"));
        if (wavs != null && wavs.length > MAX_DEBUG_WAVS) {
            Arrays.sort(wavs, (a, b) -> Long.compare(b.lastModified(), a.lastModified()));
            for (int i = MAX_DEBUG_WAVS; i < wavs.length; i++) wavs[i].delete();
        }
        return name;
    }

    // =========================================================================
    // Mel extractor
    // =========================================================================

    private float[] runMelExtractor(float[] samples) {
        ByteBuffer inputBuf = floatArrayToBuffer(samples);
        int outSize = elemCount(melExtractor.getOutputTensor(0).shape());
        ByteBuffer outputBuf = ByteBuffer.allocateDirect(outSize * Float.BYTES)
                .order(ByteOrder.nativeOrder());
        try {
            melExtractor.run(inputBuf, outputBuf);
        } catch (Exception e) {
            Log.e(TAG, "mel_extractor failed", e);
            return null;
        }
        return bufferToFloatArray(outputBuf, outSize);
    }

    // =========================================================================
    // Encoder
    // =========================================================================

    private float[] runEncoder(float[] mel) {
        ByteBuffer inputBuf = floatArrayToBuffer(mel);
        int outSize = elemCount(encoder.getOutputTensor(0).shape());
        ByteBuffer outputBuf = ByteBuffer.allocateDirect(outSize * Float.BYTES)
                .order(ByteOrder.nativeOrder());
        try {
            encoder.run(inputBuf, outputBuf);
        } catch (Exception e) {
            Log.e(TAG, "encoder failed", e);
            return null;
        }
        return bufferToFloatArray(outputBuf, outSize);
    }

    // =========================================================================
    // Greedy decoder (KV-cached: prefill once, then one token per step)
    // =========================================================================

    private Result greedyDecode(float[] encoderOut, int maxGenerated, int[] prefix,
                                AtomicBoolean cancel, TokenListener listener) {
        int[] prompt = buildPrompt();
        int maxTokens = Math.min(MAX_TOKENS, prompt.length + maxGenerated);
        // A dynamic prefill takes the whole prefix in one call; a fixed one
        // takes only the prompt, and the prefix is forced through step below.
        int forced = dynamicPrefill ? Math.min(prefix.length, MAX_TOKENS - prompt.length - 1) : 0;
        int[] first = new int[prompt.length + forced];
        System.arraycopy(prompt, 0, first, 0, prompt.length);
        System.arraycopy(prefix, 0, first, prompt.length, forced);
        List<Integer> tokens = new ArrayList<>();
        for (int t : first) tokens.add(t);

        ByteBuffer encBuf = floatArrayToBuffer(encoderOut);
        float[][] logits = new float[1][vocabSize];
        String stopReason = "token budget exhausted";

        try {
            // prefill: prompt (+ prefix) → first logits, their self K/V and
            // the cross K/V, which stay fixed for the rest of the chunk.
            float[][][][][] selfK = newSelfKv(first.length);
            float[][][][][] selfV = newSelfKv(first.length);

            Map<String, Object> inputs = new HashMap<>();
            inputs.put("input_ids", new int[][]{first});
            inputs.put("encoder_hidden_states", encBuf);

            Map<String, Object> outputs = new HashMap<>();
            outputs.put("logits",  logits);
            outputs.put("self_k",  selfK);
            outputs.put("self_v",  selfV);
            outputs.put("cross_k", rewound(crossK));
            outputs.put("cross_v", rewound(crossV));

            decoder.runSignature(inputs, outputs, SIG_PREFILL);
            tokens.add(forced < prefix.length ? prefix[forced++] : argmax(logits[0]));
            report(tokens, prompt.length, forced, prefix.length, listener);

            // step: feed the last token plus the caches; the self K/V come
            // back one position longer. Prefix tokens are forced in place of
            // the argmax until the prefix is used up.
            while (tokens.get(tokens.size() - 1) != vocab.tokenEOT
                    && tokens.size() < maxTokens) {
                if (cancel != null && cancel.get()) {
                    stopReason = "cancelled";
                    break;
                }
                int cacheLen = selfK[0][0][0].length;
                float[][][][][] nextK = newSelfKv(cacheLen + 1);
                float[][][][][] nextV = newSelfKv(cacheLen + 1);

                inputs.clear();
                inputs.put("input_ids", new int[][]{{tokens.get(tokens.size() - 1)}});
                inputs.put("encoder_hidden_states", rewound(encBuf));
                inputs.put("self_k",  selfK);
                inputs.put("self_v",  selfV);
                inputs.put("cross_k", rewound(crossK));
                inputs.put("cross_v", rewound(crossV));

                outputs.clear();
                outputs.put("logits", logits);
                outputs.put("self_k", nextK);
                outputs.put("self_v", nextV);

                decoder.runSignature(inputs, outputs, SIG_STEP);
                selfK = nextK;
                selfV = nextV;
                tokens.add(forced < prefix.length ? prefix[forced++] : argmax(logits[0]));
                report(tokens, prompt.length, forced, prefix.length, listener);
            }
            if (tokens.get(tokens.size() - 1) == vocab.tokenEOT) stopReason = "EOT";
        } catch (Exception e) {
            Log.e(TAG, "decoder failed (tokens=" + tokens.size() + ")", e);
            stopReason = "decoder failed";
        }

        // Skip the forced prefix and special tokens (>= EOT) from the visible text.
        int start = prompt.length + forced;
        StringBuilder result = new StringBuilder();
        List<Integer> textTokens = new ArrayList<>();
        for (int i = start; i < tokens.size(); i++) {
            int t = tokens.get(i);
            if (t < vocab.tokenEOT) {
                textTokens.add(t);
                String word = vocab.tokenToWord.get(t);
                if (word != null) result.append(word);
            }
        }

        lastGeneratedTokens = tokens.size() - start;

        // "token budget exhausted" here means decoding didn't finish. The
        // budget scales with the audio, so on a short chunk it almost always
        // means the model was looping; on a long one, the rest of its audio
        // is silently lost. Counts only, no text.
        Log.d(TAG, "greedyDecode: generated " + lastGeneratedTokens
                + "/" + (maxTokens - start)
                + " tokens after " + forced + " forced, stopped because: " + stopReason);

        return new Result(cleanNonSpeech(decodeBpe(result.toString()).trim()),
                toIntArray(textTokens));
    }

    /**
     * Strips Whisper's non-speech annotations — bracketed/parenthesised tags
     * such as "[Musik]", "[Applaus]", "(Gelächter)" and musical-note glyphs —
     * which the model emits for music/noise rather than spoken words.
     */
    private static String cleanNonSpeech(String text) {
        String cleaned = text
                .replaceAll("\\[[^\\]]*\\]", "")   // [Musik]
                .replaceAll("\\([^\\)]*\\)", "")   // (Gelächter)
                .replaceAll("\\*[^*]*\\*", "")     // * Musik *
                .replaceAll("[♪♫*]", "")           // stray notes / asterisks
                .replaceAll("\\s+", " ")
                .trim();
        return cleaned;
    }

    /**
     * Passes the text tokens generated so far to [listener], once the prefix
     * is used up and the newest token is real text (not EOT/special).
     */
    private void report(List<Integer> tokens, int promptLen, int forced, int prefixLen,
                        TokenListener listener) {
        int last = tokens.get(tokens.size() - 1);
        if (listener == null || forced < prefixLen || last >= vocab.tokenEOT) return;
        List<Integer> generated = new ArrayList<>();
        for (int i = promptLen + forced; i < tokens.size(); i++) {
            if (tokens.get(i) < vocab.tokenEOT) generated.add(tokens.get(i));
        }
        listener.onTokens(toIntArray(generated));
    }

    /** True when [token] begins a new word (BPE marks a leading space with 'Ġ'). */
    public boolean isWordStart(int token) {
        String word = vocab.tokenToWord.get(token);
        return word != null && word.startsWith("Ġ");
    }

    /** Text of [tokens], cleaned the same way as a transcription result. */
    public String tokensToText(int[] tokens) {
        StringBuilder sb = new StringBuilder();
        for (int t : tokens) {
            String word = vocab.tokenToWord.get(t);
            if (word != null) sb.append(word);
        }
        return cleanNonSpeech(decodeBpe(sb.toString()).trim());
    }

    private int[] buildPrompt() {
        List<Integer> p = new ArrayList<>();
        p.add(vocab.tokenSOT);
        if (vocab.tokenLang != -1) p.add(vocab.tokenLang);
        p.add(vocab.tokenTranscribe);
        p.add(vocab.tokenNoTimestamps);
        return toIntArray(p);
    }

    /**
     * Self-attention K/V cache holding [len] positions. A Java array rather
     * than a ByteBuffer: the sequence dimension is dynamic, and runSignature
     * only resizes an input to match when it can read the shape off an array.
     */
    private float[][][][][] newSelfKv(int len) {
        return new float[kvLayers][1][kvHeads][len][kvHeadDim];
    }

    private static int argmax(float[] row) {
        int best = 0;
        for (int v = 1; v < row.length; v++) {
            if (row[v] > row[best]) best = v;
        }
        return best;
    }

    private static ByteBuffer rewound(ByteBuffer buf) {
        buf.rewind();
        return buf;
    }

    // =========================================================================
    // Decoder layout detection
    // =========================================================================

    private void detectDecoderLayout() {
        List<String> sigs = java.util.Arrays.asList(decoder.getSignatureKeys());
        if (!sigs.contains(SIG_PREFILL) || !sigs.contains(SIG_STEP)) {
            throw new OutdatedModelException("whisper_decoder.tflite has signatures " + sigs
                    + "; expected the KV-cache decoder with '" + SIG_PREFILL
                    + "' and '" + SIG_STEP );
        }

        // cross_k: [layers, 1, heads, encLen, headDim]
        int[] cross = decoder.getOutputTensorFromSignature("cross_k", SIG_PREFILL).shape();
        kvLayers  = cross[0];
        kvHeads   = cross[2];
        kvHeadDim = cross[4];
        vocabSize = lastDim(decoder.getOutputTensorFromSignature("logits", SIG_PREFILL).shape());

        // Allocated once and reused: ~9 MB each for whisper-tiny.
        int crossBytes = elemCount(cross) * Float.BYTES;
        crossK = ByteBuffer.allocateDirect(crossBytes).order(ByteOrder.nativeOrder());
        crossV = ByteBuffer.allocateDirect(crossBytes).order(ByteOrder.nativeOrder());

        // -1 in the shape signature = dynamic length (extract_decoder_cache.py
        // with PROMPT_LEN = None): prefill can take prompt + prefix at once.
        int prefillLen = lastDim(decoder.getInputTensorFromSignature("input_ids", SIG_PREFILL).shapeSignature());
        int promptLen = buildPrompt().length;
        dynamicPrefill = prefillLen == -1;

        Log.d(TAG, "Decoder layout: layers=" + kvLayers + " heads=" + kvHeads
                + " headDim=" + kvHeadDim + " encLen=" + cross[3]
                + " vocab=" + vocabSize + " prefillLen=" + prefillLen);

        if (!dynamicPrefill && prefillLen != promptLen) {
            throw new IllegalStateException("decoder prefill takes " + prefillLen
                    + " prompt tokens but the prompt has " + promptLen
                    + " (missing language token?)");
        }
    }

    // =========================================================================
    // BPE detokenisation
    // =========================================================================

    /**
     * GPT-2/Whisper byte-level BPE uses the visible marker 'Ġ' for a leading
     * space and encodes raw UTF-8 bytes through a printable-character map.  The
     * vocabulary words we appended are those visible tokens; convert them back
     * to real UTF-8 text here.
     */
    private static String decodeBpe(String visible) {
        // Map each visible char back to its original byte, then UTF-8 decode.
        java.io.ByteArrayOutputStream bytes = new java.io.ByteArrayOutputStream();
        for (int i = 0; i < visible.length(); i++) {
            char c = visible.charAt(i);
            Integer b = BYTE_DECODER.get(c);
            if (b != null) {
                bytes.write(b);
            } else {
                // Not in the byte map (already plain) — emit its UTF-8 bytes.
                byte[] raw = String.valueOf(c).getBytes(java.nio.charset.StandardCharsets.UTF_8);
                bytes.write(raw, 0, raw.length);
            }
        }
        return new String(bytes.toByteArray(), java.nio.charset.StandardCharsets.UTF_8);
    }

    // GPT-2 byte<->unicode table (reverse: visible char -> byte value).
    private static final Map<Character, Integer> BYTE_DECODER = buildByteDecoder();

    private static Map<Character, Integer> buildByteDecoder() {
        List<Integer> bs = new ArrayList<>();
        for (int i = '!'; i <= '~'; i++) bs.add(i);
        for (int i = 0xA1; i <= 0xAC; i++) bs.add(i);
        for (int i = 0xAE; i <= 0xFF; i++) bs.add(i);
        List<Integer> cs = new ArrayList<>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++) {
            if (!bs.contains(b)) {
                bs.add(b);
                cs.add(256 + n);
                n++;
            }
        }
        Map<Character, Integer> decoder = new HashMap<>();
        for (int i = 0; i < bs.size(); i++) {
            decoder.put((char) (int) cs.get(i), bs.get(i));
        }
        return decoder;
    }

    // =========================================================================
    // Utilities
    // =========================================================================

    private static Interpreter loadInterpreter(File file, Interpreter.Options opts)
            throws IOException {
        FileInputStream fis = new FileInputStream(file);
        FileChannel channel = fis.getChannel();
        ByteBuffer buf = channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size());
        fis.close();
        return new Interpreter(buf, opts);
    }

    private static ByteBuffer floatArrayToBuffer(float[] data) {
        ByteBuffer buf = ByteBuffer.allocateDirect(data.length * Float.BYTES)
                .order(ByteOrder.nativeOrder());
        for (float v : data) buf.putFloat(v);
        buf.rewind();
        return buf;
    }

    private static float[] bufferToFloatArray(ByteBuffer buf, int count) {
        buf.rewind();
        float[] out = new float[count];
        for (int i = 0; i < count; i++) out[i] = buf.getFloat();
        return out;
    }

    private static int elemCount(int[] shape) {
        int n = 1;
        for (int d : shape) n *= d;
        return n;
    }

    private static int lastDim(int[] shape) {
        return shape[shape.length - 1];
    }

    private static int[] toIntArray(List<Integer> list) {
        int[] arr = new int[list.size()];
        for (int i = 0; i < list.size(); i++) arr[i] = list.get(i);
        return arr;
    }
}
