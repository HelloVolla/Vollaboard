package com.volla.vollaboard.recognition.recognizers.sources

/** The tinyasr JNI functions (rust/tinyasr-jni). A handle is models + one live session. */
object TinyAsrNative {
    init {
        System.loadLibrary("tinyasr_jni")
    }

    /** Loads the models and starts a session. Returns 0 on failure. Slow: call off the main thread. */
    @JvmStatic external fun nativeOpen(asrPath: String, vadPath: String, lang: String, threads: Int): Long

    /** Feeds 16 kHz mono PCM. */
    @JvmStatic external fun nativePush(handle: Long, pcm: ShortArray, len: Int)

    /** Final words since the last call, "" if none. */
    @JvmStatic external fun nativeCommitted(handle: Long): String

    /** The words not final yet, or null when unchanged since the last call. */
    @JvmStatic external fun nativePartial(handle: Long): String?

    /** Ends the session: everything left becomes committed. A new session starts on the same models. */
    @JvmStatic external fun nativeFinish(handle: Long)

    /** Drops everything heard so far and starts a new session. */
    @JvmStatic external fun nativeReset(handle: Long)

    @JvmStatic external fun nativeClose(handle: Long)
}
