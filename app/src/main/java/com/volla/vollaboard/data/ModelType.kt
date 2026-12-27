package com.volla.vollaboard.data

import kotlinx.serialization.Serializable

@Serializable
enum class ModelType {
    VoskLocal, WHISPER, TINYASR
}