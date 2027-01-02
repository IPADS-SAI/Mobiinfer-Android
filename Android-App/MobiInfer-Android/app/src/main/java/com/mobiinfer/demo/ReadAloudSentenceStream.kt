package com.mobiinfer.demo

import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import java.io.File

/** Owns all WAV files between synthesis and playback. Runs on an IO dispatcher. */
internal suspend fun streamReadAloudSentences(
    cacheDirectory: File,
    sentences: List<String>,
    synthesize: suspend (String, File) -> Unit,
    play: suspend (File) -> Unit,
) = coroutineScope {
    check(cacheDirectory.isDirectory || cacheDirectory.mkdirs() || cacheDirectory.isDirectory)
    val pending = Channel<File>(capacity = 2, onUndeliveredElement = { it.delete() })
    val producer = launch {
        try {
            for (sentence in sentences) {
                ensureActive()
                val wav = File.createTempFile("sentence-", ".wav", cacheDirectory)
                var handingOff = false
                try {
                    synthesize(sentence, wav)
                    handingOff = true
                    pending.send(wav)
                } finally {
                    if (!handingOff) wav.delete()
                }
            }
        } finally {
            pending.close()
        }
    }
    try {
        for (wav in pending) {
            try {
                play(wav)
            } finally {
                wav.delete()
            }
        }
    } finally {
        producer.cancel()
        pending.cancel()
    }
}
