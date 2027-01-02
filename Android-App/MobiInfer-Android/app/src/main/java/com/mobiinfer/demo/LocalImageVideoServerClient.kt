package com.mobiinfer.demo

import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.BufferedReader
import java.io.EOFException
import java.io.IOException
import java.net.ConnectException
import java.net.InetSocketAddress
import java.net.Proxy
import java.net.Socket
import java.net.URL
import java.util.Locale
import kotlin.io.encoding.Base64

/** Client for the app-only file response mode of the media HTTP API. */
object LocalImageVideoServerClient {
    sealed interface Event {
        data class Progress(
            val samplePass: Int,
            val stage: Int,
            val step: Int,
            val steps: Int,
            val elapsedMs: Double,
            val label: String?,
        ) : Event

        data class Preview(
            val samplePass: Int,
            val step: Int,
            val width: Int,
            val height: Int,
            val rgb: ByteArray,
        ) : Event

        data class Completed(
            val filePath: String,
            val seed: Long,
            val timings: ImageLocalApiServer.GenerationTimings?,
            val sampleRate: Int?,
            val channels: Int?,
        ) : Event

        data class Error(val code: String?, val message: String) : Event
    }

    class MediaException(val error: Event.Error) : IOException(error.message)

    /** Connection failed before any request bytes could reach the server. */
    class ListenerUnavailable(cause: IOException) : IOException("The local media listener is unavailable.", cause)

    fun buildLoopbackUrl(host: String, port: Int, path: String): URL =
        LocalServerChatClient.buildLoopbackUrl(host, port, path)

    suspend fun streamImageGeneration(
        endpoint: ServerFirstMediaBridge.LoopbackEndpoint,
        request: ImageLocalApiServer.GenerationRequest,
        outputPath: String? = null,
        onEvent: (Event) -> Unit,
    ): Event.Completed = stream(
        endpoint, ImageLocalApiServer.PATH_IMAGE_GENERATIONS, outputPath,
        mapOf(
            "model" to request.modelId, "prompt" to request.prompt, "negative_prompt" to request.negativePrompt,
            "size" to "${request.width}x${request.height}", "steps" to request.steps,
            "cfg_scale" to request.cfgScale, "seed" to request.seed,
        ),
        onEvent,
    )

    suspend fun streamVideoGeneration(
        endpoint: ServerFirstMediaBridge.LoopbackEndpoint,
        request: ImageLocalApiServer.VideoRequest,
        outputPath: String? = null,
        onEvent: (Event) -> Unit,
    ): Event.Completed = stream(
        endpoint, ImageLocalApiServer.PATH_VIDEO_GENERATIONS, outputPath,
        mapOf(
            "model" to request.modelId, "prompt" to request.prompt, "width" to request.width,
            "height" to request.height, "frames" to request.frames, "fps" to request.fps,
            "steps" to request.steps, "cfg_scale" to request.cfgScale, "seed" to request.seed,
            "vae_tile_size" to request.vaeTileSize, "vae_tile_height" to request.vaeTileHeight,
            "temporal_tiling" to request.temporalTiling,
        ),
        onEvent,
    )

    private suspend fun stream(
        endpoint: ServerFirstMediaBridge.LoopbackEndpoint,
        path: String,
        outputPath: String?,
        fields: Map<String, Any?>,
        onEvent: (Event) -> Unit,
    ): Event.Completed = withCancellationRaceBoundary {
        val url = buildLoopbackUrl(LocalServerChatClient.LOOPBACK_HOST, endpoint.port, path)
        val token = LocalServerChatClient.sanitizeHeaderValue(endpoint.internalToken)
        require(token.isNotEmpty())
        val body = (fields + mapOf("output_path" to outputPath, "response_format" to "file_path", "stream" to true))
            .entries.filter { it.value != null }.joinToString(",", "{", "}") { (name, value) ->
                val json = if (value is String) LocalApiSnippetBuilder.jsonString(value) else value.toString()
                "${LocalApiSnippetBuilder.jsonString(name)}:$json"
            }.toByteArray(Charsets.UTF_8)

        coroutineScope {
            // Owning the socket lets cancellation interrupt a blocked read immediately.
            // The transport connects once, with no proxy or redirect handling.
            val socket = Socket(Proxy.NO_PROXY)
            val closeOnCancel = launch(Dispatchers.IO, start = CoroutineStart.UNDISPATCHED) {
                try {
                    awaitCancellation()
                } finally {
                    runCatchingNonCancellation { socket.close() }
                }
            }
            try {
                withContext(Dispatchers.IO) {
                    try {
                        socket.connect(InetSocketAddress(url.host, url.port), 3_000)
                    } catch (e: ConnectException) {
                        throw ListenerUnavailable(e)
                    }
                    socket.soTimeout = 30 * 60 * 1_000
                    val headers = "POST ${url.file} HTTP/1.1\r\nHost: ${url.authority}\r\n" +
                        "Content-Type: application/json; charset=utf-8\r\nAccept: text/event-stream\r\n" +
                        "Authorization: Bearer $token\r\nX-MobiInfer-Client: app\r\nConnection: close\r\n" +
                        "Content-Length: ${body.size}\r\n\r\n"
                    socket.getOutputStream().apply {
                        write(headers.toByteArray(Charsets.UTF_8))
                        write(body)
                        flush()
                    }
                    val reader = socket.getInputStream().bufferedReader(Charsets.UTF_8)
                    readResponse(reader, outputPath, onEvent)
                }
            } finally {
                closeOnCancel.cancel()
            }
        }
    }

    private fun readResponse(reader: BufferedReader, outputPath: String?, onEvent: (Event) -> Unit): Event.Completed {
        val status = reader.readLine()?.split(' ', limit = 3)?.getOrNull(1)?.toIntOrNull()
            ?: throw IOException("Invalid HTTP response from media listener.")
        val headers = HashMap<String, String>()
        while (true) {
            val line = reader.readLine() ?: throw EOFException("Incomplete HTTP response headers.")
            if (line.isEmpty()) break
            headers[line.substringBefore(':').lowercase(Locale.ROOT)] = line.substringAfter(':').trim()
        }
        if (status != 200) {
            val length = headers["content-length"]?.toIntOrNull()
            val error = if (status >= 400 && length != null && length in 1..8192) {
                readError(parseObject(reader.readLine().orEmpty()))
            } else {
                Event.Error(null, "Media request failed (HTTP $status).")
            }
            onEvent(error)
            throw MediaException(error)
        }
        if (headers["content-type"]?.substringBefore(';') != "text/event-stream") {
            throw IOException("Expected a media event stream.")
        }

        val data = StringBuilder()
        while (true) {
            val line = reader.readLine() ?: throw EOFException("Media event stream ended before completion.")
            if (line.startsWith("data:")) {
                if (data.isNotEmpty()) data.append('\n')
                data.append(line.substring(5).removePrefix(" "))
            } else if (line.isEmpty() && data.isNotEmpty()) {
                val event = parseEvent(data.toString())
                data.clear()
                if (event == null) continue
                if (event is Event.Completed && outputPath != null && outputPath != event.filePath) {
                    throw IOException("Media listener returned a different output path.")
                }
                onEvent(event)
                when (event) {
                    is Event.Completed -> return event
                    is Event.Error -> throw MediaException(event)
                    else -> Unit
                }
            }
        }
    }

    internal fun parseEvent(json: String): Event? {
        val root = parseObject(json)
        return when (root["type"]) {
            "progress" -> Event.Progress(
                root.int("sample_pass") ?: 0, root.requireInt("stage"), root.requireInt("step"),
                root.requireInt("steps"), root.num("elapsed_ms")?.toDouble() ?: 0.0, root["label"] as? String,
            )
            "preview" -> {
                val width = root.requireInt("width")
                val height = root.requireInt("height")
                if (width !in 1..256 || height !in 1..256) throw IOException("Invalid media preview dimensions.")
                val encoded = root["rgb_b64"] as? String ?: throw IOException("Missing media preview.")
                val rgb = try {
                    Base64.decode(encoded)
                } catch (e: IllegalArgumentException) {
                    throw IOException("Invalid media preview encoding.", e)
                }
                if (rgb.size != width * height * 3) throw IOException("Invalid media preview size.")
                Event.Preview(root.requireInt("sample_pass"), root.requireInt("step"), width, height, rgb)
            }
            "completed" -> {
                val media = (root["data"] as? List<*>)?.singleOrNull() as? Map<*, *>
                    ?: throw IOException("Missing completed media result.")
                val file = (media["file_path"] as? String)?.takeIf { it.isNotBlank() }
                    ?: throw IOException("Missing completed media path.")
                val seed = media.num("seed")?.toLong() ?: throw IOException("Missing completed media seed.")
                val t = root["timings"] as? Map<*, *>
                val timings = t?.int("steps")?.let {
                    ImageLocalApiServer.GenerationTimings(
                        loadMs = t.num("load_ms")?.toLong(),
                        textEncodeMs = t.num("text_encode_ms")?.toLong(),
                        diffusionTotalMs = t.num("diffusion_total_ms")?.toLong(),
                        steps = it,
                        diffusionMsPerStep = t.num("diffusion_ms_per_step")?.toDouble(),
                        diffusionSteadyMsPerStep = t.num("diffusion_steady_ms_per_step")?.toDouble(),
                        vaeDecodeMs = t.num("vae_decode_ms")?.toLong(),
                        totalMs = t.num("total_ms")?.toLong(),
                    )
                }
                Event.Completed(file, seed, timings, media.int("sample_rate"), media.int("channels"))
            }
            "error" -> readError(root)
            else -> null
        }
    }

    private fun parseObject(json: String): Map<*, *> =
        (runCatching { LocalServerChatClient.MinimalJson.parse(json) }.getOrNull() as? Map<*, *>)
            ?: throw IOException("Invalid JSON from media listener.")

    private fun readError(root: Map<*, *>): Event.Error {
        val error = root["error"] as? Map<*, *>
        return Event.Error(error?.get("code") as? String, error?.get("message") as? String ?: "Media generation failed.")
    }

    private fun Map<*, *>.num(key: String): Number? = get(key) as? Number
    private fun Map<*, *>.int(key: String): Int? = num(key)?.toInt()
    private fun Map<*, *>.requireInt(key: String): Int = int(key) ?: throw IOException("Missing media event field $key.")
}
