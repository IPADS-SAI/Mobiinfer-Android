package com.mobiinfer.demo.model.definitions

import com.mobiinfer.demo.ExtraFileSource
import com.mobiinfer.demo.ModelDescriptionKey as Description
import com.mobiinfer.demo.model.ImagePackage
import com.mobiinfer.demo.model.ModelSource
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.singleModel

// Shared accessories keep their local names across checkpoints and remote repos.
private val mossExtras = mapOf(
    "qwen3.5-9b-q4km.gguf" to 5_680_522_464L,
    "flux2-vae.safetensors" to 336_211_292L,
    "tokenizer.json" to 19_989_325L,
)

private const val ENCODER = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
private const val VAE = "wan_2.1_vae.safetensors"
private val kreaExtras = mapOf(ENCODER to 2_497_281_664L, VAE to 253_815_318L)
private val kreaSources = mapOf(
    ENCODER to ExtraFileSource("Qwen/Qwen3-VL-4B-Instruct-GGUF", "Qwen/Qwen3-VL-4B-Instruct-GGUF", remotePath = ENCODER),
    VAE to ExtraFileSource("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        remotePath = "split_files/vae/$VAE"),
)

private fun moss(description: Description, file: String, bytes: Long, steps: Int) = ImagePackage(
    description, PackageFile(file, bytes = bytes), ModelSource("fengerhu1/moss-image-hexagon"),
    steps, cfg = 1f, extraBytes = mossExtras,
)

private fun krea(description: Description, path: String, bytes: Long, steps: Int, cfg: Float) = ImagePackage(
    description, PackageFile(path.substringAfterLast('/'), bytes = bytes, remotePath = path),
    ModelSource("fengerhu1/KREA-2_GGUFs", "realrebelai/KREA-2_GGUFs"),
    steps, cfg, kreaExtras, kreaSources,
)

private const val H3_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
private const val H3_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
private const val H3_CLIP = "mmh3-4b-ClipProj-v3.1.safetensors"
private const val H3_VISION = "mmproj-Qwen3VL-4B-Instruct-F16.gguf"
private const val H3_ADAPTER = "pi_h3_1_5_2step_adapter.safetensors"

private val h3 = ImagePackage(
    description = Description.MINIMAX_H3_PI15_Q4,
    gguf = PackageFile("minimax_h3_fl2va_pruned-Q4_K_M.gguf", bytes = 11_420_663_904L),
    source = ModelSource(hfRepo = "leejet/MiniMax-H3-GGUF", msRepo = "fengerhu1/MiniMax-H3-GGUF"),
    steps = 2, cfg = 1f,
    // The video runtime also uses the map's insertion order for the encoder and video VAE.
    extraBytes = mapOf(
        ENCODER to 2_497_281_664L,
        H3_VIDEO_VAE to 5_207_808_496L,
        H3_AUDIO_VAE to 605_254_808L,
        H3_CLIP to 26_256_128L,
        H3_VISION to 836_180_256L,
        H3_ADAPTER to 503_383_808L,
    ),
    extraSources = mapOf(
        ENCODER to ExtraFileSource(hfRepo = "Qwen/Qwen3-VL-4B-Instruct-GGUF", msRepo = "Qwen/Qwen3-VL-4B-Instruct-GGUF", remotePath = ENCODER),
        H3_VIDEO_VAE to ExtraFileSource(hfRepo = "Comfy-Org/MiniMax-H3", msRepo = "fengerhu1/MiniMax-H3-GGUF", remotePath = "vae/$H3_VIDEO_VAE"),
        H3_AUDIO_VAE to ExtraFileSource(hfRepo = "Comfy-Org/MiniMax-H3", msRepo = "fengerhu1/MiniMax-H3-GGUF", remotePath = "vae/$H3_AUDIO_VAE"),
        H3_CLIP to ExtraFileSource(hfRepo = "NicoLab28/ClipProj-MiniMax-H3", msRepo = "fengerhu1/MiniMax-H3-GGUF", remotePath = H3_CLIP),
        H3_VISION to ExtraFileSource(hfRepo = "Qwen/Qwen3-VL-4B-Instruct-GGUF", msRepo = "Qwen/Qwen3-VL-4B-Instruct-GGUF", remotePath = H3_VISION),
        H3_ADAPTER to ExtraFileSource(
            hfRepo = "Lakonik/pi-H3", msRepo = "fengerhu1/MiniMax-H3-GGUF", remotePath = "pi_h3_1_5_2step_adapter/diffusion_pytorch_model.safetensors",
        ),
    ),
    audioVaeFileName = H3_AUDIO_VAE,
    llmVisionFileName = H3_VISION,
    weightsOverrideFileName = H3_ADAPTER,
)

internal const val DEFAULT_CHECKPOINT = "sd-moss-image-q4"

internal val imageModels = listOf(
    singleModel("sd-moss-image-fp16", "MOSS-Image FP16 (4-step distill)",
        moss(Description.MOSS_FP16, "moss-4step-distill-f16.gguf", 10_164_640_640L, steps = 4)),
    singleModel(DEFAULT_CHECKPOINT, "MOSS-Image Q4 (8-step)",
        moss(Description.MOSS_Q4, "moss-turbo8-q4km-f16t.gguf", 3_600_669_568L, steps = 8)),
    singleModel("sd-krea2-turbo-q4", "Krea 2 Turbo Q4 (8-step)",
        krea(Description.KREA2_TURBO_Q4, "TURBO/Krea-2-Turbo-Q4_K_M.gguf", 7_216_993_376L, 8, 1f)),
    singleModel("sd-krea2-raw-q4", "Krea 2 Raw Q4 (28-step)",
        krea(Description.KREA2_RAW_Q4, "BASE/Krea-2-Base-Q4_K_M.gguf", 7_259_460_832L, 28, 4f)),
    singleModel("sd-minimax-h3-pi15-q4", "MiniMax-H3 pi-H3 1.5 Q4 (2-step video+audio)", h3),
)
