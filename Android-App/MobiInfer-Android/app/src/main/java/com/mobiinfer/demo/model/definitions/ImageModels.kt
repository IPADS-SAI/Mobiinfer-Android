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
)
