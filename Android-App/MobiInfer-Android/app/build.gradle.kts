plugins {
    alias(libs.plugins.android.application)
}

// Cap native CMake/Ninja concurrency according to host RAM so 14-16 GiB
// workstations do not OOM when clang++/ld.lld run in parallel.
// Override with -PnativeBuildJobs=N or CMAKE_BUILD_PARALLEL_LEVEL=N.
val nativeBuildJobs: Int = run {
    val override = (project.findProperty("nativeBuildJobs") as String?)?.toIntOrNull()
        ?: System.getenv("CMAKE_BUILD_PARALLEL_LEVEL")?.toIntOrNull()
    if (override != null && override >= 1) {
        override
    } else {
        val cpus = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val memGiB = runCatching {
            File("/proc/meminfo").useLines { lines ->
                lines.firstOrNull { it.startsWith("MemTotal:") }
                    ?.split(Regex("\\s+"))
                    ?.getOrNull(1)
                    ?.toLongOrNull()
                    ?.div(1024L * 1024L)
            }
        }.getOrNull()
        val ramCap = when {
            memGiB == null -> cpus.coerceAtMost(4)
            memGiB <= 16L -> 2
            memGiB <= 32L -> 4
            else -> 8
        }
        cpus.coerceAtMost(ramCap).coerceAtLeast(1)
    }
}

// Auto-detect ccache on PATH (plus ~/.local/bin) unless opted out with MOBI_NO_CCACHE=1.
val ccacheDisabled: Boolean = System.getenv("MOBI_NO_CCACHE")
    ?.trim()
    ?.lowercase()
    ?.let { it == "1" || it == "true" || it == "yes" }
    ?: false

val ccacheExecutable: String? = if (ccacheDisabled) {
    null
} else {
    val isWindows = System.getProperty("os.name").orEmpty().lowercase().contains("win")
    val exeName = if (isWindows) "ccache.exe" else "ccache"
    val pathDirs = System.getenv("PATH").orEmpty()
        .split(File.pathSeparator)
        .map { it.trim().trim('"') }
        .filter { it.isNotBlank() }
        .map { File(it) }
    val homeLocalBin = System.getProperty("user.home")
        ?.takeIf { it.isNotBlank() }
        ?.let { File(it, ".local/bin") }
    buildList {
        addAll(pathDirs)
        if (homeLocalBin != null) add(homeLocalBin)
    }.map { File(it, exeName) }
        .firstOrNull { it.isFile && it.canExecute() }
        ?.absolutePath
}

// An unset SDK selects a CPU/Vulkan build. A misconfigured SDK should still fail.
val hexagonSdkRoot = System.getenv("HEXAGON_SDK_ROOT")?.trim()?.takeIf { it.isNotEmpty() }?.also {
    require(File(it, "build/cmake/hexagon_fun.cmake").isFile) {
        "Invalid HEXAGON_SDK_ROOT '$it': missing build/cmake/hexagon_fun.cmake"
    }
}

android {
    namespace = "com.mobiinfer.demo"
    compileSdk {
        version = release(36) {
            minorApiLevel = 1
        }
    }
    ndkVersion = "27.0.12077973"

    defaultConfig {
        // `namespace` stays as the Kotlin package (it only names the generated R
        // class). `applicationId` is the real app identity seen by the device and
        // Play Store, so it must not be the `com.example.*` scaffold default.
        applicationId = "com.mobiinfer.demo"
        // minSdk = 24 (Android 7.0) covers ~99% of in-use devices.
        // The native code only requires arm64-v8a (Android 5.0+), and the
        // app itself uses no Android 13+ APIs. The adaptive icon XML is
        // placed under mipmap-anydpi-v26/ so pre-Oreo devices fall back
        // to the WebP icons in mipmap-{m,h,xh,xxh,xxxh}dpi/.
        minSdk = 24
        targetSdk = 36
        versionCode = 28
        versionName = "0.5.10"

        // Where UpdateChecker looks for the update manifest. Kept out of the
        // Kotlin source so the endpoint can move without editing code:
        //   ./gradlew assembleRelease -PupdateManifestUrl=https://example/update.json
        resValue(
            "string",
            "update_manifest_url",
            providers.gradleProperty("updateManifestUrl")
                .getOrElse("https://mobiinfer.yiguzhaojin.cn/update.json"),
        )

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            abiFilters.add("arm64-v8a")
        }

        externalNativeBuild {
            cmake {
                arguments += "-DCMAKE_BUILD_TYPE=Release"
                arguments += "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON"
                arguments += "-DCMAKE_JOB_POOLS=compile=$nativeBuildJobs;link=1"
                arguments += "-DCMAKE_JOB_POOL_COMPILE=compile"
                arguments += "-DCMAKE_JOB_POOL_LINK=link"
                arguments += "-DBUILD_SHARED_LIBS=ON"
                arguments += "-DLLAMA_BUILD_COMMON=ON"
                arguments += "-DLLAMA_BUILD_TOOLS=ON"
                arguments += "-DLLAMA_OPENSSL=OFF"

                arguments += "-DGGML_NATIVE=OFF"
                arguments += "-DGGML_LLAMAFILE=ON"
                arguments += "-DLLAMA_CURL=OFF"
                if (ccacheExecutable != null) {
                    arguments += "-DGGML_CCACHE=ON"
                    arguments += "-DCMAKE_C_COMPILER_LAUNCHER=$ccacheExecutable"
                    arguments += "-DCMAKE_CXX_COMPILER_LAUNCHER=$ccacheExecutable"
                } else if (ccacheDisabled) {
                    arguments += "-DGGML_CCACHE=OFF"
                    arguments += "-DCMAKE_C_COMPILER_LAUNCHER="
                    arguments += "-DCMAKE_CXX_COMPILER_LAUNCHER="
                } else {
                    arguments += "-DGGML_CCACHE=ON"
                    arguments += "-DCMAKE_C_COMPILER_LAUNCHER="
                    arguments += "-DCMAKE_CXX_COMPILER_LAUNCHER="
                }

                // Qualcomm Hexagon (HTP/NPU) backend. The hexagon reg is only
                // registered when ggml-base is compiled with GGML_HEXAGON=ON;
                // a prebuilt libggml-hexagon.so alone is never picked up.
                // PREBUILT_LIB_DIR must be non-empty or the SDK's
                // hexagon_fun.cmake string(FIND) aborts.
                if (hexagonSdkRoot == null) {
                    arguments += "-DGGML_HEXAGON=OFF"
                    logger.lifecycle("HEXAGON_SDK_ROOT unset, building without Hexagon and image generation")
                } else {
                    val hexagonTools = System.getenv("HEXAGON_TOOLS_ROOT")
                        ?: "$hexagonSdkRoot/tools/HEXAGON_Tools/19.0.07"
                    arguments += "-DGGML_HEXAGON=ON"
                    arguments += "-DPREBUILT_LIB_DIR=toolv19_v79"
                    arguments += "-DHEXAGON_SDK_ROOT=$hexagonSdkRoot"
                    arguments += "-DHEXAGON_TOOLS_ROOT=$hexagonTools"
                }

                // Offline/CI escape hatch: reuse a pre-populated KleidiAI checkout
                // instead of letting FetchContent hit the network.
                System.getenv("KLEIDIAI_SRC")?.let {
                    arguments += "-DFETCHCONTENT_SOURCE_DIR_KLEIDIAI_DOWNLOAD=$it"
                }

                // Mobile GPU (Vulkan) backend for non-Snapdragon devices (Mali /
                // Immortalis / Xclipse / Maleoon) and Adreno fallback. Auto-enabled
                // whenever a LunarG Vulkan SDK (providing glslc, vulkan.hpp and
                // SPIRV-Headers) is available; disable via -PenableVulkan=false.
                val enableVulkanProp = (project.findProperty("enableVulkan") as String?)
                    ?.lowercase()
                    ?.let { it != "0" && it != "false" && it != "no" && it != "off" }
                    ?: true
                val vulkanSdkDir: File? = if (!enableVulkanProp) {
                    null
                } else {
                    val explicit = (project.findProperty("vulkanSdk") as String?)
                        ?: System.getenv("VULKAN_SDK")
                    val candidates = buildList {
                        if (!explicit.isNullOrBlank()) {
                            add(File(explicit))
                            add(File(explicit, "x86_64"))
                            add(File(explicit, "macOS"))
                        }
                        val homeVulkan = File(System.getProperty("user.home"), "env/vulkan-sdk")
                        homeVulkan.listFiles { f -> f.isDirectory }
                            ?.sortedByDescending { it.name }
                            ?.forEach { ver ->
                                add(File(ver, "x86_64"))
                                add(File(ver, "macOS"))
                            }
                    }
                    candidates.firstOrNull { dir ->
                        File(dir, "bin/glslc").canExecute() &&
                            File(dir, "include/vulkan/vulkan.hpp").isFile &&
                            File(dir, "share/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake").isFile
                    }
                }
                if (vulkanSdkDir != null) {
                    val androidSdkRoot = System.getenv("ANDROID_HOME")
                        ?: file("../local.properties").takeIf { it.exists() }?.readLines()
                            ?.firstOrNull { it.startsWith("sdk.dir=") }?.substringAfter("=")
                    val vkLib = androidSdkRoot?.let { root ->
                        File("$root/ndk/27.0.12077973/toolchains/llvm/prebuilt")
                            .listFiles { f -> f.isDirectory }
                            ?.map { hostDir ->
                                File(hostDir, "sysroot/usr/lib/aarch64-linux-android/24/libvulkan.so")
                            }
                            ?.firstOrNull { it.isFile }
                    }
                    if (vkLib != null && vkLib.isFile) {
                        arguments += "-DGGML_VULKAN=ON"
                        arguments += "-DMOBIINFER_VULKAN_SDK=${vulkanSdkDir.absolutePath}"
                        arguments += "-DVulkan_INCLUDE_DIR=${File(vulkanSdkDir, "include").absolutePath}"
                        arguments += "-DVulkan_LIBRARY=${vkLib.absolutePath}"
                        arguments += "-DVulkan_GLSLC_EXECUTABLE=${File(vulkanSdkDir, "bin/glslc").absolutePath}"
                        arguments += "-DSPIRV-Headers_DIR=${File(vulkanSdkDir, "share/cmake/SPIRV-Headers").absolutePath}"
                        logger.lifecycle("Enabled GGML_VULKAN using SDK at ${vulkanSdkDir.absolutePath}")
                    }
                }
            }
        }
    }

    // Release signing config. Credentials live in ~/.gradle/gradle.properties
    // (outside any git repo, only readable by your local mac account).
    // If those properties aren't set the release build still works but produces
    // an unsigned apk - useful e.g. on CI without secrets.
    signingConfigs {
        create("release") {
            val keystorePath = providers.gradleProperty("MINICPMV_KEYSTORE").orNull
            if (!keystorePath.isNullOrBlank()) {
                storeFile = file(keystorePath)
                storePassword = providers.gradleProperty("MINICPMV_KEYSTORE_PASSWORD").orNull
                keyAlias = providers.gradleProperty("MINICPMV_KEY_ALIAS").orNull
                keyPassword = providers.gradleProperty("MINICPMV_KEY_PASSWORD").orNull
            }
            // minSdk is 24, so v2 alone would be enough for every device this
            // ships to - but the release that came before this one was signed
            // with v2+v3, and an update path should not quietly narrow what a
            // package offers. State both rather than inheriting a default.
            enableV2Signing = true
            enableV3Signing = true
        }
    }

    // Required for resValue(...) in defaultConfig: the update manifest endpoint
    // is injected as a string resource instead of being hardcoded in Kotlin.
    buildFeatures {
        resValues = true
    }

    buildTypes {
        debug {
            // Debug builds ship on their own update channel (see update.json's
            // "debug" block); the suffix keeps them distinguishable on-device.
            versionNameSuffix = "-debug"
        }
        release {
            // Keep ProGuard/R8 disabled: the app calls native JNI symbols and
            // shrinking the Kotlin side has no measurable benefit here, while
            // an over-aggressive shrinker is the most common cause of crashes
            // in apps with lots of JNI bindings.
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            // Only attach the signing config when the keystore actually exists,
            // so contributors without the secret can still run :assembleRelease
            // (it'll produce an unsigned apk in that case).
            val signingCfg = signingConfigs.getByName("release")
            if (signingCfg.storeFile?.exists() == true) {
                signingConfig = signingCfg
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "4.1.2"
        }
    }
    buildFeatures {
        viewBinding = true
    }

    androidResources {
        noCompress.add("gguf")
        noCompress.add("bin")
    }

    packaging {
        jniLibs {
            // SDK builds stage these in src/main/jniLibs, which survives clean.
            if (hexagonSdkRoot == null) {
                excludes.addAll(listOf(
                    "**/libggml-htp-*.so", "**/libggml-hexagon.so",
                    "**/libimagegen.so", "**/libstable-diffusion.so",
                ))
            }
            // The HTP skel is a Qualcomm DSP6 ELF loaded by the DSP at runtime;
            // the NDK strip step must not touch it.
            keepDebugSymbols.add("**/libggml-htp-*.so")
            // FastRPC resolves the skel as a real file on disk (ADSP_LIBRARY_PATH
            // -> nativeLibraryDir). With extractNativeLibs=false the libs only
            // exist inside the APK and the DSP loader fails with
            // AEE_EUNABLETOLOAD (0x80000406). Force extraction.
            useLegacyPackaging = true
        }
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.material)
    implementation(libs.androidx.constraintlayout)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.viewmodel.ktx)
    implementation(libs.androidx.activity.ktx)
    implementation("androidx.coordinatorlayout:coordinatorlayout:1.2.0")
    implementation("androidx.recyclerview:recyclerview:1.3.2")

    // Markdown rendering for AI streaming responses (headings, bold, lists, code, tables, etc.)
    implementation("io.noties.markwon:core:4.6.2")
    implementation("io.noties.markwon:ext-tables:4.6.2")
    implementation("io.noties.markwon:syntax-highlight:4.6.2") {
        // Kotlin already supplies these annotations under the newer artifact.
        exclude(group = "org.jetbrains", module = "annotations-java5")
    }
    annotationProcessor("io.noties:prism4j-bundler:2.0.0")
    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
}

// ---------------------------------------------------------------------------
// Dynamic CPU dispatch: build an additional libggml-cpu.so optimised for
// ARMv8.6-a (i8mm + bf16) and package it alongside the baseline build.
// At runtime the Kotlin CpuFeatures helper detects hardware capabilities
// and pre-loads the best variant before the rest of the native chain.
// ---------------------------------------------------------------------------

fun runCmd(vararg args: String) {
    val proc = ProcessBuilder(*args).inheritIO().start()
    val rc = proc.waitFor()
    if (rc != 0) error("Command failed (rc=$rc): ${args.joinToString(" ")}")
}

val sdkRoot: String = System.getenv("ANDROID_HOME")
    ?: file("../local.properties").takeIf { it.exists() }?.readLines()
        ?.firstOrNull { it.startsWith("sdk.dir=") }?.substringAfter("=")
    ?: error("Cannot locate Android SDK — set ANDROID_HOME or local.properties")

tasks.register("buildGgmlCpu_v86") {
    group = "native"
    description = "Build libggml-cpu optimised for armv8.6-a+i8mm+bf16"

    val destSo = file("src/main/jniLibs/arm64-v8a/libggml-cpu-v86.so")
    inputs.property("flexiblePageSizes", true)
    outputs.file(destSo)

    doLast {
        val cmake = "$sdkRoot/cmake/4.1.2/bin/cmake"
        val toolchain = "$sdkRoot/ndk/27.0.12077973/build/cmake/android.toolchain.cmake"
        val bd = File(project.layout.buildDirectory.asFile.get(), "v86-cmake/arm64-v8a")
        bd.mkdirs()

        val v86Args = mutableListOf(
            cmake,
            "-DCMAKE_TOOLCHAIN_FILE=$toolchain",
            "-DANDROID_ABI=arm64-v8a",
            "-DANDROID_PLATFORM=android-24",
            "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=ON",
            "-DLLAMA_BUILD_COMMON=ON",
            "-DLLAMA_OPENSSL=OFF",
            "-DLLAMA_CURL=OFF",
            "-DLLAMA_BUILD_TOOLS=ON",
            "-DGGML_NATIVE=OFF",
            "-DGGML_LLAMAFILE=ON",
            "-DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16+bf16",
            "-S", file("src/main/cpp").absolutePath,
            "-B", bd.absolutePath,
        )
        if (ccacheExecutable != null) {
            v86Args += "-DGGML_CCACHE=ON"
            v86Args += "-DCMAKE_C_COMPILER_LAUNCHER=$ccacheExecutable"
            v86Args += "-DCMAKE_CXX_COMPILER_LAUNCHER=$ccacheExecutable"
        } else if (ccacheDisabled) {
            v86Args += "-DGGML_CCACHE=OFF"
            v86Args += "-DCMAKE_C_COMPILER_LAUNCHER="
            v86Args += "-DCMAKE_CXX_COMPILER_LAUNCHER="
        } else {
            v86Args += "-DGGML_CCACHE=ON"
            v86Args += "-DCMAKE_C_COMPILER_LAUNCHER="
            v86Args += "-DCMAKE_CXX_COMPILER_LAUNCHER="
        }
        runCmd(*v86Args.toTypedArray())

        runCmd(
            cmake,
            "--build", bd.absolutePath,
            "--target", "ggml-cpu",
            "-j", nativeBuildJobs.toString(),
        )

        val builtSo = fileTree(bd).matching { include("**/libggml-cpu.so") }.singleFile
        destSo.parentFile.mkdirs()
        builtSo.copyTo(destSo, overwrite = true)
        logger.lifecycle("Copied v86 ggml-cpu -> ${destSo.absolutePath} (${destSo.length() / 1024}K)")
    }
}

// ---------------------------------------------------------------------------
// Hexagon DSP skels. The ggml-hexagon CMakeLists declares the HTP skels as
// ExternalProject targets and only installs them via `cmake --install`, which
// the Android Gradle Plugin never runs. So `:app:assemble*` alone produces an
// APK with the host-side libggml-hexagon.so but NO libggml-htp-v*.so, and the
// DSP fails to open a session at load time (AEE_EUNABLETOLOAD 0x80000406).
// Build the skels here and drop them into jniLibs so they ship in the APK.
// Override versions with -PhtpSkels=v79 (comma separated) to trim build time.
// ---------------------------------------------------------------------------

val htpSkels: List<String> =
    (project.findProperty("htpSkels") as String?)?.split(",")?.map { it.trim() }?.filter { it.isNotEmpty() }
        ?: listOf("v73", "v75", "v79", "v81", "v85")

val htpLtoRaw: String? = project.findProperty("htpLto") as String?
val htpLto: String =
    htpLtoRaw?.trim()?.lowercase()?.takeIf { it.isNotEmpty() }
        ?: "full"
require(htpLto in setOf("full", "thin", "off")) {
    "Invalid -PhtpLto='$htpLtoRaw': expected one of full, thin, off"
}

val htpLinkThreads: Int =
    (project.findProperty("htpLinkThreads") as String?)?.trim()?.takeIf { it.isNotEmpty() }?.let { raw ->
        raw.toIntOrNull()?.takeIf { it >= 1 }
            ?: error("Invalid -PhtpLinkThreads='$raw': expected a positive integer")
    } ?: 4

tasks.register("buildHtpSkels") {
    group = "native"
    description = "Build libggml-htp-v*.so DSP skels and stage them in jniLibs"

    val hexagonSdk = hexagonSdkRoot ?: return@register
    val hexagonTools = System.getenv("HEXAGON_TOOLS_ROOT")
        ?: File(hexagonSdk, "tools/HEXAGON_Tools")
            .listFiles { file -> file.isDirectory }
            ?.maxByOrNull { it.name }
            ?.absolutePath
        ?: error("Set HEXAGON_TOOLS_ROOT to the Hexagon tools directory")

    val htpSrc = file("../../../ggml/src/ggml-hexagon/htp").canonicalFile
    val destDir = file("src/main/jniLibs/arm64-v8a")
    val outputsList = htpSkels.map { destDir.resolve("libggml-htp-$it.so") }

    inputs.dir(htpSrc)
    inputs.property("htpSkels", htpSkels)
    inputs.property("htpLto", htpLto)
    inputs.property("htpLinkThreads", htpLinkThreads)
    inputs.property("hexagonSdk", File(hexagonSdk).canonicalPath)
    inputs.property("hexagonTools", File(hexagonTools).canonicalPath)
    outputs.files(outputsList)

    doLast {
        val cmake = "$sdkRoot/cmake/4.1.2/bin/cmake"
        destDir.mkdirs()
        // Only this task's own family is pruned. libggml-htp-img-v*.so belongs
        // to buildImageGen (vendored ggml, different op set) and must survive a
        // -PskipImageGen build, otherwise skipping one build silently strips the
        // text-to-image skels from the next APK.
        val selected = htpSkels.map { "libggml-htp-$it.so" }.toSet()
        destDir.listFiles { file ->
            file.isFile && file.name.startsWith("libggml-htp-") &&
                !file.name.startsWith("libggml-htp-img-") &&
                file.extension == "so" && file.name !in selected
        }?.forEach { stale ->
            stale.delete()
            logger.lifecycle("Removed stale HTP skel ${stale.absolutePath}")
        }
        if (ccacheExecutable != null) {
            logger.lifecycle("buildHtpSkels: using ccache launcher at $ccacheExecutable (set MOBI_NO_CCACHE=1 to disable)")
        }
        for (ver in htpSkels) {
            val bd = File(project.layout.buildDirectory.asFile.get(), "htp-cmake/$ver")
            bd.mkdirs()
            val htpArgs = mutableListOf(
                cmake,
                "-S", htpSrc.absolutePath,
                "-B", bd.absolutePath,
                "-DCMAKE_TOOLCHAIN_FILE=${htpSrc.absolutePath}/cmake-toolchain.cmake",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DDSP_VERSION=$ver",
                "-DHTP_LTO=$htpLto",
                "-DHTP_LINK_THREADS=$htpLinkThreads",
                "-DPREBUILT_LIB_DIR=toolv19_$ver",
                "-DHEXAGON_SDK_ROOT=$hexagonSdk",
                "-DHEXAGON_TOOLS_ROOT=$hexagonTools",
                "-DCMAKE_C_COMPILER_LAUNCHER=${ccacheExecutable ?: ""}",
                "-DCMAKE_CXX_COMPILER_LAUNCHER=${ccacheExecutable ?: ""}",
            )
            runCmd(*htpArgs.toTypedArray())
            runCmd(
                cmake,
                "--build", bd.absolutePath,
                "-j", nativeBuildJobs.toString(),
            )
            val builtSo = fileTree(bd).matching { include("**/libggml-htp-$ver.so") }.singleFile
            val destSo = destDir.resolve("libggml-htp-$ver.so")
            builtSo.copyTo(destSo, overwrite = true)
            logger.lifecycle("Copied $ver HTP skel -> ${destSo.absolutePath} (${destSo.length() / 1024}K)")
        }
    }
}

// ---------------------------------------------------------------------------
// Text-to-image: build the sdcpp-hexagon fork of stable-diffusion.cpp +
// the imagegen JNI wrapper as a self-contained set of shared libraries and
// bundle them into jniLibs.
//
// sdcpp-hexagon vendors its own (patched) ggml WITH the ggml-hexagon backend,
// whose CMake targets collide with the llama.cpp-omni ggml. It is therefore
// built as a separate CMake project (tools/imagegen) producing
// libimagegen.so plus its own libstable-diffusion.so (ggml inside) and the
// libggml-htp-v*.so skels, loaded independently at runtime.
//
// Requires HEXAGON_SDK_ROOT / HEXAGON_TOOLS_ROOT (same as the llama hexagon
// build). The runtime loads the matching image skel for each DSP architecture.
//
// The two ggml trees use different HTP op sets and skel names:
//   libggml-htp-v<arch>.so      <- buildHtpSkels (llama + MoE)
//   libggml-htp-img-v<arch>.so  <- buildImageGen (text-to-image)
//
// -PskipImageGen=1 skips this task (and its vendored ggml build) entirely:
// it is the slowest part of assembleDebug and MoE work does not need it.
// Default is off, i.e. imagegen is built normally.
// ---------------------------------------------------------------------------
val skipImageGen: Boolean =
    (project.findProperty("skipImageGen") as String?)
        ?.lowercase()
        ?.let { it == "1" || it == "true" || it == "yes" || it == "on" }
        ?: false

val buildImageGen = tasks.register("buildImageGen") {
    group = "native"
    description = "Build sdcpp-hexagon + imagegen shared libs for arm64-v8a"

    val destDir = file("src/main/jniLibs/arm64-v8a")
    val repoRoot = file("../../..").absoluteFile
    val srcDir = File(repoRoot, "tools/imagegen")
    val sdSrcDir = File(repoRoot, "vendor/sdcpp-hexagon")
    // imagegen builds its own skels from the vendored ggml; they are staged
    // under libggml-htp-img-v<arch>.so (see the note in doLast).
    val imageGenSkels = listOf("v73", "v75", "v79", "v81", "v85")
    val imageGenTargets = listOf("imagegen") + imageGenSkels.map { "htp-$it" }

    val hexagonSdk = hexagonSdkRoot ?: return@register
    val hexagonTools = System.getenv("HEXAGON_TOOLS_ROOT")
        ?: "$hexagonSdk/tools/HEXAGON_Tools/21.0.04"

    // Incremental: re-run only when the vendored sources, the wrapper or the
    // toolchain identity change. Outputs are this task's own files only --
    // libggml-htp-v*.so (the llama/MoE skels) belong to buildHtpSkels, so they
    // are deliberately not part of this task's output snapshot.
    if (srcDir.isDirectory) inputs.dir(srcDir)
    if (sdSrcDir.isDirectory) inputs.dir(sdSrcDir)
    inputs.property("imageGenTargets", imageGenTargets)
    inputs.property("hexagonSdk", File(hexagonSdk).canonicalPath)
    inputs.property("hexagonTools", File(hexagonTools).canonicalPath)
    inputs.property("ndkToolchain", "$sdkRoot/ndk/27.0.12077973")
    inputs.property("flexiblePageSizes", true)
    outputs.files(
        listOf(destDir.resolve("libimagegen.so"), destDir.resolve("libstable-diffusion.so")) +
            imageGenSkels.map { destDir.resolve("libggml-htp-img-$it.so") }
    )

    onlyIf { !skipImageGen }

    doLast {
        if (!File(sdSrcDir, "CMakeLists.txt").exists()) {
            logger.lifecycle("Skipping buildImageGen: vendor/sdcpp-hexagon not present")
            return@doLast
        }

        val cmake = "$sdkRoot/cmake/4.1.2/bin/cmake"
        val toolchain = "$sdkRoot/ndk/27.0.12077973/build/cmake/android.toolchain.cmake"
        val bd = File(project.layout.buildDirectory.asFile.get(), "imagegen-cmake/arm64-v8a")
        bd.mkdirs()

        runCmd(
            cmake,
            "-S", srcDir.absolutePath,
            "-B", bd.absolutePath,
            "-DCMAKE_TOOLCHAIN_FILE=$toolchain",
            "-DANDROID_ABI=arm64-v8a",
            "-DANDROID_PLATFORM=android-29",
            "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSDCPP_SOURCE_DIR=${sdSrcDir.absolutePath}",
            "-DHEXAGON_SDK_ROOT=$hexagonSdk",
            "-DHEXAGON_TOOLS_ROOT=$hexagonTools",
            // SDK 6.7's hexagon_fun.cmake breaks on an empty PREBUILT_LIB_DIR;
            // any non-empty value works for the top-level configure, the skels
            // set their own per-DSP value.
            "-DPREBUILT_LIB_DIR=toolv19_v79",
        )
        // Single-job build: stable-diffusion.cpp translation units are very
        // memory-heavy (each clang peak ~0.8-1.5 GiB) and OOM a 16 GiB host
        // when several run at once. Override with IMAGEGEN_JOBS if desired.
        val jobs = System.getenv("IMAGEGEN_JOBS") ?: "1"
        runCmd(cmake, "--build", bd.absolutePath, "--target", *imageGenTargets.toTypedArray(), "-j", jobs)

        destDir.mkdirs()
        val soNames = listOf("libimagegen.so", "libstable-diffusion.so")
        for (name in soNames) {
            val f = fileTree(bd).matching { include("**/$name") }.files.firstOrNull()
                ?: error("buildImageGen: missing $name under ${bd.absolutePath}")
            f.copyTo(File(destDir, name), overwrite = true)
            logger.lifecycle("Copied $name -> ${File(destDir, name).absolutePath}")
        }
        // imagegen ships its OWN skels under a distinct name. vendor/sdcpp-hexagon
        // carries a separate (older) ggml tree whose HTP op set differs from ours
        // (conv2dhmx / group-norm / rope-apply vs conv2d / dsv4-hc / glu /
        // top-k-mask), and its ggml-hexagon.cpp is patched to load
        // libggml-htp-img-v<arch>.so. The llama/MoE backend keeps loading
        // libggml-htp-v<arch>.so, which buildHtpSkels stages from our ggml.
        for (name in imageGenSkels) {
            val f = fileTree(bd).matching { include("**/ggml-hexagon/libggml-htp-$name.so") }.files.firstOrNull()
                ?: error("buildImageGen: missing skel libggml-htp-$name.so under ${bd.absolutePath}")
            f.copyTo(File(destDir, "libggml-htp-img-$name.so"), overwrite = true)
            logger.lifecycle("Copied imagegen skel libggml-htp-img-$name.so (${f.length() / 1024}K)")
        }
    }
}

// Both GGML CPU backends need OpenMP even when image generation is skipped.
val stageOpenMP = tasks.register("stageOpenMP") {
    group = "native"
    val prebuilt = file("$sdkRoot/ndk/${android.ndkVersion}/toolchains/llvm/prebuilt")
    val runtime = fileTree(prebuilt) { include("*/lib/clang/*/lib/linux/aarch64/libomp.so") }
    val destSo = file("src/main/jniLibs/arm64-v8a/libomp.so")
    inputs.files(runtime)
    outputs.file(destSo)

    doLast {
        val srcSo = runtime.files.singleOrNull()
            ?: error("Expected one arm64 libomp.so under $prebuilt, found ${runtime.files}")
        destSo.parentFile.mkdirs()
        srcSo.copyTo(destSo, overwrite = true)
    }
}

afterEvaluate {
    listOf("Debug", "Release").forEach { buildType ->
        tasks.findByName("merge${buildType}JniLibFolders")?.dependsOn("buildGgmlCpu_v86")
        tasks.findByName("merge${buildType}JniLibFolders")?.dependsOn("buildHtpSkels")
        tasks.findByName("merge${buildType}JniLibFolders")?.dependsOn(buildImageGen, stageOpenMP)
    }
}
