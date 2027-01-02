import java.io.RandomAccessFile
import java.nio.channels.FileChannel
import java.nio.file.StandardOpenOption
import java.security.MessageDigest

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

private val MOBI_NDK_VERSION = "27.0.12077973"
private val MOBI_CMAKE_VERSION = "4.1.2"
private val MOBI_HEXAGON_TOOLS_RELATIVE = "tools/HEXAGON_Tools"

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

// Resolve once for app CMake, both DSP builds and their cache keys.
private val hexagonToolsRoot: String? = hexagonSdkRoot?.let { sdk ->
    System.getenv("HEXAGON_TOOLS_ROOT")?.trim()?.takeIf { it.isNotEmpty() }
        ?: File(sdk, MOBI_HEXAGON_TOOLS_RELATIVE)
            .listFiles { dir -> dir.isDirectory }
            ?.maxByOrNull { it.name }
            ?.absolutePath
        ?: error("Set HEXAGON_TOOLS_ROOT to the Hexagon tools directory")
}

// Resolve short Git commit SHA for crash-report provenance headers (strictly
// hex or "unknown"; safe when building outside a git checkout).
val buildGitCommit: String = run {
    val override = (project.findProperty("buildGitCommit") as String?)?.trim()?.lowercase()
    val raw = if (!override.isNullOrEmpty()) {
        override
    } else {
        runCatching {
            val repoDir = rootProject.projectDir.parentFile?.parentFile ?: projectDir
            val proc = ProcessBuilder("git", "rev-parse", "--short=12", "HEAD")
                .directory(repoDir)
                .redirectErrorStream(true)
                .start()
            val out = proc.inputStream.bufferedReader().readText().trim().lowercase()
            if (proc.waitFor() == 0) out else ""
        }.getOrDefault("")
    }
    if (Regex("^[0-9a-f]{7,40}$").matches(raw)) raw.take(12) else "unknown"
}

// Optional pinned official APK signing certificate SHA-256 short prefix (16 lowercase hex).
val officialSigningCertSha256Short: String = run {
    val raw = (project.findProperty("officialSigningCertSha256") as String?)
        ?.trim()
        ?.lowercase()
        ?.replace(":", "")
        .orEmpty()
    if (Regex("^[0-9a-f]{16,64}$").matches(raw)) raw.take(16) else ""
}

android {
    namespace = "com.mobiinfer.demo"
    compileSdk {
        version = release(36) {
            minorApiLevel = 1
        }
    }
    ndkVersion = MOBI_NDK_VERSION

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
        versionCode = 38
        versionName = "0.5.17-preview.1"

        // Where UpdateChecker looks for the update manifest. Kept out of the
        // Kotlin source so the endpoint can move without editing code:
        //   ./gradlew assembleRelease -PupdateManifestUrl=https://example/update.json
        resValue(
            "string",
            "update_manifest_url",
            providers.gradleProperty("updateManifestUrl")
                .getOrElse("https://mobiinfer.yiguzhaojin.cn/update.json"),
        )
        buildConfigField("String", "GIT_COMMIT", "\"$buildGitCommit\"")
        buildConfigField(
            "String",
            "OFFICIAL_SIGNING_CERT_SHA256_SHORT",
            "\"$officialSigningCertSha256Short\"",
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
                    val hexagonTools = checkNotNull(hexagonToolsRoot)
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
                        File("$root/ndk/$MOBI_NDK_VERSION/toolchains/llvm/prebuilt")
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

    // Required for resValue(...) and buildConfigField(...) in defaultConfig:
    // the update manifest endpoint and build provenance are injected at build
    // time instead of being hardcoded in Kotlin.
    buildFeatures {
        resValues = true
        buildConfig = true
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
            version = MOBI_CMAKE_VERSION
        }
    }
    buildFeatures {
        viewBinding = true
        compose = true
    }

    sourceSets {
        getByName("main") {
            // Package from a staged directory managed by prepareJniLibs so a
            // -PskipImageGen=1 build never picks up stale imagegen artifacts
            // left in src/main/jniLibs/arm64-v8a by an earlier run.
            jniLibs.directories.clear()
            jniLibs.directories.add(layout.buildDirectory.dir("generated-jniLibs").get().asFile.absolutePath)
        }
    }

    androidResources {
        noCompress.add("gguf")
        noCompress.add("bin")
        // Retain regional & script Chinese qualifiers so AndroidX/Material
        // dependencies keep their Simplified/Traditional Chinese translations
        // and Traditional Chinese (zh-TW/zh-HK/zh-Hant) resolves natively.
        localeFilters += listOf("en", "zh", "zh-rCN", "zh-rTW", "zh-rHK", "b+zh+Hans", "b+zh+Hant", "de")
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
            // These ELF programs launch in a child process. Keep the loader layout intact.
            keepDebugSymbols.addAll(listOf("**/libmobishell.so", "**/libmobilinux-*.so"))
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
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.foundation)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.graphics.shapes)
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
    implementation("com.squareup.okhttp3:okhttp:4.12.0")

    testImplementation(libs.junit)
    testImplementation("org.json:json:20240303")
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

abstract class PrepareLinuxShell : Exec() {
    @get:OutputDirectory abstract val shellAssets: DirectoryProperty
    @get:OutputDirectory abstract val shellLibraries: DirectoryProperty
}

// Separate tasks give AGP distinct output paths. The full image is a test fixture only.
abstract class StageLinuxShellTestImage : Exec() {
    @get:OutputDirectory abstract val testAssets: DirectoryProperty
}

// Let AGP supply the per-variant output paths and wire up all consumers,
// including the lint model. The Gradle user cache only stores verified inputs.
androidComponents.onVariants { variant ->
    val buildShell = tasks.register<PrepareLinuxShell>("prepare${variant.name.replaceFirstChar { it.uppercase() }}LinuxShell") {
        group = "native"
        description = "Build arm64 PRoot and index the optional Alpine image"
        val dir = rootProject.file("tools/linux-shell")
        val cache = gradle.gradleUserHomeDir.resolve("caches/mobi-linux-shell")
        inputs.files(dir.resolve("prepare.py"), dir.resolve("dependencies.py"), dir.resolve("replace.h"), dir.resolve("launch.c"))
        inputs.property("ndkVersion", MOBI_NDK_VERSION)
        commandLine(
            "python3", dir.resolve("prepare.py"),
            "--ndk", "$sdkRoot/ndk/$MOBI_NDK_VERSION", "--cache", cache,
        )
        if (gradle.startParameter.isOffline) args("--offline")
        doFirst {
            args("--assets", shellAssets.get().asFile, "--libs", shellLibraries.get().asFile)
        }
    }
    variant.sources.assets?.addGeneratedSourceDirectory(buildShell, PrepareLinuxShell::shellAssets)
    variant.sources.jniLibs?.addGeneratedSourceDirectory(buildShell, PrepareLinuxShell::shellLibraries)
    variant.androidTest?.sources?.assets?.let { assets ->
        val fixture = tasks.register<StageLinuxShellTestImage>("stage${variant.name.replaceFirstChar { it.uppercase() }}LinuxShellTestImage") {
            val dir = rootProject.file("tools/linux-shell")
            val cache = gradle.gradleUserHomeDir.resolve("caches/mobi-linux-shell")
            inputs.files(dir.resolve("prepare.py"), dir.resolve("dependencies.py"))
            commandLine("python3", dir.resolve("prepare.py"), "--cache", cache)
            if (gradle.startParameter.isOffline) args("--offline")
            doFirst { args("--test-assets", testAssets.get().asFile) }
        }
        assets.addGeneratedSourceDirectory(fixture, StageLinuxShellTestImage::testAssets)
    }
}

val v86StagedSo: File =
    layout.buildDirectory.file("generated-v86-jniLibs/arm64-v8a/libggml-cpu-v86.so").get().asFile

tasks.register("buildGgmlCpu_v86") {
    group = "native"
    description = "Build libggml-cpu optimised for armv8.6-a+i8mm+bf16"

    val repoRootDir = file("../../..")
    val destSo = v86StagedSo
    inputs.property("flexiblePageSizes", true)
    inputs.property("ndkVersion", android.ndkVersion)
    inputs.property("kleidiaiSrc", System.getenv("KLEIDIAI_SRC") ?: "")
    inputs.file(File(repoRootDir, "CMakeLists.txt"))
    inputs.file(File(repoRootDir, "cmake/reproducible-paths.cmake"))
    inputs.file(file("src/main/cpp/CMakeLists.txt"))
    inputs.files(fileTree(File(repoRootDir, "ggml")) {
        include("CMakeLists.txt", "cmake/**", "include/**", "src/**")
    })
    outputs.file(destSo)

    doLast {
        val cmake = "$sdkRoot/cmake/$MOBI_CMAKE_VERSION/bin/cmake"
        val toolchain = "$sdkRoot/ndk/$MOBI_NDK_VERSION/build/cmake/android.toolchain.cmake"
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
        // Offline/CI escape hatch: reuse a pre-populated KleidiAI checkout
        // instead of letting FetchContent hit the network.
        System.getenv("KLEIDIAI_SRC")?.takeIf { it.isNotBlank() }?.let {
            v86Args += "-DFETCHCONTENT_SOURCE_DIR_KLEIDIAI_DOWNLOAD=$it"
        }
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
    val hexagonTools = checkNotNull(hexagonToolsRoot)

    val htpSrc = file("../../../ggml/src/ggml-hexagon/htp").canonicalFile
    val destDir = file("src/main/jniLibs/arm64-v8a")
    val outputsList = htpSkels.map { destDir.resolve("libggml-htp-$it.so") }

    inputs.dir(htpSrc)
    inputs.files(
        file("../../../cmake/reproducible-paths.cmake"),
        file("../../../cmake/hexagon-reproducible.cmake"),
        file("../../../cmake/hexagon-relative-source.py"),
    )
    inputs.property("htpSkels", htpSkels)
    inputs.property("htpLto", htpLto)
    inputs.property("htpLinkThreads", htpLinkThreads)
    inputs.property("hexagonSdk", File(hexagonSdk).canonicalPath)
    inputs.property("hexagonTools", File(hexagonTools).canonicalPath)
    outputs.files(outputsList)

    doLast {
        val cmake = "$sdkRoot/cmake/$MOBI_CMAKE_VERSION/bin/cmake"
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
// Text-to-image: prepare upstream stable-diffusion.cpp (submodule) +
// patches/sdcpp into an isolated source copy, build libimagegen.so,
// libstable-diffusion.so, and libggml-htp-img-v*.so atomically into a
// content-keyed staging directory, then assemble jniLibs via prepareJniLibs.
//
// The two ggml trees use different HTP op sets and skel names:
//   libggml-htp-v<arch>.so      <- buildHtpSkels (llama + MoE)
//   libggml-htp-img-v<arch>.so  <- buildImageGen (text-to-image)
//
// -PskipImageGen=1 skips compiling imagegen. For Debug builds: if a matching
// complete bundle already exists for the current build key it is reused;
// otherwise imagegen libs are omitted cleanly (no stale artifacts packaged).
// Release builds fail if imagegen is skipped without an explicit opt-in or
// matching bundle.
// ---------------------------------------------------------------------------
val skipImageGen: Boolean =
    (project.findProperty("skipImageGen") as String?)
        ?.lowercase()
        ?.let { it == "1" || it == "true" || it == "yes" || it == "on" }
        ?: false

val imageGenRepoRoot = file("../../..").absoluteFile
val imageGenSrcDir = File(imageGenRepoRoot, "tools/imagegen")
val imageGenJniFile = file("src/main/cpp/image_jni.cpp")
val imageGenEnvGuardFile = file("src/main/cpp/android_env_guard.h")
val imageGenPropRegistryFile = file("src/main/cpp/android_prop_registry.h")
val imageGenJniUtf8File = file("src/main/cpp/jni_utf8.h")
val imageGenVideoGuardFile = file("src/main/cpp/image_video_guard.h")
val imageGenRamTierFile = File(imageGenRepoRoot, "common/ram_tier.h")
val imageGenReproducibleInputs = listOf(
    "reproducible-paths.cmake",
    "hexagon-reproducible.cmake",
    "hexagon-relative-source.py",
).map { File(imageGenRepoRoot, "cmake/$it") }
val imageGenLockFile = File(imageGenRepoRoot, "patches/sdcpp/source.lock")
val imageGenPatchesDir = File(imageGenRepoRoot, "patches/sdcpp")
val imageGenSourceCacheRoot = File(project.layout.buildDirectory.asFile.get(), "imagegen-source")
val imageGenSkels: List<String> =
    (project.findProperty("imageGenSkels") as String?)?.split(",")?.map { it.trim() }?.filter { it.isNotEmpty() }
        ?: listOf("v73", "v75", "v79", "v81", "v85")
// Guarded at runtime by CpuFeatures.imageGenCpuUnsupportedReason() and native
// imagegen_check_cpu_support() (getauxval AT_HWCAP) before sdcpp/ggml-cpu runs.
val imageGenCpuArmArch = "armv8.2-a+dotprod+fp16"
val imageGenLibNames = listOf("libimagegen.so", "libstable-diffusion.so") +
    imageGenSkels.map { "libggml-htp-img-$it.so" }

val imageGenBuildKey: String = run {
    val digest = MessageDigest.getInstance("SHA-256")
    fun feed(label: String, value: String) {
        digest.update("$label=$value\n".toByteArray(Charsets.UTF_8))
    }
    fun feedFile(label: String, file: File) {
        feed(label, if (file.isFile) MessageDigest.getInstance("SHA-256")
            .digest(file.readBytes()).joinToString("") { b -> "%02x".format(b) } else "MISSING")
    }
    feed("abi", "arm64-v8a")
    feed("platform", "android-29")
    feed("flexiblePageSizes", "true")
    feed("ndk", MOBI_NDK_VERSION)
    feed("cmake", MOBI_CMAKE_VERSION)
    feed("cpuArmArch", imageGenCpuArmArch)
    feed("llamafile", "ON")
    feed("skels", imageGenSkels.joinToString(","))
    feed("hexagonSdk", hexagonSdkRoot?.let { runCatching { File(it).canonicalPath }.getOrNull() ?: it } ?: "UNSET")
    feed("hexagonTools", hexagonToolsRoot?.let { runCatching { File(it).canonicalPath }.getOrNull() ?: it } ?: "UNSET")
    feedFile("source.lock", imageGenLockFile)
    if (imageGenPatchesDir.isDirectory) {
        imageGenPatchesDir.walkTopDown()
            .onEnter { dir -> dir == imageGenPatchesDir || !dir.name.startsWith(".") }
            .filter { f -> f.isFile && !f.name.startsWith(".") }
            .sortedBy { it.relativeTo(imageGenPatchesDir).invariantSeparatorsPath }
            .forEach { f ->
                val rel = f.relativeTo(imageGenPatchesDir).invariantSeparatorsPath
                feedFile("sdcpp:$rel", f)
            }
    }
    if (imageGenSrcDir.isDirectory) {
        imageGenSrcDir.listFiles { f -> f.isFile && (f.name.endsWith(".h") || f.name.endsWith(".cpp") || f.name == "CMakeLists.txt" || f.name == "prepare-sdcpp") }
            ?.sortedBy { it.name }
            ?.forEach { feedFile("wrapper:${it.name}", it) }
    }
    feedFile("image_jni.cpp", imageGenJniFile)
    feedFile("android_env_guard.h", imageGenEnvGuardFile)
    feedFile("android_prop_registry.h", imageGenPropRegistryFile)
    feedFile("jni_utf8.h", imageGenJniUtf8File)
    feedFile("image_video_guard.h", imageGenVideoGuardFile)
    feedFile("common/ram_tier.h", imageGenRamTierFile)
    imageGenReproducibleInputs.forEach { feedFile("cmake:${it.name}", it) }
    digest.digest().joinToString("") { b -> "%02x".format(b) }.take(16)
}

val imageGenStagedDir = File(project.layout.buildDirectory.asFile.get(), "imagegen-libs/$imageGenBuildKey/arm64-v8a")
val imageGenStagedReady = imageGenStagedDir.resolve("READY")
val imageGenSourcePtr = File(imageGenSourceCacheRoot, "CURRENT_SOURCE_DIR.$imageGenBuildKey")
val imageGenPublishLockFile = File(imageGenStagedDir.parentFile, ".publish.lock")
val sha256HexRegex = Regex("^[0-9a-f]{64}$")

fun sha256Hex(file: File): String {
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { inp ->
        val buf = ByteArray(1 shl 20)
        while (true) {
            val n = inp.read(buf)
            if (n <= 0) break
            digest.update(buf, 0, n)
        }
    }
    return digest.digest().joinToString("") { b -> "%02x".format(b) }
}

fun runCmdCapture(vararg args: String): Triple<Int, String, String> {
    val proc = ProcessBuilder(*args).redirectErrorStream(false).start()
    val stdoutBuf = StringBuilder()
    val stderrBuf = StringBuilder()
    val stdoutThread = Thread {
        proc.inputStream.bufferedReader(Charsets.UTF_8).use { reader ->
            stdoutBuf.append(reader.readText())
        }
    }.apply { isDaemon = true; start() }
    val stderrThread = Thread {
        proc.errorStream.bufferedReader(Charsets.UTF_8).use { reader ->
            stderrBuf.append(reader.readText())
        }
    }.apply { isDaemon = true; start() }
    val rc = proc.waitFor()
    stdoutThread.join()
    stderrThread.join()
    return Triple(rc, stdoutBuf.toString().trim(), stderrBuf.toString().trim())
}

fun parseReadyManifest(readyFile: File): Map<String, String>? {
    if (!readyFile.isFile) return null
    val result = LinkedHashMap<String, String>()
    for (rawLine in readyFile.readLines(Charsets.UTF_8)) {
        val line = rawLine.trim()
        if (line.isEmpty()) continue
        val eq = line.indexOf('=')
        if (eq <= 0) return null
        val key = line.substring(0, eq).trim()
        val value = line.substring(eq + 1).trim()
        if (key.isEmpty() || value.isEmpty() || result.containsKey(key)) return null
        result[key] = value
    }
    return result
}

fun readElf32Soname(file: File): String? {
    if (!file.isFile || file.length() < 52L) return null
    return RandomAccessFile(file, "r").use { raf ->
        val fileLen = raf.length()
        val ehdr = ByteArray(52)
        if (raf.read(ehdr) != 52) return@use null
        if (ehdr[0] != 0x7f.toByte() || ehdr[1] != 'E'.code.toByte() || ehdr[2] != 'L'.code.toByte() || ehdr[3] != 'F'.code.toByte()) {
            return@use null
        }
        // Require ELF32 (EI_CLASS = 1) little-endian (EI_DATA = 1)
        if (ehdr[4].toInt() != 1 || ehdr[5].toInt() != 1) return@use null

        fun u16(buf: ByteArray, off: Int): Int =
            (buf[off].toInt() and 0xff) or ((buf[off + 1].toInt() and 0xff) shl 8)
        fun u32(buf: ByteArray, off: Int): Long =
            (buf[off].toLong() and 0xffL) or
                ((buf[off + 1].toLong() and 0xffL) shl 8) or
                ((buf[off + 2].toLong() and 0xffL) shl 16) or
                ((buf[off + 3].toLong() and 0xffL) shl 24)

        val shoff = u32(ehdr, 32)
        val shentsize = u16(ehdr, 46)
        val shnum = u16(ehdr, 48)
        if (shoff <= 0L || shentsize < 40 || shnum <= 0) return@use null
        if (shoff + shentsize.toLong() * shnum.toLong() > fileLen) return@use null

        val shdr = ByteArray(shentsize)
        var dynOff = -1L
        var dynSize = -1L
        var dynLink = -1
        for (i in 0 until shnum) {
            raf.seek(shoff + i.toLong() * shentsize.toLong())
            if (raf.read(shdr) != shentsize) return@use null
            if (u32(shdr, 4) == 6L /* SHT_DYNAMIC */) {
                dynOff = u32(shdr, 16)
                dynSize = u32(shdr, 20)
                dynLink = u32(shdr, 24).toInt()
                break
            }
        }
        if (dynOff < 0L || dynSize < 8L || dynSize > 16L * 1024L * 1024L || dynOff + dynSize > fileLen) return@use null
        if (dynLink < 0 || dynLink >= shnum) return@use null

        raf.seek(shoff + dynLink.toLong() * shentsize.toLong())
        if (raf.read(shdr) != shentsize) return@use null
        if (u32(shdr, 4) != 3L /* SHT_STRTAB */) return@use null
        val strOff = u32(shdr, 16)
        val strSize = u32(shdr, 20)
        if (strOff < 0L || strSize <= 0L || strOff + strSize > fileLen) return@use null

        val dynBytes = ByteArray(dynSize.toInt())
        raf.seek(dynOff)
        raf.readFully(dynBytes)
        var sonameOffset = -1L
        var pos = 0
        while (pos + 8 <= dynBytes.size) {
            val tag = u32(dynBytes, pos)
            val value = u32(dynBytes, pos + 4)
            if (tag == 0L /* DT_NULL */) break
            if (tag == 14L /* DT_SONAME */) {
                sonameOffset = value
                break
            }
            pos += 8
        }
        if (sonameOffset < 0L || sonameOffset >= strSize) return@use null

        val maxLen = minOf(256L, strSize - sonameOffset).toInt()
        val strBuf = ByteArray(maxLen)
        raf.seek(strOff + sonameOffset)
        raf.readFully(strBuf)
        val nulIdx = strBuf.indexOf(0.toByte())
        if (nulIdx <= 0) return@use null
        String(strBuf, 0, nulIdx, Charsets.UTF_8)
    }
}

fun isValidImageGenBundle(dir: File, expectedBuildKey: String = imageGenBuildKey): Boolean {
    if (!dir.isDirectory) return false
    val ready = parseReadyManifest(dir.resolve("READY")) ?: return false
    if (ready["build_key"] != expectedBuildKey) return false

    val expectedNames = imageGenLibNames.toSet()
    val recordedLibKeys = ready.keys.filter { it != "build_key" && it != "sdcpp_source_dir" }.toSet()
    if (recordedLibKeys != expectedNames) return false

    val actualSoNames = dir.listFiles { f -> f.isFile && f.extension == "so" }
        ?.map { it.name }
        ?.toSet()
        ?: return false
    if (actualSoNames != expectedNames) return false

    return imageGenLibNames.all { name ->
        val f = dir.resolve(name)
        if (!f.isFile || f.length() < 64L) return@all false
        val expectedSha = ready[name] ?: return@all false
        if (!sha256HexRegex.matches(expectedSha)) return@all false

        val hdr = f.inputStream().use { inp ->
            val buf = ByteArray(20)
            if (inp.read(buf) < 20) null else buf
        } ?: return@all false
        if (hdr[0] != 0x7f.toByte() || hdr[1] != 'E'.code.toByte() || hdr[2] != 'L'.code.toByte() || hdr[3] != 'F'.code.toByte()) {
            return@all false
        }
        val machine = if (hdr[5].toInt() == 1) {
            (hdr[18].toInt() and 0xff) or ((hdr[19].toInt() and 0xff) shl 8)
        } else {
            ((hdr[18].toInt() and 0xff) shl 8) or (hdr[19].toInt() and 0xff)
        }
        val expectedMachine = if (name.startsWith("libggml-htp-img-")) 164 /* EM_QDSP6 */ else 183 /* EM_AARCH64 */
        if (machine != expectedMachine) return@all false
        if (name.startsWith("libggml-htp-img-") && readElf32Soname(f) != name) {
            return@all false
        }

        sha256Hex(f) == expectedSha
    }
}

val prepareSdCpp = tasks.register("prepareSdCpp") {
    group = "native"
    description = "Replay patches/sdcpp onto pinned stable-diffusion.cpp submodule in an isolated copy"

    val prepareScript = File(imageGenSrcDir, "prepare-sdcpp")
    inputs.file(prepareScript)
    inputs.file(imageGenLockFile)
    inputs.property("imageGenBuildKey", imageGenBuildKey)
    if (imageGenPatchesDir.isDirectory) inputs.dir(imageGenPatchesDir)
    outputs.file(imageGenSourcePtr)
    // Always re-run prepare-sdcpp so its fast tree-hash verification catches
    // any out-of-band modification of the cached source directory.
    outputs.upToDateWhen { false }

    onlyIf { !skipImageGen && hexagonSdkRoot != null }

    doLast {
        val (rc, stdout, stderr) = runCmdCapture(
            "python3",
            prepareScript.absolutePath,
            "--repo-root", imageGenRepoRoot.absolutePath,
            "--lock", imageGenLockFile.absolutePath,
            "--out-dir", imageGenSourceCacheRoot.absolutePath,
            "--format", "path",
        )
        if (rc != 0) {
            error("prepareSdCpp failed (exit $rc):\n$stderr")
        }
        if (stdout.isEmpty() || !File(stdout, "CMakeLists.txt").isFile) {
            error("prepareSdCpp returned invalid source dir: '$stdout'")
        }
        check(imageGenSourceCacheRoot.mkdirs() || imageGenSourceCacheRoot.isDirectory) {
            "prepareSdCpp: failed to create cache root ${imageGenSourceCacheRoot.absolutePath}"
        }
        val tmpPtr = File(imageGenSourceCacheRoot, ".${imageGenSourcePtr.name}.tmp.${ProcessHandle.current().pid()}")
        try {
            tmpPtr.writeText("$stdout\n", Charsets.UTF_8)
            check(tmpPtr.renameTo(imageGenSourcePtr)) {
                "prepareSdCpp: failed to atomically update ${imageGenSourcePtr.absolutePath}"
            }
        } finally {
            if (tmpPtr.exists()) tmpPtr.delete()
        }
        logger.lifecycle("prepareSdCpp: using verified source tree at $stdout")
    }
}

val buildImageGen = tasks.register("buildImageGen") {
    group = "native"
    description = "Build patched stable-diffusion.cpp + imagegen shared libs for arm64-v8a"
    dependsOn(prepareSdCpp)

    val imageGenTargets = listOf("imagegen") + imageGenSkels.map { "htp-$it" }
    inputs.property("imageGenBuildKey", imageGenBuildKey)
    inputs.property("imageGenTargets", imageGenTargets)
    inputs.property("ndkToolchain", "$sdkRoot/ndk/$MOBI_NDK_VERSION")
    inputs.property("flexiblePageSizes", true)
    if (imageGenSrcDir.isDirectory) inputs.dir(imageGenSrcDir)
    if (imageGenJniFile.isFile) inputs.file(imageGenJniFile)
    if (imageGenEnvGuardFile.isFile) inputs.file(imageGenEnvGuardFile)
    if (imageGenJniUtf8File.isFile) inputs.file(imageGenJniUtf8File)
    if (imageGenVideoGuardFile.isFile) inputs.file(imageGenVideoGuardFile)
    inputs.file(imageGenRamTierFile)
    inputs.files(imageGenReproducibleInputs)
    inputs.file(imageGenLockFile)
    if (imageGenPatchesDir.isDirectory) inputs.dir(imageGenPatchesDir)
    outputs.file(imageGenStagedReady)
    outputs.files(imageGenLibNames.map { imageGenStagedDir.resolve(it) })

    onlyIf { !skipImageGen && hexagonSdkRoot != null }

    doLast {
        val parentDir = imageGenStagedDir.parentFile
        check(parentDir.mkdirs() || parentDir.isDirectory) {
            "buildImageGen: failed to create staging parent dir ${parentDir.absolutePath}"
        }
        FileChannel.open(
            imageGenPublishLockFile.toPath(),
            StandardOpenOption.CREATE,
            StandardOpenOption.WRITE,
        ).use { channel ->
            channel.lock().use {
                if (isValidImageGenBundle(imageGenStagedDir)) {
                    logger.lifecycle("buildImageGen: reusing verified bundle at ${imageGenStagedDir.absolutePath}")
                    return@doLast
                }
                if (!imageGenSourcePtr.isFile) {
                    error("buildImageGen: prepareSdCpp did not produce ${imageGenSourcePtr.absolutePath}")
                }
                val sdSrcDir = File(imageGenSourcePtr.readText(Charsets.UTF_8).trim())
                if (!File(sdSrcDir, "CMakeLists.txt").isFile || !File(sdSrcDir, "ggml/CMakeLists.txt").isFile) {
                    error("buildImageGen: invalid prepared stable-diffusion.cpp source dir: ${sdSrcDir.absolutePath}")
                }

                val hexagonSdk = hexagonSdkRoot
                    ?: error("Set HEXAGON_SDK_ROOT to the Hexagon SDK installation directory")
                val hexagonTools = checkNotNull(hexagonToolsRoot)

                val cmake = "$sdkRoot/cmake/$MOBI_CMAKE_VERSION/bin/cmake"
                val toolchain = "$sdkRoot/ndk/$MOBI_NDK_VERSION/build/cmake/android.toolchain.cmake"
                val bd = File(project.layout.buildDirectory.asFile.get(), "imagegen-cmake/$imageGenBuildKey/arm64-v8a")
                check(bd.mkdirs() || bd.isDirectory) {
                    "buildImageGen: failed to create build dir ${bd.absolutePath}"
                }

                val imageGenArgs = mutableListOf(
                    cmake,
                    "-S", imageGenSrcDir.absolutePath,
                    "-B", bd.absolutePath,
                    "-DCMAKE_TOOLCHAIN_FILE=$toolchain",
                    "-DANDROID_ABI=arm64-v8a",
                    "-DANDROID_PLATFORM=android-29",
                    "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DGGML_NATIVE=OFF",
                    "-DGGML_LLAMAFILE=ON",
                    "-DGGML_CPU_ARM_ARCH=$imageGenCpuArmArch",
                    "-DSDCPP_SOURCE_DIR=${sdSrcDir.absolutePath}",
                    "-DHEXAGON_SDK_ROOT=$hexagonSdk",
                    "-DHEXAGON_TOOLS_ROOT=$hexagonTools",
                    "-DPREBUILT_LIB_DIR=toolv19_v79",
                )
                if (ccacheExecutable != null) {
                    imageGenArgs += "-DGGML_CCACHE=ON"
                    imageGenArgs += "-DCMAKE_C_COMPILER_LAUNCHER=$ccacheExecutable"
                    imageGenArgs += "-DCMAKE_CXX_COMPILER_LAUNCHER=$ccacheExecutable"
                } else if (ccacheDisabled) {
                    imageGenArgs += "-DGGML_CCACHE=OFF"
                    imageGenArgs += "-DCMAKE_C_COMPILER_LAUNCHER="
                    imageGenArgs += "-DCMAKE_CXX_COMPILER_LAUNCHER="
                }
                runCmd(*imageGenArgs.toTypedArray())
                val jobs = System.getenv("IMAGEGEN_JOBS") ?: "1"
                runCmd(cmake, "--build", bd.absolutePath, "--target", *imageGenTargets.toTypedArray(), "-j", jobs)

                // Stage into a sibling temp directory, verify all 7 ELFs + SHA-256, then publish under lock.
                val tmpDir = File(parentDir, ".tmp-arm64-v8a-${ProcessHandle.current().pid()}")
                if (tmpDir.exists()) {
                    check(tmpDir.deleteRecursively()) {
                        "buildImageGen: failed to clear temp staging dir ${tmpDir.absolutePath}"
                    }
                }
                check(tmpDir.mkdirs() || tmpDir.isDirectory) {
                    "buildImageGen: failed to create temp staging dir ${tmpDir.absolutePath}"
                }
                try {
                    val manifestLines = mutableListOf("build_key=$imageGenBuildKey", "sdcpp_source_dir=${sdSrcDir.absolutePath}")
                    val soNames = listOf("libimagegen.so", "libstable-diffusion.so")
                    for (name in soNames) {
                        val matches = fileTree(bd).matching { include("**/$name") }.files
                        val f = matches.singleOrNull()
                            ?: error("buildImageGen: expected single $name under ${bd.absolutePath}, found ${matches.size}")
                        val dst = File(tmpDir, name)
                        f.copyTo(dst, overwrite = true)
                        manifestLines += "$name=${sha256Hex(dst)}"
                    }
                    for (ver in imageGenSkels) {
                        val outName = "libggml-htp-img-$ver.so"
                        val matches = fileTree(bd).matching { include("**/ggml-hexagon/$outName") }.files
                        val f = matches.singleOrNull()
                            ?: error("buildImageGen: expected single $outName under ${bd.absolutePath}, found ${matches.size}")
                        val dst = File(tmpDir, outName)
                        f.copyTo(dst, overwrite = true)
                        val actualSoname = readElf32Soname(dst)
                        check(actualSoname == outName) {
                            "buildImageGen: $outName has mismatched DT_SONAME=$actualSoname (expected $outName)"
                        }
                        manifestLines += "$outName=${sha256Hex(dst)}"
                    }
                    File(tmpDir, "READY").writeText(manifestLines.joinToString("\n") + "\n", Charsets.UTF_8)
                    if (!isValidImageGenBundle(tmpDir)) {
                        error("buildImageGen: staged bundle failed ELF/SHA-256/completeness validation at ${tmpDir.absolutePath}")
                    }
                    val backupDir = File(parentDir, ".stale-arm64-v8a-${ProcessHandle.current().pid()}")
                    if (backupDir.exists()) {
                        check(backupDir.deleteRecursively()) {
                            "buildImageGen: failed to clear stale backup dir ${backupDir.absolutePath}"
                        }
                    }
                    if (imageGenStagedDir.exists()) {
                        check(imageGenStagedDir.renameTo(backupDir)) {
                            "buildImageGen: failed to move stale bundle aside: ${imageGenStagedDir.absolutePath}"
                        }
                    }
                    if (!tmpDir.renameTo(imageGenStagedDir)) {
                        if (backupDir.exists() && !imageGenStagedDir.exists()) {
                            backupDir.renameTo(imageGenStagedDir)
                        }
                        error("buildImageGen: failed to atomically publish ${imageGenStagedDir.absolutePath}")
                    }
                    if (backupDir.exists() && !backupDir.deleteRecursively()) {
                        logger.warn("buildImageGen: could not remove stale backup dir ${backupDir.absolutePath}")
                    }
                    logger.lifecycle("buildImageGen: published verified 7-lib bundle -> ${imageGenStagedDir.absolutePath}")
                } finally {
                    if (tmpDir.exists()) tmpDir.deleteRecursively()
                }
            }
        }
    }
}

// Assemble the exact jniLibs directory packaged into the APK:
// copy non-imagegen libraries from src/main/jniLibs, then layer the verified
// imagegen bundle (or omit all imagegen libs cleanly when -PskipImageGen=1
// has no matching cache).
val prepareJniLibs = tasks.register("prepareJniLibs") {
    group = "native"
    description = "Stage combined jniLibs (chat/MoE + verified imagegen bundle) for APK packaging"
    dependsOn("buildGgmlCpu_v86", "buildHtpSkels", "stageOpenMP", buildImageGen)

    val rawJniLibsDir = file("src/main/jniLibs")
    val outJniLibsDir = layout.buildDirectory.dir("generated-jniLibs").get().asFile
    outputs.dir(outJniLibsDir)
    outputs.upToDateWhen { false }

    doLast {
        if (outJniLibsDir.exists()) {
            check(outJniLibsDir.deleteRecursively()) {
                "prepareJniLibs: failed to delete previous staging directory ${outJniLibsDir.absolutePath}"
            }
        }
        val outArm64 = File(outJniLibsDir, "arm64-v8a")
        check(outArm64.mkdirs() || outArm64.isDirectory) {
            "prepareJniLibs: failed to create ${outArm64.absolutePath}"
        }

        // Copy all non-imagegen, non-v86 files from src/main/jniLibs without modifying originals.
        // libggml-cpu-v86.so is staged exclusively from build/generated-v86-jniLibs so stale
        // prebuilt copies left under src/main/jniLibs can never shadow a fresh build.
        if (rawJniLibsDir.isDirectory) {
            rawJniLibsDir.walkTopDown().filter { it.isFile }.forEach { srcFile ->
                val rel = srcFile.relativeTo(rawJniLibsDir)
                val name = srcFile.name
                val isImageLib = name == "libimagegen.so" ||
                    name == "libstable-diffusion.so" ||
                    name.startsWith("libggml-htp-img-")
                val isStaleV86 = name == "libggml-cpu-v86.so"
                if (!isImageLib && !isStaleV86) {
                    val dst = File(outJniLibsDir, rel.path)
                    check(dst.parentFile.mkdirs() || dst.parentFile.isDirectory) {
                        "prepareJniLibs: failed to create ${dst.parentFile.absolutePath}"
                    }
                    srcFile.copyTo(dst, overwrite = true)
                }
            }
        }

        check(v86StagedSo.isFile) {
            "prepareJniLibs: expected staged v86 library at ${v86StagedSo.absolutePath}"
        }
        v86StagedSo.copyTo(outArm64.resolve("libggml-cpu-v86.so"), overwrite = true)

        val copyBundle: () -> Boolean = {
            if (hexagonSdkRoot == null) {
                logger.lifecycle("prepareJniLibs: HEXAGON_SDK_ROOT unset; omitting imagegen libraries")
                false
            } else {
                val valid = isValidImageGenBundle(imageGenStagedDir)
                if (!skipImageGen && !valid) {
                    error("prepareJniLibs: imagegen bundle missing or invalid at ${imageGenStagedDir.absolutePath}")
                }
                if (valid) {
                    imageGenLibNames.forEach { name ->
                        imageGenStagedDir.resolve(name).copyTo(outArm64.resolve(name), overwrite = true)
                    }
                    logger.lifecycle("prepareJniLibs: packaged ${imageGenLibNames.size} verified imagegen libraries (key=$imageGenBuildKey)")
                } else {
                    logger.lifecycle("prepareJniLibs: -PskipImageGen=1 and no matching bundle for key=$imageGenBuildKey; omitting imagegen libraries")
                }
                valid
            }
        }

        if (imageGenPublishLockFile.parentFile.isDirectory && imageGenPublishLockFile.isFile) {
            FileChannel.open(
                imageGenPublishLockFile.toPath(),
                StandardOpenOption.READ,
            ).use { channel ->
                channel.lock(0L, Long.MAX_VALUE, true).use {
                    copyBundle()
                }
            }
        } else {
            copyBundle()
        }
    }
}

val verifyReleaseImageGenBundle = tasks.register("verifyReleaseImageGenBundle") {
    group = "native"
    description = "Fail Release packaging if the verified 7-lib imagegen bundle is missing"
    dependsOn(prepareJniLibs)
    outputs.upToDateWhen { false }

    onlyIf { hexagonSdkRoot != null }

    doLast {
        if (!isValidImageGenBundle(imageGenStagedDir)) {
            error(
                "verifyReleaseImageGenBundle: Release build requires a complete, verified imagegen bundle " +
                    "for key=$imageGenBuildKey (even with -PskipImageGen=1)."
            )
        }
    }
}

// Both GGML CPU backends need OpenMP even when image generation is skipped.
val stageOpenMP = tasks.register("stageOpenMP") {
    group = "native"
    val prebuilt = file("$sdkRoot/ndk/$MOBI_NDK_VERSION/toolchains/llvm/prebuilt")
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
    tasks.findByName("mergeDebugJniLibFolders")?.dependsOn(prepareJniLibs)
    tasks.findByName("mergeReleaseJniLibFolders")?.dependsOn(verifyReleaseImageGenBundle)
}
