package com.mobiinfer.demo

import java.util.Locale

/**
 * Canonical Hexagon HTP DSP architecture versions supported by MobiInfer.
 *
 * Prefer hardware-probed architecture information ([fromArchVersion] /
 * [fromBackendDescription] from `ggml-hexagon`) whenever the native backend
 * has initialized, and fall back to [fromSocModel] before native init or in
 * pure JVM tests.
 */
enum class HexagonArch(val version: Int, val skelTag: String) {
    V73(73, "v73"),
    V75(75, "v75"),
    V79(79, "v79"),
    V81(81, "v81"),
    V85(85, "v85");

    companion object {
        val ALL_SKEL_TAGS: Set<String> = entries.mapTo(LinkedHashSet()) { it.skelTag }

        private data class SocSpec(
            val baseToken: String,
            val arch: HexagonArch,
            val marketingName: String?,
        ) {
            // Matches exact SMxxxx tokens and suffixed variants (e.g. "SM8850",
            // "SM8850P", "SM8850-AC", "QTI SM8750-AB") without false-matching
            // longer numeric codes ("SM85500") or alphanumeric prefixes ("XSM8650").
            val variantRegex: Regex = Regex(
                "(?<![A-Z0-9])(${baseToken}(?:(?![0-9])[A-Z0-9_-]*)?)(?![A-Z0-9_-])",
                RegexOption.IGNORE_CASE,
            )
        }

        private val SOC_SPECS: List<SocSpec> = listOf(
            SocSpec("SM8975", V85, null),
            SocSpec("SM8850", V81, "Snapdragon 8 Elite Gen 5"),
            SocSpec("SM8750", V79, "Snapdragon 8 Elite"),
            SocSpec("SM8735", V73, "Snapdragon 8s Gen 4"),
            SocSpec("SM8650", V75, "Snapdragon 8 Gen 3"),
            SocSpec("SM8635", V75, "Snapdragon 8s Gen 3"),
            SocSpec("SM7675", V75, null),
            SocSpec("SM7550", V75, null),
            SocSpec("SM8550", V73, "Snapdragon 8 Gen 2"),
            SocSpec("SM8475", V73, "Snapdragon 8+ Gen 1"),
            SocSpec("SM8450", V73, "Snapdragon 8 Gen 1"),
        )

        private val BACKEND_DESC_ARCH_REGEX =
            Regex("(?<![A-Z0-9])v(73|75|79|81|85)(?![0-9])", RegexOption.IGNORE_CASE)

        fun fromArchVersion(version: Int): HexagonArch? =
            entries.firstOrNull { it.version == version }

        /**
         * Extracts the hardware-probed HTP arch from a native backend description
         * string such as `"Hexagon NPU (v81)"`, `"HTP0 (v81)"`, or `"v79"`.
         */
        fun fromBackendDescription(desc: String): HexagonArch? {
            if (desc.isBlank()) return null
            val match = BACKEND_DESC_ARCH_REGEX.find(desc) ?: return null
            val ver = match.groupValues[1].toIntOrNull() ?: return null
            return fromArchVersion(ver)
        }

        /**
         * Resolves the Hexagon HTP arch from an Android SoC model string
         * (e.g. `"SM8850"`, `"SM8850P"`, `"SM8850-AC"`, `"SM8750-AB"`,
         * `"QTI SM8550-AC"`, `"SM8975P"`).
         */
        fun fromSocModel(soc: String): HexagonArch? =
            findSocMatch(soc)?.first?.arch

        /**
         * Resolves the active Hexagon HTP arch, preferring the hardware-probed
         * [backendDescription] when present and falling back to [socModel].
         */
        fun resolve(backendDescription: String? = null, socModel: String = ""): HexagonArch? =
            backendDescription?.let(::fromBackendDescription) ?: fromSocModel(socModel)

        /**
         * Returns the canonical base Snapdragon token (e.g. `"SM8650"`) matched
         * inside [soc], or `null` when [soc] does not match a known Snapdragon SoC.
         */
        internal fun matchBaseSocToken(soc: String): String? =
            findSocMatch(soc)?.first?.baseToken

        /**
         * Formats a user-facing chip name for [soc]:
         * - Exact base SoC code (e.g. `"SM8850"`, `"SM8750"`, `"SM8650"`, `"SM8550"`,
         *   `"SM8450"`) returns the clean marketing name (`"Snapdragon 8 Elite Gen 5"`).
         * - Suffixed variants (e.g. `"SM8850-AC"`, `"SM8850P"`, `"SM8750-AB"`)
         *   preserve the suffixed SoC code in parentheses
         *   (`"Snapdragon 8 Elite Gen 5 (SM8850-AC)"`).
         * - Unmapped or raw-display SoCs (`"SM8975"`, `"SM8975P"`, unknown) preserve
         *   the trimmed raw [soc] string.
         */
        fun displayName(soc: String): String {
            val trimmed = soc.trim()
            if (trimmed.isEmpty()) return ""
            val (spec, rawVariant) = findSocMatch(trimmed) ?: return trimmed
            val marketing = spec.marketingName ?: return trimmed
            val normalizedVariant = rawVariant.trimEnd('-', '_').uppercase(Locale.US)
            return if (normalizedVariant == spec.baseToken) {
                marketing
            } else {
                "$marketing ($normalizedVariant)"
            }
        }

        private fun findSocMatch(soc: String): Pair<SocSpec, String>? {
            val trimmed = soc.trim()
            if (trimmed.isEmpty()) return null
            for (spec in SOC_SPECS) {
                val match = spec.variantRegex.find(trimmed)
                if (match != null) {
                    return spec to match.groupValues[1]
                }
            }
            return null
        }
    }
}
