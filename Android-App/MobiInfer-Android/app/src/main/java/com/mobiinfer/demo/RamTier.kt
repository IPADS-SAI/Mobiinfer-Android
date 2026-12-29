package com.mobiinfer.demo

/** One policy table for all Android RAM-tier decisions. */
enum class RamTier(val nativeCode: Int) {
    UNKNOWN(0),
    RAM_LE_6G(1),
    RAM_8G(2),
    RAM_12G(3),
    RAM_16G(4),
    RAM_24G_PLUS(5);

    companion object {
        const val POLICY_VERSION = 1
        private const val SIX_GB = 7_000_000_000L
        private const val LONG_CONTEXT_64K = 9_000_000_000L
        private const val TWELVE_GB = 11_000_000_000L
        private const val SIXTEEN_GB = 14_000_000_000L
        private const val TWENTY_FOUR_GB = 20_000_000_000L

        fun fromBytes(bytes: Long): RamTier = when {
            bytes <= 0L -> UNKNOWN
            bytes < SIX_GB -> RAM_LE_6G
            bytes < TWELVE_GB -> RAM_8G
            bytes < SIXTEEN_GB -> RAM_12G
            bytes < TWENTY_FOUR_GB -> RAM_16G
            else -> RAM_24G_PLUS
        }

        fun fromDecimalMb(megabytes: Long): RamTier =
            if (megabytes <= 0L) UNKNOWN else fromBytes(megabytes * 1_000_000L)

        fun longContextCapForMb(megabytes: Long): Int = when {
            megabytes * 1_000_000L >= TWENTY_FOUR_GB -> 1_048_576
            megabytes * 1_000_000L >= SIXTEEN_GB -> 1_048_576
            megabytes * 1_000_000L >= TWELVE_GB -> 262_144
            megabytes * 1_000_000L >= LONG_CONTEXT_64K -> 65_536
            else -> 32_768
        }
    }
}
