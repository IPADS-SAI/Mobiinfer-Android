package com.mobiinfer.demo

/** Limit UTF-16 units without splitting a surrogate pair. This does not count grapheme clusters. */
internal fun truncateSurrogateSafe(text: String, maxLen: Int): String {
    if (maxLen <= 0) return ""
    if (text.length <= maxLen) return text
    var end = maxLen
    if (end > 0 && Character.isHighSurrogate(text[end - 1])) {
        end -= 1
    }
    return text.substring(0, end)
}
