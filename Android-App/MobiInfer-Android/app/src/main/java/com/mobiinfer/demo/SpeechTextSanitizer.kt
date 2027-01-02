package com.mobiinfer.demo

internal object SpeechTextSanitizer {
    private val nonSpokenBlocks = Regex(
        """(?mis)<(think|tool_call)\b[^>]*>.*?(?:</\1\s*>|\z)|^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\2[`~]*[ \t]*$|\z)|^ {0,3}(?:`{3,}|~{3,})[^\n]*\z""",
    )
    private val blockTags = Regex("""(?i)</?(?:p|div|br|li|tr|ul|ol|h[1-6])\b[^<>]*>""")
    private val autolinks = Regex("""(?i)<(?:[a-z][a-z0-9+.-]*://|www\.)[^\s<>]+>""")
    private val htmlTags = Regex("""(?is)<!--.*?(?:-->|\z)|</?[a-z][a-z0-9:-]*(?:\s[^<>]*?)?\s*/?>""")
    private val tableDivider = Regex("""\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*""")
    private val links = Regex("""!?\[([^\]\n]*)]\((?:[^()\n]|\([^()\n]*\))*\)""")
    private val urls = Regex("""(?i)(?<![a-z0-9_])(?:[a-z][a-z0-9+.-]*://|www\.)[^\s<>`。！？；，、]+""")
    private val lineMarkers = Regex("""(?m)^[ \t]*(?:>\s*|#{1,6}\s+|(?:[-+*]|\d+[.)])\s+)+""")
    private val inlineMarkers = Regex("""[`*]+|(?<![\p{L}\p{N}])_+|_+(?![\p{L}\p{N}])|~~""")
    private val sentenceEnd = Regex("""(?<=[。！？；!?;…])(?![。！？；!?;…])|(?<=\.)(?=\s|$)|\n+""")
    private val cjk = Regex("""[\p{sc=Han}\p{sc=Hiragana}\p{sc=Katakana}\p{sc=Hangul}]""")
    private val horizontalSpace = Regex("""[^\S\n]+""")
    private val spaceBeforePunctuation = Regex("""[ \t]+(?=[,.!?;:。！？；，、])""")
    private val blankLines = Regex("""\n{2,}""")
    private val rule = Regex("""\s*(?:-{3,}|\*{3,}|_{3,})\s*""")

    fun sanitize(text: String, codeCue: String = "", tableCue: String = ""): String {
        val stripped = nonSpokenBlocks.replace(text.replace("\r\n", "\n").replace('\r', '\n')) {
            if (it.groups[1] != null) " " else "\n$codeCue\n"
        }
        val lines = stripped.lines()
        val prose = buildString {
            var index = 0
            while (index < lines.size) {
                val line = lines[index++]
                if ('|' in line && index < lines.size &&
                    '|' in lines[index] && tableDivider.matches(lines[index])
                ) {
                    appendLine(tableCue)
                    index++
                    while (index < lines.size && '|' in lines[index] && lines[index].isNotBlank()) index++
                } else if (!rule.matches(line)) {
                    appendLine(line)
                }
            }
        }
        val markdown = autolinks.replace(links.replace(prose, "$1"), "")
        val plainText = htmlTags.replace(blockTags.replace(markdown, "\n"), "")
        return inlineMarkers.replace(
            lineMarkers.replace(
                urls.replace(plainText) {
                    it.value.takeLastWhile { char -> char in ".,!?;:。！？；" }
                },
                "",
            ),
            "",
        ).replace(horizontalSpace, " ").replace(spaceBeforePunctuation, "")
            .lineSequence().map(String::trim).joinToString("\n")
            .replace(blankLines, "\n").trim()
    }

    fun sentences(cleanedText: String): List<String> {
        val chunks = mutableListOf<String>()
        for (sentence in sentenceEnd.split(cleanedText)) {
            var remaining = sentence.trim()
            if (remaining.codePoints().noneMatch(Character::isLetterOrDigit)) continue
            val isCjk = cjk.containsMatchIn(remaining)
            val maxLength = if (isCjk) 80 else 160
            val tinyLength = if (isCjk) 6 else 14
            while (remaining.length > maxLength) {
                val naturalBreak = remaining.take(maxLength).indexOfLast { it.isWhitespace() || it in ",，、:：" } + 1
                val hardBreak = if (remaining[maxLength].isLowSurrogate()) maxLength - 1 else maxLength
                val end = if (naturalBreak >= maxLength / 2) naturalBreak else hardBreak
                chunks += remaining.substring(0, end).trimEnd()
                remaining = remaining.substring(end).trimStart()
            }
            val previous = chunks.lastOrNull()
            if (remaining.isNotEmpty() && previous != null &&
                (remaining.length < tinyLength || previous.length < tinyLength) &&
                cjk.containsMatchIn(previous) == isCjk && previous.length + 1 + remaining.length <= maxLength
            ) {
                chunks[chunks.lastIndex] = if (isCjk) previous + remaining else "$previous $remaining"
            } else if (remaining.isNotEmpty()) {
                chunks += remaining
            }
        }
        return chunks
    }
}
