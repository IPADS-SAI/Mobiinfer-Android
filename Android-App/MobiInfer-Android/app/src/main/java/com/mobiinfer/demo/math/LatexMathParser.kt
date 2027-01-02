package com.mobiinfer.demo.math

/**
 * Pure-Kotlin recursive-descent LaTeX math parser producing a structured [MathNode] AST.
 *
 * Designed for LLM-generated Markdown mathematics:
 * - Zero external dependencies (JVM unit-testable without Android framework).
 * - Hard depth and node-count guards prevent stack overflow or OOM on adversarial inputs.
 * - Never throws on malformed or partial LaTeX; degrades gracefully to readable nodes.
 */
internal object LatexMathParser {

    internal const val MAX_DEPTH = 32
    internal const val MAX_NODES = 2048

    internal enum class FontStyle {
        NORMAL,
        ITALIC,
        BOLD,
        BOLD_ITALIC,
        ROMAN,
        SANS,
        MONO,
        DOUBLE_STRUCK,
        SCRIPT,
        FRAKTUR,
        OPERATOR,
        BIG_OP,
        RELATION,
        BIN_OP,
        PUNCT,
    }

    internal enum class AccentKind {
        HAT,
        BAR,
        OVERLINE,
        UNDERLINE,
        VEC,
        LEFT_VEC,
        TILDE,
        DOT,
        DDOT,
        BOXED,
        CANCEL,
    }

    internal enum class ColAlign { LEFT, CENTER, RIGHT }

    internal sealed class MathNode {
        data class Row(val children: List<MathNode>) : MathNode()
        data class Symbol(val text: String, val style: FontStyle) : MathNode()
        data class Space(val emWidth: Float) : MathNode()
        data class Script(
            val base: MathNode,
            val sub: MathNode?,
            val sup: MathNode?,
            val limitsAboveBelow: Boolean,
        ) : MathNode()

        data class Frac(
            val numerator: MathNode,
            val denominator: MathNode,
            val hasRule: Boolean = true,
            val forceDisplay: Boolean? = null,
        ) : MathNode()

        data class Sqrt(
            val radicand: MathNode,
            val index: MathNode? = null,
        ) : MathNode()

        data class Delimited(
            val left: String,
            val right: String,
            val content: MathNode,
        ) : MathNode()

        data class Accent(
            val kind: AccentKind,
            val content: MathNode,
        ) : MathNode()

        data class Stack(
            val base: MathNode,
            val over: MathNode?,
            val under: MathNode?,
        ) : MathNode()

        data class Matrix(
            val rows: List<List<MathNode>>,
            val leftDelim: String,
            val rightDelim: String,
            val colAligns: List<ColAlign> = emptyList(),
            val compact: Boolean = false,
            val rowGapEm: Float = 0.35f,
            val colGapEm: Float = 0.75f,
        ) : MathNode()

        data class Styled(
            val style: FontStyle,
            val content: MathNode,
        ) : MathNode()
    }

    private val TEX_DIMENSION_REGEX =
        Regex("""^[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:pt|em|ex|px|mm|cm|in|mu|sp|bp|dd|cc|pc)$""")

    internal fun parse(latex: String): MathNode {
        val state = ParserState(latex)
        return state.parseTopLevel()
    }

    private class ParserState(
        private val s: String,
        private val nodeCounter: IntArray = IntArray(1),
    ) {
        var pos = 0

        private val nodeCount: Int get() = nodeCounter[0]

        fun parseTopLevel(): MathNode {
            val rows = ArrayList<List<MathNode>>()
            while (pos < s.length && nodeCount <= MAX_NODES) {
                val line = parseSequence(
                    stopCommands = setOf("\\", "cr"),
                    stopOnRight = false,
                    stopOnBrace = false,
                    depth = 0,
                )
                rows.add(listOf(line))
                skipSpaces()
                if (pos < s.length && s[pos] == '\\') {
                    val cmd = peekCommand()
                    if (cmd == "\\" || cmd == "cr") {
                        consumeCommand()
                        skipOptionalDimensionBracketArg()
                        continue
                    }
                }
                break
            }
            if (rows.isEmpty()) return MathNode.Row(emptyList())
            if (rows.size == 1) return rows[0][0]
            return MathNode.Matrix(
                rows = rows,
                leftDelim = "",
                rightDelim = "",
                colAligns = listOf(ColAlign.CENTER),
                compact = false,
                rowGapEm = 0.42f,
                colGapEm = 0f,
            )
        }

        fun bumpNode(): Boolean {
            nodeCounter[0]++
            return nodeCounter[0] <= MAX_NODES
        }

        fun skipSpaces() {
            while (pos < s.length && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
                pos++
            }
        }

        fun parseSequence(
            stopCommands: Set<String>,
            stopOnRight: Boolean,
            stopOnBrace: Boolean,
            depth: Int,
            stopOnCellSep: Boolean = false,
        ): MathNode {
            if (depth > MAX_DEPTH || nodeCount > MAX_NODES) {
                return MathNode.Row(emptyList())
            }
            val items = ArrayList<MathNode>()
            var infixOp: String? = null
            var infixLeft: MutableList<MathNode>? = null

            while (pos < s.length && nodeCount <= MAX_NODES) {
                skipSpaces()
                if (pos >= s.length) break
                val c = s[pos]

                if (c == '}') {
                    if (stopOnBrace) {
                        pos++
                        break
                    }
                    pos++
                    continue
                }

                if (stopOnCellSep && c == '&') {
                    break
                }

                if (c == '\\') {
                    val saved = pos
                    val cmd = peekCommand()
                    if (stopOnRight && cmd == "right") {
                        break
                    }
                    if (stopCommands.contains(cmd)) {
                        break
                    }
                    if (stopOnCellSep && (cmd == "\\" || cmd == "cr" || cmd == "end")) {
                        break
                    }
                    if (cmd == "over" || cmd == "atop" || cmd == "choose") {
                        consumeCommand()
                        if (infixLeft == null) {
                            infixLeft = ArrayList(items)
                            items.clear()
                            infixOp = cmd
                        }
                        continue
                    }
                    pos = saved
                }

                val atom = parseAtomWithScripts(depth + 1) ?: break
                items.add(atom)
            }

            if (infixLeft != null && infixOp != null) {
                val num = simplifyRow(infixLeft)
                val den = simplifyRow(items)
                return when (infixOp) {
                    "over" -> MathNode.Frac(num, den, hasRule = true)
                    "atop" -> MathNode.Frac(num, den, hasRule = false)
                    "choose" -> MathNode.Delimited("(", ")", MathNode.Frac(num, den, hasRule = false))
                    else -> MathNode.Frac(num, den, hasRule = true)
                }
            }
            return simplifyRow(items)
        }

        private fun simplifyRow(items: List<MathNode>): MathNode =
            when (items.size) {
                0 -> MathNode.Row(emptyList())
                1 -> items[0]
                else -> MathNode.Row(items)
            }

        private fun parseAtomWithScripts(depth: Int): MathNode? {
            if (depth > MAX_DEPTH || !bumpNode()) return null
            val base = parseAtom(depth) ?: return null
            var sub: MathNode? = null
            var sup: MathNode? = null
            var forceLimits: Boolean? = null
            var primeCount = 0

            while (pos < s.length && nodeCount <= MAX_NODES) {
                skipSpaces()
                if (pos >= s.length) break
                val c = s[pos]
                when {
                    c == '\'' -> {
                        pos++
                        primeCount++
                    }
                    c == '_' -> {
                        pos++
                        val arg = parseRequiredArg(depth + 1)
                        sub = if (sub == null) arg else MathNode.Row(listOf(sub, arg))
                    }
                    c == '^' -> {
                        pos++
                        val arg = parseRequiredArg(depth + 1)
                        sup = if (sup == null) arg else MathNode.Row(listOf(sup, arg))
                    }
                    c == '\\' -> {
                        val cmd = peekCommand()
                        if (cmd == "limits") {
                            consumeCommand()
                            forceLimits = true
                        } else if (cmd == "nolimits") {
                            consumeCommand()
                            forceLimits = false
                        } else {
                            break
                        }
                    }
                    else -> break
                }
            }

            if (primeCount > 0) {
                val primeText = when (primeCount) {
                    1 -> "′"
                    2 -> "″"
                    3 -> "‴"
                    else -> "′".repeat(primeCount.coerceAtMost(6))
                }
                val primeNode = MathNode.Symbol(primeText, FontStyle.NORMAL)
                sup = if (sup == null) primeNode else MathNode.Row(listOf(primeNode, sup))
            }

            if (sub == null && sup == null) {
                return base
            }
            val defaultLimits = isLimitsOperator(base)
            return MathNode.Script(
                base = base,
                sub = sub,
                sup = sup,
                limitsAboveBelow = forceLimits ?: defaultLimits,
            )
        }

        private fun parseAtom(depth: Int): MathNode? {
            skipSpaces()
            if (pos >= s.length || depth > MAX_DEPTH) return null
            val c = s[pos]

            if (c == '{') {
                pos++
                return parseSequence(stopCommands = emptySet(), stopOnRight = false, stopOnBrace = true, depth = depth + 1)
            }
            if (c == '~') {
                pos++
                return MathNode.Space(0.33f)
            }
            if (c == '\\') {
                return parseCommand(depth)
            }
            if (c == '&') {
                // Stray alignment tab outside matrix/aligned
                pos++
                return MathNode.Space(0.5f)
            }
            pos++
            return classifySingleChar(c)
        }

        private fun parseRequiredArg(depth: Int): MathNode {
            skipSpaces()
            if (pos >= s.length || depth > MAX_DEPTH) return MathNode.Row(emptyList())
            if (s[pos] == '{') {
                pos++
                return parseSequence(stopCommands = emptySet(), stopOnRight = false, stopOnBrace = true, depth = depth + 1)
            }
            return parseAtom(depth + 1) ?: MathNode.Row(emptyList())
        }

        private fun parseOptionalBracketArg(depth: Int): MathNode? {
            skipSpaces()
            if (pos >= s.length || s[pos] != '[') return null
            pos++
            val start = pos
            var braceDepth = 0
            while (pos < s.length) {
                val ch = s[pos]
                if (ch == '\\' && pos + 1 < s.length) {
                    pos += 2
                    continue
                }
                if (ch == '{') braceDepth++
                else if (ch == '}' && braceDepth > 0) braceDepth--
                else if (ch == ']' && braceDepth == 0) {
                    val inner = s.substring(start, pos)
                    pos++
                    val subParser = ParserState(inner, nodeCounter)
                    return subParser.parseSequence(emptySet(), stopOnRight = false, stopOnBrace = false, depth = depth + 1)
                }
                pos++
            }
            // Unclosed `[` -> rewind
            pos = start - 1
            return null
        }

        /**
         * Consumes an optional TeX row-spacing dimension like `\\[6pt]` or `\\[-0.5em]`,
         * while preserving genuine bracketed math intervals such as `a = b \\ [0, 1]`.
         */
        private fun skipOptionalDimensionBracketArg() {
            val saved = pos
            skipSpaces()
            if (pos >= s.length || s[pos] != '[') {
                pos = saved
                return
            }
            val start = pos + 1
            val close = s.indexOf(']', start)
            if (close < 0) {
                pos = saved
                return
            }
            val candidate = s.substring(start, close).trim()
            if (TEX_DIMENSION_REGEX.matches(candidate)) {
                pos = close + 1
            } else {
                pos = saved
            }
        }

        private fun readRawBraceGroup(): String {
            skipSpaces()
            if (pos >= s.length) return ""
            if (s[pos] != '{') {
                return s[pos++].toString()
            }
            pos++
            val sb = StringBuilder()
            var braceDepth = 1
            while (pos < s.length && braceDepth > 0) {
                val ch = s[pos++]
                if (ch == '\\' && pos < s.length) {
                    val next = s[pos++]
                    when (next) {
                        '{', '}', '%', '$', '&', '#', '_', ' ' -> sb.append(next)
                        else -> {
                            sb.append('\\').append(next)
                        }
                    }
                } else if (ch == '{') {
                    braceDepth++
                    sb.append(ch)
                } else if (ch == '}') {
                    braceDepth--
                    if (braceDepth > 0) sb.append(ch)
                } else {
                    sb.append(ch)
                }
            }
            return sb.toString()
        }

        private fun peekCommand(): String {
            if (pos >= s.length || s[pos] != '\\') return ""
            val start = pos + 1
            if (start >= s.length) return ""
            val first = s[start]
            if (!first.isLetter()) {
                return first.toString()
            }
            var end = start + 1
            while (end < s.length && s[end].isLetter()) end++
            return s.substring(start, end)
        }

        private fun consumeCommand(): String {
            if (pos >= s.length || s[pos] != '\\') return ""
            pos++
            if (pos >= s.length) return ""
            val first = s[pos]
            if (!first.isLetter()) {
                pos++
                return first.toString()
            }
            val start = pos
            while (pos < s.length && s[pos].isLetter()) pos++
            // Optional trailing `*` (e.g. `\operatorname*`) is handled by caller if needed.
            return s.substring(start, pos)
        }

        private fun parseDelimiterToken(): String {
            skipSpaces()
            if (pos >= s.length) return ""
            val c = s[pos]
            if (c == '.') {
                pos++
                return ""
            }
            if (c == '\\') {
                val cmd = consumeCommand()
                return when (cmd) {
                    "{", "lbrace" -> "{"
                    "}", "rbrace" -> "}"
                    "|", "Vert", "lVert", "rVert" -> "‖"
                    "vert", "lvert", "rvert" -> "|"
                    "langle" -> "⟨"
                    "rangle" -> "⟩"
                    "lfloor" -> "⌊"
                    "rfloor" -> "⌋"
                    "lceil" -> "⌈"
                    "rceil" -> "⌉"
                    "backslash" -> "\\"
                    "uparrow" -> "↑"
                    "downarrow" -> "↓"
                    "updownarrow" -> "↕"
                    else -> SYMBOLS[cmd] ?: ""
                }
            }
            pos++
            return c.toString()
        }

        private fun parseCommand(depth: Int): MathNode {
            val cmd = consumeCommand()
            if (cmd.isEmpty()) return MathNode.Symbol("\\", FontStyle.NORMAL)

            // Fractions & binomials
            when (cmd) {
                "frac", "cfrac" -> {
                    val num = parseRequiredArg(depth + 1)
                    val den = parseRequiredArg(depth + 1)
                    return MathNode.Frac(num, den, hasRule = true, forceDisplay = null)
                }
                "dfrac" -> {
                    val num = parseRequiredArg(depth + 1)
                    val den = parseRequiredArg(depth + 1)
                    return MathNode.Frac(num, den, hasRule = true, forceDisplay = true)
                }
                "tfrac" -> {
                    val num = parseRequiredArg(depth + 1)
                    val den = parseRequiredArg(depth + 1)
                    return MathNode.Frac(num, den, hasRule = true, forceDisplay = false)
                }
                "binom", "dbinom", "tbinom" -> {
                    val num = parseRequiredArg(depth + 1)
                    val den = parseRequiredArg(depth + 1)
                    val forceDisp = when (cmd) {
                        "dbinom" -> true
                        "tbinom" -> false
                        else -> null
                    }
                    return MathNode.Delimited("(", ")", MathNode.Frac(num, den, hasRule = false, forceDisplay = forceDisp))
                }
                "sqrt" -> {
                    val idx = parseOptionalBracketArg(depth + 1)
                    val rad = parseRequiredArg(depth + 1)
                    return MathNode.Sqrt(rad, idx)
                }
                "left" -> {
                    val leftDelim = parseDelimiterToken()
                    val inner = parseSequence(emptySet(), stopOnRight = true, stopOnBrace = false, depth = depth + 1)
                    var rightDelim = ""
                    skipSpaces()
                    if (pos < s.length && s[pos] == '\\' && peekCommand() == "right") {
                        consumeCommand()
                        rightDelim = parseDelimiterToken()
                    }
                    return MathNode.Delimited(leftDelim, rightDelim, inner)
                }
                "right" -> {
                    // Unmatched \right: consume delimiter token gracefully.
                    val d = parseDelimiterToken()
                    return if (d.isEmpty()) MathNode.Row(emptyList()) else MathNode.Symbol(d, FontStyle.NORMAL)
                }
                "big", "Big", "bigg", "Bigg",
                "bigl", "Bigl", "biggl", "Biggl",
                "bigr", "Bigr", "biggr", "Biggr",
                "bigm", "Bigm", "biggm", "Biggm" -> {
                    val d = parseDelimiterToken()
                    return if (d.isEmpty()) MathNode.Row(emptyList()) else MathNode.Symbol(d, FontStyle.NORMAL)
                }
                "begin" -> {
                    val envName = readRawBraceGroup().trim()
                    return parseEnvironment(envName, depth + 1)
                }
                "end" -> {
                    // Unmatched \end{...}
                    readRawBraceGroup()
                    return MathNode.Row(emptyList())
                }
                "text", "textrm", "mbox", "hbox" -> {
                    val raw = readRawBraceGroup()
                    return MathNode.Symbol(raw, FontStyle.ROMAN)
                }
                "textbf" -> {
                    val raw = readRawBraceGroup()
                    return MathNode.Symbol(raw, FontStyle.BOLD)
                }
                "textit" -> {
                    val raw = readRawBraceGroup()
                    return MathNode.Symbol(raw, FontStyle.ITALIC)
                }
                "texttt" -> {
                    val raw = readRawBraceGroup()
                    return MathNode.Symbol(raw, FontStyle.MONO)
                }
                "operatorname" -> {
                    if (pos < s.length && s[pos] == '*') pos++
                    val raw = readRawBraceGroup()
                    return MathNode.Symbol(raw, FontStyle.OPERATOR)
                }
                "mathrm", "rm" -> return MathNode.Styled(FontStyle.ROMAN, parseRequiredArg(depth + 1))
                "mathbf", "bf", "boldsymbol", "bm" -> return MathNode.Styled(FontStyle.BOLD, parseRequiredArg(depth + 1))
                "mathit", "it" -> return MathNode.Styled(FontStyle.ITALIC, parseRequiredArg(depth + 1))
                "mathsf", "sf" -> return MathNode.Styled(FontStyle.SANS, parseRequiredArg(depth + 1))
                "mathtt", "tt" -> return MathNode.Styled(FontStyle.MONO, parseRequiredArg(depth + 1))
                "mathbb", "Bbb" -> {
                    val raw = readRawBraceGroup()
                    return MathNode.Symbol(mapBlackboardBold(raw), FontStyle.DOUBLE_STRUCK)
                }
                "mathcal", "mathscr" -> {
                    val raw = readRawBraceGroup()
                    return MathNode.Symbol(mapCalligraphic(raw), FontStyle.SCRIPT)
                }
                "mathfrak" -> {
                    val raw = readRawBraceGroup()
                    return MathNode.Symbol(mapFraktur(raw), FontStyle.FRAKTUR)
                }
                // Accents & decorations
                "hat", "widehat" -> return MathNode.Accent(AccentKind.HAT, parseRequiredArg(depth + 1))
                "bar" -> return MathNode.Accent(AccentKind.BAR, parseRequiredArg(depth + 1))
                "overline" -> return MathNode.Accent(AccentKind.OVERLINE, parseRequiredArg(depth + 1))
                "underline" -> return MathNode.Accent(AccentKind.UNDERLINE, parseRequiredArg(depth + 1))
                "vec", "overrightarrow" -> return MathNode.Accent(AccentKind.VEC, parseRequiredArg(depth + 1))
                "overleftarrow" -> return MathNode.Accent(AccentKind.LEFT_VEC, parseRequiredArg(depth + 1))
                "tilde", "widetilde" -> return MathNode.Accent(AccentKind.TILDE, parseRequiredArg(depth + 1))
                "dot" -> return MathNode.Accent(AccentKind.DOT, parseRequiredArg(depth + 1))
                "ddot" -> return MathNode.Accent(AccentKind.DDOT, parseRequiredArg(depth + 1))
                "boxed" -> return MathNode.Accent(AccentKind.BOXED, parseRequiredArg(depth + 1))
                "cancel", "bcancel", "xcancel" -> return MathNode.Accent(AccentKind.CANCEL, parseRequiredArg(depth + 1))
                // Stacked constructions
                "overset", "stackrel" -> {
                    val over = parseRequiredArg(depth + 1)
                    val base = parseRequiredArg(depth + 1)
                    return MathNode.Stack(base = base, over = over, under = null)
                }
                "underset" -> {
                    val under = parseRequiredArg(depth + 1)
                    val base = parseRequiredArg(depth + 1)
                    return MathNode.Stack(base = base, over = null, under = under)
                }
                "underbrace" -> {
                    val base = MathNode.Accent(AccentKind.UNDERLINE, parseRequiredArg(depth + 1))
                    return base
                }
                "overbrace" -> {
                    val base = MathNode.Accent(AccentKind.OVERLINE, parseRequiredArg(depth + 1))
                    return base
                }
                "xrightarrow" -> {
                    val under = parseOptionalBracketArg(depth + 1)
                    val over = parseRequiredArg(depth + 1)
                    return MathNode.Stack(MathNode.Symbol("⟶", FontStyle.RELATION), over = over, under = under)
                }
                "xleftarrow" -> {
                    val under = parseOptionalBracketArg(depth + 1)
                    val over = parseRequiredArg(depth + 1)
                    return MathNode.Stack(MathNode.Symbol("⟵", FontStyle.RELATION), over = over, under = under)
                }
                "not" -> {
                    skipSpaces()
                    if (pos < s.length && s[pos] == '\\') {
                        val nextCmd = consumeCommand()
                        val negated = NEGATED_SYMBOLS[nextCmd]
                        if (negated != null) return MathNode.Symbol(negated, FontStyle.RELATION)
                    } else if (pos < s.length && s[pos] == '=') {
                        pos++
                        return MathNode.Symbol("≠", FontStyle.RELATION)
                    }
                    return MathNode.Symbol("¬", FontStyle.NORMAL)
                }
                // Spaces
                "," -> return MathNode.Space(0.17f)
                ":" , ">" -> return MathNode.Space(0.22f)
                ";" -> return MathNode.Space(0.28f)
                "!" -> return MathNode.Space(-0.10f)
                " ", "enspace" -> return MathNode.Space(0.35f)
                "quad" -> return MathNode.Space(1.0f)
                "qquad" -> return MathNode.Space(2.0f)
                "thinspace" -> return MathNode.Space(0.17f)
                "medspace" -> return MathNode.Space(0.22f)
                "thickspace" -> return MathNode.Space(0.28f)
                "hspace", "vspace", "kern", "mkern" -> {
                    if (pos < s.length && s[pos] == '*') pos++
                    readRawBraceGroup()
                    return MathNode.Space(0.5f)
                }
                // Style/metadata commands silently consumed so arguments render cleanly
                "displaystyle", "textstyle", "scriptstyle", "scriptscriptstyle",
                "nonumber", "notag", "allowbreak", "mathstrut", "strut" -> {
                    return MathNode.Row(emptyList())
                }
                "color", "label" -> {
                    readRawBraceGroup()
                    return MathNode.Row(emptyList())
                }
                "tag" -> {
                    if (pos < s.length && s[pos] == '*') pos++
                    val tagText = readRawBraceGroup()
                    return MathNode.Row(listOf(MathNode.Space(1.0f), MathNode.Symbol("($tagText)", FontStyle.ROMAN)))
                }
                "textcolor", "colorbox" -> {
                    readRawBraceGroup() // skip color name
                    return parseRequiredArg(depth + 1)
                }
                "phantom", "hphantom", "vphantom" -> {
                    readRawBraceGroup()
                    return MathNode.Space(0.4f)
                }
                "\\" , "cr", "newline" -> {
                    // Optional spacing arg like `\\[4pt]` (never eats `[0, 1]`)
                    skipOptionalDimensionBracketArg()
                    return MathNode.Space(0.6f)
                }
                "pmod" -> {
                    val arg = parseRequiredArg(depth + 1)
                    return MathNode.Row(
                        listOf(
                            MathNode.Space(0.45f),
                            MathNode.Symbol("(", FontStyle.NORMAL),
                            MathNode.Symbol("mod", FontStyle.OPERATOR),
                            MathNode.Space(0.22f),
                            arg,
                            MathNode.Symbol(")", FontStyle.NORMAL),
                        )
                    )
                }
                "mod" -> {
                    return MathNode.Row(listOf(MathNode.Space(0.45f), MathNode.Symbol("mod", FontStyle.OPERATOR), MathNode.Space(0.22f)))
                }
                "bmod" -> {
                    return MathNode.Symbol("mod", FontStyle.BIN_OP)
                }
            }

            // Big operators
            BIG_OPS[cmd]?.let { return MathNode.Symbol(it, FontStyle.BIG_OP) }

            // Named operators (\sin, \cos, \lim, \max, ...)
            NAMED_OPERATORS[cmd]?.let { return MathNode.Symbol(it, FontStyle.OPERATOR) }

            // Relations (\le, \ge, \to, \in, ...)
            RELATIONS[cmd]?.let { return MathNode.Symbol(it, FontStyle.RELATION) }

            // Binary operators (\pm, \times, \cdot, ...)
            BIN_OPS[cmd]?.let { return MathNode.Symbol(it, FontStyle.BIN_OP) }

            // General symbols (Greek, punctuation, special letters)
            SYMBOLS[cmd]?.let { return MathNode.Symbol(it, FontStyle.NORMAL) }

            // Escaped literal punctuation (`\{`, `\}`, `\%`, `\_`, `\&`, `\#`, `\$`)
            if (cmd.length == 1 && !cmd[0].isLetter()) {
                return MathNode.Symbol(cmd, FontStyle.NORMAL)
            }

            // Unknown command fallback: show readable command name without crashing.
            return MathNode.Symbol(cmd, FontStyle.ROMAN)
        }

        private fun parseEnvironment(envName: String, depth: Int): MathNode {
            if (depth > MAX_DEPTH) return MathNode.Row(emptyList())
            val colAligns = ArrayList<ColAlign>()
            if (envName == "array") {
                val spec = readRawBraceGroup()
                for (ch in spec) {
                    when (ch) {
                        'l' -> colAligns.add(ColAlign.LEFT)
                        'c' -> colAligns.add(ColAlign.CENTER)
                        'r' -> colAligns.add(ColAlign.RIGHT)
                    }
                }
            }

            val rows = ArrayList<List<MathNode>>()
            var currentRow = ArrayList<MathNode>()

            while (pos < s.length && nodeCount <= MAX_NODES) {
                val cell = parseSequence(
                    stopCommands = emptySet(),
                    stopOnRight = false,
                    stopOnBrace = false,
                    depth = depth + 1,
                    stopOnCellSep = true,
                )
                currentRow.add(cell)

                skipSpaces()
                if (pos >= s.length) break

                if (s[pos] == '&') {
                    pos++
                    continue
                }
                if (s[pos] == '\\') {
                    val cmd = peekCommand()
                    if (cmd == "\\" || cmd == "cr") {
                        consumeCommand()
                        skipOptionalDimensionBracketArg() // e.g. \\[6pt]
                        rows.add(currentRow)
                        currentRow = ArrayList()
                        continue
                    }
                    if (cmd == "end") {
                        consumeCommand()
                        readRawBraceGroup()
                        break
                    }
                }
                break
            }
            if (currentRow.isNotEmpty()) {
                val hasNonEmpty = currentRow.any { it !is MathNode.Row || it.children.isNotEmpty() }
                if (hasNonEmpty || rows.isEmpty()) {
                    rows.add(currentRow)
                }
            }

            val (leftDelim, rightDelim) = when (envName) {
                "pmatrix" -> "(" to ")"
                "bmatrix" -> "[" to "]"
                "Bmatrix" -> "{" to "}"
                "vmatrix" -> "|" to "|"
                "Vmatrix" -> "‖" to "‖"
                "cases", "dcases", "rcases" -> if (envName == "rcases") ("" to "}") else ("{" to "")
                else -> "" to ""
            }

            val isAligned = envName in setOf("aligned", "align", "align*", "split", "eqnarray", "eqnarray*", "flalign", "flalign*")
            val isCases = envName in setOf("cases", "dcases", "rcases")
            val effectiveAligns = when {
                colAligns.isNotEmpty() -> colAligns
                isAligned -> listOf(ColAlign.RIGHT, ColAlign.LEFT, ColAlign.RIGHT, ColAlign.LEFT)
                isCases -> listOf(ColAlign.LEFT, ColAlign.LEFT)
                else -> emptyList()
            }

            return MathNode.Matrix(
                rows = rows,
                leftDelim = leftDelim,
                rightDelim = rightDelim,
                colAligns = effectiveAligns,
                compact = envName == "smallmatrix",
                rowGapEm = if (isAligned || isCases) 0.42f else 0.35f,
                colGapEm = when {
                    isAligned -> 0.15f
                    isCases -> 0.90f
                    envName == "smallmatrix" -> 0.45f
                    else -> 0.75f
                },
            )
        }

        private fun classifySingleChar(c: Char): MathNode =
            when {
                c in 'a'..'z' || c in 'A'..'Z' -> MathNode.Symbol(c.toString(), FontStyle.ITALIC)
                c in '0'..'9' -> MathNode.Symbol(c.toString(), FontStyle.NORMAL)
                c == '+' -> MathNode.Symbol("+", FontStyle.BIN_OP)
                c == '-' -> MathNode.Symbol("−", FontStyle.BIN_OP)
                c == '*' -> MathNode.Symbol("∗", FontStyle.BIN_OP)
                c == '=' || c == '<' || c == '>' -> MathNode.Symbol(c.toString(), FontStyle.RELATION)
                c == ',' || c == ';' -> MathNode.Symbol(c.toString(), FontStyle.PUNCT)
                else -> MathNode.Symbol(c.toString(), FontStyle.NORMAL)
            }

        private fun isLimitsOperator(node: MathNode): Boolean =
            when (node) {
                is MathNode.Symbol -> node.style == FontStyle.BIG_OP ||
                    (node.style == FontStyle.OPERATOR && node.text in LIMITS_OPERATOR_NAMES)
                else -> false
            }
    }

    private val LIMITS_OPERATOR_NAMES = setOf(
        "lim", "lim sup", "lim inf", "max", "min", "sup", "inf", "argmax", "argmin", "det", "Pr"
    )

    private val BIG_OPS = mapOf(
        "sum" to "∑",
        "prod" to "∏",
        "coprod" to "∐",
        "int" to "∫",
        "iint" to "∬",
        "iiint" to "∭",
        "oint" to "∮",
        "bigcup" to "⋃",
        "bigcap" to "⋂",
        "bigsqcup" to "⨆",
        "bigvee" to "⋁",
        "bigwedge" to "⋀",
        "bigoplus" to "⨁",
        "bigotimes" to "⨂",
        "bigodot" to "⨀",
    )

    private val NAMED_OPERATORS = mapOf(
        "sin" to "sin", "cos" to "cos", "tan" to "tan",
        "cot" to "cot", "sec" to "sec", "csc" to "csc",
        "arcsin" to "arcsin", "arccos" to "arccos", "arctan" to "arctan",
        "sinh" to "sinh", "cosh" to "cosh", "tanh" to "tanh", "coth" to "coth",
        "exp" to "exp", "log" to "log", "ln" to "ln", "lg" to "lg",
        "lim" to "lim", "limsup" to "lim sup", "liminf" to "lim inf",
        "max" to "max", "min" to "min", "sup" to "sup", "inf" to "inf",
        "argmax" to "argmax", "argmin" to "argmin", "arg" to "arg",
        "det" to "det", "dim" to "dim", "ker" to "ker", "hom" to "hom",
        "deg" to "deg", "gcd" to "gcd", "lcm" to "lcm", "Pr" to "Pr",
        "Re" to "Re", "Im" to "Im", "tr" to "tr", "rank" to "rank", "diag" to "diag",
    )

    private val RELATIONS = mapOf(
        "le" to "≤", "leq" to "≤", "leqslant" to "≤",
        "ge" to "≥", "geq" to "≥", "geqslant" to "≥",
        "ne" to "≠", "neq" to "≠",
        "approx" to "≈", "equiv" to "≡", "cong" to "≅",
        "sim" to "∼", "simeq" to "≃", "asymp" to "≍",
        "propto" to "∝", "ll" to "≪", "gg" to "≫",
        "prec" to "≺", "succ" to "≻", "preceq" to "⪯", "succeq" to "⪰",
        "in" to "∈", "notin" to "∉", "ni" to "∋",
        "subset" to "⊂", "supset" to "⊃", "subseteq" to "⊆", "supseteq" to "⊇",
        "subsetneq" to "⊊", "supsetneq" to "⊋",
        "to" to "→", "rightarrow" to "→", "leftarrow" to "←", "gets" to "←",
        "leftrightarrow" to "↔", "mapsto" to "↦",
        "Rightarrow" to "⇒", "Leftarrow" to "⇐", "Leftrightarrow" to "⇔",
        "implies" to "⟹", "impliedby" to "⟸", "iff" to "⟺",
        "longrightarrow" to "⟶", "longleftarrow" to "⟵", "longleftrightarrow" to "⟷",
        "Longrightarrow" to "⟹", "Longleftarrow" to "⟸", "Longleftrightarrow" to "⟺",
        "lt" to "<", "gt" to ">", "leqq" to "≦", "geqq" to "≧",
        "nleq" to "≰", "ngeq" to "≱", "nless" to "≮", "ngtr" to "≯",
        "uparrow" to "↑", "downarrow" to "↓", "updownarrow" to "↕",
        "nearrow" to "↗", "searrow" to "↘", "swarrow" to "↙", "nwarrow" to "↖",
        "perp" to "⊥", "parallel" to "∥", "mid" to "∣", "nmid" to "∤",
        "vdash" to "⊢", "models" to "⊨", "dashv" to "⊣",
        "doteq" to "≐", "triangleq" to "≜", "coloneqq" to "≔",
    )

    private val BIN_OPS = mapOf(
        "pm" to "±", "mp" to "∓",
        "times" to "×", "div" to "÷", "cdot" to "·", "ast" to "∗", "star" to "⋆",
        "circ" to "∘", "bullet" to "•",
        "oplus" to "⊕", "ominus" to "⊖", "otimes" to "⊗", "oslash" to "⊘", "odot" to "⊙",
        "cup" to "∪", "cap" to "∩", "sqcup" to "⊔", "sqcap" to "⊓",
        "setminus" to "∖", "smallsetminus" to "∖",
        "wedge" to "∧", "land" to "∧", "vee" to "∨", "lor" to "∨",
        "dagger" to "†", "ddagger" to "‡", "triangleleft" to "◁", "triangleright" to "▷",
    )

    private val NEGATED_SYMBOLS = mapOf(
        "in" to "∉",
        "equiv" to "≢",
        "sim" to "≁",
        "approx" to "≉",
        "subset" to "⊄",
        "subseteq" to "⊈",
        "supset" to "⊅",
        "supseteq" to "⊉",
        "le" to "≰", "leq" to "≰",
        "ge" to "≱", "geq" to "≱",
        "mid" to "∤", "parallel" to "∦",
    )

    private val SYMBOLS = mapOf(
        // Lowercase Greek
        "alpha" to "α", "beta" to "β", "gamma" to "γ", "delta" to "δ",
        "epsilon" to "ϵ", "varepsilon" to "ε", "zeta" to "ζ", "eta" to "η",
        "theta" to "θ", "vartheta" to "ϑ", "iota" to "ι", "kappa" to "κ",
        "varkappa" to "ϰ", "lambda" to "λ", "mu" to "μ", "nu" to "ν",
        "xi" to "ξ", "omicron" to "ο", "pi" to "π", "varpi" to "ϖ",
        "rho" to "ρ", "varrho" to "ϱ", "sigma" to "σ", "varsigma" to "ς",
        "tau" to "τ", "upsilon" to "υ", "phi" to "ϕ", "varphi" to "φ",
        "chi" to "χ", "psi" to "ψ", "omega" to "ω",
        // Uppercase Greek
        "Gamma" to "Γ", "Delta" to "Δ", "Theta" to "Θ", "Lambda" to "Λ",
        "Xi" to "Ξ", "Pi" to "Π", "Sigma" to "Σ", "Upsilon" to "Υ",
        "Phi" to "Φ", "Psi" to "Ψ", "Omega" to "Ω",
        // Calculus, logic, sets & constants
        "infty" to "∞", "partial" to "∂", "nabla" to "∇",
        "forall" to "∀", "exists" to "∃", "nexists" to "∄",
        "neg" to "¬", "lnot" to "¬", "top" to "⊤", "bot" to "⊥",
        "emptyset" to "∅", "varnothing" to "∅",
        "aleph" to "ℵ", "hbar" to "ℏ", "ell" to "ℓ", "wp" to "℘",
        "imath" to "ı", "jmath" to "ȷ",
        "angle" to "∠", "triangle" to "△", "square" to "□", "blacksquare" to "■",
        "diamond" to "◇", "clubsuit" to "♣", "diamondsuit" to "♢", "heartsuit" to "♡", "spadesuit" to "♠",
        "prime" to "′", "backprime" to "‵", "degree" to "°",
        "therefore" to "∴", "because" to "∵",
        "checkmark" to "✓", "surd" to "√",
        // Dots & punctuation
        "dots" to "…", "ldots" to "…", "cdots" to "⋯", "vdots" to "⋮", "ddots" to "⋱",
        "colon" to ":", "ldotp" to ".", "cdotp" to "·",
        // Brackets & delimiters
        "lbrace" to "{", "rbrace" to "}", "{" to "{", "}" to "}",
        "lbrack" to "[", "rbrack" to "]",
        "langle" to "⟨", "rangle" to "⟩",
        "lfloor" to "⌊", "rfloor" to "⌋", "lceil" to "⌈", "rceil" to "⌉",
        "vert" to "|", "lvert" to "|", "rvert" to "|",
        "Vert" to "‖", "lVert" to "‖", "rVert" to "‖", "|" to "‖",
        "backslash" to "\\", "slash" to "/",
    )

    private fun mapBlackboardBold(raw: String): String =
        buildString(raw.length * 2) {
            for (c in raw) {
                append(
                    when (c) {
                        'C' -> "ℂ"
                        'H' -> "ℍ"
                        'N' -> "ℕ"
                        'P' -> "ℙ"
                        'Q' -> "ℚ"
                        'R' -> "ℝ"
                        'Z' -> "ℤ"
                        in 'A'..'Z' -> String(Character.toChars(0x1D538 + (c - 'A')))
                        in '0'..'9' -> String(Character.toChars(0x1D7D8 + (c - '0')))
                        else -> c.toString()
                    }
                )
            }
        }

    private fun mapCalligraphic(raw: String): String =
        buildString(raw.length * 2) {
            for (c in raw) {
                append(
                    when (c) {
                        'B' -> "ℬ"
                        'E' -> "ℰ"
                        'F' -> "ℱ"
                        'H' -> "ℋ"
                        'I' -> "ℐ"
                        'L' -> "ℒ"
                        'M' -> "ℳ"
                        'R' -> "ℛ"
                        in 'A'..'Z' -> String(Character.toChars(0x1D49C + (c - 'A')))
                        else -> c.toString()
                    }
                )
            }
        }

    private fun mapFraktur(raw: String): String =
        buildString(raw.length * 2) {
            for (c in raw) {
                append(
                    when (c) {
                        'C' -> "ℭ"
                        'H' -> "ℌ"
                        'I' -> "ℑ"
                        'R' -> "ℜ"
                        'Z' -> "ℨ"
                        in 'A'..'Z' -> String(Character.toChars(0x1D504 + (c - 'A')))
                        in 'a'..'z' -> String(Character.toChars(0x1D51E + (c - 'a')))
                        else -> c.toString()
                    }
                )
            }
        }
}
