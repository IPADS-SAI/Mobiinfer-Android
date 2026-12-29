package com.mobiinfer.demo.tools

import java.math.BigDecimal
import java.math.MathContext

/** Finite decimal arithmetic with DECIMAL128 rounding for division. */
internal object SafeMathEvaluator {
    const val MAX_EXPRESSION_LENGTH = 256
    private const val MAX_NESTING = 32
    private val magnitudeLimit = BigDecimal.ONE.scaleByPowerOfTen(128)

    enum class Error { INVALID_EXPRESSION, TOO_LONG, DIVIDE_BY_ZERO, OVERFLOW }

    class EvaluationException(val error: Error) : IllegalArgumentException(error.name)

    fun evaluate(expression: String): BigDecimal {
        if (expression.length > MAX_EXPRESSION_LENGTH) fail(Error.TOO_LONG)
        return Parser(expression).parse().stripTrailingZeros()
    }

    private class Parser(private val input: String) {
        private var position = 0

        fun parse(): BigDecimal {
            val value = expression(0)
            skipWhitespace()
            if (position != input.length) fail(Error.INVALID_EXPRESSION)
            return value
        }

        private fun expression(depth: Int): BigDecimal {
            var value = term(depth)
            while (true) {
                value = when {
                    consume('+') -> checked(value.add(term(depth)))
                    consume('-') -> checked(value.subtract(term(depth)))
                    else -> return value
                }
            }
        }

        private fun term(depth: Int): BigDecimal {
            var value = factor(depth)
            while (true) {
                value = when {
                    consume('*') -> checked(value.multiply(factor(depth)))
                    consume('/') -> checked(value.divide(nonzeroFactor(depth), MathContext.DECIMAL128))
                    consume('%') -> checked(value.remainder(nonzeroFactor(depth)))
                    else -> return value
                }
            }
        }

        private fun nonzeroFactor(depth: Int): BigDecimal {
            val value = factor(depth)
            if (value.signum() == 0) fail(Error.DIVIDE_BY_ZERO)
            return value
        }

        private fun factor(depth: Int): BigDecimal {
            if (depth > MAX_NESTING) fail(Error.INVALID_EXPRESSION)
            if (consume('-')) return factor(depth + 1).negate()
            if (consume('(')) {
                val value = expression(depth + 1)
                if (!consume(')')) fail(Error.INVALID_EXPRESSION)
                return value
            }

            val start = position
            while (position < input.length && input[position] in '0'..'9') position++
            if (input.getOrNull(position) == '.') {
                position++
                while (position < input.length && input[position] in '0'..'9') position++
            }
            val value = input.substring(start, position).toBigDecimalOrNull()
                ?: fail(Error.INVALID_EXPRESSION)
            return checked(value)
        }

        private fun consume(char: Char): Boolean {
            skipWhitespace()
            if (input.getOrNull(position) != char) return false
            position++
            return true
        }

        private fun skipWhitespace() {
            while (input.getOrNull(position)?.isWhitespace() == true) position++
        }
    }

    private fun checked(value: BigDecimal): BigDecimal {
        if (value.abs() >= magnitudeLimit) fail(Error.OVERFLOW)
        return value
    }

    private fun fail(error: Error): Nothing = throw EvaluationException(error)
}
