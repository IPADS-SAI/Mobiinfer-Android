package com.mobiinfer.demo.ui.home

/**
 * Thin UI port between chat coordinators and the composer text field.
 * Business logic keeps reading/writing through this contract so the Compose
 * composer and coordinators share the same wiring.
 */
interface ChatInputPort {
    fun getText(): String
    fun setText(text: String)
    fun clearText()
    fun moveCursorToEnd()
    fun clearFocus()
    fun hideKeyboard()
}
