package com.mobiinfer.demo.ui.home

/** UI port used by the Local API / Image API status capsule controllers. */
fun interface LocalApiCapsuleUiPort {
    fun render(state: HomeApiCapsuleState)
}
