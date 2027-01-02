package com.mobiinfer.demo.ui.call

import android.graphics.RuntimeShader
import android.os.Build
import android.util.Log
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.size
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.ShaderBrush
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import kotlin.math.cos
import kotlin.math.sin

private const val TAG = "VoiceOrb"

/**
 * Luminous pearl orb: a soft mesh gradient of three slow colour pools inside a
 * crisp, anti-aliased sphere with gentle spherical shading and a faint halo.
 * Everything is low-frequency and low-contrast so it reads as calm light, not texture.
 */
private const val ORB_AGSL_SHADER = """
uniform float2 uResolution;
uniform float uTime;
uniform float uFlow;
uniform float uEnergy;
uniform float uAiMix;
uniform float uBargeIn;
uniform float uMuted;
uniform float uConnecting;

float hash12(float2 p) {
    return fract(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453);
}

float pool(float2 q, float2 c, float k) {
    float2 d = q - c;
    return exp(-dot(d, d) * k);
}

half4 main(float2 fragCoord) {
    float minDim = min(uResolution.x, uResolution.y);
    float2 uv = (fragCoord - 0.5 * uResolution) / minDim;
    float px = 1.0 / max(minDim, 1.0);
    float d = length(uv);

    float e = clamp(uEnergy, 0.0, 1.0);
    float radius = 0.330 + 0.006 * sin(uTime * 1.3) + e * 0.032 - uMuted * 0.020;

    // ---- palettes -------------------------------------------------------
    float3 lTop = float3(0.93, 0.97, 1.00);
    float3 lBot = float3(0.16, 0.46, 0.98);
    float3 lA   = float3(0.48, 0.82, 1.00);
    float3 lB   = float3(0.28, 0.40, 1.00);
    float3 lC   = float3(0.80, 0.95, 1.00);

    float3 aTop = float3(0.97, 0.94, 1.00);
    float3 aBot = float3(0.34, 0.28, 0.96);
    float3 aA   = float3(0.66, 0.55, 1.00);
    float3 aB   = float3(0.38, 0.50, 1.00);
    float3 aC   = float3(1.00, 0.80, 0.94);

    float3 mTop = float3(0.60, 0.63, 0.69);
    float3 mBot = float3(0.20, 0.22, 0.27);
    float3 mA   = float3(0.44, 0.47, 0.53);
    float3 mB   = float3(0.30, 0.33, 0.39);
    float3 mC   = float3(0.54, 0.57, 0.62);

    float3 cTop = mix(lTop, aTop, uAiMix);
    float3 cBot = mix(lBot, aBot, uAiMix);
    float3 cA   = mix(lA, aA, uAiMix);
    float3 cB   = mix(lB, aB, uAiMix);
    float3 cC   = mix(lC, aC, uAiMix);

    cTop = mix(cTop, mTop, uMuted);
    cBot = mix(cBot, mBot, uMuted);
    cA   = mix(cA, mA, uMuted);
    cB   = mix(cB, mB, uMuted);
    cC   = mix(cC, mC, uMuted);

    cA = mix(cA, float3(1.00, 0.74, 0.36), uBargeIn * 0.75);
    cB = mix(cB, float3(1.00, 0.55, 0.30), uBargeIn * 0.60);

    // ---- sphere body ----------------------------------------------------
    float2 p = uv / max(radius, 0.001);
    float r2 = min(dot(p, p), 1.0);
    float z = sqrt(1.0 - r2);

    // very gentle low-frequency warp so pools feel liquid
    float f = uFlow;
    float2 q = p + 0.10 * float2(sin(p.y * 2.1 + f * 0.9), cos(p.x * 1.9 - f * 0.7));

    float2 c1 = 0.46 * float2(cos(f * 0.83), sin(f * 0.67));
    float2 c2 = 0.52 * float2(cos(f * 0.61 + 2.1), sin(f * 0.79 + 1.3));
    float2 c3 = 0.40 * float2(cos(f * 0.71 + 4.2), sin(f * 0.53 + 3.7));

    float k = 2.0 - e * 0.5;
    float w1 = pool(q, c1, k);
    float w2 = pool(q, c2, k * 1.1);
    float w3 = pool(q, c3, k * 1.3);

    float3 col = mix(cTop, cBot, smoothstep(-1.0, 1.1, p.y));
    col = mix(col, cA, w1 * 0.85);
    col = mix(col, cB, w2 * 0.70);
    col = mix(col, cC, w3 * 0.60);

    // soft spherical depth: slightly deeper toward the limb
    col *= 0.80 + 0.20 * z;

    // luminous limb (inner fresnel) — soft, not a hard line
    float fres = pow(1.0 - z, 3.0);
    col = mix(col, mix(cC, float3(1.0), 0.5), fres * (0.38 + e * 0.20));

    // soft top-left highlight
    float2 hs = p - float2(-0.34, -0.42);
    col += float3(1.0) * exp(-dot(hs, hs) * 4.5) * 0.22 * (1.0 - uMuted * 0.6);

    col *= 0.96 + e * 0.10;
    col *= 1.0 - uMuted * 0.25;

    float mask = 1.0 - smoothstep(radius - px, radius + px, d);

    // ---- halo -----------------------------------------------------------
    float3 haloCol = mix(cA, cB, 0.5);
    float outside = max(0.0, d - radius);
    float halo = exp(-outside * (22.0 - e * 8.0)) * (0.28 + e * 0.32);
    halo *= 1.0 - smoothstep(radius + 0.06, 0.49, d);
    halo *= 1.0 - uMuted * 0.70;

    // connecting: a soft light gliding along the limb
    float ang = atan(uv.y, uv.x);
    float sweep = pow(0.5 + 0.5 * cos(ang - uTime * 2.2), 8.0);
    float ringBand = exp(-pow((d - radius) / (px * 3.0), 2.0));
    float glide = sweep * ringBand * uConnecting * 0.55;

    float3 rgb = col * mask + haloCol * halo * (1.0 - mask) + float3(1.0) * glide;
    float a = clamp(mask + halo * (1.0 - mask) + glide, 0.0, 1.0);

    // dither to kill banding on dark backgrounds
    rgb += (hash12(fragCoord) - 0.5) / 255.0 * a;

    return half4(half3(rgb), half(a));
}
"""

/** Full-screen atmospheric glow behind the orb. */
@Composable
internal fun VoiceAmbientBackdrop(
    phase: OmniCallPhase,
    physics: OrbPhysicsState,
    modifier: Modifier = Modifier,
) {
    Canvas(modifier = modifier.fillMaxSize()) {
        if (size.minDimension <= 0f) return@Canvas
        val base = when (phase) {
            OmniCallPhase.AI_SPEAKING -> Color(0xFF5B4CF0)
            OmniCallPhase.BARGE_IN -> Color(0xFFF59E0B)
            OmniCallPhase.MUTED, OmniCallPhase.ERROR -> Color(0xFF3F4756)
            else -> Color(0xFF2E6BF0)
        }
        val energy = physics.energy
        val cx = size.width * 0.5f
        val cy = size.height * 0.43f
        val radius = size.minDimension * (0.85f + energy * 0.10f)
        val alpha = if (phase == OmniCallPhase.MUTED || phase == OmniCallPhase.ERROR) {
            0.07f
        } else {
            0.12f + energy * 0.08f
        }
        drawRect(color = Color(0xFF05070C))
        drawCircle(
            brush = Brush.radialGradient(
                colorStops = arrayOf(
                    0.0f to base.copy(alpha = alpha),
                    0.45f to base.copy(alpha = alpha * 0.35f),
                    1.0f to Color.Transparent,
                ),
                center = Offset(cx, cy),
                radius = radius,
            ),
            radius = radius,
            center = Offset(cx, cy),
        )
    }
}

/**
 * Centerpiece voice orb. AGSL [RuntimeShader] on Android 13+, matching Canvas renderer below.
 */
@Composable
internal fun VoiceOrb(
    physics: OrbPhysicsState,
    modifier: Modifier = Modifier,
    size: Dp = 264.dp,
) {
    val runtimeShader = remember {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            runCatching { RuntimeShader(ORB_AGSL_SHADER) }
                .onFailure { Log.w(TAG, "Orb shader compile failed; using Canvas fallback", it) }
                .getOrNull()
        } else {
            null
        }
    }

    Box(modifier = modifier.size(size), contentAlignment = Alignment.Center) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            if (this.size.minDimension <= 0f) return@Canvas
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && runtimeShader != null) {
                runtimeShader.setFloatUniform("uResolution", this.size.width, this.size.height)
                runtimeShader.setFloatUniform("uTime", physics.timeSec)
                runtimeShader.setFloatUniform("uFlow", physics.flow)
                runtimeShader.setFloatUniform("uEnergy", physics.energy)
                runtimeShader.setFloatUniform("uAiMix", physics.aiMix)
                runtimeShader.setFloatUniform("uBargeIn", physics.bargeIn)
                runtimeShader.setFloatUniform("uMuted", physics.muted)
                runtimeShader.setFloatUniform("uConnecting", physics.connecting)
                drawRect(brush = ShaderBrush(runtimeShader))
            } else {
                drawFallbackOrb(physics)
            }
        }
    }
}

internal class OrbPhysicsState {
    var timeSec by mutableFloatStateOf(0f)

    /** Integrated animation phase; speeds up with energy without jumping. */
    var flow by mutableFloatStateOf(0f)
    var energy by mutableFloatStateOf(0f)
    var aiMix by mutableFloatStateOf(0f)
    var bargeIn by mutableFloatStateOf(0f)
    var muted by mutableFloatStateOf(0f)
    var connecting by mutableFloatStateOf(0f)
}

@Composable
internal fun rememberOrbPhysics(
    phase: OmniCallPhase,
    audioProvider: () -> OmniCallAudioTelemetry,
): OrbPhysicsState {
    val state = remember { OrbPhysicsState() }
    val currentPhase by rememberUpdatedState(phase)
    val currentAudioProvider by rememberUpdatedState(audioProvider)
    var lastBargeNonce by remember { mutableLongStateOf(0L) }

    LaunchedEffect(Unit) {
        var lastFrameNs = 0L
        while (true) {
            withFrameNanos { frameNs ->
                val dt = if (lastFrameNs == 0L) {
                    0.016f
                } else {
                    ((frameNs - lastFrameNs) / 1_000_000_000f).coerceIn(0.004f, 0.05f)
                }
                lastFrameNs = frameNs
                state.timeSec = (state.timeSec + dt) % 3600f

                val livePhase = currentPhase
                val telemetry = currentAudioProvider()
                if (telemetry.bargeInNonce != lastBargeNonce && telemetry.bargeInNonce != 0L) {
                    lastBargeNonce = telemetry.bargeInNonce
                    state.bargeIn = 1f
                }

                val isMuted = livePhase == OmniCallPhase.MUTED || livePhase == OmniCallPhase.ERROR
                val isAi = livePhase == OmniCallPhase.AI_SPEAKING ||
                    (!isMuted && telemetry.aiSpeaking && telemetry.aiLevel >= telemetry.micLevel)
                val isConnecting = livePhase == OmniCallPhase.CONNECTING ||
                    livePhase == OmniCallPhase.UPGRADING_VISION

                val rawEnergy = when {
                    isMuted -> 0f
                    isConnecting -> 0.10f
                    else -> maxOf(telemetry.micLevel, telemetry.aiLevel).coerceIn(0f, 1f)
                }
                val energyRate = if (rawEnergy > state.energy) 12f else 4f
                state.energy += (rawEnergy - state.energy) * (dt * energyRate).coerceIn(0f, 1f)

                val flowSpeed = if (isMuted) 0.15f else 0.35f + state.energy * 1.1f
                state.flow = (state.flow + dt * flowSpeed) % 6283.1855f

                val targetAi = if (isAi) 1f else 0f
                state.aiMix += (targetAi - state.aiMix) * (dt * 4f).coerceIn(0f, 1f)

                val targetMuted = if (isMuted) 1f else 0f
                state.muted += (targetMuted - state.muted) * (dt * 6f).coerceIn(0f, 1f)

                val targetConn = if (isConnecting) 1f else 0f
                state.connecting += (targetConn - state.connecting) * (dt * 5f).coerceIn(0f, 1f)

                val targetBarge = if (livePhase == OmniCallPhase.BARGE_IN) 0.7f else 0f
                val bargeRate = if (state.bargeIn > targetBarge) 2.6f else 8f
                state.bargeIn += (targetBarge - state.bargeIn) * (dt * bargeRate).coerceIn(0f, 1f)
            }
        }
    }
    return state
}

/** API 24-32 renderer: same composition built from clipped radial gradients. */
private fun DrawScope.drawFallbackOrb(physics: OrbPhysicsState) {
    val minDim = size.minDimension
    if (minDim <= 0f) return
    val cx = size.width * 0.5f
    val cy = size.height * 0.5f
    val e = physics.energy
    val radius = minDim * (0.330f + 0.006f * sin(physics.timeSec * 1.3f) + e * 0.032f - physics.muted * 0.020f)
    if (radius <= 0f) return
    val f = physics.flow

    fun pick(listen: Color, ai: Color, mute: Color): Color =
        lerp(lerp(listen, ai, physics.aiMix), mute, physics.muted)

    val top = pick(Color(0xFFEDF7FF), Color(0xFFF7F0FF), Color(0xFF9AA1B0))
    val bottom = pick(Color(0xFF2975FA), Color(0xFF5747F5), Color(0xFF333845))
    var a = pick(Color(0xFF7AD1FF), Color(0xFFA88CFF), Color(0xFF707887))
    var b = pick(Color(0xFF4766FF), Color(0xFF6180FF), Color(0xFF4D5463))
    val c = pick(Color(0xFFCCF2FF), Color(0xFFFFCCF0), Color(0xFF8A919E))
    a = lerp(a, Color(0xFFFFBD5C), physics.bargeIn * 0.75f)
    b = lerp(b, Color(0xFFFF8C4D), physics.bargeIn * 0.6f)

    // halo
    val haloR = radius * 1.45f
    val haloAlpha = (0.26f + e * 0.30f) * (1f - physics.muted * 0.7f)
    drawCircle(
        brush = Brush.radialGradient(
            colorStops = arrayOf(
                0.0f to lerp(a, b, 0.5f).copy(alpha = haloAlpha),
                (radius / haloR) to lerp(a, b, 0.5f).copy(alpha = haloAlpha * 0.8f),
                1.0f to Color.Transparent,
            ),
            center = Offset(cx, cy),
            radius = haloR,
        ),
        radius = haloR,
        center = Offset(cx, cy),
    )

    val circle = Path().apply { addOval(Rect(Offset(cx, cy), radius)) }
    clipPath(circle) {
        drawRect(
            brush = Brush.verticalGradient(
                colors = listOf(top, bottom),
                startY = cy - radius,
                endY = cy + radius * 1.05f,
            ),
        )
        val pools = listOf(
            Triple(Offset(cos(f * 0.83f), sin(f * 0.67f)) * 0.46f, a, 0.85f),
            Triple(Offset(cos(f * 0.61f + 2.1f), sin(f * 0.79f + 1.3f)) * 0.52f, b, 0.70f),
            Triple(Offset(cos(f * 0.71f + 4.2f), sin(f * 0.53f + 3.7f)) * 0.40f, c, 0.60f),
        )
        for ((unit, color, strength) in pools) {
            val center = Offset(cx + unit.x * radius, cy + unit.y * radius)
            val r = radius * 0.95f
            drawCircle(
                brush = Brush.radialGradient(
                    colors = listOf(color.copy(alpha = strength), Color.Transparent),
                    center = center,
                    radius = r,
                ),
                radius = r,
                center = center,
            )
        }
        val hl = Offset(cx - radius * 0.34f, cy - radius * 0.42f)
        drawCircle(
            brush = Brush.radialGradient(
                colors = listOf(Color.White.copy(alpha = 0.22f * (1f - physics.muted * 0.6f)), Color.Transparent),
                center = hl,
                radius = radius * 0.6f,
            ),
            radius = radius * 0.6f,
            center = hl,
        )
        drawCircle(
            brush = Brush.radialGradient(
                colorStops = arrayOf(
                    0.70f to Color.Transparent,
                    1.0f to lerp(c, Color.White, 0.5f).copy(alpha = 0.35f + e * 0.2f),
                ),
                center = Offset(cx, cy),
                radius = radius,
            ),
            radius = radius,
            center = Offset(cx, cy),
        )
    }
    drawCircle(
        color = Color.White.copy(alpha = 0.10f),
        radius = radius,
        center = Offset(cx, cy),
        style = Stroke(width = 0.75.dp.toPx()),
    )
}
