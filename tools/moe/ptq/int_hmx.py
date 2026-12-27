"""Optional HQ calibration pass for the MobiInfer INT HMX path (CPU or CUDA)."""

import torch


def _fwht32(x):
    """Unnormalised Sylvester transform on consecutive blocks of 32."""
    shape = x.shape
    for width in (1, 2, 4, 8, 16):
        a, b = x.reshape(-1, 2, width).unbind(1)
        x = torch.stack((a + b, a - b), dim=1)
    return x.reshape(shape)


def simulate(x, scales, codes, group=2048, fwht=False, level_count=8):
    """Predict [tokens, channels] outputs from decoded scales and signed LUT values.

    Models v79+ alternating ties, asymmetric activation storage (after zero-point
    cancellation), and the HMX high/low byte conversion. Float operations here
    approximate the DSP reciprocal and qf32 arithmetic.
    """
    k = x.shape[-1]
    width = codes.shape[-1]
    if (
        group not in (256, 512, 1024, 2048)
        or k % 64
        or width not in (16, 32)
        or scales.shape[-1] * width != k
    ):
        raise ValueError(
            "Expected a whole number of 64-wide HQ tiles and a supported group"
        )
    x = x.float()
    out = x.new_zeros((len(x), len(scales)))
    # Mirror w8_fwht_shift on the DSP. HQ2 and HQ4 use one extra bit.
    divisor = 128 if level_count in (4, 16) else 64
    pos = torch.arange(32, device=x.device)
    tie = (pos // 4) % 2
    # Rudin-Shapiro sign is (-1) to the count of adjacent 11 bit pairs.
    signs = x.new_tensor([(-1) ** (i & (i >> 1)).bit_count() for i in range(32)])
    for start in range(0, k, group):
        a = x[:, start : start + group]
        d = scales[:, start // width : (start + group) // width].float()
        q = codes[:, start // width : (start + group) // width].float()
        peak = d.amax(1, keepdim=True)
        mult = (d * 127 / peak.clamp_min(1e-30) + 0.5).floor()
        w = (q * mult[..., None]).reshape(len(q), -1, 32)
        if fwht:
            a = _fwht32(a.reshape(len(a), -1, 32) * signs).reshape_as(a)
            w = _fwht32(((w * signs + 8 - tie) / 16).floor())
            w = ((w + divisor // 2 - tie) / divisor).floor()
        else:
            w = ((w + 64 - tie) / 128).floor()
        w = w.clamp(-128, 127).flatten(1)
        da = a.abs().amax(1, keepdim=True) / 127
        aq = (a / da.clamp_min(1e-30) + 0.5).floor().clamp(-127, 127)
        # p = max(0, bit_length(128*l1) - 15)
        shift = (torch.frexp(w.abs().sum(1) * 128).exponent - 15).clamp_min(0)
        step = (1 << shift).float()
        acc = ((aq @ w.T) / step + 0.5).floor().clamp(-32768, 32767)
        out += acc * da * (peak.T * ((divisor // 2 if fwht else 128) / 127) * step)
    return out


def refine(x, weight, d, idx, levels, lut, group, fwht):
    """Select scale neighbours per output row, with a guard for the legacy path."""

    def decode(raw):
        return lut[raw.long()] if raw.dtype == torch.uint8 else raw.float()

    if not len(x):
        return d, idx, (decode(d)[..., None] * levels[idx.long()]).flatten(1)
    target = x @ weight.T
    base = d.int()
    mids = (levels[:-1] + levels[1:]) * 0.5
    for offset in (0, -1, 1):
        if d.dtype == torch.float16:
            candidate = (d.float() * (1 + 0.02 * offset)).clamp_max(65504).half()
        else:
            candidate = torch.where(
                base == 0, base, (base + offset).clamp(1, 247)
            ).byte()
        scales = decode(candidate)
        ids = (
            idx
            if offset == 0
            else torch.bucketize(
                weight.reshape_as(idx) / scales[..., None].clamp_min(1e-30), mids
            ).byte()
        )
        codes = levels[ids.long()]
        decoded = (scales[..., None] * codes).flatten(1)
        legacy = ((x @ decoded.T) - target).square().sum(0)
        loss = (
            (simulate(x, scales, codes, group, fwht, len(levels)) - target)
            .square()
            .sum(0)
        )
        if offset == 0:
            best_d, best_ids, best_loss, bound = d, idx, loss, legacy
        else:
            better = (loss < best_loss) & (legacy <= bound)
            best_d = torch.where(better[:, None], candidate, best_d)
            best_ids = torch.where(better[:, None, None], ids, best_ids)
            best_loss = torch.where(better, loss, best_loss)
    return (
        best_d,
        best_ids,
        (decode(best_d)[..., None] * levels[best_ids.long()]).flatten(1),
    )
