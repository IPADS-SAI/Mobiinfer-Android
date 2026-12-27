"""CPU checks for the optional INT HMX calibration pass."""

import pytest

torch = pytest.importorskip("torch")

from .int_hmx import _fwht32, refine, simulate
from .nl_packers import KVALUES_IQ2NL, KVALUES_IQ3NL, UE5M3_LUT_NP


def test_transform_and_group_tail():
    x = torch.arange(576).float().reshape(1, -1)
    torch.testing.assert_close(_fwht32(_fwht32(x)), 32 * x)
    d = torch.ones(1, 36)
    q = torch.full((1, 36, 16), 12.0)
    assert simulate(x * 0, d, q).item() == 0
    assert simulate(x, d * 0, q).item() == 0
    # Multipliers 127, signed weights 12, A8 127 and d_a=1.
    # The two groups round to a multiple of 32 and 4 respectively.
    assert simulate(x * 0 + 127, d, q, 512).item() == pytest.approx(576 * 12 * 128)
    assert torch.isfinite(simulate(x, d, q, 512, True)).all()


@pytest.mark.parametrize("fwht", [False, True])
@pytest.mark.parametrize("table", [KVALUES_IQ2NL, KVALUES_IQ3NL])
def test_refinement_preserves_both_objectives(table, fwht):
    torch.manual_seed(17)
    lv, lut = torch.tensor(table), torch.tensor(UE5M3_LUT_NP)
    x = torch.randn(13, 512)
    d = torch.randint(38, 52, (9, 32), dtype=torch.uint8)
    idx = torch.randint(0, len(lv), (9, 32, 16), dtype=torch.uint8)
    w = (lv[idx.long()] * lut[d.long()][..., None]).flatten(1)
    target = w * 1.06
    new_d, new_idx, new_w = refine(x, target, d, idx, lv, lut, 256, fwht)
    assert new_d.dtype == new_idx.dtype == torch.uint8

    def score(v):
        return (v - x @ target.T).square().sum(0)

    def replay(scales, ids):
        return simulate(x, lut[scales.long()], lv[ids.long()], 256, fwht, len(lv))

    assert (score(x @ new_w.T) <= score(x @ w.T)).all()
    assert (score(replay(new_d, new_idx)) <= score(replay(d, idx))).all()
    assert (new_d != d).any()


@pytest.mark.parametrize("fmt", ["iq2_nl_g16", "iq3_nl_g16", "iq4_nl", "iq5_nl_g16"])
def test_ptq_and_wire_layout(fmt):
    from .ptq_calibrate import FMT_SPECS, quantize_blocks_weighted

    torch.manual_seed(11)
    spec = FMT_SPECS[fmt]
    width = spec["g"]
    levels = torch.tensor(spec["kvalues"])
    lut = torch.tensor(UE5M3_LUT_NP)
    weight = torch.randn(4, 256)
    blocks = weight.reshape(4, -1, width)
    mids = 0.5 * (levels[:-1] + levels[1:])
    d, _, idx, _ = quantize_blocks_weighted(
        blocks, torch.ones_like(blocks), fmt, levels, mids, lut
    )
    d, idx, decoded = refine(
        torch.randn(8, 256), weight, d, idx, levels, lut, 256, True
    )
    packed = spec["pack_torch_fn"](d, idx)
    assert packed.shape == d.shape + (spec["block_bytes"],)
    assert torch.isfinite(decoded).all()
    if fmt == "iq4_nl":
        assert torch.equal(
            packed[..., :2].contiguous().view(torch.float16).squeeze(-1), d
        )
        assert torch.equal(packed[..., 2:] & 15, idx[..., :16])
        assert torch.equal(packed[..., 2:] >> 4, idx[..., 16:])
    elif fmt == "iq5_nl_g16":
        assert torch.equal(packed[..., 0], d)
        for i in range(16):
            low = (packed[..., 1 + i // 2] >> (4 * (i % 2))) & 15
            high = (packed[..., 9 + i // 8] >> (i % 8)) & 1
            assert torch.equal(low | (high << 4), idx[..., i])
