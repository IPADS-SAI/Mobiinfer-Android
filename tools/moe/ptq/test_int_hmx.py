"""CPU checks for the optional INT HMX calibration pass."""

import unittest

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("INT HMX replay requires PyTorch") from exc

if __package__:
    from .expert_calibration import group_routes
    from .int_hmx import ExpertReplay, _fwht32, refine, simulate
    from .nl_packers import KVALUES_IQ2NL, KVALUES_IQ3NL, KVALUES_IQ4NL, UE5M3_LUT_NP
    from .ptq_calibrate import FMT_SPECS, quantize_blocks_weighted
else:
    from expert_calibration import group_routes
    from int_hmx import ExpertReplay, _fwht32, refine, simulate
    from nl_packers import KVALUES_IQ2NL, KVALUES_IQ3NL, KVALUES_IQ4NL, UE5M3_LUT_NP
    from ptq_calibrate import FMT_SPECS, quantize_blocks_weighted


class TestIntHmx(unittest.TestCase):
    def test_group_routes_in_token_order(self):
        ids = torch.tensor(
            [
                [5, 0, 1, 2, 7, 6, 4, 3],
                [1, 9, 5, 4, 3, 2, 6, 7],
                [9, 0, 2, 3, 4, 7, 6, 1],
            ],
            dtype=torch.int16,
        )
        counts = ids.long().flatten().bincount(minlength=256)
        order, offsets = group_routes(ids, counts.numpy())
        self.assertEqual(len(offsets), 257)
        self.assertEqual(offsets[-1], ids.numel())
        for expert in range(256):
            actual = order[offsets[expert] : offsets[expert + 1]]
            expected = (ids == expert).nonzero()[:, 0]
            torch.testing.assert_close(actual, expected)

    def test_transform_and_group_tail(self):
        x = torch.arange(576).float().reshape(1, -1)
        torch.testing.assert_close(_fwht32(_fwht32(x)), 32 * x)
        d = torch.ones(1, 36)
        q = torch.full((1, 36, 16), 12.0)
        assert simulate(x * 0, d, q).item() == 0
        assert simulate(x, d * 0, q).item() == 0
        # Multipliers 127, signed weights 12, A8 127 and d_a=1.
        # The two groups round to a multiple of 32 and 4 respectively.
        self.assertAlmostEqual(simulate(x * 0 + 127, d, q, 512).item(), 576 * 12 * 128)
        assert torch.isfinite(simulate(x, d, q, 512, True)).all()

    def test_refinement_preserves_both_objectives(self):
        for table in (KVALUES_IQ2NL, KVALUES_IQ3NL):
            for fwht in (False, True):
                with self.subTest(levels=len(table), fwht=fwht):
                    self._check_objectives(table, fwht)

    def _check_objectives(self, table, fwht):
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

    def test_ptq_and_wire_layout(self):
        for fmt in ("iq2_nl_g16", "iq3_nl_g16", "iq4_nl", "iq5_nl_g16"):
            with self.subTest(fmt=fmt):
                self._check_layout(fmt)

    def _check_layout(self, fmt):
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

    def test_refine_external_hessian(self):
        # The Hessian comes from distinct activations, including cross-block correlations.
        torch.manual_seed(125)
        lv, lut = torch.tensor(KVALUES_IQ3NL), torch.tensor(UE5M3_LUT_NP)
        x = torch.randn(24, 256)
        corpus = torch.randn(300, 256)
        h = corpus.T @ corpus / len(corpus)
        d = torch.randint(37, 60, (48, 16), dtype=torch.uint8)
        idx = torch.randint(0, len(lv), (48, 16, 16), dtype=torch.uint8)
        w = (lv[idx.long()] * lut[d.long()][..., None]).flatten(1)
        target = w + 0.15 * w.std() * torch.randn_like(w)
        new_d, new_idx, new_w = refine(x, target, d, idx, lv, lut, 256, False, h)

        def h_loss(v):
            return (((v - target) @ h) * (v - target)).sum(1)

        def replay_loss(scales, ids):
            pred = simulate(x, lut[scales.long()], lv[ids.long()], 256)
            return (pred - x @ target.T).square().sum(0)

        assert ((new_d != d).sum(1) == 1).any()
        assert (h_loss(new_w) <= h_loss(w)).all()
        assert (replay_loss(new_d, new_idx) <= replay_loss(d, idx)).all()
        assert (
            (x @ (new_w - target).T).square().sum(0)
            <= (x @ (w - target).T).square().sum(0)
        ).all()

    def test_empty_expert_and_bad_geometry(self):
        lv, lut = torch.tensor(KVALUES_IQ3NL), torch.tensor(UE5M3_LUT_NP)
        x = torch.zeros(0, 64)
        d = torch.full((2, 4), 70, dtype=torch.uint8)
        idx = torch.zeros(2, 4, 16, dtype=torch.uint8)
        w = (lv[idx.long()] * lut[d.long()][..., None]).flatten(1)
        assert simulate(x, lut[d.long()], lv[idx.long()], fwht=True).shape == (0, 2)
        a, b, value = refine(x, w, d, idx, lv, lut, 256, True)
        assert torch.equal(a, d) and torch.equal(b, idx) and torch.equal(value, w)
        with self.assertRaisesRegex(ValueError, "Hessian"):
            refine(x, w, d, idx, lv, lut, 256, True, torch.eye(16))
        with self.assertRaisesRegex(ValueError, "shapes"):
            refine(x, w, d[:, :3], idx, lv, lut, 256, True)
        with self.assertRaisesRegex(ValueError, "supported group"):
            simulate(x, lut[d.long()], lv[idx.long()], 192)
        with self.assertRaisesRegex(ValueError, "HQ codes"):
            simulate(x, lut[d.long()], lv[idx[:1].long()])

    def test_signed_iq4_scale(self):
        for fwht in (False, True):
            with self.subTest(fwht=fwht):
                torch.manual_seed(11)
                x = torch.randn(3, 64)
                d = torch.tensor([[-0.5, 0.125], [-1.0, -0.25]])
                q = torch.randint(-110, 111, (2, 2, 32)).float()
                expected = simulate(x, d.abs(), q * d.sign()[..., None], 256, fwht, 16)
                torch.testing.assert_close(simulate(x, d, q, 256, fwht, 16), expected)

    def test_refine_negative_fp16_scales(self):
        for fwht in (False, True):
            with self.subTest(fwht=fwht):
                levels = torch.tensor(KVALUES_IQ4NL)
                x = torch.eye(64)
                d = torch.full((1, 2), -0.5, dtype=torch.float16)
                ids = torch.full((1, 2, 32), 7, dtype=torch.uint8)
                correct_ids = torch.arange(64).reshape_as(ids) % 8 + 4
                correct_d = (d.float() * 1.02).half()
                w = (levels[correct_ids] * correct_d[..., None]).flatten(1)
                new_d, new_ids, new_w = refine(x, w, d, ids, levels, None, 256, fwht)
                assert torch.equal(new_ids.long(), correct_ids)
                assert torch.equal(new_d, correct_d)
                assert torch.equal(new_w, w)

    def test_large_group(self):
        # One group at K=4096, two at K=4160. Isolate the second contribution
        # so this also exercises the 64-element group tail.
        x = torch.full((1, 4160), 127.0)
        d = torch.ones(1, 260)
        q = torch.full((1, 260, 16), 12.0)
        for k in (4096, 4160):
            y = simulate(x[:, :k], d[:, : k // 16], q[:, : k // 16], 4096)
            self.assertEqual(y.item(), k * 12 * 128)

    def test_replay_scope_and_coverage(self):
        torch.manual_seed(42)
        levels = torch.tensor(KVALUES_IQ3NL)
        lut = torch.tensor(UE5M3_LUT_NP)
        # One route to an expert in a previous batch, no routes to the first
        # expert in this batch, and a long final segment capped at 128 rows.
        offsets = [0, 1, 1, 201]
        x = torch.randn(201, 64)
        order = torch.randperm(201)
        h = torch.eye(64).repeat(3, 1, 1)
        d = torch.randint(28, 55, (3, 64, 4), dtype=torch.uint8)
        idx = torch.randint(0, 8, (3, 64, 4, 16), dtype=torch.uint8)
        decoded = (levels[idx.long()] * lut[d.long()][..., None]).flatten(2)
        weights = 1.07 * decoded

        for mode in ("auto", 2048):
            replay = ExpertReplay(mode, False, offsets, levels, lut)
            projections = [
                (weights, d.clone(), idx.clone(), decoded.clone(), h) for _ in range(3)
            ]
            for start, end in ((0, 1), (1, 3)):
                batch = [tuple(t[start:end] for t in p) for p in projections]
                replay.apply(x, order, start, *batch)
            result = replay.summary()
            self.assertEqual(result["experts_replayed"], 2)
            self.assertEqual(result["experts_without_samples"], 1)
            self.assertEqual(result["routed_rows_replayed"], 129)
            target = {"gate", "up"} if mode == "auto" else {"gate", "up", "down"}
            self.assertEqual(set(result["projections"]), target)
            for name, (_, raw, ids, value, _) in zip(
                ("gate", "up", "down"), projections
            ):
                self.assertTrue(torch.equal(raw[1], d[1]))
                self.assertTrue(torch.equal(ids[1], idx[1]))
                self.assertTrue(torch.equal(value[1], decoded[1]))
                if name not in target:
                    self.assertTrue(torch.equal(raw, d))
                    self.assertTrue(torch.equal(ids, idx))
                    self.assertTrue(torch.equal(value, decoded))
                    continue
                metric = result["projections"][name]
                self.assertLess(metric["sse_after"], metric["sse_before"])
                changed = (value != decoded).any(-1).sum().item()
                self.assertEqual(metric["channels_changed"], changed)
