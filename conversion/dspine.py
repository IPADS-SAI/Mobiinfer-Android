from __future__ import annotations

import logging
from typing import Any, Iterable

import numpy as np
import torch
from torch import Tensor

import gguf

from .base import LazyTorchTensor, ModelBase
from .qwen import DFlashModel, _LinearAttentionVReorderBase

logger = logging.getLogger("hf-to-gguf")


@ModelBase.register("Qwen4DSpine2DraftModel")
class Qwen4DSpine2Model(DFlashModel):
    """Converter for Qwen4-DSpine2 (CLSM + QSP-Bridge + CausalTailCorrector) draft models."""

    model_arch = gguf.MODEL_ARCH.DSPINE

    _SKIP_TENSORS = frozenset({
        "bridge.centroids_raw",
        "bridge.centroids_unit",
        "bridge.cluster_valid_mask",
    })

    _GDN_MODE_MAP = {
        "none": 0,
        "readonly": 1,
        "inblock_wy": 2,
    }

    # Exact 1:1 non-block tensor renames (HF stripped of optional "model." -> GGUF name)
    _STATIC_MAP = {
        "aux_fusion.down.weight":        "aux_fusion_down.weight",
        "aux_fusion.up.weight":          "aux_fusion_up.weight",
        "mtp_slot0.enorm.weight":        "mtp_slot0_enorm.weight",
        "mtp_slot0.hnorm.weight":        "mtp_slot0_hnorm.weight",
        "mtp_slot0.eh_proj.weight":      "mtp_slot0_eh_proj.weight",
        "mtp_slot0.gate":                "mtp_slot0_gate",
        "slot_init.enorm.weight":        "slot_init_enorm.weight",
        "slot_init.hnorm.weight":        "slot_init_hnorm.weight",
        "slot_init.down.weight":         "slot_init_down.weight",
        "slot_init.slot_embed":          "slot_init_embed",
        "context_proj.weight":           "fc.weight",
        "context_norm.weight":           "enc.output_norm.weight",
        "layer_fusion_weights":          "layer_fusion_weights",
        "norm.weight":                   "output_norm.weight",
        "bridge.pfx_q.weight":           "bridge_pfx_q.weight",
        "bridge.pfx_k.weight":           "bridge_pfx_k.weight",
        "bridge.pfx_v.weight":           "bridge_pfx_v.weight",
        "bridge.adj_v.weight":           "bridge_adj_v.weight",
        "bridge.gate_q.weight":          "bridge_gate_q.weight",
        "bridge.gate_e.weight":          "bridge_gate_e.weight",
        "bridge.gate_biases":            "bridge_gate_biases",
        "bridge.rec_gate_biases":        "bridge_rec_gate_biases",
        "bridge.raw_inv_temp":           "bridge_raw_inv_temp",
        "bridge.read_res_scales":        "bridge_read_res_scales",
        "bridge.write_scales":           "bridge_write_scales",
        "bridge.steer_scales":           "bridge_steer_scales",
        "bridge.innov_norm.weight":      "bridge_innov_norm.weight",
        "bridge.spine_norm.weight":      "bridge_spine_norm.weight",
        "bridge.innov_down.weight":      "bridge_innov_down.weight",
        "bridge.innov_up.weight":        "bridge_innov_up.weight",
        "tail_corrector.h_norm.weight":      "tail_h_norm.weight",
        "tail_corrector.embed_norm.weight":  "tail_embed_norm.weight",
        "tail_corrector.lm_norm.weight":     "tail_lm_norm.weight",
        "tail_corrector.pfx_norm.weight":    "tail_pfx_norm.weight",
        "tail_corrector.gate_proj.weight":   "tail_gate_proj.weight",
        "tail_corrector.up_proj.weight":     "tail_up_proj.weight",
        "tail_corrector.down_proj.weight":   "tail_down_proj.weight",
        "tail_corrector.pfx_q.weight":       "tail_pfx_q.weight",
        "tail_corrector.pfx_k.weight":       "tail_pfx_k.weight",
        "tail_corrector.pfx_v.weight":       "tail_pfx_v.weight",
        "tail_corrector.pfx_o.weight":       "tail_pfx_o.weight",
        "selector_hidden.weight":            "selector_hidden.weight",
        "selector_predecessor.weight":       "selector_predecessor.weight",
        "selector_successor.weight":         "selector_successor.weight",
        "selector_decay_logit":              "selector_decay_logit",
        "minitail.h_proj.weight":            "minitail.h_proj.weight",
        "minitail.emb_proj.weight":          "minitail.emb_proj.weight",
        "minitail.in_norm.weight":           "minitail.in_norm.weight",
        "minitail.gru_ih.weight":            "minitail.gru_ih.weight",
        "minitail.gru_ih.bias":              "minitail.gru_ih.bias",
        "minitail.gru_hh.weight":            "minitail.gru_hh.weight",
        "minitail.gru_hh.bias":              "minitail.gru_hh.bias",
        "minitail.gru.weight_ih":            "minitail.gru_ih.weight",
        "minitail.gru.bias_ih":              "minitail.gru_ih.bias",
        "minitail.gru.weight_hh":            "minitail.gru_hh.weight",
        "minitail.gru.bias_hh":              "minitail.gru_hh.bias",
        "minitail.gru_cell.weight_ih":       "minitail.gru_ih.weight",
        "minitail.gru_cell.bias_ih":         "minitail.gru_ih.bias",
        "minitail.gru_cell.weight_hh":       "minitail.gru_hh.weight",
        "minitail.gru_cell.bias_hh":         "minitail.gru_hh.bias",
        "minitail.out_norm.weight":          "minitail.out_norm.weight",
        "minitail.out_proj.weight":          "minitail.out_proj.weight",
        "lm_head_sl81k.weight":              "output.weight",
        "lm_head.weight":                    "output.weight",
        "output.weight":                     "output.weight",
    }

    _BRIDGE_HOP_MAP = {
        "read_norms":      "bridge_read_norm.weight",
        "read_gate":       "bridge_read_gate.weight",
        "read_down":       "bridge_read_down.weight",
        "read_up":         "bridge_read_up.weight",
        "cluster_routers": "bridge_router.weight",
        "emb_norms":       "bridge_emb_norm.weight",
        "state_norms":     "bridge_state_norm.weight",
        "ctx_mods":        "bridge_ctx_mod.weight",
        "steer_e_projs":   "bridge_steer_e.weight",
        "steer_out_projs": "bridge_steer_out.weight",
        "write_projs":     "bridge_write_proj.weight",
    }

    _LAYER_MAP = {
        "input_layernorm.weight":               "attn_norm.weight",
        "post_attention_layernorm.weight":      "ffn_norm.weight",
        "ctx_inject_proj.weight":               "ctx_inject_proj.weight",
        "ctx_inject_gate":                      "ctx_inject_gate",
        "attn_conv.base_kernel":                "attn_conv_base",
        "attn_conv.kernel_projection.weight":   "attn_conv_proj.weight",
        "mlp_conv.base_kernel":                 "ffn_conv_base",
        "mlp_conv.kernel_projection.weight":    "ffn_conv_proj.weight",
        "qsa_reader.q_proj.weight":             "attn_q.weight",
        "qsa_reader.k_proj.weight":             "attn_k.weight",
        "qsa_reader.v_proj.weight":             "attn_v.weight",
        "qsa_reader.o_proj.weight":             "attn_output.weight",
        "qsa_reader.sink_logits":               "attn_sinks.weight",
        "qsa_reader.o_adapt_down.weight":       "qsa_oadapt_down.weight",
        "qsa_reader.o_adapt_up.weight":         "qsa_oadapt_up.weight",
        "mlp.gate_proj.weight":                 "ffn_gate.weight",
        "mlp.up_proj.weight":                   "ffn_up.weight",
        "mlp.down_proj.weight":                 "ffn_down.weight",
        "gdn_reader.q_proj.weight":             "gdn_q_proj.weight",
        "gdn_reader.conv_q_weight":             "gdn_conv_q",
        "gdn_reader.norm.weight":               "gdn_norm.weight",
        "clsm_gate.base_scale":                 "clsm_base_scale",
        "clsm_gate.h_down.weight":              "clsm_h_down.weight",
        "clsm_gate.s_down.weight":              "clsm_s_down.weight",
        "clsm_gate.s_down.bias":                "clsm_s_down.bias",
        "clsm_gate.gate_up.weight":             "clsm_gate_up.weight",
    }

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._aux_norms: dict[int, Tensor] = {}
        self._cached_bridge_hops: int | None = None
        self._cached_tail_steps: int | None = None
        self._cached_has_selector: bool | None = None
        self._cached_minitail_type: str | None = None

    def _dspine_cfg(self) -> dict[str, Any]:
        cfg = self.hparams.get("dspine2_config")
        if not isinstance(cfg, dict):
            raise ValueError("Qwen4DSpine2DraftModel requires 'dspine2_config' in config.json")
        return cfg

    @classmethod
    def filter_tensors(cls, item):
        # Keep raw HF names without adding a redundant "model." prefix
        name, gen = item
        if name.startswith("model."):
            name = name[len("model."):]
        return name, gen

    def _bridge_hops(self) -> int:
        if self._cached_bridge_hops is not None:
            return self._cached_bridge_hops
        dcfg = self._dspine_cfg()
        if not bool(dcfg.get("enable_qsp_bridge", True)):
            self._cached_bridge_hops = 0
        elif "bridge.core_ids" not in self.model_tensors:
            self._cached_bridge_hops = 0
        else:
            self._cached_bridge_hops = max(0, self.block_count - 1)
        return self._cached_bridge_hops

    def _tail_steps(self) -> int:
        if self._cached_tail_steps is not None:
            return self._cached_tail_steps
        dcfg = self._dspine_cfg()
        if str(dcfg.get("tail_mode", "causal_dual")) == "none":
            self._cached_tail_steps = 0
        elif "tail_corrector.h_norm.weight" not in self.model_tensors:
            self._cached_tail_steps = 0
        else:
            block_size = int(dcfg.get("block_size", self.hparams.get("block_size", 8)))
            self._cached_tail_steps = max(0, block_size - 1)
        return self._cached_tail_steps

    def _has_selector(self) -> bool:
        if self._cached_has_selector is not None:
            return self._cached_has_selector
        has_markov_tensors = (
            "selector_hidden.weight" in self.model_tensors
            and "selector_predecessor.weight" in self.model_tensors
            and "selector_successor.weight" in self.model_tensors
        )
        # In pure MiniTail mode, selector_predecessor/successor are absent (0 MiB Markov RAM).
        # Only emit Markov selector metadata when the selector tensors are present.
        if has_markov_tensors:
            self._cached_has_selector = True
        elif self._minitail_type() != "none":
            self._cached_has_selector = False
        else:
            dcfg = self._dspine_cfg()
            self._cached_has_selector = bool(dcfg.get("enable_dflash_selector", False)) or (
                "selector_hidden.weight" in self.model_tensors
            )
        return self._cached_has_selector

    def _minitail_type(self) -> str:
        if self._cached_minitail_type is not None:
            return self._cached_minitail_type
        dcfg = self._dspine_cfg()
        raw_type = dcfg.get("minitail_type")
        if raw_type is None and isinstance(dcfg.get("minitail"), dict):
            raw_type = dcfg["minitail"].get("type")
        has_mt_tensors = "minitail.h_proj.weight" in self.model_tensors
        if raw_type is not None:
            mt = str(raw_type).strip().lower()
            if mt in ("", "none", "false", "0") or not has_mt_tensors:
                self._cached_minitail_type = "none"
            else:
                self._cached_minitail_type = mt
        elif has_mt_tensors:
            self._cached_minitail_type = "gru"
        else:
            self._cached_minitail_type = "none"
        return self._cached_minitail_type

    def set_gguf_parameters(self):
        # Call Qwen3Model.set_gguf_parameters() directly rather than DFlashModel's
        # so we control every DSpine2 / CLSM-DFlash metadata key cleanly.
        super(DFlashModel, self).set_gguf_parameters()

        dcfg = self._dspine_cfg()
        dfcfg = self.hparams.get("dflash_config") or {}
        arch = self.gguf_writer.arch

        head_dim = int(dcfg.get("qsa_head_dim", self.hparams.get("head_dim", 256)))
        rot_dim = int(dcfg.get("qsa_rotary_dim", int(head_dim * float(self.hparams.get("partial_rotary_factor", 0.25)))))
        self.gguf_writer.add_rope_dimension_count(rot_dim)

        block_size = int(dcfg.get("block_size", self.hparams.get("block_size", 8)))
        self.gguf_writer.add_block_size(block_size)

        # Target layer indices (1-based shift: HF target_layer_ids=[19,23,27,31,35] -> cap layers [20,24,28,32,36])
        target_layer_ids = dcfg.get("target_layer_ids", dfcfg.get("target_layer_ids", []))
        if not target_layer_ids:
            raise ValueError("DSpine2 requires non-empty target_layer_ids")
        self.gguf_writer.add_target_layers([int(i) + 1 for i in target_layer_ids])

        qsa_target_layers = [int(i) for i in dcfg.get("qsa_target_layers", [])]
        if len(qsa_target_layers) != self.block_count:
            raise ValueError(f"DSpine2 qsa_target_layers length {len(qsa_target_layers)} != block_count {self.block_count}")
        self.gguf_writer.add_array(gguf.Keys.LLM.QSA_TARGET_LAYERS.format(arch=arch), qsa_target_layers)

        raw_gdn_map = dcfg.get("gdn_layer_map", [None] * self.block_count)
        raw_gdn_modes = dcfg.get("gdn_modes", ["none"] * self.block_count)
        gdn_target_layers = [-1 if x is None else int(x) for x in raw_gdn_map]
        gdn_modes = [self._GDN_MODE_MAP[str(m)] for m in raw_gdn_modes]
        self.gguf_writer.add_array(gguf.Keys.LLM.GDN_TARGET_LAYERS.format(arch=arch), gdn_target_layers)
        self.gguf_writer.add_array(gguf.Keys.LLM.GDN_MODES.format(arch=arch), gdn_modes)

        bridge_hops = self._bridge_hops()
        tail_steps = self._tail_steps()
        self.gguf_writer.add_uint32(gguf.Keys.LLM.BRIDGE_HOPS.format(arch=arch), bridge_hops)
        self.gguf_writer.add_uint32(gguf.Keys.LLM.TAIL_STEPS.format(arch=arch), tail_steps)

        if self._has_selector():
            sel_rank = int(dcfg.get("dflash_selector_rank", dfcfg.get("selector_rank", 256)))
            sel_topk = int(dcfg.get("dflash_selector_topk", dfcfg.get("selector_top_k", 16)))
            self.gguf_writer.add_selector_rank(sel_rank)
            self.gguf_writer.add_selector_top_k(sel_topk)
            self.gguf_writer.add_uint32(gguf.Keys.LLM.DSPINE_SELECTOR_TOP_K.format(arch=arch), sel_topk)

        mt_type = self._minitail_type()
        if mt_type != "none":
            mt_cfg = dcfg.get("minitail") if isinstance(dcfg.get("minitail"), dict) else {}
            mt_dim_raw = dcfg.get("minitail_dim", mt_cfg.get("dim"))
            if mt_dim_raw is None:
                if "minitail.in_norm.weight" in self.model_tensors:
                    mt_dim_raw = int(self.model_tensors["minitail.in_norm.weight"]().shape[0])
                elif "minitail.h_proj.weight" in self.model_tensors:
                    mt_dim_raw = int(self.model_tensors["minitail.h_proj.weight"]().shape[0])
                else:
                    mt_dim_raw = 512
            mt_dim = int(mt_dim_raw)
            mt_topk_raw = dcfg.get("minitail_top_k", dcfg.get("minitail_topk", mt_cfg.get("top_k")))
            if mt_topk_raw is None:
                mt_topk_raw = dcfg.get("dflash_selector_topk", 32)
            mt_topk = int(mt_topk_raw)
            self.gguf_writer.add_string(gguf.Keys.LLM.DSPINE_MINITAIL_TYPE.format(arch=arch), mt_type)
            self.gguf_writer.add_uint32(gguf.Keys.LLM.DSPINE_MINITAIL_DIM.format(arch=arch), mt_dim)
            self.gguf_writer.add_uint32(gguf.Keys.LLM.DSPINE_MINITAIL_TOP_K.format(arch=arch), mt_topk)

        self.gguf_writer.add_conv_kernel_size(int(dcfg.get("conv_kernel_size", 2)))
        self.gguf_writer.add_conv_group_size(int(dcfg.get("conv_group_size", 16)))
        self.gguf_writer.add_uint32(gguf.Keys.LLM.AUX_FUSION_RANK.format(arch=arch), int(dcfg.get("aux_fusion_rank", 512)))
        self.gguf_writer.add_uint32(gguf.Keys.LLM.CTX_SLOT_RANK.format(arch=arch), int(dcfg.get("ctx_slot_rank", 512)))

        if bridge_hops > 0:
            self.gguf_writer.add_uint32(gguf.Keys.LLM.QSP_CORE_K.format(arch=arch), int(dcfg.get("qsp_core_k", 8192)))
            self.gguf_writer.add_uint32(gguf.Keys.LLM.QSP_NUM_CLUSTERS.format(arch=arch), int(dcfg.get("qsp_num_clusters", 1024)))
            self.gguf_writer.add_uint32(gguf.Keys.LLM.QSP_CLUSTER_CAP.format(arch=arch), int(dcfg.get("qsp_cluster_cap", 256)))
            self.gguf_writer.add_uint32(gguf.Keys.LLM.QSP_TOP_CLUSTERS.format(arch=arch), int(dcfg.get("qsp_top_clusters", 2)))
            self.gguf_writer.add_uint32(gguf.Keys.LLM.QSP_TRANSLATOR_RANK.format(arch=arch), int(dcfg.get("qsp_translator_rank", 384)))
            self.gguf_writer.add_uint32(gguf.Keys.LLM.QSP_SPINE_DIM.format(arch=arch), int(dcfg.get("qsp_spine_dim", 512)))
            self.gguf_writer.add_uint32(gguf.Keys.LLM.QSP_NUM_HEADS.format(arch=arch), int(dcfg.get("qsp_num_heads", 8)))

        if tail_steps > 0:
            self.gguf_writer.add_uint32(gguf.Keys.LLM.TAIL_INTERMEDIATE_SIZE.format(arch=arch), int(dcfg.get("tail_intermediate_size", 2048)))
            self.gguf_writer.add_uint32(gguf.Keys.LLM.TAIL_NUM_HEADS.format(arch=arch), int(dcfg.get("tail_num_heads", 16)))
            self.gguf_writer.add_uint32(gguf.Keys.LLM.PASS1_TOPK_CAND.format(arch=arch), int(dcfg.get("pass1_topk_cand", 1024)))

        self.gguf_writer.add_uint32(gguf.Keys.LLM.K_SEL.format(arch=arch), int(dcfg.get("k_sel", 2048)))
        self.gguf_writer.add_uint32(gguf.Keys.LLM.W_LOC.format(arch=arch), int(dcfg.get("w_loc", 512)))
        self.gguf_writer.add_causal_attention(True)

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        # Keep small F32/norm/conv/scale/index tensors in exact F32
        if new_name.endswith((
            "_norm.weight",
            "_enorm.weight",
            "_hnorm.weight",
            "clsm_s_down.weight",
            "clsm_s_down.bias",
            "attn_sinks.weight",
            "qsa_q_scale",
            "gdn_conv_q",
            "gdn_conv_kv",
            "gdn_dt_bias",
            "gdn_a",
            "attn_conv_base",
            "ffn_conv_base",
            "ctx_inject_gate",
            "clsm_base_scale",
            "mtp_slot0_gate",
            "slot_init_embed",
            "layer_fusion_weights",
            "bridge_gate_biases",
            "bridge_rec_gate_biases",
            "bridge_raw_inv_temp",
            "bridge_read_res_scales",
            "bridge_write_scales",
            "bridge_steer_scales",
            "selector_decay_logit",
            "minitail.in_norm.weight",
            "minitail.out_norm.weight",
            "minitail.gru_ih.bias",
            "minitail.gru_hh.bias",
            "minitail.alpha",
        )):
            return gguf.GGMLQuantizationType.F32
        return False

    def prepare_tensors(self):
        bridge_hops = self._bridge_hops()
        tail_steps = self._tail_steps()
        _ = self._has_selector()

        # Emit optional shortlist token ID table directly as I32 before base.prepare_tensors() casts to float32.
        for sl_key in ("lm_head_sl81k.ids", "dspine_shortlist.ids", "shortlist_ids"):
            if sl_key in self.model_tensors:
                sl_ids = LazyTorchTensor.to_eager(self.model_tensors.pop(sl_key)()).to(torch.int32).contiguous().numpy()
                self.gguf_writer.add_tensor("dspine_shortlist.ids", sl_ids, raw_dtype=gguf.GGMLQuantizationType.I32)
                logger.info(f"dspine_shortlist.ids, n_dims = {sl_ids.ndim}, int32 -> I32, shape = {sl_ids.shape}")
                break

        # Emit bridge integer / bool lookup tables only when QSP-Bridge is active (bridge_hops > 0).
        if bridge_hops > 0:
            raw_special = ("bridge.core_ids", "bridge.cluster_token_ids", "bridge.cluster_is_novel")
            for key in raw_special:
                if key not in self.model_tensors:
                    raise ValueError(f"DSpine2 checkpoint missing required tensor {key!r}")

            core_ids = LazyTorchTensor.to_eager(self.model_tensors.pop("bridge.core_ids")()).to(torch.int32).contiguous().numpy()
            self.gguf_writer.add_tensor("bridge_core_ids", core_ids, raw_dtype=gguf.GGMLQuantizationType.I32)
            logger.info(f"bridge_core_ids, n_dims = {core_ids.ndim}, int32 -> I32, shape = {core_ids.shape}")

            cluster_toks = LazyTorchTensor.to_eager(self.model_tensors.pop("bridge.cluster_token_ids")()).to(torch.int32).contiguous().numpy()
            cluster_novel = LazyTorchTensor.to_eager(self.model_tensors.pop("bridge.cluster_is_novel")()).to(torch.bool).contiguous().numpy()
            # Clamp padded sentinel slots (-1) to 0 so ggml_get_rows never sees negative indices;
            # bridge_cluster_novel_mask already masks every padded/non-novel slot with -1e9.
            valid_novel = cluster_novel & (cluster_toks >= 0)
            cluster_toks_safe = np.where(cluster_toks >= 0, cluster_toks, np.int32(0)).astype(np.int32)
            self.gguf_writer.add_tensor("bridge_cluster_tok_ids", cluster_toks_safe, raw_dtype=gguf.GGMLQuantizationType.I32)
            logger.info(f"bridge_cluster_tok_ids, n_dims = {cluster_toks_safe.ndim}, int32 -> I32 (clamped {(cluster_toks < 0).sum()} padded slots), shape = {cluster_toks_safe.shape}")

            novel_mask = np.where(valid_novel, np.float32(0.0), np.float32(-1.0e9)).astype(np.float32)
            self.gguf_writer.add_tensor("bridge_cluster_novel_mask", novel_mask, raw_dtype=gguf.GGMLQuantizationType.F32)
            logger.info(f"bridge_cluster_novel_mask, n_dims = {novel_mask.ndim}, bool -> F32 additive mask, shape = {novel_mask.shape}")
        else:
            for k in [k for k in list(self.model_tensors.keys()) if k.startswith("bridge.")]:
                self.model_tensors.pop(k, None)

        if tail_steps == 0:
            for k in [k for k in list(self.model_tensors.keys()) if k.startswith("tail_corrector.")]:
                self.model_tensors.pop(k, None)

        if not self._has_selector():
            for k in ("selector_hidden.weight", "selector_predecessor.weight", "selector_successor.weight", "selector_decay_logit"):
                self.model_tensors.pop(k, None)

        if self._minitail_type() == "none":
            for k in [k for k in list(self.model_tensors.keys()) if k.startswith("minitail.")]:
                self.model_tensors.pop(k, None)

        # Stack aux_fusion.norms.{0..4}.weight into a single [5, H] F32 tensor
        aux_norm_tensors = []
        for idx in range(5):
            k = f"aux_fusion.norms.{idx}.weight"
            if k not in self.model_tensors:
                raise ValueError(f"DSpine2 checkpoint missing {k!r}")
            aux_norm_tensors.append(LazyTorchTensor.to_eager(self.model_tensors.pop(k)()).to(torch.float32))
        aux_norm_stacked = torch.stack(aux_norm_tensors, dim=0).contiguous().numpy()
        self.gguf_writer.add_tensor("aux_fusion_norm.weight", aux_norm_stacked, raw_dtype=gguf.GGMLQuantizationType.F32)
        logger.info(f"aux_fusion_norm.weight, n_dims = {aux_norm_stacked.ndim}, F32, shape = {aux_norm_stacked.shape}")

        super().prepare_tensors()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name in self._SKIP_TENSORS:
            return []

        if name == "slot_init.up":
            # HF [6, 512, 2048] -> transpose last 2 dims to [6, 2048, 512] so GGML [512, 2048, 6]
            # matches ggml_mul_mat directly and has K=512 divisible by 32 for quantization.
            return [("slot_init_up.weight", data_torch.transpose(-2, -1).contiguous())]

        if name == "minitail.alpha":
            # Accept either 0-D scalar or 1-D [1] parameter and emit exact [1] F32 tensor.
            return [("minitail.alpha", data_torch.float().reshape(1).contiguous())]

        if name in self._STATIC_MAP:
            return [(self._STATIC_MAP[name], data_torch)]

        # Per-hop bridge tensors: bridge.<part>.<hop>.weight -> blk.<hop>.<gguf_suffix>
        if name.startswith("bridge."):
            parts = name.split(".")
            if len(parts) == 4 and parts[1] in self._BRIDGE_HOP_MAP and parts[2].isdecimal() and parts[3] == "weight":
                hop = int(parts[2])
                return [(f"blk.{hop}.{self._BRIDGE_HOP_MAP[parts[1]]}", data_torch)]
            raise ValueError(f"Unmapped DSpine2 bridge tensor: {name!r}")

        # Per-layer tensors: layers.<li >.<rest>
        if name.startswith("layers."):
            parts = name.split(".", 2)
            li = int(parts[1])
            rest = parts[2]

            # Gemma-style (1 + w) pre-folding for QSA norms and query scale
            if rest == "qsa_reader.q_norm.weight":
                return [(f"blk.{li}.attn_q_norm.weight", data_torch.float() + 1.0)]
            if rest == "qsa_reader.k_norm.weight":
                return [(f"blk.{li}.attn_k_norm.weight", data_torch.float() + 1.0)]
            if rest == "qsa_reader.q_scale":
                return [(f"blk.{li}.qsa_q_scale", data_torch.float() + 1.0)]

            # GDN V-head reordering (grouped [16, 2, ...] -> tiled [2, 16, ...])
            # to match Qwen4Exp target ssm_s layout in llama.cpp with zero runtime permutation.
            reorder = _LinearAttentionVReorderBase._reorder_v_heads
            if rest == "gdn_reader.in_proj_z.weight":
                return [(f"blk.{li}.gdn_in_proj_z.weight", reorder(data_torch, 0, 16, 2, 128))]
            if rest == "gdn_reader.out_proj.weight":
                return [(f"blk.{li}.gdn_out_proj.weight", reorder(data_torch, 1, 16, 2, 128))]
            if rest == "gdn_reader.kv_proj.weight":
                k_part = data_torch[:2048]
                v_part = reorder(data_torch[2048:], 0, 16, 2, 128)
                return [(f"blk.{li}.gdn_kv_proj.weight", torch.cat([k_part, v_part], dim=0).contiguous())]
            if rest == "gdn_reader.conv_kv_weight":
                k_part = data_torch[:2048]
                v_part = reorder(data_torch[2048:], 0, 16, 2, 128)
                return [(f"blk.{li}.gdn_conv_kv", torch.cat([k_part, v_part], dim=0).contiguous())]
            if rest == "gdn_reader.in_proj_a.weight":
                return [(f"blk.{li}.gdn_in_proj_a.weight", reorder(data_torch, 0, 16, 2, 1))]
            if rest == "gdn_reader.in_proj_b.weight":
                return [(f"blk.{li}.gdn_in_proj_b.weight", reorder(data_torch, 0, 16, 2, 1))]
            if rest == "gdn_reader.dt_bias":
                return [(f"blk.{li}.gdn_dt_bias", reorder(data_torch.float(), 0, 16, 2, 1))]
            if rest == "gdn_reader.A_log":
                a_reordered = reorder(data_torch.float(), 0, 16, 2, 1)
                return [(f"blk.{li}.gdn_a", -torch.exp(a_reordered))]

            if rest in self._LAYER_MAP:
                return [(f"blk.{li}.{self._LAYER_MAP[rest]}", data_torch)]

        raise ValueError(f"Unmapped DSpine2 tensor: {name!r}")
