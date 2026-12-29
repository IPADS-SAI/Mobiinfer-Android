from __future__ import annotations

import json
import os

from typing import Any, Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import MmprojModel, ModelBase, TextModel, gguf, logger

from .llama import LlamaModel
from .qwen import Qwen3_5MoeTextModel, Qwen3_5TextModel


@ModelBase.register("MiniCPMForCausalLM")
class MiniCPMModel(TextModel):
    model_arch = gguf.MODEL_ARCH.MINICPM

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        embedding_scale = float(self.hparams["scale_emb"])
        self.gguf_writer.add_embedding_scale(embedding_scale)
        logger.info(f"gguf: (minicpm) embedding_scale = {embedding_scale}")
        residual_scale = self.hparams["scale_depth"] / self.hparams["num_hidden_layers"] ** 0.5
        self.gguf_writer.add_residual_scale(residual_scale)
        logger.info(f"gguf: (minicpm) residual_scale = {residual_scale}")
        logit_scale = self.hparams["hidden_size"] / self.hparams["dim_model_base"]
        self.gguf_writer.add_logit_scale(logit_scale)
        logger.info(f"gguf: (minicpm) logit_scale = {logit_scale}")

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        rope_dims = self.hparams["hidden_size"] // self.hparams["num_attention_heads"]

        rope_scaling = self.find_hparam(['rope_scaling'], True)
        if rope_scaling is not None:
            long_factors = rope_scaling.get('long_factor', None)
            short_factors = rope_scaling.get('short_factor', None)

            if long_factors is None or short_factors is None:
                raise KeyError('Missing the required key rope_scaling.long_factor or rope_scaling_short_factor')

            if len(long_factors) != len(short_factors) or len(long_factors) != rope_dims / 2:
                raise ValueError(f'The length of rope long and short factors must be {rope_dims / 2}')

            yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FACTORS_LONG), torch.tensor(long_factors, dtype=torch.float32))
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FACTORS_SHORT), torch.tensor(short_factors, dtype=torch.float32))

    def set_vocab(self):
        self._set_vocab_sentencepiece()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        n_head = self.hparams["num_attention_heads"]
        n_kv_head = self.hparams.get("num_key_value_heads")

        # HF models permute some of the tensors, so we need to undo that
        if name.endswith(("q_proj.weight")):
            data_torch = LlamaModel.permute(data_torch, n_head, n_head)
        if name.endswith(("k_proj.weight")):
            data_torch = LlamaModel.permute(data_torch, n_head, n_kv_head)

        yield from super().modify_tensors(data_torch, name, bid)


@ModelBase.register("MiniCPM3ForCausalLM")
class MiniCPM3Model(TextModel):
    model_arch = gguf.MODEL_ARCH.MINICPM3

    def set_gguf_parameters(self):
        hparams = self.hparams

        self.gguf_writer.add_file_type(self.ftype)
        self.gguf_writer.add_context_length(hparams["max_position_embeddings"])
        self.gguf_writer.add_embedding_length(hparams["hidden_size"])
        self.gguf_writer.add_block_count(self.block_count)
        self.gguf_writer.add_feed_forward_length(hparams["intermediate_size"])
        self.gguf_writer.add_head_count(hparams["num_attention_heads"])
        self.gguf_writer.add_head_count_kv(hparams["num_key_value_heads"])
        self.gguf_writer.add_layer_norm_rms_eps(hparams["rms_norm_eps"])
        self.gguf_writer.add_vocab_size(hparams["vocab_size"])
        if "q_lora_rank" in hparams and hparams["q_lora_rank"] is not None:
            self.gguf_writer.add_q_lora_rank(hparams["q_lora_rank"])
        self.gguf_writer.add_kv_lora_rank(hparams["kv_lora_rank"])
        self.gguf_writer.add_key_length(hparams["qk_nope_head_dim"] + hparams["qk_rope_head_dim"])
        self.gguf_writer.add_rope_dimension_count(hparams["qk_rope_head_dim"])

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        rope_scaling = self.find_hparam(['rope_scaling'], True)
        if rope_scaling is not None:
            rope_dims = self.hparams["qk_rope_head_dim"]

            long_factors = rope_scaling.get('long_factor', None)
            short_factors = rope_scaling.get('short_factor', None)

            if long_factors is None or short_factors is None:
                raise KeyError('Missing the required key rope_scaling.long_factor or rope_scaling_short_factor')

            if len(long_factors) != len(short_factors) or len(long_factors) != rope_dims / 2:
                raise ValueError(f'The length of rope long and short factors must be {rope_dims / 2}')

            yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FACTORS_LONG), torch.tensor(long_factors, dtype=torch.float32))
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FACTORS_SHORT), torch.tensor(short_factors, dtype=torch.float32))

    def set_vocab(self):
        self._set_vocab_sentencepiece()

    def _reverse_hf_permute(self, weights: Tensor, n_head: int, n_kv_head: int | None = None) -> Tensor:
        if n_kv_head is not None and n_head != n_kv_head:
            n_head //= n_kv_head

        return (
            weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:])
            .swapaxes(1, 2)
            .reshape(weights.shape)
        )


# MiniCPM-V 4.6: text tower is Qwen3.5 (linear+full hybrid attention) wrapped under
# `model.language_model.*`; vision tower is SigLIP + a window-attention ViT merger
# + a final DownsampleMLP merger. The same HF arch is registered twice below: once as
# the LM (text mode) and once as the mmproj (vision mode), mirroring the Qwen3-VL setup.

@ModelBase.register("MiniCPMV4_6ForConditionalGeneration")
class MiniCPMV4_6TextModel(Qwen3_5TextModel):
    model_arch = gguf.MODEL_ARCH.QWEN35

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item

        if name.startswith("model.merger."):
            return None
        # MTP tensors are not used at inference yet; align with Qwen3Next behaviour
        if name.startswith("mtp"):
            return None

        return super().filter_tensors(item)


@ModelBase.register("MiniCPMV4_6ForConditionalGeneration")
class MiniCPMV4_6VisionModel(MmprojModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.hparams_vision is not None:
            # In MiniCPM-V 4.6 `vision_config.image_size` (980) describes the SigLIP
            # positional embedding bucket grid (70 x 70), while the per-slice processing
            # resolution is the preprocessor's `scale_resolution` (448).
            # The CLIP loader in tools/mtmd/clip.cpp consumes `clip.vision.image_size`
            # as the slice size and warmup resolution, so report `scale_resolution` there
            # to match the upstream MiniCPMV4_6ImageProcessorPil slicing rules.
            # MiniCPM-V 4.7's preprocessor_config.json omits `scale_resolution`, so fall
            # back to the upstream MiniCPMV4_7ImageProcessor default (448) rather than
            # leaking the 980 position-embedding grid into the CLIP hparams.
            scale_resolution = self.preprocessor_config.get("scale_resolution", 448)
            self.hparams_vision["image_size"] = int(scale_resolution)
            logger.info(f"gguf: (minicpm) clip slice resolution = {scale_resolution}")

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        assert self.hparams_vision is not None

        # projector type string is consumed by clip_projector_type_from_string() in clip.cpp
        # (mapped to PROJECTOR_TYPE_MINICPMV4_6).
        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.MINICPMV4_6)

        # ViT merger 2x2 + final merger 2x2 = 4x spatial merge per dimension; used for slice alignment
        self.gguf_writer.add_vision_projector_scale_factor(4)

        # borrow wa_layer_indexes for vit_merger insertion point
        insert_layer_id = int(self.global_config.get(
            "insert_layer_id", self.hparams_vision.get("insert_layer_id", 6)))
        self.gguf_writer.add_vision_wa_layer_indexes([insert_layer_id])

        # SigLIP vision body uses gelu_pytorch_tanh, which matches ggml_gelu (tanh approx).
        self.gguf_writer.add_vision_use_gelu(True)
        self.gguf_writer.add_vision_attention_layernorm_eps(
            self.hparams_vision.get("layer_norm_eps", 1e-6))

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item

        # lm_head / MTP -> belong to the LM file
        if name.startswith(("lm_head.", "mtp")):
            return None

        return super().filter_tensors(item)


# MiniCPM-V 4.7 shares the v4.6 stack: the same Qwen3.5 text tower (MoE variant when the
# checkpoint says so) and the same SigLIP + vit_merger + merger vision tower.

@ModelBase.register("MiniCPMV4_7ForConditionalGeneration")
class MiniCPMV4_7TextModel(Qwen3_5TextModel):
    model_arch = gguf.MODEL_ARCH.QWEN35

    @staticmethod
    def _resolve_model_arch(hparams: dict[str, Any]) -> gguf.MODEL_ARCH:
        text_config = hparams.get("text_config", {})
        if text_config.get("model_type") == "qwen3_5_moe_text":
            return gguf.MODEL_ARCH.QWEN35MOE
        return gguf.MODEL_ARCH.QWEN35

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        # mtmd puts the time of the image canvas in slot z, slot t stays the KV cache position
        self.gguf_writer.add_rope_section_order(gguf.RopeSectionOrder.ZYXT)

    def __init__(self, dir_model, ftype, fname_out, *, hparams: dict | None = None, **kwargs):
        if hparams is None:
            hparams = ModelBase.load_hparams(dir_model, is_mistral_format=False)
        self.model_arch = self._resolve_model_arch(hparams)
        super().__init__(dir_model, ftype, fname_out, hparams=hparams, **kwargs)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item

        # vision merger -> belongs to the mmproj file
        if name.startswith("model.merger."):
            return None
        # MTP tensors are not used at inference yet; align with Qwen3Next behaviour
        if name.startswith("mtp"):
            return None

        return super().filter_tensors(item)


@ModelBase.register("MiniCPMV4_7ForConditionalGeneration")
class MiniCPMV4_7VisionModel(MmprojModel):
    # MiniCPMV4_7ImageProcessorPil default; 4.7 checkpoints may omit scale_resolution
    default_scale_resolution = 448

    def _resolve_downsample_mode(self) -> str:
        # 4.7 moved downsample_mode to the model config, but an explicit preprocessor
        # value still wins so that a copy of the model dir can export the 4x variant
        return self.preprocessor_config.get(
            "downsample_mode", self.global_config.get("downsample_mode", "16x"))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.downsample_mode = self._resolve_downsample_mode()
        if self.downsample_mode not in {"4x", "16x"}:
            raise ValueError(f"Unsupported downsample mode: {self.downsample_mode}")
        if self.downsample_mode == "4x":
            self.model_tensors = {
                name: tensor for name, tensor in self.model_tensors.items()
                if ".vit_merger." not in name
            }

        if self.hparams_vision is not None:
            # like 4.6, `vision_config.image_size` is the SigLIP bucket grid, not the
            # per-slice resolution; report scale_resolution so clip.cpp slices correctly
            scale_resolution = self.preprocessor_config.get(
                "scale_resolution", self.default_scale_resolution)
            self.hparams_vision["image_size"] = int(scale_resolution)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        assert self.hparams_vision is not None

        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.MINICPMV4_7)

        # ViT merger 2x2 + final merger 2x2 = 4x; the 4x export drops the ViT merger
        self.gguf_writer.add_vision_projector_scale_factor(
            2 if self.downsample_mode == "4x" else 4)

        # slice cap read by the reference image processor, so it travels with the model
        max_slice_nums = self.preprocessor_config.get("max_slice_nums")
        if max_slice_nums is not None:
            self.gguf_writer.add_vision_max_slice_nums(int(max_slice_nums))

        # borrow wa_layer_indexes for vit_merger insertion point
        insert_layer_id = int(self.global_config.get(
            "insert_layer_id", self.hparams_vision.get("insert_layer_id", 6)))
        self.gguf_writer.add_vision_wa_layer_indexes([insert_layer_id])

        self.gguf_writer.add_vision_use_gelu(True)
        self.gguf_writer.add_vision_attention_layernorm_eps(
            self.hparams_vision.get("layer_norm_eps", 1e-6))

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item

        if name.startswith(("lm_head.", "mtp")):
            return None

        return super().filter_tensors(item)


# MiniCPM-o (e.g. MiniCPM-o 5.5): Omni model bundling Qwen3.5 (dense or MoE) text LLM
# under `llm.*`, SigLIP + vit_merger + resampler vision tower under `vpm.*` / `resampler.mlp.*`,
# plus audio (`apm.*`, `audio_projection_layer.*`) and TTS (`tts.*`, `token2wav.*`) modules.

@ModelBase.register("MiniCPMO")
class MiniCPMOTextModel(MiniCPMV4_7TextModel):
    model_arch = gguf.MODEL_ARCH.QWEN35MOE

    _QWEN35_PRETOKENIZE_REGEX = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )

    @staticmethod
    def _resolve_model_arch(hparams: dict[str, Any]) -> gguf.MODEL_ARCH:
        text_config = hparams.get("text_config", {})
        if (
            text_config.get("model_type") == "qwen3_5_moe_text"
            or hparams.get("text_model_type") == "qwen3_5_moe_text"
            or hparams.get("num_experts", 0) > 0
            or text_config.get("num_experts", 0) > 0
        ):
            return gguf.MODEL_ARCH.QWEN35MOE
        return gguf.MODEL_ARCH.QWEN35

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if "partial_rotary_factor" not in self.hparams and "partial_rotary_factor" in self.rope_parameters:
            self.hparams["partial_rotary_factor"] = self.rope_parameters["partial_rotary_factor"]

        # MiniCPM-o checkpoints may declare mtp_num_hidden_layers > 0 in config.json even
        # when no mtp.* tensors are saved in the weights. Detect missing MTP tensors so we
        # do not inflate block_count or emit nextn_predict_layers without matching weights.
        orig_layers = int(self.hparams["num_hidden_layers"])
        mtp_layers = int(self.hparams.get("mtp_num_hidden_layers", 0))
        if not self.no_mtp and mtp_layers > 0:
            has_mtp = any(
                name.startswith(f"model.layers.{orig_layers}.")
                for name in self.model_tensors
            )
            if not has_mtp:
                if self.mtp_only:
                    raise ValueError("Requested --mtp export, but no MTP tensors were found in the checkpoint")
                logger.info(
                    f"gguf: (minicpmo) config declares mtp_num_hidden_layers={mtp_layers} "
                    f"but no MTP tensors were found; using block_count = {orig_layers}"
                )
                self.no_mtp = True
                self.block_count = orig_layers
                self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item

        # Reject vision, audio, TTS, and merger tensors
        if name.startswith((
            "vpm.",
            "resampler.",
            "apm.",
            "audio_projection_layer.",
            "tts.",
            "token2wav.",
            "model.merger.",
        )):
            return None

        if name.startswith("llm."):
            name = name[len("llm."):]

        # Bypass MiniCPMV4_7TextModel.filter_tensors (which drops mtp.* unconditionally)
        # so _Qwen35MtpMixin handles --no-mtp / --mtp and remaps mtp.* when present.
        return super(MiniCPMV4_7TextModel, cls).filter_tensors((name, gen))

    def _load_tokenizer(self):
        from transformers import AutoTokenizer, PreTrainedTokenizerFast
        try:
            return AutoTokenizer.from_pretrained(self.dir_model)
        except Exception as e:
            tokenizer_json = self.dir_model / "tokenizer.json"
            if not tokenizer_json.is_file():
                raise
            logger.warning(
                f"AutoTokenizer.from_pretrained failed ({e}); "
                f"falling back to PreTrainedTokenizerFast(tokenizer_file={tokenizer_json})"
            )
            return PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_json))

    def get_vocab_base(self) -> tuple[list[str], list[int], str]:
        tokens: list[str] = []
        toktypes: list[int] = []

        tokenizer = self._load_tokenizer()
        vocab = tokenizer.get_vocab()
        vocab_size = self.hparams.get("vocab_size", len(vocab))
        assert max(vocab.values()) < vocab_size

        tokpre = self.get_vocab_base_pre(tokenizer)

        reverse_vocab = {id_: encoded_tok for encoded_tok, id_ in vocab.items()}
        added_vocab = tokenizer.get_added_vocab()
        added_tokens_decoder = tokenizer.added_tokens_decoder

        for i in range(vocab_size):
            if i not in reverse_vocab:
                tokens.append(f"[PAD{i}]")
                toktypes.append(gguf.TokenType.UNUSED)
            else:
                token: str = reverse_vocab[i]
                if token in added_vocab and i in added_tokens_decoder:
                    if not added_tokens_decoder[i].normalized:
                        previous_token = token
                        token = tokenizer.decode(tokenizer.encode(token, add_special_tokens=False))
                        if previous_token != token:
                            logger.info(f"{repr(previous_token)} is encoded and decoded back to {repr(token)} using AutoTokenizer")

                    if added_tokens_decoder[i].special or self.does_token_look_special(token):
                        toktypes.append(gguf.TokenType.CONTROL)
                    else:
                        token = token.replace(b"\xe2\x96\x81".decode("utf-8"), " ")
                        toktypes.append(gguf.TokenType.USER_DEFINED)
                else:
                    toktypes.append(gguf.TokenType.NORMAL)
                tokens.append(token)

        return tokens, toktypes, tokpre

    def get_vocab_base_pre(self, tokenizer) -> str:
        try:
            return super().get_vocab_base_pre(tokenizer)
        except NotImplementedError:
            tokenizer_cfg_path = self.dir_model / "tokenizer_config.json"
            if tokenizer_cfg_path.is_file():
                with open(tokenizer_cfg_path, "r", encoding="utf-8") as f:
                    regex = json.load(f).get("pretokenize_regex")
                if regex == self._QWEN35_PRETOKENIZE_REGEX:
                    logger.info("gguf: (minicpmo) matched Qwen3.5 pretokenize_regex; using pre-tokenizer 'qwen35'")
                    return "qwen35"
            raise


@MmprojModel.register("MiniCPMO")
class MiniCPMOVisionModel(MiniCPMV4_7VisionModel):
    _ORIG_UNALIGNED_FFN_SIZE = 4304
    _PADDED_HTP_FFN_SIZE = 4320

    def _resolve_downsample_mode(self) -> str:
        env_mode = os.environ.get("MINICPMO_DOWNSAMPLE_MODE")
        if env_mode:
            return env_mode
        return (
            self.preprocessor_config.get("downsample_mode")
            or self.global_config.get("downsample_mode")
            or (self.hparams_vision or {}).get("downsample_mode")
            or "16x"
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        slice_config = self.global_config.get("slice_config") or {}
        if self.hparams_vision is not None and "scale_resolution" not in self.preprocessor_config:
            scale_resolution = slice_config.get("scale_resolution", self.default_scale_resolution)
            self.hparams_vision["image_size"] = int(scale_resolution)
        if "max_slice_nums" not in self.preprocessor_config:
            max_slice_nums = slice_config.get("max_slice_nums", 9)
            if max_slice_nums is not None:
                self.preprocessor_config["max_slice_nums"] = int(max_slice_nums)

        pad_ffn_env = os.environ.get("MINICPMO_PAD_FFN_4320", "").strip().lower()
        self.pad_ffn_4320 = False
        if (
            pad_ffn_env in {"1", "true", "yes", "on"}
            and self.hparams_vision is not None
            and int(self.hparams_vision.get("intermediate_size", 0)) == self._ORIG_UNALIGNED_FFN_SIZE
        ):
            self.hparams_vision["intermediate_size"] = self._PADDED_HTP_FFN_SIZE
            self.pad_ffn_4320 = True
            logger.info(
                f"gguf: (minicpmo) MINICPMO_PAD_FFN_4320=1: zero-padding SigLIP vision "
                f"intermediate_size {self._ORIG_UNALIGNED_FFN_SIZE} -> {self._PADDED_HTP_FFN_SIZE}"
            )

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if (
            self.pad_ffn_4320
            and bid is not None
            and "vit_merger" not in name
            and "resampler" not in name
            and "model.merger." not in name
        ):
            pad_delta = self._PADDED_HTP_FFN_SIZE - self._ORIG_UNALIGNED_FFN_SIZE
            if (
                name.endswith(".mlp.fc1.weight")
                and data_torch.ndim == 2
                and data_torch.shape[0] == self._ORIG_UNALIGNED_FFN_SIZE
            ):
                data_torch = torch.nn.functional.pad(data_torch, (0, 0, 0, pad_delta))
            elif (
                name.endswith(".mlp.fc1.bias")
                and data_torch.ndim == 1
                and data_torch.shape[0] == self._ORIG_UNALIGNED_FFN_SIZE
            ):
                data_torch = torch.nn.functional.pad(data_torch, (0, pad_delta))
            elif (
                name.endswith(".mlp.fc2.weight")
                and data_torch.ndim == 2
                and data_torch.shape[1] == self._ORIG_UNALIGNED_FFN_SIZE
            ):
                data_torch = torch.nn.functional.pad(data_torch, (0, pad_delta, 0, 0))

        yield from super().modify_tensors(data_torch, name, bid)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item

        # Keep only vision tower (vpm.*) and vision resampler MLP (resampler.mlp.*)
        if name.startswith("vpm."):
            name = "model.vision_tower." + name[len("vpm."):]
            return super().filter_tensors((name, gen))
        if name.startswith("resampler.mlp."):
            name = "model.merger.mlp." + name[len("resampler.mlp."):]
            return super().filter_tensors((name, gen))

        return None
