from transformers.pipelines.base import Pipeline
from tokenizers import Tokenizer
from ..heartmula.modeling_heartmula import HeartMuLa
from ..heartcodec.modeling_heartcodec import HeartCodec
from ..utils.temperature_schedule import parse_temperature_spec, compute_temperature
import torch
from typing import Dict, Any, Optional
import os
from dataclasses import dataclass
from tqdm import tqdm
import torchaudio
import json
from transformers import BitsAndBytesConfig
import warnings


def _get_compile_backend(requested_backend: Optional[str]) -> str:
    """Determine best available backend for torch.compile."""
    if requested_backend:
        return requested_backend

    # Check if triton is available (triton-windows on Windows)
    try:
        import triton
        return "inductor"  # Full optimization with triton
    except ImportError:
        warnings.warn(
            "Triton not found. On Windows, install triton-windows for best performance: "
            "pip install -U 'triton-windows<3.6'. Falling back to eager backend."
        )
        return "eager"


@dataclass
class HeartMuLaGenConfig:
    text_bos_id: int = 128000
    text_eos_id: int = 128001
    audio_eos_id: int = 8193
    empty_id: int = 0

    @classmethod
    def from_file(cls, path: str):
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
        return cls(**data)


class HeartMuLaGenPipeline(Pipeline):
    def __init__(
        self,
        model: HeartMuLa,
        audio_codec: HeartCodec,
        muq_mulan: Optional[Any],
        text_tokenizer: Tokenizer,
        config: HeartMuLaGenConfig,
        device: torch.device,
        dtype: torch.dtype,
        offload_before_decode: bool = False,
    ):
        super().__init__(model, dtype=dtype)
        self.model = model
        self.audio_codec = audio_codec
        self.muq_mulan = muq_mulan
        self.text_tokenizer = text_tokenizer
        self.config = config
        self.device = device
        self._offload_before_decode = offload_before_decode

        self._parallel_number = audio_codec.config.num_quantizers + 1
        self._muq_dim = model.config.muq_dim

        # Style projection: HeartCodec 128-dim → muq_dim (512)
        self.style_projection = torch.nn.Linear(128, self._muq_dim)
        self.style_projection.to(device=device, dtype=dtype)

    def _sanitize_parameters(self, **kwargs):
        preprocess_kwargs = {"cfg_scale": kwargs.get("cfg_scale", 1.5)}

        # Parse temperature specification (supports static float, tuple, or dict)
        temperature = kwargs.get("temperature", 1.0)
        temp_config = parse_temperature_spec(temperature)

        forward_kwargs = {
            "max_audio_length_ms": kwargs.get("max_audio_length_ms", 120_000),
            "temp_config": temp_config,
            "topk": kwargs.get("topk", 50),
            "cfg_scale": kwargs.get("cfg_scale", 1.5),
            "seed": kwargs.get("seed", None),
        }
        postprocess_kwargs = {
            "save_path": kwargs.get("save_path", "output.mp3"),
        }
        return preprocess_kwargs, forward_kwargs, postprocess_kwargs

    def _offload_model(self):
        """Offload HeartMuLa to CPU to free VRAM for codec."""
        self.model.reset_caches()
        self.model.to("cpu")
        torch.cuda.empty_cache()

    def preprocess(self, inputs: Dict[str, Any], cfg_scale: float):

        # process tags
        tags = inputs["tags"]
        if os.path.isfile(tags):
            with open(tags, encoding="utf-8") as fp:
                tags = fp.read()
        assert isinstance(tags, str), f"tags must be a string, but got {type(tags)}"

        tags = tags.lower()
        # encapsulate with special <tag> and </tag> tokens
        if not tags.startswith("<tag>"):
            tags = f"<tag>{tags}"
        if not tags.endswith("</tag>"):
            tags = f"{tags}</tag>"

        tags_ids = self.text_tokenizer.encode(tags).ids
        if tags_ids[0] != self.config.text_bos_id:
            tags_ids = [self.config.text_bos_id] + tags_ids
        if tags_ids[-1] != self.config.text_eos_id:
            tags_ids = tags_ids + [self.config.text_eos_id]

        # process reference audio for style conditioning
        ref_audio_path = inputs.get("ref_audio", None)
        if ref_audio_path is not None:
            # Load audio
            ref_waveform, sr = torchaudio.load(ref_audio_path)
            if sr != 48000:
                ref_waveform = torchaudio.functional.resample(ref_waveform, sr, 48000)
            # Ensure mono
            if ref_waveform.shape[0] > 1:
                ref_waveform = ref_waveform.mean(dim=0, keepdim=True)

            # Extract style features via HeartCodec encoder
            with torch.no_grad():
                ref_waveform = ref_waveform.unsqueeze(0).to(self.device)  # (1, 1, samples)
                style_emb = self.audio_codec.scalar_model.encode(ref_waveform)  # (1, 128, T)
                style_emb = style_emb.mean(dim=2)  # (1, 128) - temporal mean pooling
                muq_embed = self.style_projection(style_emb.to(self.dtype)).squeeze(0)  # (512,)

            # Apply style strength (interpolate with zero embedding)
            style_strength = inputs.get("style_strength", 1.0)
            if style_strength != 1.0:
                zero_embed = torch.zeros_like(muq_embed)
                muq_embed = zero_embed + style_strength * (muq_embed - zero_embed)
        else:
            muq_embed = torch.zeros([self._muq_dim], dtype=self.dtype)
        muq_idx = len(tags_ids)

        # process lyrics
        lyrics = inputs["lyrics"]
        if os.path.isfile(lyrics):
            with open(lyrics, encoding="utf-8") as fp:
                lyrics = fp.read()
        assert isinstance(
            lyrics, str
        ), f"lyrics must be a string, but got {type(lyrics)}"
        lyrics = lyrics.lower()

        lyrics_ids = self.text_tokenizer.encode(lyrics).ids
        if lyrics_ids[0] != self.config.text_bos_id:
            lyrics_ids = [self.config.text_bos_id] + lyrics_ids
        if lyrics_ids[-1] != self.config.text_eos_id:
            lyrics_ids = lyrics_ids + [self.config.text_eos_id]

        # cat them together. tags, ref_audio, lyrics
        prompt_len = len(tags_ids) + 1 + len(lyrics_ids)

        tokens = torch.zeros([prompt_len, self._parallel_number], dtype=torch.long)
        tokens[: len(tags_ids), -1] = torch.tensor(tags_ids)
        tokens[len(tags_ids) + 1 :, -1] = torch.tensor(lyrics_ids)

        tokens_mask = torch.zeros_like(tokens, dtype=torch.bool)
        tokens_mask[:, -1] = True

        bs_size = 2 if cfg_scale != 1.0 else 1

        def _cfg_cat(tensor: torch.Tensor, cfg_scale: float):
            tensor = tensor.unsqueeze(0)
            if cfg_scale != 1.0:
                tensor = torch.cat([tensor, tensor], dim=0)
            return tensor

        return {
            "tokens": _cfg_cat(tokens, cfg_scale),
            "tokens_mask": _cfg_cat(tokens_mask, cfg_scale),
            "muq_embed": _cfg_cat(muq_embed, cfg_scale),
            "muq_idx": [muq_idx] * bs_size,
            "pos": _cfg_cat(torch.arange(prompt_len, dtype=torch.long), cfg_scale),
        }

    def _forward(
        self,
        model_inputs: Dict[str, Any],
        max_audio_length_ms: int,
        temp_config: Dict[str, Any],
        topk: int,
        cfg_scale: float,
        seed: Optional[int] = None,
    ):
        # Set seed for reproducibility
        if seed is None:
            seed = torch.randint(0, 2**32, (1,)).item()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        prompt_tokens = model_inputs["tokens"]
        prompt_tokens_mask = model_inputs["tokens_mask"]
        continuous_segment = model_inputs["muq_embed"]
        starts = model_inputs["muq_idx"]
        prompt_pos = model_inputs["pos"]

        frames = []

        bs_size = 2 if cfg_scale != 1.0 else 1
        self.model.setup_caches(bs_size)

        # Initial generation uses start temperature
        initial_temp = temp_config["start"]

        with torch.autocast(device_type=self.device.type, dtype=self.dtype):
            curr_token = self.model.generate_frame(
                tokens=prompt_tokens,
                tokens_mask=prompt_tokens_mask,
                input_pos=prompt_pos,
                temperature=initial_temp,
                topk=topk,
                cfg_scale=cfg_scale,
                continuous_segments=continuous_segment,
                starts=starts,
            )
        frames.append(curr_token[0:1,])

        def _pad_audio_token(token: torch.Tensor):
            padded_token = (
                torch.ones(
                    (token.shape[0], self._parallel_number),
                    device=token.device,
                    dtype=torch.long,
                )
                * self.config.empty_id
            )
            padded_token[:, :-1] = token
            padded_token = padded_token.unsqueeze(1)
            padded_token_mask = torch.ones_like(
                padded_token, device=token.device, dtype=torch.bool
            )
            padded_token_mask[..., -1] = False
            return padded_token, padded_token_mask

        max_audio_frames = max_audio_length_ms // 80

        for i in tqdm(range(max_audio_frames)):
            # Compute dynamic temperature based on progress
            if max_audio_frames > 3000:
                progress = i / 3000
            else:
                progress = i / max_audio_frames

            current_temp = compute_temperature(
                progress,
                temp_config["start"],
                temp_config["end"],
                temp_config["schedule"],
            )

            curr_token, curr_token_mask = _pad_audio_token(curr_token)
            with torch.autocast(device_type=self.device.type, dtype=self.dtype):
                curr_token = self.model.generate_frame(
                    tokens=curr_token,
                    tokens_mask=curr_token_mask,
                    input_pos=prompt_pos[..., -1:] + i + 1,
                    temperature=current_temp,
                    topk=topk,
                    cfg_scale=cfg_scale,
                    continuous_segments=None,
                    starts=None,
                )
            if torch.any(curr_token[0:1, :] >= self.config.audio_eos_id):
                break
            frames.append(curr_token[0:1,])
        frames = torch.stack(frames).permute(1, 2, 0).squeeze(0)
        torch.cuda.empty_cache()

        if self._offload_before_decode:
            self._offload_model()

        wav = self.audio_codec.detokenize(frames)
        return {"wav": wav, "seed": seed}

    def postprocess(self, model_outputs: Dict[str, Any], save_path: str):
        wav = model_outputs["wav"]
        seed = model_outputs.get("seed")
        torchaudio.save(save_path, wav, 48000)
        return {"save_path": save_path, "seed": seed}

    @classmethod
    def from_pretrained(
        cls,
        pretrained_path: str,
        device,
        dtype: torch.dtype,
        version: str,
        bnb_config: Optional[BitsAndBytesConfig] = None,
        max_memory: Optional[Dict[Any, str]] = None,
        offload_before_decode: bool = False,
        compile_model: bool = False,
        compile_backend: Optional[str] = None,
        compile_mode: str = "default",
    ):
        use_auto_device = device == "auto"
        codec_device = "auto" if use_auto_device else device

        if os.path.exists(
            heartcodec_path := os.path.join(pretrained_path, "HeartCodec-oss")
        ):
            codec_load_kwargs = {}
            if use_auto_device:
                codec_load_kwargs["device_map"] = "auto"
                if max_memory is not None:
                    codec_load_kwargs["max_memory"] = max_memory
            else:
                codec_load_kwargs["device_map"] = codec_device
            heartcodec = HeartCodec.from_pretrained(heartcodec_path, **codec_load_kwargs)
        else:
            raise FileNotFoundError(
                f"Expected to find checkpoint for HeartCodec at {heartcodec_path} but not found. Please check your folder {pretrained_path}."
            )

        if os.path.exists(
            heartmula_path := os.path.join(pretrained_path, f"HeartMuLa-oss-{version}")
        ):
            load_kwargs = {"torch_dtype": dtype}
            if bnb_config is not None:
                load_kwargs["quantization_config"] = bnb_config
            if use_auto_device:
                load_kwargs["device_map"] = "auto"
                if max_memory is not None:
                    load_kwargs["max_memory"] = max_memory
            else:
                load_kwargs["device_map"] = device
            heartmula = HeartMuLa.from_pretrained(heartmula_path, **load_kwargs)

            # Apply torch.compile if requested
            if compile_model:
                try:
                    backend = _get_compile_backend(compile_backend)
                    # Compile the backbone and decoder transformers specifically
                    # (not the whole model, which has control flow that causes graph breaks)
                    heartmula.backbone = torch.compile(
                        heartmula.backbone,
                        backend=backend,
                        mode=compile_mode,
                        dynamic=True,
                    )
                    heartmula.decoder = torch.compile(
                        heartmula.decoder,
                        backend=backend,
                        mode=compile_mode,
                        dynamic=True,
                    )
                    print(f"Backbone and decoder compiled with backend={backend}, mode={compile_mode}")
                except Exception as e:
                    warnings.warn(f"torch.compile failed ({e}), continuing without compilation")
        else:
            raise FileNotFoundError(
                f"Expected to find checkpoint for HeartMuLa at {heartmula_path} but not found. Please check your folder {pretrained_path}."
            )

        if os.path.isfile(
            vocab_path := os.path.join(pretrained_path, "tokenizer.json")
        ):
            tokenizer = Tokenizer.from_file(vocab_path)
        else:
            raise FileNotFoundError(
                f"Expected to find tokenizer.json for HeartMuLa at {vocab_path} but not found. Please check your folder {pretrained_path}."
            )

        if os.path.isfile(
            gen_config_path := os.path.join(pretrained_path, "gen_config.json")
        ):
            gen_config = HeartMuLaGenConfig.from_file(gen_config_path)
        else:
            raise FileNotFoundError(
                f"Expected to find gen_config.json for HeartMuLa at {gen_config_path} but not found. Please check your folder {pretrained_path}."
            )

        # When using device_map="auto", use cuda as the device for autocast
        actual_device = torch.device("cuda") if use_auto_device else device
        return cls(heartmula, heartcodec, None, tokenizer, gen_config, actual_device, dtype, offload_before_decode)

    @classmethod
    def from_pretrained_with_lora(
        cls,
        pretrained_path: str,
        lora_path: str,
        device,
        dtype: torch.dtype,
        version: str,
        merge_lora: bool = True,
        lora_strength: float = 1.0,
        offload_before_decode: bool = False,
        compile_model: bool = False,
        compile_backend: Optional[str] = None,
        compile_mode: str = "default",
    ):
        """
        Load HeartMuLa with LoRA adapter weights.

        Args:
            pretrained_path: Path to base model checkpoint directory.
            lora_path: Path to LoRA adapter weights directory.
            device: Target device (e.g., torch.device("cuda")).
            dtype: Target dtype (e.g., torch.bfloat16).
            version: Model version ("3B" or "7B").
            merge_lora: If True, merge LoRA into base weights for faster inference.
                        If False, keep LoRA separate (allows disabling/swapping).
            lora_strength: Scaling factor for LoRA effect (0.0=none, 1.0=full, >1.0=amplified).
                           Only applies when merge_lora=True.
            offload_before_decode: Offload model to CPU before audio decoding.
            compile_model: If True, apply torch.compile for faster inference.
            compile_backend: torch.compile backend (default: auto-detect).
            compile_mode: torch.compile mode.

        Returns:
            HeartMuLaGenPipeline with LoRA-finetuned model.
        """
        from pathlib import Path
        from torchtune.modules.peft import get_merged_lora_ckpt

        from ..heartmula.lora_config import HeartMuLaLoRAConfig
        from ..heartmula.lora_heartmula import HeartMuLaLoRA
        from ..heartmula.lora_utils import load_lora_config, load_lora_weights

        use_auto_device = device == "auto"
        codec_device = "auto" if use_auto_device else device

        # Load HeartCodec
        heartcodec_path = os.path.join(pretrained_path, "HeartCodec-oss")
        if os.path.exists(heartcodec_path):
            codec_load_kwargs = {}
            if use_auto_device:
                codec_load_kwargs["device_map"] = "auto"
            else:
                codec_load_kwargs["device_map"] = codec_device
            heartcodec = HeartCodec.from_pretrained(heartcodec_path, **codec_load_kwargs)
        else:
            raise FileNotFoundError(
                f"HeartCodec not found at {heartcodec_path}"
            )

        # Load HeartMuLa with LoRA
        heartmula_path = os.path.join(pretrained_path, f"HeartMuLa-oss-{version}")
        if not os.path.exists(heartmula_path):
            raise FileNotFoundError(
                f"HeartMuLa not found at {heartmula_path}"
            )

        # Load LoRA config
        lora_config = load_lora_config(lora_path)

        # Debug: Print loaded config
        print(f"\n=== LoRA Config Loaded ===")
        print(f"  Backbone rank: {lora_config.lora_rank}, alpha: {lora_config.lora_alpha}")
        print(f"  Backbone modules: {lora_config.backbone_lora_attn_modules}")
        print(f"  Decoder rank: {lora_config.get_decoder_rank()}, alpha: {lora_config.get_decoder_alpha()}")
        print(f"  Decoder modules: {lora_config.decoder_lora_attn_modules}")
        print(f"  decoder_lora_rank raw: {lora_config.decoder_lora_rank}")
        print(f"  decoder_lora_alpha raw: {lora_config.decoder_lora_alpha}")

        if merge_lora:
            # Merge LoRA weights into base model for faster inference
            from safetensors.torch import load_file

            # Load base model state
            base_path = Path(heartmula_path)
            if (base_path / "model.safetensors").exists():
                base_state_dict = load_file(base_path / "model.safetensors")
            else:
                base_state_dict = {}
                for shard in sorted(base_path.glob("model*.safetensors")):
                    base_state_dict.update(load_file(shard))

            # Load LoRA state
            lora_state_dict = torch.load(
                Path(lora_path) / "lora_adapter.pt",
                map_location="cpu"
            )

            # Merge - handle different ranks for backbone vs decoder
            full_state_dict = {**base_state_dict, **lora_state_dict}

            # Expand audio_head into per-layer weights if audio_head LoRA was used
            has_audio_head_lora = any(k.startswith("audio_head_layers.") for k in lora_state_dict)
            if has_audio_head_lora and "audio_head" in full_state_dict:
                audio_head_param = full_state_dict.pop("audio_head")  # [7, 3072, 8197]
                for i in range(audio_head_param.shape[0]):
                    # nn.Linear weight is [out, in], original is [in, out]
                    full_state_dict[f"audio_head_layers.{i}.weight"] = audio_head_param[i].T

            # Check if decoder has different rank/alpha
            decoder_rank = lora_config.get_decoder_rank()
            decoder_alpha = lora_config.get_decoder_alpha()
            audio_head_rank = lora_config.get_audio_head_rank()
            audio_head_alpha = lora_config.get_audio_head_alpha()
            backbone_rank = lora_config.lora_rank
            backbone_alpha = lora_config.lora_alpha

            # Separate into groups by rank/alpha for merging
            all_same = (decoder_rank == backbone_rank and decoder_alpha == backbone_alpha
                        and audio_head_rank == backbone_rank and audio_head_alpha == backbone_alpha)

            if all_same:
                merged_state_dict = get_merged_lora_ckpt(
                    full_state_dict,
                    rank=backbone_rank,
                    alpha=backbone_alpha * lora_strength,
                )
            else:
                # Separate by component and merge with respective rank/alpha
                backbone_dict = {k: v for k, v in full_state_dict.items()
                                 if not k.startswith("decoder.") and not k.startswith("audio_head_layers.")}
                decoder_dict = {k: v for k, v in full_state_dict.items()
                                if k.startswith("decoder.")}
                audio_head_dict = {k: v for k, v in full_state_dict.items()
                                   if k.startswith("audio_head_layers.")}

                merged_backbone = get_merged_lora_ckpt(
                    backbone_dict,
                    rank=backbone_rank,
                    alpha=backbone_alpha * lora_strength,
                )
                merged_decoder = get_merged_lora_ckpt(
                    decoder_dict,
                    rank=decoder_rank,
                    alpha=decoder_alpha * lora_strength,
                )
                merged_audio_head = get_merged_lora_ckpt(
                    audio_head_dict,
                    rank=audio_head_rank,
                    alpha=audio_head_alpha * lora_strength,
                ) if audio_head_dict else {}
                merged_state_dict = {**merged_backbone, **merged_decoder, **merged_audio_head}

            # Collapse audio_head_layers back into single audio_head parameter
            if has_audio_head_lora:
                audio_head_weights = []
                i = 0
                while f"audio_head_layers.{i}.weight" in merged_state_dict:
                    # Transpose back: [out, in] -> [in, out]
                    w = merged_state_dict.pop(f"audio_head_layers.{i}.weight")
                    audio_head_weights.append(w.T)
                    i += 1
                if audio_head_weights:
                    merged_state_dict["audio_head"] = torch.stack(audio_head_weights)

            # Load fully fine-tuned decoder weights if present
            decoder_weights_path = os.path.join(lora_path, "decoder_weights.pt")
            if os.path.isfile(decoder_weights_path):
                decoder_state = torch.load(decoder_weights_path, map_location="cpu", weights_only=True)
                merged_state_dict.update(decoder_state)
                print(f"Loaded fine-tuned decoder weights ({sum(v.numel() for v in decoder_state.values()):,} params)")

            # Load merged weights into standard HeartMuLa
            heartmula = HeartMuLa.from_pretrained(
                heartmula_path,
                torch_dtype=dtype,
                device_map=device if not use_auto_device else "auto",
            )
            heartmula.load_state_dict(merged_state_dict, strict=False)
        else:
            # Keep LoRA separate - create LoRA model and load adapter weights
            heartmula = HeartMuLaLoRA.from_pretrained(
                heartmula_path,
                lora_config=lora_config,
                device=device if not use_auto_device else torch.device("cuda"),
                dtype=dtype,
            )
            load_lora_weights(heartmula, lora_path)

        # Apply torch.compile if requested
        if compile_model:
            try:
                backend = _get_compile_backend(compile_backend)
                # Compile the backbone and decoder transformers specifically
                # (not the whole model, which has control flow that causes graph breaks)
                heartmula.backbone = torch.compile(
                    heartmula.backbone,
                    backend=backend,
                    mode=compile_mode,
                    dynamic=True,
                )
                heartmula.decoder = torch.compile(
                    heartmula.decoder,
                    backend=backend,
                    mode=compile_mode,
                    dynamic=True,
                )
                print(f"Backbone and decoder compiled with backend={backend}, mode={compile_mode}")
            except Exception as e:
                warnings.warn(f"torch.compile failed ({e}), continuing without compilation")

        # Load tokenizer
        vocab_path = os.path.join(pretrained_path, "tokenizer.json")
        if os.path.isfile(vocab_path):
            tokenizer = Tokenizer.from_file(vocab_path)
        else:
            raise FileNotFoundError(f"Tokenizer not found at {vocab_path}")

        # Load generation config
        gen_config_path = os.path.join(pretrained_path, "gen_config.json")
        if os.path.isfile(gen_config_path):
            gen_config = HeartMuLaGenConfig.from_file(gen_config_path)
        else:
            raise FileNotFoundError(f"gen_config.json not found at {gen_config_path}")

        actual_device = torch.device("cuda") if use_auto_device else device
        return cls(heartmula, heartcodec, None, tokenizer, gen_config, actual_device, dtype, offload_before_decode)
