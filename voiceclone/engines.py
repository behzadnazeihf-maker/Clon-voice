"""TTS back-ends. All expose: sample_rate, synth(text, seed) -> float32 mono numpy array."""
import gc, os
import numpy as np


class Engine:
    sample_rate = 24000
    def synth(self, text: str, seed: int) -> np.ndarray: ...
    def cleanup(self): gc.collect()


def _torch_cleanup(device):
    gc.collect()
    try:
        import torch
        if str(device).startswith("cuda"): torch.cuda.empty_cache()
    except Exception: pass


def _seed(seed):
    import torch, random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


class ChatterboxFaEngine(Engine):
    """Default for Persian. Chatterbox multilingual + Persian T3 fine-tune (MIT).
    Settings follow the model card: temperature 0.6, repetition_penalty 1.5."""
    def __init__(self, reference, device=None, repo="amirzandi/Chatterbox-Persian-TTS",
                 temperature=0.6, repetition_penalty=1.5, **_):
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS, punc_norm
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
        sd = load_file(hf_hub_download(repo, "t3_persian_v1.safetensors"))
        self.model.t3.load_state_dict({(k[3:] if k.startswith("t3.") else k): v for k, v in sd.items()}, strict=False)
        self.model.t3.to(self.device).eval()
        self.ref, self.punc_norm = reference, punc_norm
        self.t, self.rp = temperature, repetition_penalty
        self.sample_rate = self.model.sr

    def synth(self, text, seed):
        _seed(seed)
        wav = self.model.generate(self.punc_norm(text), language_id=None, audio_prompt_path=self.ref,
                                  temperature=self.t, repetition_penalty=self.rp)
        return wav.squeeze(0).detach().cpu().numpy().astype("float32")

    def cleanup(self): _torch_cleanup(self.device)


class XTTSEngine(Engine):
    """Coqui XTTS-v2. model: 'xtts-base' (official, no Persian), 'xtts-fa' (ParsVoice fine-tune;
    gated on Hugging Face + CPML non-commercial licence) or a local checkpoint directory.
    Voice conditioning is computed ONCE so the voice stays identical for hours."""
    ALIASES = {"xtts-fa": "MohammadJRanjbar/ParsVoice-XTTS",
               "xtts-base": "coqui/XTTS-v2"}

    def __init__(self, reference, language="fa", device=None, model="xtts-fa",
                 temperature=0.65, repetition_penalty=5.0, **_):
        import torch
        from huggingface_hub import snapshot_download
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        path = model if os.path.isdir(model) else None
        if path is None:
            try: path = snapshot_download(self.ALIASES.get(model, model))
            except Exception as e:
                raise SystemExit(f"Could not download '{model}': {e}\nGated models need: `huggingface-cli login` "
                                 "and accepting the licence on the model page.")
        cfg = XttsConfig(); cfg.load_json(os.path.join(path, "config.json"))
        self.model = Xtts.init_from_config(cfg)
        try: self.model.load_checkpoint(cfg, checkpoint_dir=path, eval=True, use_deepspeed=False)
        except Exception as e:
            raise SystemExit(f"Could not load XTTS checkpoint from {path} ({e}). Files there: {os.listdir(path)}")
        self.model.to(self.device)
        self.lang, self.t, self.rp = language, temperature, repetition_penalty
        self.latent, self.spk = self.model.get_conditioning_latents(
            audio_path=[reference], gpt_cond_len=30, gpt_cond_chunk_len=6, max_ref_length=30, sound_norm_refs=True)
        self.sample_rate = 24000

    def synth(self, text, seed):
        _seed(seed)
        out = self.model.inference(text, self.lang, self.latent, self.spk, temperature=self.t,
                                   length_penalty=1.0, repetition_penalty=self.rp, top_k=50, top_p=0.8,
                                   enable_text_splitting=False)
        return np.asarray(out["wav"], dtype="float32")

    def cleanup(self): _torch_cleanup(self.device)


class DummyEngine(Engine):
    """Tone generator: exercises the whole pipeline without a model."""
    def synth(self, text, seed):
        t = np.arange(int(max(0.5, len(text) / 13) * self.sample_rate)) / self.sample_rate
        return (0.2 * np.sin(2 * np.pi * (200 + seed % 50) * t)).astype("float32")


def make_engine(name, **kw):
    if name == "dummy": return DummyEngine()
    if name == "chatterbox-fa": return ChatterboxFaEngine(**kw)
    if name == "xtts": return XTTSEngine(**kw)
    raise SystemExit(f"unknown engine {name}")
