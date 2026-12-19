"""ASR round-trip check: transcribe what the TTS produced and compare to the intended text.
Catches skipped words, hallucinations and mispronunciation before they reach the final file."""
import os, tempfile
import soundfile as sf
from .fa_text import for_compare


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(hyp: str, ref: str) -> float:
    h, r = for_compare(hyp), for_compare(ref)
    return min(1.0, levenshtein(h, r) / max(1, len(r)))


class Verifier:
    def __init__(self, language="fa", model="large-v3-turbo", device=None):
        from faster_whisper import WhisperModel
        import torch
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lang = language
        self.model = WhisperModel(model, device=dev, compute_type="float16" if dev == "cuda" else "int8")

    def transcribe(self, x, sr) -> str:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.wav"); sf.write(p, x, sr)
            segs, _ = self.model.transcribe(p, language=self.lang, beam_size=5,
                                            condition_on_previous_text=False, temperature=0.0)
            return " ".join(s.text for s in segs)

    def cer(self, x, sr, ref_text) -> float:
        return cer(self.transcribe(x, sr), ref_text)
