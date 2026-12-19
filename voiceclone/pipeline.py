"""Crash-safe long-form pipelines: every chunk is verified, post-processed and saved to disk."""
import hashlib, json, os, shutil, time
from dataclasses import dataclass
import numpy as np
import soundfile as sf
from . import audio, audio_proc
from .chunker import split_text
from .fa_text import normalize


@dataclass
class Opts:
    lang: str = "fa"
    max_chars: int = 180
    attempts: int = 4          # takes per chunk; best-of-N by ASR error
    cer_ok: float = 0.15       # accept a take at or below this character-error-rate
    seed: int = 1234
    lexicon: dict | None = None
    wrapped: bool = False
    verifier: object = None


def _log(m): print(m, flush=True)


def _workdir(out_path, key):
    wd = out_path + ".work"; os.makedirs(wd, exist_ok=True)
    kp = os.path.join(wd, "key.txt")
    if os.path.exists(kp) and open(kp).read() != key:       # inputs changed -> stale cache
        for f in os.listdir(wd):
            if f.endswith((".wav", ".json")): os.remove(os.path.join(wd, f))
    open(kp, "w").write(key)
    return wd


def _silence(wd, seconds, sr):
    p = os.path.join(wd, f"pause_{int(seconds * 1000)}ms.wav")
    if not os.path.exists(p): audio_proc.write_wav(p, np.zeros(int(seconds * sr), "float32"), sr)
    return p


def synth_chunk(engine, text, path, o: Opts):
    sr = engine.sample_rate; n = len(text)
    best, info = None, None
    for k in range(o.attempts):
        seed = o.seed + k * 7919
        try:
            x = audio_proc.finish_chunk(engine.synth(text, seed), sr)
        except Exception as e:
            _log(f"  ! take {k+1} failed: {str(e)[:100]}"); engine.cleanup(); time.sleep(1); continue
        dur = len(x) / sr
        sane = n / 30 <= dur <= max(n / 4.5, 2.0)          # catches truncation and runaway babble
        err = o.verifier.cer(x, sr, text) if o.verifier else 0.0
        score = err + (0.0 if sane else 1.0)
        if best is None or score < info["score"]:
            best, info = x, {"cer": round(err, 3), "sane": sane, "take": k + 1, "score": score, "text": text}
        if score <= o.cer_ok: break
    if best is None: raise RuntimeError(f"all takes crashed for: {text[:60]!r}")
    audio_proc.write_wav(path + ".tmp.wav", best, sr); os.replace(path + ".tmp.wav", path)
    json.dump(info, open(path[:-4] + ".json", "w", encoding="utf-8"), ensure_ascii=False)
    return info


def render_text(engine, text, wd, tag, o: Opts, trailing_pause=True, log_every=10):
    """Text -> ordered list of wav files (chunks + pauses). Resumable."""
    if o.lang == "fa": text = normalize(text, o.lexicon, o.wrapped)
    chunks = split_text(text, o.max_chars)
    files, t0 = [], time.time()
    for i, (c, pause) in enumerate(chunks, 1):
        p = os.path.join(wd, f"{tag}_{i:05d}.wav")
        if not os.path.exists(p): synth_chunk(engine, c, p, o)
        files.append(p)
        if pause > 0 and (trailing_pause or i < len(chunks)): files.append(_silence(wd, pause, engine.sample_rate))
        if i % 20 == 0: engine.cleanup()
        if log_every and i % log_every == 0:
            _log(f"  {i}/{len(chunks)}  elapsed {(time.time()-t0)/60:.1f} min")
    return files, len(chunks)


def _report(wd, tag, out_path):
    rows = []
    for f in sorted(os.listdir(wd)):
        if f.startswith(tag + "_") and f.endswith(".json"):
            d = json.load(open(os.path.join(wd, f), encoding="utf-8")); d["chunk"] = f[:-5]; rows.append(d)
    json.dump(rows, open(out_path + ".report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    bad = sorted([r for r in rows if r["score"] > 0.25], key=lambda r: -r["score"])[:8]
    if bad:
        _log(f"\n{len(bad)} weakest chunks (edit the text or add a --lexicon entry, then re-run):")
        for r in bad: _log(f"  [{r['chunk']}] cer={r['cer']} sane={r['sane']}  {r['text'][:70]}")


def text_to_speech(engine, text, out_path, o: Opts, keep_work=False):
    key = hashlib.sha1(json.dumps([o.lang, o.max_chars, o.seed, o.wrapped, sorted((o.lexicon or {}).items()), text],
                                  ensure_ascii=False).encode()).hexdigest()
    wd = _workdir(out_path, key)
    files, n = render_text(engine, text, wd, "c", o)
    _log(f"{n} chunks, joining...")
    audio.concat_wavs(files, out_path, wd, sr=engine.sample_rate, loudnorm=True)
    _report(wd, "c", out_path)
    _log(f"done -> {out_path}")
    if not keep_work: shutil.rmtree(wd, ignore_errors=True)


def _transcribe(video, wd, language, model_name):
    cache = os.path.join(wd, "segments.json")
    if os.path.exists(cache): return json.load(open(cache, encoding="utf-8"))
    import torch
    from faster_whisper import WhisperModel
    wav = os.path.join(wd, "src_audio.wav"); audio.extract_audio(video, wav)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = WhisperModel(model_name if model_name != "auto" else ("large-v3" if dev == "cuda" else "medium"),
                         device=dev, compute_type="float16" if dev == "cuda" else "int8")
    segs, _ = model.transcribe(wav, language=language, vad_filter=True, condition_on_previous_text=False)
    out = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segs if s.text.strip()]
    json.dump(out, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    del model
    return out


def dub_video(engine, video, out_path, o: Opts, whisper_model="auto", max_speedup=1.4, script=None, keep_work=False):
    key = hashlib.sha1(f"{video}{os.path.getmtime(video)}{o.lang}{o.seed}{script}{o.wrapped}".encode()).hexdigest()
    wd = _workdir(out_path, key)
    segs = json.load(open(script, encoding="utf-8")) if script else \
        (_log("transcribing..."), _transcribe(video, wd, o.lang, whisper_model))[1]
    _log(f"{len(segs)} segments")
    sr, dub, pos, t0 = engine.sample_rate, os.path.join(wd, "dub.wav"), 0.0, time.time()
    with sf.SoundFile(dub, "w", samplerate=sr, channels=1, subtype="PCM_16") as out:
        for i, s in enumerate(segs, 1):
            seg_wav = os.path.join(wd, f"seg_{i:05d}.wav")
            if not os.path.exists(seg_wav):
                files, n = render_text(engine, s["text"], wd, f"s{i:05d}", o, trailing_pause=False, log_every=0)
                if not files: continue
                audio.concat_wavs(files, seg_wav + ".raw.wav", wd, sr=sr)
                slot, dur = max(0.3, s["end"] - s["start"]), sf.info(seg_wav + ".raw.wav").duration
                if dur > slot * 1.02: audio.fit_tempo(seg_wav + ".raw.wav", seg_wav, min(max_speedup, dur / slot))
                else: os.replace(seg_wav + ".raw.wav", seg_wav)
            if s["start"] > pos:
                out.write(np.zeros(int((s["start"] - pos) * sr), dtype="int16")); pos = s["start"]
            data, _ = sf.read(seg_wav, dtype="int16")
            out.write(data if data.ndim == 1 else data[:, 0]); pos += len(data) / sr
            if i % 10 == 0: _log(f"  {i}/{len(segs)}  elapsed {(time.time()-t0)/60:.1f} min")
    audio.mux(video, dub, out_path)
    _log(f"done -> {out_path}")
    if not keep_work: shutil.rmtree(wd, ignore_errors=True)
