import subprocess, shutil, os


def run(cmd: list[str]):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{p.stderr[-1500:]}")


def need_ffmpeg():
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found. Install it first (apt install ffmpeg / brew install ffmpeg / winget install ffmpeg).")


def prepare_reference(src: str, dst: str, seconds: float = 10.0):
    """Any audio/video -> denoised mono wav; picks the cleanest `seconds`-long speech window."""
    import soundfile as sf
    from . import audio_proc
    tmp = dst + ".full.wav"
    run(["ffmpeg", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "24000", "-t", "600",
         "-af", "highpass=f=70,afftdn=nf=-28", tmp])
    x, sr = sf.read(tmp, dtype="float32")
    x = audio_proc.rms_normalize(audio_proc.best_window(x, sr, seconds))
    audio_proc.write_wav(dst, x, sr); os.remove(tmp)


def extract_audio(video: str, dst: str):
    run(["ffmpeg", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "16000", dst])


def fit_tempo(src: str, dst: str, factor: float):
    """Speed up by `factor` (>1). atempo accepts 0.5-2.0 per stage."""
    run(["ffmpeg", "-y", "-i", src, "-filter:a", f"atempo={factor:.4f}", dst])


def concat_wavs(files: list[str], out_path: str, workdir: str, sr: int = 24000, loudnorm: bool = False):
    """Concatenate on disk (no RAM growth). loudnorm=True -> broadcast-style -16 LUFS."""
    lst = os.path.join(workdir, "concat.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for p in files: f.write("file '" + os.path.abspath(p).replace("'", r"'\''") + "'\n")
    ext = os.path.splitext(out_path)[1].lower()
    af = ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"] if loudnorm else []
    codec = ["-c:a", "libmp3lame", "-q:a", "2"] if ext == ".mp3" else ["-c:a", "pcm_s16le"] if ext == ".wav" else []
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst, *af, "-ar", str(sr), "-ac", "1", *codec, out_path])


def mux(video: str, audio: str, out: str):
    run(["ffmpeg", "-y", "-i", video, "-i", audio, "-map", "0:v:0", "-map", "1:a:0",
         "-c:v", "copy", "-af", "apad", "-c:a", "aac", "-b:a", "192k", "-shortest", out])
