"""Signal-level polish: pick the best reference window, trim/level each chunk."""
import numpy as np, soundfile as sf


def _frames_db(x, sr, ms=30):
    n = max(1, int(sr * ms / 1000)); k = len(x) // n
    if k == 0: return np.array([-120.0]), n
    f = x[: k * n].reshape(k, n)
    return 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9), n


def best_window(x: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    """Return the `seconds` window with the most clean speech (energy-VAD based)."""
    if len(x) <= seconds * sr: return x
    db, n = _frames_db(x, sr)
    floor = np.percentile(db, 10); speech = db > floor + 12
    w = int(seconds * 1000 / 30); step = int(1000 / 30)
    best, best_i = -1, 0
    for i in range(0, max(1, len(db) - w), step):
        seg = speech[i:i + w]
        score = seg.mean() - 0.002 * np.std(db[i:i + w][~seg]) if (~seg).any() else seg.mean()
        if score > best: best, best_i = score, i
    s = best_i * n
    return x[s: s + int(seconds * sr)]


def rms_normalize(x: np.ndarray, target_db=-21.0, peak=0.97) -> np.ndarray:
    db, _ = _frames_db(x, 24000)
    act = x[np.abs(x) > 10 ** (-45 / 20)]
    rms = np.sqrt((act ** 2).mean()) if len(act) else 1e-6
    g = 10 ** (target_db / 20) / max(rms, 1e-6)
    g = min(g, peak / max(np.abs(x).max(), 1e-6))
    return (x * g).astype("float32")


def finish_chunk(x: np.ndarray, sr: int) -> np.ndarray:
    """Trim leading/trailing silence, level, 8 ms fades (stops clicks at joins)."""
    x = np.asarray(x, dtype="float32").reshape(-1)
    db, n = _frames_db(x, sr, 10)
    keep = np.where(db > db.max() - 38)[0]
    if len(keep):
        pad = int(0.06 * sr)
        x = x[max(0, keep[0] * n - pad): keep[-1] * n + n + pad]
    x = rms_normalize(x)
    f = min(int(0.008 * sr), len(x) // 2)
    if f > 0:
        r = np.linspace(0, 1, f, dtype="float32"); x[:f] *= r; x[-f:] *= r[::-1]
    return x


def write_wav(path: str, x: np.ndarray, sr: int):
    sf.write(path, x, sr, subtype="PCM_16")
