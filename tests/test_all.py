"""Run: python tests/test_all.py   (no models needed)"""
import os, sys, json, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, soundfile as sf
from voiceclone.fa_text import normalize, num_to_words
from voiceclone.engines import DummyEngine
from voiceclone.pipeline import Opts, text_to_speech, dub_video
from voiceclone.verify import cer
from voiceclone import audio

assert num_to_words(1403) == "هزار و چهارصد و سه" and num_to_words(2024) == "دو هزار و بیست و چهار"
assert "پنجاه درصد" in normalize("۵۰٪") and "می\u200cرود" in normalize("می رود")
assert "دوازدهم مرداد" in normalize("۱۴۰۳/۰۵/۱۲") and "هشت و نیم" in normalize("۸:۳۰")
assert cer("سلام دنیا", "سلام دنیا.") == 0 and cer("سلام", "خداحافظ شما") > 0.5

class FlakyVerifier:                      # first take of every chunk is 'bad', second is 'good'
    def __init__(self): self.calls = 0
    def cer(self, x, sr, text): self.calls += 1; return 0.9 if self.calls % 2 == 1 else 0.02

tmp = tempfile.mkdtemp(); out = os.path.join(tmp, "o.mp3")
text = ("این یک متن آزمایشی طولانی است. " * 25 + "\n\n") * 4
v = FlakyVerifier()
text_to_speech(DummyEngine(), text, out, Opts(verifier=v, attempts=3), keep_work=True)
n_chunks = len([f for f in os.listdir(out + ".work") if f.startswith("c_") and f.endswith(".wav")])
assert v.calls == 2 * n_chunks, (v.calls, n_chunks)        # retry loop picked the 2nd take everywhere
rep = json.load(open(out + ".report.json", encoding="utf-8")); assert all(r["take"] == 2 for r in rep)
d1 = sf.info(out).duration
# resume: remove 2 chunks, re-run, same duration, only 2 re-synthesised
for f in ("c_00001.wav", "c_00002.wav"): os.remove(os.path.join(out + ".work", f))
v2 = FlakyVerifier(); text_to_speech(DummyEngine(), text, out, Opts(verifier=v2, attempts=3), keep_work=True)
assert v2.calls == 4, v2.calls
assert abs(sf.info(out).duration - d1) < 0.5
# dub
vid = os.path.join(tmp, "v.mp4")
audio.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=20:size=320x240:rate=10",
           "-f", "lavfi", "-i", "sine=duration=20", "-shortest", vid])
sj = os.path.join(tmp, "s.json")
json.dump([{"start": 1, "end": 4, "text": "سلام این یک آزمایش ۱۲ است"},
           {"start": 5, "end": 6, "text": "این جمله عمداً برای بازهٔ زمانی کوتاه خیلی خیلی طولانی است"},
           {"start": 12, "end": 15, "text": "پایان"}], open(sj, "w", encoding="utf-8"), ensure_ascii=False)
ov = os.path.join(tmp, "v_out.mp4")
dub_video(DummyEngine(), vid, ov, Opts(), script=sj)
dur = float(os.popen(f"ffprobe -v error -show_entries format=duration -of csv=p=0 {ov}").read())
assert 19.5 < dur < 20.5, dur
print("ALL TESTS PASSED")
