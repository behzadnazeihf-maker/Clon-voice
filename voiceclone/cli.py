import argparse, os, sys
from .audio import need_ffmpeg, prepare_reference
from .engines import make_engine
from .fa_text import load_lexicon
from .pipeline import Opts, text_to_speech, dub_video


def main():
    ap = argparse.ArgumentParser(prog="voiceclone", description="Voice cloning for long Persian (and other) text / video, resumable.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("tts", "dub"):
        p = sub.add_parser(name)
        p.add_argument("--ref", required=True, help="reference voice: audio or video, clean speech (best 10 s are auto-selected)")
        p.add_argument("--out", required=True)
        p.add_argument("--lang", default="fa")
        p.add_argument("--engine", choices=["chatterbox-fa", "xtts", "dummy"], help="default: chatterbox-fa for fa, xtts otherwise")
        p.add_argument("--model", help="xtts only: xtts-fa | xtts-base | local checkpoint dir")
        p.add_argument("--device"); p.add_argument("--seed", type=int, default=1234)
        p.add_argument("--attempts", type=int, default=4, help="takes per chunk (best-of-N by ASR check)")
        p.add_argument("--cer-ok", type=float, default=0.15, help="accept a take with character error rate <= this")
        p.add_argument("--no-verify", action="store_true", help="skip the Whisper round-trip check (faster, less accurate)")
        p.add_argument("--verify-model", default="large-v3-turbo")
        p.add_argument("--max-chars", type=int, default=180)
        p.add_argument("--ref-seconds", type=float, default=10.0)
        p.add_argument("--lexicon", help="TSV/`word=replacement` file: pronunciation overrides for names/terms")
        p.add_argument("--wrapped", action="store_true", help="text has hard line-wraps (PDF copy): join lines inside paragraphs")
        p.add_argument("--keep-work", action="store_true")
        p.add_argument("--i-have-consent", action="store_true", help="confirm you have the right to clone this voice")
    sub.choices["tts"].add_argument("--text", required=True, help="UTF-8 text file")
    d = sub.choices["dub"]
    d.add_argument("--video", required=True); d.add_argument("--whisper", default="auto")
    d.add_argument("--script", help="JSON [{start,end,text}] instead of Whisper"); d.add_argument("--max-speedup", type=float, default=1.4)
    a = ap.parse_args()

    if not a.i_have_consent:
        sys.exit("Refusing to run: add --i-have-consent to confirm you own this voice or have the speaker's permission.")
    need_ffmpeg()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    engine_name = a.engine or ("chatterbox-fa" if a.lang == "fa" else "xtts")
    ref = a.out + ".ref.wav"; prepare_reference(a.ref, ref, a.ref_seconds)
    kw = dict(reference=ref, language=a.lang, device=a.device)
    if a.model: kw["model"] = a.model
    elif engine_name == "xtts": kw["model"] = "xtts-fa" if a.lang == "fa" else "xtts-base"
    eng = make_engine(engine_name, **kw)
    ver = None
    if not a.no_verify and engine_name != "dummy":
        from .verify import Verifier
        ver = Verifier(a.lang, a.verify_model, a.device)
    o = Opts(lang=a.lang, max_chars=a.max_chars, attempts=a.attempts, cer_ok=a.cer_ok, seed=a.seed,
             lexicon=load_lexicon(a.lexicon), wrapped=a.wrapped, verifier=ver)
    if a.cmd == "tts": text_to_speech(eng, open(a.text, encoding="utf-8").read(), a.out, o, a.keep_work)
    else: dub_video(eng, a.video, a.out, o, a.whisper, a.max_speedup, a.script, a.keep_work)


if __name__ == "__main__":
    main()
