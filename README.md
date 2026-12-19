# voiceclone — کلون صدا با تمرکز بر فارسی طبیعی

کلون صدا از روی یک نمونه‌ی مرجع؛ خواندن متن‌های بلند و جایگزینی صدای ویدیو، مقاوم برای کارهای چندساعته و با قابلیت ادامه بعد از قطع.

## چه چیزی فارسی را طبیعی می‌کند
1. **موتور فارسیِ واقعی**: پیش‌فرض `chatterbox-fa` (Chatterbox + فاین‌تیون فارسی روی ۴۱۷ ساعت گفتار، لایسنس MIT). موتور جایگزین: `xtts` با مدل `xtts-fa` (ParsVoice).
2. **پیش‌پردازش متن فارسی** (`fa_text.py`): اعداد، تاریخ شمسی/میلادی، ساعت، درصد، اعشار و واحدها (km، m²، kg، ...) به حروف؛ اصلاح ي/ك عربی، حذف اعراب، نیم‌فاصله‌ی «می‌روم»، «کتاب‌ها»؛ ترمیم نقطه‌گذاری (مدل‌ها روی متن نقطه‌گذاری‌شده آموزش دیده‌اند).
3. **لحن و مکث**: متن جمله‌به‌جمله خوانده می‌شود؛ مکث بعد از ویرگول، نقطه و پاراگراف متفاوت است.
4. **کنترل کیفیت خودکار**: هر جمله چند بار (پیش‌فرض ۴) تولید و با Whisper دوباره پیاده می‌شود؛ بهترین نسخه (کمترین خطای کاراکتر) نگه داشته می‌شود. این همان روشی است که کارت مدل برای کاهش «توهم» پیشنهاد می‌کند.
5. **ثبات صدا**: بهترین ۱۰ ثانیه‌ی گفتار از فایل مرجع خودکار انتخاب و نویززدایی می‌شود؛ بلندی صدا بین جمله‌ها یکسان و در پایان به ‎-16 LUFS‎ نرمال می‌شود.
6. **فرهنگ لغت تلفظ** (`--lexicon`): برای نام‌ها و اصطلاحات تخصصی (مثلاً نام شهرها و واژه‌های معدنی).
7. **گزارش کیفیت**: بعد از هر اجرا `<out>.report.json` و فهرست ضعیف‌ترین جمله‌ها چاپ می‌شود تا متنشان را اصلاح کنید.

## نصب
نیاز: Python 3.10/3.11، ffmpeg، ترجیحاً GPU (NVIDIA ≥ 8GB).
```bash
pip install -r requirements.txt
```
(برای موتور XTTS یک virtualenv جدا بسازید: `pip install -r requirements-xtts.txt`؛ مدل `xtts-fa` روی Hugging Face قفل‌شده است: `huggingface-cli login` و پذیرش شرایط در صفحه‌ی مدل. لایسنس آن CPML و غیرتجاری است.)

## استفاده
```bash
# خواندن متن
python -m voiceclone tts --ref my_voice.wav --text matn.txt --out out.mp3 --i-have-consent

# متن کپی‌شده از PDF (خط‌های شکسته) + فرهنگ تلفظ
python -m voiceclone tts --ref my_voice.wav --text matn.txt --wrapped --lexicon lexicon.tsv --out out.mp3 --i-have-consent

# جایگزینی صدای ویدیو
python -m voiceclone dub --ref my_voice.wav --video film.mp4 --out film_fa.mp4 --i-have-consent
# با متن ویرایش/ترجمه‌شده‌ی خودتان:  --script lines.json   ([{"start":0,"end":4.2,"text":"..."}])
```
نکات: فایل مرجع باید تمیز و بدون موسیقی باشد (۶ تا ۳۰ ثانیه). اگر سرعت مهم‌تر از دقت است `--no-verify` یا `--attempts 2` بزنید. اگر اجرا قطع شد، همان دستور را دوباره بزنید.

## محدودیت‌های صادقانه
- مدل‌های فارسی محدودیت دارند: عددهای عجیب، واژه‌های خارجی و اسم‌های نادر ممکن است غلط خوانده شوند (برای این‌ها `--lexicon`).
- مدل Chatterbox فارسی روی ۱۰۹ ساعت گفتار عمومی آموزش دیده و «شبیه‌ترین» صدا را به گوینده‌ی مرجع می‌سازد، نه کپی دقیق او. خروجی خام ۱۶ کیلوهرتز است.
- بازخوانی ویدیو: صدای پس‌زمینه/موسیقی حفظ نمی‌شود.
- تست خودکار با موتور آزمایشی انجام شده (`python tests/test_all.py`)؛ کیفیت صدای واقعی روی سیستم شما باید سنجیده شود.

## استفاده‌ی مسئولانه
فقط صدایی را کلون کنید که مال خودتان است یا اجازه‌ی کتبی صاحبش را دارید. جعل هویت و کلاهبرداری ممنوع است؛ خروجی مصنوعی را برچسب بزنید.

## English
Persian-first long-form voice cloning: Persian text normalisation (numbers/dates/units → words, ZWNJ, punctuation), a Persian-finetuned Chatterbox engine (MIT) or XTTS (ParsVoice), Whisper round-trip best-of-N selection per sentence, automatic best-reference-window selection, loudness-levelled output, resumable on-disk chunking, and video re-voicing. See above for usage. Clone only voices you have permission to use.
