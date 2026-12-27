"""Synthesize the constructed clips with macOS `say` (same approach as the Oct 2026 Nemotron checks).

Writes 16 kHz mono PCM16 wavs plus manifest rows: short replies in several languages,
assistant-style commands, and sentences with product names. Run on a Mac:
    python scripts/asr_compare/make_say_clips.py OUT_DIR
"""

import json
import subprocess
import sys
from pathlib import Path

VOICES = {
    "en": ["Samantha", "Daniel", "Aman", "Fred"],
    "es": ["Mónica", "Paulina"],
    "fr": ["Thomas", "Amélie"],
    "de": ["Anna"],
    "it": ["Alice"],
    "pt": ["Luciana", "Joana"],
    "nl": ["Xander", "Ellen"],
    "pl": ["Zosia"],
    "ja": ["Kyoko"],
    "ko": ["Yuna"],
    "zh": ["Tingting"],
    "ar": ["Majed"],
    "ru": ["Milena"],
    "sv": ["Alva"],
    "tr": ["Yelda"],
    "hi": ["Lekha"],
}
SHORT = {
    "en": [
        "Yes.",
        "No.",
        "Stop.",
        "Okay.",
        "Thank you.",
        "No thanks.",
        "Go on.",
        "What time is it?",
        "Say that again.",
        "Not now.",
    ],
    "es": ["Sí.", "No.", "Vale.", "Muchas gracias.", "Para, por favor.", "¿Qué hora es?", "Otra vez.", "Ahora no."],
    "fr": [
        "Oui.",
        "Non.",
        "D'accord.",
        "Merci beaucoup.",
        "Arrête, s'il te plaît.",
        "Quelle heure est-il ?",
        "Encore une fois.",
        "Pas maintenant.",
    ],
    "de": [
        "Ja.",
        "Nein.",
        "In Ordnung.",
        "Vielen Dank.",
        "Hör bitte auf.",
        "Wie spät ist es?",
        "Noch einmal.",
        "Nicht jetzt.",
    ],
    "it": [
        "Sì.",
        "No.",
        "Va bene.",
        "Grazie mille.",
        "Fermati, per favore.",
        "Che ore sono?",
        "Ancora una volta.",
        "Non adesso.",
    ],
    "pt": [
        "Sim.",
        "Não.",
        "Tudo bem.",
        "Muito obrigado.",
        "Pare, por favor.",
        "Que horas são?",
        "Outra vez.",
        "Agora não.",
    ],
    "nl": ["Ja.", "Nee.", "Dank je wel.", "Stop alsjeblieft.", "Hoe laat is het?", "Nog een keer.", "Nu niet."],
    "pl": [
        "Tak.",
        "Nie.",
        "Dziękuję bardzo.",
        "Przestań, proszę.",
        "Która jest godzina?",
        "Jeszcze raz.",
        "Nie teraz.",
    ],
    "ja": [
        "はい。",
        "いいえ。",
        "ありがとうございます。",
        "やめてください。",
        "今何時ですか。",
        "もう一度お願いします。",
    ],
    "ko": ["네.", "아니요.", "감사합니다.", "그만하세요.", "지금 몇 시예요?", "다시 한 번 말해 주세요."],
    "zh": ["是的。", "不是。", "谢谢你。", "请停下来。", "现在几点了？", "请再说一遍。"],
    "ar": ["نعم.", "لا.", "شكرا جزيلا.", "توقف من فضلك.", "كم الساعة الآن؟"],
    "ru": ["Да.", "Нет.", "Большое спасибо.", "Остановись, пожалуйста.", "Который час?", "Ещё раз."],
    "sv": ["Ja.", "Nej.", "Tack så mycket.", "Sluta, snälla.", "Vad är klockan?", "En gång till."],
    "tr": ["Evet.", "Hayır.", "Çok teşekkür ederim.", "Lütfen dur.", "Saat kaç?", "Bir kez daha."],
    "hi": ["हाँ।", "नहीं।", "बहुत धन्यवाद।", "कृपया रुको।", "अभी क्या समय हुआ है?"],
}
COMMANDS = [
    "Can you look at me and wave?",
    "What's the weather like in Paris tomorrow?",
    "Tell me a joke about robots.",
    "Turn your head to the left, please.",
    "How do I fine tune a small language model?",
    "Set a timer for fifteen minutes.",
    "Wait, I meant the second one.",
    "Can you repeat the last thing you said?",
]
NAMES = [
    ("Hey Reachy Mini, are you awake?", ["Reachy Mini"]),
    ("Reachy Mini was built by Pollen Robotics.", ["Reachy Mini", "Pollen Robotics"]),
    ("I downloaded the model from Hugging Face yesterday.", ["Hugging Face"]),
    ("Does Hugging Face host the Reachy Mini apps?", ["Hugging Face", "Reachy Mini"]),
    ("Pollen Robotics and Hugging Face work together.", ["Pollen Robotics", "Hugging Face"]),
    ("Reachy Mini, dance for me.", ["Reachy Mini"]),
    ("Is this running on a Hugging Face endpoint?", ["Hugging Face"]),
    ("My Reachy Mini keeps looking at the ceiling.", ["Reachy Mini"]),
]


def synth(text: str, voice: str, path: Path) -> bool:
    aiff = path.with_suffix(".aiff")
    if subprocess.run(["say", "-v", voice, "-o", str(aiff), text], capture_output=True).returncode != 0:
        return False
    ok = (
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(path)], capture_output=True
        ).returncode
        == 0
    )
    aiff.unlink(missing_ok=True)
    return ok and path.stat().st_size > 2000


def main() -> None:
    out = Path(sys.argv[1])
    (out / "say").mkdir(parents=True, exist_ok=True)
    rows = []

    def add(subset: str, lang: str, voice: str, text: str, index: int, names: list[str] | None = None) -> None:
        clip_id = f"{subset}-{lang}-{voice}-{index:02d}"
        path = out / "say" / f"{clip_id}.wav"
        if synth(text, voice, path):
            rows.append(
                {
                    "id": clip_id,
                    "subset": subset,
                    "lang": lang,
                    "ref": text,
                    "path": f"say/{path.name}",
                    "names": names or [],
                }
            )

    for lang, phrases in SHORT.items():
        for voice in VOICES[lang]:
            for i, text in enumerate(phrases):
                add("short_reply", lang, voice, text, i)
    for voice in VOICES["en"]:
        for i, text in enumerate(COMMANDS):
            add("command", "en", voice, text, i)
        for i, (text, names) in enumerate(NAMES):
            add("names", "en", voice, text, i, names)
    with (out / "say_manifest.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(len(rows), "clips")


if __name__ == "__main__":
    main()
