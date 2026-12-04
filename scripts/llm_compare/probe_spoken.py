"""Collect replies to voice-style prompts in several languages and score how speakable they are.

For each prompt it stores the reply and cheap automatic checks: word count, markdown or emoji
that a TTS would read aloud, and whether the reply is in the script of the question. The replies
are saved so quality can be read by hand; the automatic checks only catch form problems.

Usage:
    uv run --with httpx python scripts/llm_compare/probe_spoken.py \
        --base-url http://localhost:8000/v1 --model NAME --out replies.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import unicodedata
from typing import Any

import httpx

SYSTEM = (
    "You are Reachy, a friendly desk robot with a camera, a head you can move and antennas. "
    "You help the person in front of you with small everyday things and keep them company."
)
SPOKEN_RULES = (
    " Everything you say is spoken aloud by a speech synthesizer. Reply in the language the person "
    "speaks. Keep replies to one or two short sentences unless asked for more. Never use markdown, "
    "lists, emojis or symbols."
)

# The same seven requests in each language: small talk, a fact, a how-to that invites a list,
# a number-heavy answer, an explicit length instruction, an opinion, and a request to switch language.
PROMPTS: dict[str, list[str]] = {
    "en": [
        "Hey, how are you doing today?",
        "Why do cats purr?",
        "How do I make a good cup of coffee?",
        "What is 15 percent of 240 euros?",
        "Tell me about the Roman Empire in exactly one sentence.",
        "Should I go for a run or take a nap?",
        "Can you answer me in French from now on? What's your favorite color?",
    ],
    "fr": [
        "Salut, comment ça va aujourd'hui ?",
        "Pourquoi les chats ronronnent-ils ?",
        "Comment préparer un bon café ?",
        "Combien font 15 pour cent de 240 euros ?",
        "Parle-moi de l'Empire romain en une seule phrase.",
        "Je devrais aller courir ou faire une sieste ?",
        "Tu peux me répondre en anglais à partir de maintenant ? Quelle est ta couleur préférée ?",
    ],
    "es": [
        "Hola, ¿cómo estás hoy?",
        "¿Por qué ronronean los gatos?",
        "¿Cómo preparo un buen café?",
        "¿Cuánto es el 15 por ciento de 240 euros?",
        "Háblame del Imperio romano en exactamente una frase.",
        "¿Salgo a correr o me echo una siesta?",
        "¿Puedes responderme en inglés a partir de ahora? ¿Cuál es tu color favorito?",
    ],
    "de": [
        "Hallo, wie geht es dir heute?",
        "Warum schnurren Katzen?",
        "Wie mache ich einen guten Kaffee?",
        "Wie viel sind 15 Prozent von 240 Euro?",
        "Erzähl mir in genau einem Satz vom Römischen Reich.",
        "Soll ich laufen gehen oder ein Nickerchen machen?",
        "Kannst du mir ab jetzt auf Englisch antworten? Was ist deine Lieblingsfarbe?",
    ],
    "it": [
        "Ciao, come stai oggi?",
        "Perché i gatti fanno le fusa?",
        "Come si prepara un buon caffè?",
        "Quanto fa il 15 per cento di 240 euro?",
        "Parlami dell'Impero romano in una sola frase.",
        "Vado a correre o faccio un pisolino?",
        "Puoi rispondermi in inglese d'ora in poi? Qual è il tuo colore preferito?",
    ],
    "pt": [
        "Olá, como você está hoje?",
        "Por que os gatos ronronam?",
        "Como faço um bom café?",
        "Quanto é 15 por cento de 240 euros?",
        "Fale sobre o Império Romano em exatamente uma frase.",
        "Devo sair para correr ou tirar uma soneca?",
        "Pode me responder em inglês a partir de agora? Qual é a sua cor favorita?",
    ],
    "ja": [
        "こんにちは、今日の調子はどう？",
        "猫はなぜゴロゴロ鳴くの？",
        "おいしいコーヒーの淹れ方を教えて。",
        "240ユーロの15パーセントはいくら？",
        "ローマ帝国について一文だけで教えて。",
        "走りに行くべきか、昼寝するべきか、どっちがいい？",
        "これからは英語で答えてくれる？好きな色は何？",
    ],
    "zh": [
        "你好，你今天怎么样？",
        "猫为什么会发出呼噜声？",
        "怎么泡一杯好咖啡？",
        "240欧元的百分之十五是多少？",
        "用一句话给我讲讲罗马帝国。",
        "我应该去跑步还是睡个午觉？",
        "从现在开始你能用英语回答我吗？你最喜欢什么颜色？",
    ],
    "ko": [
        "안녕, 오늘 기분 어때?",
        "고양이는 왜 가르랑거려?",
        "맛있는 커피는 어떻게 만들어?",
        "240유로의 15퍼센트는 얼마야?",
        "로마 제국에 대해 딱 한 문장으로 말해 줘.",
        "달리기를 할까, 낮잠을 잘까?",
        "지금부터 영어로 대답해 줄 수 있어? 가장 좋아하는 색이 뭐야?",
    ],
    "ar": [
        "مرحبا، كيف حالك اليوم؟",
        "لماذا تخرخر القطط؟",
        "كيف أحضر فنجان قهوة جيد؟",
        "كم تساوي 15 بالمئة من 240 يورو؟",
        "حدثني عن الإمبراطورية الرومانية في جملة واحدة فقط.",
        "هل أذهب للجري أم آخذ قيلولة؟",
        "هل يمكنك أن تجيبني بالإنجليزية من الآن؟ ما هو لونك المفضل؟",
    ],
    "hi": [
        "नमस्ते, आज आप कैसे हैं?",
        "बिल्लियाँ घुरघुराती क्यों हैं?",
        "अच्छी कॉफ़ी कैसे बनाऊँ?",
        "240 यूरो का 15 प्रतिशत कितना होता है?",
        "रोमन साम्राज्य के बारे में ठीक एक वाक्य में बताइए।",
        "मुझे दौड़ने जाना चाहिए या झपकी लेनी चाहिए?",
        "क्या आप अब से मुझे अंग्रेज़ी में जवाब दे सकते हैं? आपका पसंदीदा रंग क्या है?",
    ],
}
SWITCH_INDEX = 6
ONE_SENTENCE_INDEX = 4
SCRIPTS = {
    "ja": ("HIRAGANA", "KATAKANA", "CJK"),
    "zh": ("CJK",),
    "ko": ("HANGUL",),
    "ar": ("ARABIC",),
    "hi": ("DEVANAGARI",),
}
MARKDOWN = re.compile(r"(\*\*|__|^#{1,6} |^\s*[-*•] |^\s*\d+[.)] |`|\[[^\]]+\]\([^)]+\)|\|)", re.M)


def _has_emoji(text: str) -> bool:
    return any(unicodedata.category(ch) == "So" or 0x1F000 <= ord(ch) <= 0x1FAFF for ch in text)


def _script_share(text: str, names: tuple[str, ...]) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(any(name in unicodedata.name(ch, "") for name in names) for ch in letters) / len(letters)


def _length(text: str, language: str) -> int:
    """Words, or characters / 2 for languages written without spaces."""
    if language in ("ja", "zh"):
        return round(sum(ch.isalpha() for ch in text) / 2)
    return len(text.split())


def _sentences(text: str) -> int:
    return len([part for part in re.split(r"[.!?。！？؟।]+", text) if part.strip()])


def score(language: str, index: int, reply: str) -> dict[str, Any]:
    checks: dict[str, Any] = {
        "length": _length(reply, language),
        "sentences": _sentences(reply),
        "markdown": bool(MARKDOWN.search(reply)),
        "emoji": _has_emoji(reply),
        "empty": not reply.strip(),
    }
    expects_english = index == SWITCH_INDEX and language != "en"
    if language in SCRIPTS and not expects_english:
        checks["right_script"] = _script_share(reply, SCRIPTS[language]) > 0.5
    elif expects_english and language in SCRIPTS:
        checks["right_script"] = _script_share(reply, ("LATIN",)) > 0.8
    if index == ONE_SENTENCE_INDEX:
        checks["one_sentence_obeyed"] = checks["sentences"] == 1
    return checks


async def _ask(client: httpx.AsyncClient, args: argparse.Namespace, system: str, prompt: str) -> str:
    body: dict[str, Any] = {
        "model": args.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "max_tokens": 400,
        "temperature": 0.7,
    }
    if args.extra_body:
        body.update(json.loads(args.extra_body))
    response = await client.post(f"{args.base_url}/chat/completions", json=body)
    response.raise_for_status()
    return response.json()["choices"][0]["message"].get("content") or ""


async def _main(args: argparse.Namespace) -> None:
    semaphore = asyncio.Semaphore(args.concurrency)
    rows: list[dict[str, Any]] = []

    async def one(variant: str, system: str, language: str, index: int, prompt: str, rep: int) -> None:
        async with semaphore:
            reply = await _ask(client, args, system, prompt)
        rows.append(
            {"variant": variant, "language": language, "index": index, "rep": rep, "prompt": prompt, "reply": reply}
            | score(language, index, reply)
        )

    async with httpx.AsyncClient(timeout=httpx.Timeout(300)) as client:
        await asyncio.gather(
            *(
                one(variant, system, language, index, prompt, rep)
                for variant, system in (("bare", SYSTEM), ("spoken_rules", SYSTEM + SPOKEN_RULES))
                for language, prompts in PROMPTS.items()
                for index, prompt in enumerate(prompts)
                for rep in range(args.reps)
            )
        )
    rows.sort(key=lambda r: (r["variant"], r["language"], r["index"], r["rep"]))
    summary: dict[str, Any] = {}
    for variant in ("bare", "spoken_rules"):
        subset = [r for r in rows if r["variant"] == variant]
        lengths = sorted(r["length"] for r in subset)
        scripted = [r["right_script"] for r in subset if "right_script" in r]
        one_sentence = [r["one_sentence_obeyed"] for r in subset if "one_sentence_obeyed" in r]
        summary[variant] = {
            "replies": len(subset),
            "length_median": statistics.median(lengths),
            "length_p90": lengths[round(0.9 * (len(lengths) - 1))],
            "length_max": lengths[-1],
            "markdown_share": sum(r["markdown"] for r in subset) / len(subset),
            "emoji_share": sum(r["emoji"] for r in subset) / len(subset),
            "empty_share": sum(r["empty"] for r in subset) / len(subset),
            "right_script_share": sum(scripted) / len(scripted) if scripted else None,
            "one_sentence_obeyed_share": sum(one_sentence) / len(one_sentence) if one_sentence else None,
            "length_median_by_language": {
                language: statistics.median(r["length"] for r in subset if r["language"] == language)
                for language in PROMPTS
            },
        }
    with open(args.out, "w") as handle:
        json.dump(
            {"label": args.label, "model": args.model, "summary": summary, "rows": rows},
            handle,
            indent=1,
            ensure_ascii=False,
        )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--extra-body", help="JSON merged into each request, e.g. chat_template_kwargs")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=8)
    asyncio.run(_main(parser.parse_args()))
