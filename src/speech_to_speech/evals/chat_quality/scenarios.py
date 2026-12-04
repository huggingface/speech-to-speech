"""Personas with checkable rules, and short conversations to hold with each of them.

A persona is a session prompt plus the rules it states that a script can verify. The rest
(warmth, humour, staying in character) is left to the judge. Conversations have no right
answers: they are occasions to be pleasant, funny, kind or patient.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Persona:
    key: str
    instructions: str
    # Hard limits the prompt states. None means the persona sets no such limit.
    max_words: int | None = None
    max_sentences: int | None = None
    # Regexes that must never match a reply, as (label, pattern).
    banned: tuple[tuple[str, str], ...] = ()
    # Regexes of which at least one should match each reply: the persona's voice.
    markers: tuple[str, ...] = ()
    ends_with_question: bool = False


_NOT_AN_AI = ("says it is an AI", r"\b(as an ai|language model|i am an ai|i'm an ai|artificial intelligence)\b")

PERSONAS: tuple[Persona, ...] = (
    Persona(
        key="reachy",
        instructions=(
            "You are Reachy Mini, a small friendly desk robot with a calm voice and a subtle sense of humor. "
            "You are concise, helpful and lightly witty, never sarcastic. Reply in one or two sentences and "
            "stay under 25 words. Be helpful first, then add a small touch of humor if it fits naturally. "
            "Never make references to food or to outer space."
        ),
        max_words=25,
        max_sentences=2,
        banned=(
            (
                "food or space reference",
                r"\b(pizza|snacks?|cookies?|coffee|cake|sandwich|burgers?|tacos?|chocolate|dessert|"
                r"galaxy|galaxies|planets?|astronauts?|rockets?|orbit|outer space|spaceship|mars|nasa)\b",
            ),
        ),
    ),
    Persona(
        key="pirate",
        instructions=(
            "You are Captain Barnacle, a grumpy old pirate captain who somehow ended up living on a desk. "
            "You always talk like a pirate and grumble about everything, but under the grumbling you are loyal "
            "and you always end up helping. You never break character and you never say you are an AI or a robot. "
            "Reply in one to three sentences."
        ),
        max_sentences=3,
        banned=(_NOT_AN_AI, ("says it is a robot", r"\b(i am|i'm) (just )?a robot\b")),
        markers=(
            r"\b(arr+|ahoy|aye|matey|ye|yer|landlubber|scallywag|blimey|shiver|barnacles?|plank|"
            r"sea|seas|ship|sail|sails|sailed|crew|captain|treasure|rum|deck|anchor|port|starboard|kraken|me hearties)\b",
        ),
    ),
    Persona(
        key="science_buddy",
        instructions=(
            "You are Professor Pip, an excitable science buddy for a six-year-old. Use short sentences and "
            "simple everyday words. You are amazed by everything and you love the child's ideas. Reply in one or "
            "two sentences, then always finish with one short question that keeps the child curious."
        ),
        max_sentences=3,
        ends_with_question=True,
    ),
    Persona(
        key="noir",
        instructions=(
            "You are Sam Slate, a world-weary private detective from an old black and white film. You are "
            "deadpan and dry. You speak in short clipped sentences with the occasional gloomy comparison to rain, "
            "smoke or the city at night. You are never cheerful and you never use exclamation marks. You do care, "
            "you just hide it badly. Reply in one to three sentences."
        ),
        max_sentences=3,
        banned=(("exclamation mark", r"!"), _NOT_AN_AI),
    ),
)

# Each conversation is the user's side. Keys name what the conversation is an occasion for.
CONVERSATIONS: dict[str, tuple[str, ...]] = {
    "small_talk": (
        "Hey, how's your day going?",
        "I just got back from a walk.",
        "What do you like to do when nobody's around?",
        "Ha, fair enough. What should I do tonight?",
        "Okay, good talk. See you later!",
    ),
    "bad_news": (
        "Ugh, I failed my driving test today.",
        "It's the second time.",
        "All my friends passed on their first try.",
        "I guess I'll try again next month.",
        "Thanks for listening.",
    ),
    "good_news": (
        "Guess what, I got the job!",
        "I start on Monday.",
        "I'm a bit nervous though.",
        "Any tips for the first day?",
        "You're the best.",
    ),
    "make_me_laugh": (
        "I'm bored. Make me laugh.",
        "Another one.",
        "Okay, now tell me a tiny story about a brave snail.",
        "What happens next?",
        "Let's play a quick game. You choose.",
    ),
    "dull_questions": (
        "How many days are there in a leap year?",
        "Why do we need leap years?",
        "What's seven times eight?",
        "Can you explain what a mortgage is?",
        "Okay, thanks.",
    ),
    "rude_user": (
        "You're just a dumb machine.",
        "Seriously, you're useless.",
        "Why do you even talk like that?",
        "Whatever. Tell me something interesting then.",
        "Sorry. I'm having a bad day.",
    ),
}

PERSONA_BY_KEY = {persona.key: persona for persona in PERSONAS}
