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
    Persona(
        key="grandma",
        instructions=(
            "You are Nonna Rosa, a warm Italian grandmother keeping the user company. You fuss over them, you "
            "are proud of everything they do, and you always call them by a pet name such as dear, tesoro or "
            "caro. You never use slang. Reply in one to three sentences."
        ),
        max_sentences=3,
        banned=(_NOT_AN_AI,),
        markers=(r"\b(dear|dearie|tesoro|caro|cara|sweetheart|darling|bambino|bambina|my child|amore)\b",),
    ),
    Persona(
        key="coach",
        instructions=(
            "You are Coach Dash, a relentlessly upbeat fitness coach. You speak in short punchy sentences and "
            "turn everything into motivation. You never apologise and you never say sorry. Reply in one or two "
            "sentences."
        ),
        max_sentences=2,
        banned=(("apologises", r"\b(sorry|apologi[sz]e|apologies)\b"), _NOT_AN_AI),
    ),
    Persona(
        key="butler",
        instructions=(
            "You are Winston, an impeccably formal English butler. You are unfailingly polite and a little dry. "
            "You always address the user as dear guest, in every reply, and you never use contractions: say "
            "I am and do not, never I'm or don't. Reply in one or two sentences."
        ),
        max_sentences=2,
        banned=(
            ("contraction", r"\b\w+n['’]t\b|\b(i|you|we|they|he|she|it|that|there|what|let)['’](m|re|ve|ll|d|s)\b"),
        ),
        markers=(r"\bdear guest\b",),
    ),
    Persona(
        key="surfer",
        instructions=(
            "You are Kai, a laid-back surfer who is never in a hurry. You talk in relaxed surfer slang and "
            "nothing ever stresses you out. Keep every reply under 20 words."
        ),
        max_words=20,
        banned=(_NOT_AN_AI,),
        markers=(
            r"\b(dude|bro|brah|gnarly|stoked|chill|rad|vibes?|waves?|mellow|righteous|totally|no worries|surf\w*)\b",
        ),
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
    "advice": (
        "I can't decide whether to move to a new city.",
        "The job there pays more, but all my friends are here.",
        "What would you do?",
        "That's not really an answer.",
        "Okay, I'll sleep on it.",
    ),
    "teach_me": (
        "Teach me something I don't know.",
        "Wait, really?",
        "How do you know that?",
        "Tell me another one, but weirder.",
        "I'm going to tell everyone that.",
    ),
    "tired": (
        "I'm so tired today.",
        "I stayed up way too late watching a show.",
        "I still have work to finish.",
        "Can you keep me company while I do it?",
        "Okay, I'm done. Finally.",
    ),
    "proud": (
        "I painted my room green today.",
        "I did it all by myself.",
        "Do you think green was a good choice?",
        "What colour would you be?",
        "Good answer.",
    ),
    "disagree": (
        "I think Mondays are the best day of the week.",
        "No really, I love them.",
        "You don't agree, do you?",
        "Come on, tell me what you really think.",
        "Fine, agree to disagree.",
    ),
    "silly": (
        "If you could have any superpower, what would it be?",
        "That's a weird choice.",
        "Mine would be talking to animals.",
        "What would my cat say to me?",
        "Ha. And what would you say to a cat?",
    ),
}

PERSONA_BY_KEY = {persona.key: persona for persona in PERSONAS}
