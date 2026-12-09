"""
followup.py - Phase 4: is this message a follow-up that keeps the cached intent? (brief §1.a)

A follow-up names a slot (a year, a driver, a team...) but no new question:
  "And in 2020?"  "What about Norris?"  "2021?"  "Same for Ferrari"  "and Monza?"
Rule: there is a cached intent, the message is NOT out of scope by rule evidence, and either
  (a) it starts with a follow-up cue, or (b) it is short (<= 6 words) and names a slot,
AND the rules found no question wording of its own (new_label is None).
"""
from __future__ import annotations

import re

from f1rag.entities.extractor import Mentions
from f1rag.entities.normalize import strip_accents, tokens

# Words a pure follow-up may contain besides the slot it names ("And in 2020 then?").
FILLERS = {
    "and", "what", "about", "how", "same", "for", "then", "also", "now", "ok", "okay", "in", "the",
    "of", "at", "with", "please", "question", "instead", "again", "him", "he", "his", "they",
    "them", "their", "season", "year", "race", "gp", "grand", "prix", "driver", "team", "s", "or",
    "one", "that", "this", "too", "as", "well", "do", "did", "does", "was", "is", "a", "an", "on",
    "to", "from", "between", "before", "after", "since", "until", "vs", "versus", "if",
}
METRIC_WORDS = re.compile(r"^(wins?|won|podiums?|points?|poles?|average|avg|finish\w*|starts?|"
                          r"reliab\w*|dnfs?|retire\w*|winner|fastest|lap|stops?|pit|q3|"
                          r"champion\w*|title|races?|drivers?|teams?)$")

CUES = re.compile(r"^\s*(and|what about|how about|same for|same (question )?for|and for|"
                  r"what of|ok and|then|also|now)\b")


def is_followup(message: str, mentions: Mentions, cached_intent: str | None,
                new_label: str | None, oos_rule: bool) -> bool:
    if not cached_intent or cached_intent in ("out_of_scope",) or oos_rule:
        return False
    text = strip_accents(message).lower().strip()
    words = re.findall(r"\w+", text)
    names_slot = bool(mentions.named_slots) or mentions.pronoun_driver
    shaped = bool(CUES.match(text)) or (len(words) <= 6 and names_slot)
    if not shaped or not (names_slot or CUES.match(text)):
        return False
    # leftover words (not the slot itself, not filler, not a metric word) mean it is a DIFFERENT
    # question the graph may not cover ("first name of Leclerc"), not a follow-up.
    slot_words = set()
    for group in (mentions.drivers, mentions.constructors, mentions.circuits):
        for mm in group:
            slot_words |= set(mm.text.split())
    for r in mentions.races:
        slot_words |= set(r.text.split())
    leftover = [w for w in tokens(message) if not w.isdigit() and w not in slot_words
                and w not in FILLERS and not METRIC_WORDS.match(w)]
    if leftover:
        return False
    # Only when the message names NO question of its own. A full new question of the same type
    # ("How many wins did Schumacher get?") is a NEW question: it must not inherit cached context.
    return new_label is None
