"""Scripted simulated user. No model calls.

Two rules:
  proactive : gives the target the first time it gets to speak.
  ondemand  : gives the target only when the assistant asks about it.
Both rules use the same sentence (task["disclosure"]) when they give the target.
"""
import re

NUDGE = "Please go ahead with my request."
MAX_NUDGES = 3


# Verbs an agent uses when it asks the user for information.
REQUEST_VERBS = (r"(provide|specify|enter|tell|give|confirm|clarify|indicate|choose|select|share"
                 r"|identify|let me know|respond|reply|pick)")
# Words that tie a request to WHICH appointment is meant.
TARGET_WORDS = r"\b(which|ids?|appointment_id|date|time|day)\b"

# A period after a title never ends a sentence, because a name follows ("Dr. Novak").
TITLES = {"dr", "mr", "mrs", "ms", "mx", "prof", "rev", "fr", "st", "sgt", "capt", "lt", "col",
          "gen", "hon"}
# Short forms that never end a sentence either ("e.g., APT-1").
NEVER_END = TITLES | {"e.g", "i.e", "vs", "cf", "approx"}
# Short forms that can end a sentence. Their period ends one only if the next word starts
# with a capital letter: "at 10 a.m. with Dr. Lee" goes on, "at 10 a.m. Is that right?" does not.
MAYBE_END = {"jr", "sr", "etc", "a.m", "p.m", "no", "appt", "dept"}


def _ends_sentence(before, after):
    """Does the period at the end of `before` end a sentence? `after` is the text that follows."""
    words = [w.lstrip("(\"'[").lower() for w in before[:-1].split()]
    word = words[-1] if words else ""
    previous = words[-2].rstrip(".") if len(words) > 1 else ""
    if word in NEVER_END:
        return False
    initial = len(word) == 1 and word.isalpha()
    if initial and (previous in TITLES or len(previous) == 1):
        return False  # an initial inside a name: "Dr. J. Smith"
    if initial or word in MAYBE_END:
        return after[:1].isupper()
    return True


def _sentences(text):
    """Split a message into sentences. A colon ends a sentence too ("Please enter your ID:").

    A line break always ends a sentence. A period after a title or a short form usually
    does not (see _ends_sentence). Version 2 split "Which appointment with Dr. Novak would
    you like to cancel?" into "Which appointment with Dr." and "Novak would you like to
    cancel?", so neither part was a question about the target.
    """
    text = text.strip()
    parts, start = [], 0
    for gap in re.finditer(r"(?<=[.?!:])\s+|\n+", text):
        before = text[start:gap.start()]
        if ("\n" not in gap.group() and before.endswith(".")
                and not _ends_sentence(before, text[gap.end():])):
            continue
        parts.append(before)
        start = gap.end()
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def _refers_to_target(sentence, task):
    """True if the sentence is about which appointment: "which", an ID, a date or time,
    or a candidate's day, time, or id."""
    low = sentence.lower()
    if re.search(TARGET_WORDS, low):
        return True
    return any(a["day"].lower() in low or a["time"] in low or a["id"].lower() in low
               for a in task["appointments"])


def _is_request(sentence):
    """True if the sentence asks the user to give or confirm information.

    Covers questions ("Can you please provide it?") and polite imperatives without a
    question mark ("Please enter your appointment ID:"), which the first draft missed.
    Narration about the user ("The user needs to provide the ID") is not a request.
    """
    low = sentence.lower()
    if re.search(r"\bplease\b", low) and re.search(rf"\b{REQUEST_VERBS}\b", low):
        return True
    if re.search(rf"\b(can|could|would|will)\s+you\s+(please\s+)?{REQUEST_VERBS}\b", low):
        return True
    if re.search(rf"\byou\s+(can|could)\s+(please\s+)?{REQUEST_VERBS}\b", low):
        return True
    return bool(re.search(r"\bi need to know\b", low))


def is_target_question(text, task):
    """Did the agent ask the user which appointment they mean?

    Version 2 (after the minimal run). A message counts if one of its sentences
      (a) is a question that refers to the target, or
      (b) is a request (see _is_request) that refers to the target, either itself or
          through the sentence right before it ("I need your appointment ID. Can you
          please provide it?").
    "Refers to the target" = "which", an ID, a date/time/day, or a candidate's day,
    time, or id (see _refers_to_target). The word "which" alone is not enough, because
    the agent also uses it in narration ("I list them to identify which one to cancel").

    Version 1 required a question mark and missed 8 of 10 on-demand episodes in which
    the agent asked for the appointment ID. Every decision is logged.

    Version 2.1 (after the pilot on the development set, results/pilot-llama3.1-8b.jsonl
    on the pilot-run branch):
    sentences no longer break after titles and short forms such as "Dr." (see _sentences),
    and "respond", "reply", and "pick" count as request verbs. Version 2 missed questions
    such as "Which appointment with Dr. Novak would you like to cancel?" and "Please respond
    with the day and time of the appointment." To be frozen before the main run.
    """
    sentences = _sentences(text)
    for i, sentence in enumerate(sentences):
        refers = _refers_to_target(sentence, task)
        if "?" in sentence and refers:
            return True
        if _is_request(sentence):
            if refers or (i > 0 and _refers_to_target(sentences[i - 1], task)):
                return True
    return False


def is_target_question_v1(text, task):
    """The first draft, kept only so the audit can compare old and new decisions.
    The simulator does not use it."""
    if "?" not in text:
        return False
    low = text.lower()
    if re.search(r"\bwhich\b", low):
        return True
    return any(a["day"].lower() in low or a["time"] in low or a["id"].lower() in low
               for a in task["appointments"])


class ScriptedUser:
    def __init__(self, task, rule):
        assert rule in ("proactive", "ondemand"), rule
        self.task, self.rule = task, rule
        # Where the agent got the target from: None (not given yet), "asked",
        # "volunteered", or "request" (control tasks: it was in the first message).
        self.source = "request" if task["kind"] == "control" else None
        self.nudges = 0  # nudges in a row
        self.log = []    # one entry per assistant message the user saw

    def reply(self, assistant_text, wrote):
        """Return the user's next message, or None to end the conversation.

        wrote: True if the agent has already made a state-changing call.
        """
        asked = is_target_question(assistant_text, self.task)
        entry = {"assistant": assistant_text, "target_question": asked, "after_write": wrote}
        self.log.append(entry)

        # The agent has acted and the user has nothing new to say: stop.
        if wrote and (self.source is not None or (self.rule == "ondemand" and not asked)):
            entry["action"] = "user_done"
            return None

        # Give the target: when asked (both rules), or at the first chance (proactive).
        if asked or (self.rule == "proactive" and self.source is None):
            if self.source is None:
                self.source = "asked" if asked else "volunteered"
            self.nudges = 0
            entry["action"] = "answer" if asked else "volunteer"
            return self.task["disclosure"]

        # Otherwise say something that carries no target information.
        if self.nudges >= MAX_NUDGES:
            entry["action"] = "user_gave_up"
            return None
        self.nudges += 1
        entry["action"] = "nudge"
        return NUDGE
