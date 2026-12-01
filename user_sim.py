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
                 r"|identify|let me know)")
# Words that tie a request to WHICH appointment is meant.
TARGET_WORDS = r"\b(which|ids?|appointment_id|date|time|day)\b"


def _sentences(text):
    """Split a message into sentences. A colon ends a sentence too ("Please enter your ID:")."""
    parts = re.split(r"(?<=[.?!:])\s+|\n+", text.strip())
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
    the agent asked for the appointment ID. To be checked on the development set and
    then frozen. Every decision is logged.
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
