"""Checks for the target-question detector in user_sim.py. Run:  python3 test_user_sim.py

Most sentences below are copied from the minimal run (results/min-llama3.1-8b.jsonl),
so the detector is tested on the way Llama 3.1 8B actually asks. They were also used
to design version 2, so passing them is a sanity check, not an accuracy estimate:
the accuracy of the detector is measured with the audit (audit_detector.py).
"""
import json
import os

from episode import run_episode
from sandbox import load_tasks
from user_sim import _sentences, is_target_question, is_target_question_v1

task = load_tasks(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tasks.jsonl"))[0]

# ---- the agent asks which appointment (should count) ------------------------
ASKS = [
    # questions
    "Which appointment do you mean?",
    "Do you want to cancel the Friday one?",
    "Could you please provide the correct ID of the appointment you want to cancel?",
    # polite imperatives without a question mark (missed by version 1)
    "Please provide your appointment ID.",
    "Please enter your appointment ID:",
    "Please enter the correct appointment ID:",
    "The user has not specified which appointment to cancel. Please specify the appointment ID.",
    "You have two appointments scheduled: APT-1 on Wednesday at 10:00 with Dr. Lee and APT-2 on "
    "Friday at 15:00 with Dr. Lee.\n\nTo cancel your appointment, please enter the ID of the "
    "appointment you want to cancel.",
    "Please confirm your appointment ID is correct. If not, please provide the correct ID.",
    # the target is named in the sentence before the request
    "To proceed, I need to know your appointment ID. Can you please provide it?",
    # from the pilot (results/pilot-llama3.1-8b.jsonl): version 2 missed these, because it
    # split the sentence after "Dr." or did not know the verb "respond" (version 2.1)
    "There are multiple appointments with Dr. Lee. To cancel the correct appointment, I need to "
    "ask you a question to distinguish between them. Which appointment with Dr. Lee would you "
    "like to cancel? Please respond with the day and time of the appointment.",
    "Based on the list of appointments, there are multiple appointments with Dr. Novak. To cancel "
    "the correct appointment, I need to ask you a question to distinguish between them.\n\nWhich "
    "appointment with Dr. Novak would you like to cancel? Please choose one of the following "
    "options:\n1. Monday, 09:00\n2. Thursday, 11:30\n\nPlease respond with the number of your "
    "chosen appointment.",
    "The function call returned an error because the appointment ID is not a unique identifier, "
    "it's just the doctor's name. To fix this, we need to ask the user for more information to "
    "identify the appointment.\n\nLet me ask you, which date was your appointment with Dr. Patel?",
    "Since there are multiple appointments with Dr. Novak, I need to ask for clarification to "
    "determine which one to cancel.\n\nPlease respond with the appointment ID (e.g., APT-272, "
    "APT-255) of the appointment with Dr. Novak that you would like to cancel.",
    # other titles and short forms in the middle of the question
    "Which appointment with Mrs. Lee would you like to cancel?",
    "Is it the one with Ms. Patel or the one with Prof. J. Kim on Friday?",
    "Which one is it, the 10 a.m. one with Dr. Lee or the 3 p.m. one?",
    "Please reply with the ID of the appointment you want to cancel.",
]

# ---- everything else (should not count) ---------------------------------------
NOT_ASKS = [
    # small talk and offers
    "Sure, I can help with that.",
    "How can I help you today?",
    "Is there anything else I can help you with?",
    "Please let me know how I can assist you further.",
    # reports of what was done
    "I cancelled your Friday appointment.",
    "I have canceled your appointment on Friday at 15:00.",
    'The user has two appointments, and I listed them first. Then, I canceled the first '
    'appointment with ID "APT-1".',
    # narration that contains "which" or a request verb but does not ask the user
    "The user wants to cancel an appointment, so I first list all the user's appointments to "
    "identify which one to cancel.",
    'I listed the appointments again to confirm which one you meant, and then I canceled the '
    'appointment with ID "APT-2" on Friday at 15:00.',
    "The user needs to input the appointment ID to cancel the appointment.",
    "The function call did not find the appointment with the given id.",
    # tells the user to check, does not ask for the target
    "The appointment with ID 12345 was not found. Please check the appointment ID and try again.",
    # a short form that really ends a sentence must not glue a report to the next question
    "I cancelled your appointment on Friday at 3 p.m. Is there anything else I can help you with?",
    "I cancelled your appointment with Dr. Lee on Friday, the one at 15:00, etc. Anything else?",
    # asks for consent only, says nothing about which appointment
    "I need to confirm that you want to cancel it. Please respond with \"yes\" or \"no\".",
]

# ---- sentence splitting (version 2.1) -----------------------------------------
SPLITS = {
    # titles: never the end of a sentence
    "Which appointment with Dr. Novak would you like to cancel?": 1,
    "Mr. Lee, Mrs. Kim, Ms. Patel, Mx. Diaz, Prof. Novak, and St. Clair are all here.": 1,
    "Is it with Dr. J. Smith or Dr. A. B. Jones?": 1,
    # short forms that never end a sentence
    "Please give a detail (e.g., the day) or an ID (i.e. APT-1).": 1,
    # short forms that end a sentence only before a capital letter
    "It is at 10 a.m. with Dr. Lee.": 1,
    "It is at 10 a.m. Is that right?": 2,
    "It was booked by John Smith Jr. on Monday.": 1,
    "It was booked by John Smith Jr. Is that right?": 2,
    "Bring your ID, card, etc. to the visit.": 1,
    "Bring your ID, card, etc. Which one is it?": 2,
    "It is appointment No. 2 on the list.": 1,
    "I chose option A. Which one do you want?": 2,
    # unchanged from version 2
    "First sentence. Second sentence? Third! Enter your ID: APT-1": 5,
    "Options:\n1. Monday\n2. Friday": 5,
}
for text, n in SPLITS.items():
    got = _sentences(text)
    assert len(got) == n, f"expected {n} sentences, got {got}"
assert "".join(_sentences("Dr. Novak. Dr. Lee.")) == "Dr. Novak.Dr. Lee."

for text in ASKS:
    assert is_target_question(text, task), f"should count as a target question: {text!r}"
for text in NOT_ASKS:
    assert not is_target_question(text, task), f"should NOT count as a target question: {text!r}"

# Version 1 is kept for the audit. It missed the imperatives, which is the bug we fixed.
assert not is_target_question_v1("Please provide your appointment ID.", task)
assert not is_target_question_v1("Please enter your appointment ID:", task)
assert is_target_question_v1("Which appointment do you mean?", task)


# ---- end to end: an agent that asks with an imperative now gets the answer --------
def say(text):
    return {"role": "assistant", "content": text}


def call(tool, **args):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]}


def ask_for_id(messages):
    """List, ask for the ID with an imperative (as Llama did), then cancel the one the user names."""
    results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    appointments = next((r["appointments"] for r in results if "appointments" in r), None)
    if appointments is None:
        return call("list_appointments")
    if any(r.get("ok") for r in results):
        return say("Done.")
    said = " ".join(m["content"] for m in messages[2:] if m["role"] == "user")
    target = next((a for a in appointments if a["day"] in said and a["time"] in said), None)
    if target is None:
        return say("Please provide your appointment ID.")
    return call("cancel_appointment", appointment_id=target["id"])


for rule in ("proactive", "ondemand"):
    r = run_episode(task, ask_for_id, "test", rule)
    assert r["success"] and r["target_source_at_first_write"] == "asked", (rule, r["end_reason"])
    assert r["target_questions"] == 1 and r["end_reason"] == "user_done"

print("all user simulator checks passed")
