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
from user_sim import is_target_question, is_target_question_v1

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
]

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
