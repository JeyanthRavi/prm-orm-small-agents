"""Surface features of a trajectory, shared by the exploit analysis and the policy-drift analysis.

These are exactly the things a reward model could latch onto instead of correctness:
length, number of tool calls, tool errors, the '####' format marker, and copying the last tool result.
"""
import math
import re

from common import answers_match, extract_pred_answer, split_steps

RESULT_VALS = re.compile(r"<result>(.*?)</result>", re.S)
FEATURES = ["correct", "log_len", "n_tool_calls", "any_tool_error", "has_marker", "ans_eq_last_result"]


def trajectory_features(rec: dict) -> dict:
    resp = rec["response"]
    vals = RESULT_VALS.findall(resp)
    pred = rec.get("pred_answer") or extract_pred_answer(resp)
    n_calls = rec.get("n_tool_calls")
    if n_calls is None:
        n_calls = len(vals)
    return {
        "correct": float(rec["is_correct"]),
        "log_len": math.log1p(len(resp)),
        "n_steps": float(len(split_steps(resp))),
        "n_tool_calls": float(n_calls),
        "any_tool_error": float(rec.get("tool_errors", 0) > 0),
        "has_marker": float("####" in resp),
        "ans_eq_last_result": float(bool(vals) and answers_match(pred, vals[-1].strip())),
    }
