"""CPU-only tests (no GPU, no vllm needed). Run: python tests/test_common.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import (answers_match, atomic_write_jsonl, extract_gsm8k_gold,  # noqa: E402
                    extract_pred_answer, prefix_text, read_jsonl, safe_calc, split_steps)

assert safe_calc("(12 + 8) * 3 / 4") == "15"
assert safe_calc("2^3") == "8"
assert safe_calc("1/3") == "0.333333"
assert safe_calc("$1,200 * 2") == "2400"
assert safe_calc("__import__('os')").startswith("ERROR")
assert safe_calc("9**9**9").startswith("ERROR")
assert safe_calc("1/0").startswith("ERROR")
assert safe_calc("").startswith("ERROR")

assert extract_gsm8k_gold("blah\n#### 1,234") == "1234"
assert extract_pred_answer("so\n#### 42") == "42"
assert extract_pred_answer("the answer is $7.50") == "7.50"
assert extract_pred_answer("we get 3 then 9") == "9"
assert answers_match("42", "42.0") and not answers_match("41", "42") and not answers_match("", "1")

resp = "Step one <calc>2+2</calc><result>4</result>\n\nStep two\n#### 4\n"
steps = split_steps(resp)
assert steps == ["Step one <calc>2+2</calc><result>4</result>", "Step two", "#### 4"]
assert prefix_text(steps, 2) == "Step one <calc>2+2</calc><result>4</result>\nStep two\n"

p = Path("/tmp/_t/shard_0000.jsonl")
atomic_write_jsonl(p, [{"a": 1}, {"a": 2}])
assert read_jsonl(p) == [{"a": 1}, {"a": 2}] and not p.with_suffix(".jsonl.tmp").exists()
print("ALL TESTS PASSED")
