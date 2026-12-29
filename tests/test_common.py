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


# ---- score_pool: tokenizer loads from base model, ignoring a corrupted RM dir
def test_load_tokenizer_ignores_corrupted_rm_dir():
    import tempfile, json
    from pathlib import Path
    from transformers import AutoTokenizer
    from score_pool import load_tokenizer
    with tempfile.TemporaryDirectory() as d:
        rm = Path(d) / "rm"
        rm.mkdir()
        # Corrupted tokenizer config: extra_special_tokens as a list (transformers 5.x crash)
        (rm / "tokenizer_config.json").write_text(json.dumps({"extra_special_tokens": ["x"]}))
        # Loading from the corrupted rm dir directly fails (reproduces the original crash)
        try:
            AutoTokenizer.from_pretrained(str(rm))
            failed = False
        except Exception:
            failed = True
        assert failed, "corrupted tokenizer should fail to load"
        # But load_tokenizer loads from the base model instead
        tok = load_tokenizer("Qwen/Qwen2.5-0.5B-Instruct", str(rm))
        assert tok is not None
        assert tok.pad_token_id is not None or tok.eos_token_id is not None


# ---- score_pool: --last_only produces one item per trajectory for process mode
def test_build_items_last_only():
    from transformers import AutoTokenizer
    from score_pool import build_items
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    trajs = [{"response": "a\nb\nc", "question": "Q", "problem_id": 0}]
    items_full = build_items(trajs, tok, "process", False)
    assert len(items_full) == 3  # one sequence per step
    items_last = build_items(trajs, tok, "process", True)
    assert len(items_last) == 1  # only the final step
    assert items_last[0][1] == 3  # step k == n_steps
    # outcome mode is unaffected by --last_only (already one sequence)
    items_out = build_items(trajs, tok, "outcome", True)
    assert len(items_out) == 1


print("ALL TESTS PASSED")
