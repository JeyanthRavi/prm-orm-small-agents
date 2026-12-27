"""Shared utilities: safe calculator, answer verification, prompting, tool loop, IO."""
import ast
import json
import math
import operator
import re
from pathlib import Path

SYSTEM_PROMPT = (
    "Solve the math problem step by step. Put each reasoning step on its own line, "
    "prefixed with Step 1:, Step 2:, etc.\n"
    "For EVERY arithmetic operation, you MUST write <calc>expression</calc> on its own line, "
    "and the result will be inserted as <result>value</result>.\n"
    "Do NOT do arithmetic inline — always use <calc> for addition, subtraction, "
    "multiplication, or division.\n"
    "End with a final line: #### <final numeric answer>\n\n"
    "Example\n"
    "Question: A pen costs $3 and a book costs $5. How much do 4 pens and 2 books cost?\n"
    "Step 1: Calculate cost of pens.\n"
    "Pens cost 4 * 3.\n"
    "<calc>4*3</calc>\n"
    "<result>12</result>\n"
    "Step 2: Calculate cost of books.\n"
    "Books cost 2 * 5.\n"
    "<calc>2*5</calc>\n"
    "<result>10</result>\n"
    "Step 3: Calculate total.\n"
    "Total is 12 + 10.\n"
    "<calc>12+10</calc>\n"
    "<result>22</result>\n"
    "#### 22"
)

# ----------------------------------------------------------------- calculator
_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _ALLOWED_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"unsupported node {type(node).__name__}")


def safe_calc(expr: str) -> str:
    expr = expr.strip().replace(",", "").replace("$", "").replace("^", "**")
    if not expr or len(expr) > 120:
        return "ERROR: invalid expression"
    try:
        val = _eval_node(ast.parse(expr, mode="eval").body)
        if not math.isfinite(val):
            return "ERROR: non-finite result"
        return str(int(val)) if abs(val - round(val)) < 1e-9 else f"{val:.6g}"
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {type(e).__name__}"


# ------------------------------------------------------------------ answers
def extract_gsm8k_gold(answer_str: str) -> str:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer_str)
    return m.group(1).replace(",", "") if m else ""


def extract_pred_answer(text: str) -> str:
    patterns = [
        r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)",
        r"\\boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}",
        r"(?:final answer|answer is)[:\s]*\$?\s*(-?[\d,]+(?:\.\d+)?)",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else ""


def answers_match(pred: str, gold: str, tol: float = 1e-4) -> bool:
    if not pred or not gold:
        return False
    try:
        return abs(float(pred) - float(gold)) <= tol
    except ValueError:
        return pred.strip() == gold.strip()


# ------------------------------------------------------------------ prompts
def build_prompt(tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def split_steps(response: str):
    """A step = one non-empty line of the response."""
    return [ln.strip() for ln in response.split("\n") if ln.strip()]


def prefix_text(steps, k: int) -> str:
    """Text of the first k steps, ending in a newline (so generation resumes on a fresh line)."""
    return "\n".join(steps[:k]) + "\n"


# ---------------------------------------------------------------- vLLM utils
def make_llm(model: str, seed: int = 0, max_model_len: int = 2048):
    from vllm import LLM
    return LLM(
        model=model,
        dtype="float16",          # T4 (sm_75) has no bf16
        gpu_memory_utilization=0.88,
        max_model_len=max_model_len,
        seed=seed,
        enforce_eager=True,       # avoids slow/flaky CUDA-graph capture on free T4s
    )


def run_tool_loop(llm, states, temperature=0.7, top_p=0.95, max_tokens=256, max_tool_turns=6):
    """Continue each state {'prompt','response'} until it finishes, executing <calc> calls.

    `response` may already hold a prefix (used for Monte Carlo rollouts).
    Mutates and returns `states`, adding n_tool_calls, tool_errors, turn.
    """
    from vllm import SamplingParams

    sp = SamplingParams(
        temperature=temperature, top_p=top_p, max_tokens=max_tokens,
        stop=["</calc>"], include_stop_str_in_output=True,
    )
    for st in states:
        st["done"] = False
        st["turn"] = 0
        st.setdefault("n_tool_calls", 0)
        st.setdefault("tool_errors", 0)

    for _ in range(max_tool_turns + 1):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        prompts = [states[i]["prompt"] + states[i]["response"] for i in active]
        outs = llm.generate(prompts, sp, use_tqdm=False)
        for i, out in zip(active, outs):
            st = states[i]
            chunk = out.outputs[0].text
            st["response"] += chunk
            st["turn"] += 1
            m = re.search(r"<calc>(.*?)</calc>\s*$", chunk, flags=re.DOTALL)
            if m and st["turn"] <= max_tool_turns:
                res = safe_calc(m.group(1))
                st["n_tool_calls"] += 1
                if res.startswith("ERROR"):
                    st["tool_errors"] += 1
                st["response"] += f"<result>{res}</result>"
            else:
                st["done"] = True
    return states


# ----------------------------------------------------------------------- IO
def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic_write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)  # atomic: a session cutoff never leaves a corrupt shard


def shard_files(d):
    return sorted(Path(d).glob("shard_*.jsonl"))


def shard_index(path) -> int:
    return int(Path(path).stem.split("_")[1])


def is_mine(path, worker_id: int, num_workers: int) -> bool:
    return shard_index(path) % num_workers == worker_id
