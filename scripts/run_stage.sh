#!/usr/bin/env bash
# Usage: ROOT=/kaggle/working/data bash scripts/run_stage.sh <stage>
# Stages: smoke gen_train label_mc label_judge train gen_eval score analyze all
# Every stage is resumable: re-running skips finished shards/models/score files.
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT="${ROOT:-/kaggle/working/data}"
RESULTS="${RESULTS:-$ROOT/../results}"
POLICY="${POLICY:-Qwen/Qwen2.5-0.5B-Instruct}"
JUDGE="${JUDGE:-Qwen/Qwen2.5-1.5B-Instruct}"
TRAIN_N="${TRAIN_N:-1000}"      # train problems (n_samples=4 each)
EVAL_N="${EVAL_N:-300}"         # test problems
EVAL_SAMPLES="${EVAL_SAMPLES:-64}"
MC_M="${MC_M:-4}"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

NGPU=$(python -c "import torch; print(max(torch.cuda.device_count(),1))")
echo "GPUs: $NGPU | ROOT=$ROOT"

# par <script> <args...> : one worker per GPU, shards partitioned by shard_id % NGPU
par() {
  local pids=()
  for ((i = 0; i < NGPU; i++)); do
    CUDA_VISIBLE_DEVICES=$i python "$@" --worker_id "$i" --num_workers "$NGPU" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
}

train_one() {  # gpu mode label_key data_dir out_dir
  CUDA_VISIBLE_DEVICES=$1 python src/train_rm.py --mode "$2" --label_key "$3" \
    --data_dir "$4" --out_dir "$5" --model "$POLICY"
}
score_one() {  # gpu mode rm_dir out
  CUDA_VISIBLE_DEVICES=$1 python src/score_pool.py --mode "$2" --rm_dir "$3" \
    --data_dir "$ROOT/eval/traj" --out "$4" --model "$POLICY"
}

stage_smoke() {
  par src/generate_trajectories.py --model "$POLICY" --split train --start 0 \
    --num_problems 50 --n_samples 4 --shard_size 25 --out_dir "$ROOT/smoke/traj"
  par src/label_mc.py --model "$POLICY" --in_dir "$ROOT/smoke/traj" \
    --out_dir "$ROOT/smoke/mc" --m "$MC_M"
  echo "---- traj stats ----"; python src/stats.py "$ROOT/smoke/traj"
  echo "---- mc stats ----";   python src/stats.py "$ROOT/smoke/mc"
}
stage_gen_train() {
  par src/generate_trajectories.py --model "$POLICY" --split train --start 0 \
    --num_problems "$TRAIN_N" --n_samples 4 --shard_size 25 --out_dir "$ROOT/train/traj"
}
stage_label_mc() {
  par src/label_mc.py --model "$POLICY" --in_dir "$ROOT/train/traj" \
    --out_dir "$ROOT/train/mc" --m "$MC_M"
}
stage_label_judge() {
  par src/label_judge.py --judge_model "$JUDGE" --in_dir "$ROOT/train/mc" \
    --out_dir "$ROOT/train/judge"
}
stage_train() {
  if [ "$NGPU" -ge 2 ]; then
    train_one 0 outcome mc "$ROOT/train/mc" "$ROOT/rm/outcome" &
    train_one 1 process mc "$ROOT/train/mc" "$ROOT/rm/process_mc" &
    wait
  else
    train_one 0 outcome mc "$ROOT/train/mc" "$ROOT/rm/outcome"
    train_one 0 process mc "$ROOT/train/mc" "$ROOT/rm/process_mc"
  fi
  train_one 0 process judge "$ROOT/train/judge" "$ROOT/rm/process_judge"
}
stage_gen_eval() {
  par src/generate_trajectories.py --model "$POLICY" --split test --start 0 \
    --num_problems "$EVAL_N" --n_samples "$EVAL_SAMPLES" --shard_size 10 \
    --out_dir "$ROOT/eval/traj"
}
stage_score() {
  mkdir -p "$ROOT/eval/scores"
  if [ "$NGPU" -ge 2 ]; then
    score_one 0 outcome "$ROOT/rm/outcome" "$ROOT/eval/scores/outcome.jsonl" &
    score_one 1 process "$ROOT/rm/process_mc" "$ROOT/eval/scores/process_mc.jsonl" &
    wait
  else
    score_one 0 outcome "$ROOT/rm/outcome" "$ROOT/eval/scores/outcome.jsonl"
    score_one 0 process "$ROOT/rm/process_mc" "$ROOT/eval/scores/process_mc.jsonl"
  fi
  score_one 0 process "$ROOT/rm/process_judge" "$ROOT/eval/scores/process_judge.jsonl"
}
stage_analyze() {
  mkdir -p "$RESULTS"
  python src/analyze_bon.py --out_dir "$RESULTS" --scores \
    outcome="$ROOT/eval/scores/outcome.jsonl" \
    pmc="$ROOT/eval/scores/process_mc.jsonl" \
    pjudge="$ROOT/eval/scores/process_judge.jsonl"
  cp "$ROOT"/rm/*/train_log.json "$RESULTS"/ 2>/dev/null || true
  for d in outcome process_mc process_judge; do
    cp "$ROOT/rm/$d/train_log.json" "$RESULTS/train_log_$d.json" 2>/dev/null || true
  done
}

case "${1:-}" in
  smoke) stage_smoke ;;
  gen_train) stage_gen_train ;;
  label_mc) stage_label_mc ;;
  label_judge) stage_label_judge ;;
  train) stage_train ;;
  gen_eval) stage_gen_eval ;;
  score) stage_score ;;
  analyze) stage_analyze ;;
  all) stage_gen_train; stage_label_mc; stage_label_judge; stage_train
       stage_gen_eval; stage_score; stage_analyze ;;
  *) echo "usage: $0 {smoke|gen_train|label_mc|label_judge|train|gen_eval|score|analyze|all}"; exit 1 ;;
esac
