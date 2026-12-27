#!/usr/bin/env bash
# Usage: ROOT=/kaggle/working/data bash scripts/run_stage.sh <stage>
# Original stages: smoke gen_train label_mc label_judge train gen_eval score analyze all
# v2 stages:       train_controls make_diag score_diag v2
# v3 stages:       exploits gen_policy_pool score_policy_pool build_pairs train_dpo eval_policy v3
# Every stage is resumable: re-running skips finished shards / models / score files.
# SEED=<k> trains/scores an extra seed; outputs get an _s<k> suffix (seed 0 keeps the old names).
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT="${ROOT:-/kaggle/working/data}"
RESULTS="${RESULTS:-$ROOT/../results}"
POLICY="${POLICY:-Qwen/Qwen2.5-0.5B-Instruct}"
JUDGE="${JUDGE:-Qwen/Qwen2.5-1.5B-Instruct}"
TRAIN_N="${TRAIN_N:-1000}"
EVAL_N="${EVAL_N:-300}"
EVAL_SAMPLES="${EVAL_SAMPLES:-64}"
MC_M="${MC_M:-4}"
SEED="${SEED:-0}"
# v3: policy optimization (DPO against each proxy RM)
PDIR="${PDIR:-policy}"                      # use PDIR=policy_smoke for a throw-away smoke run
POLICY_START="${POLICY_START:-1000}"       # fresh train problems, disjoint from RM training (0-999)
POLICY_PROMPTS="${POLICY_PROMPTS:-1000}"
POLICY_SAMPLES="${POLICY_SAMPLES:-8}"      # samples per prompt used to build pairs
PEVAL_PROBLEMS="${PEVAL_PROBLEMS:-300}"    # held-out test problems per policy evaluation
PEVAL_SAMPLES="${PEVAL_SAMPLES:-8}"
N_CKPTS="${N_CKPTS:-5}"
DPO_EPOCHS="${DPO_EPOCHS:-4}"
DPO_LR="${DPO_LR:-1e-4}"
DPO_BETA="${DPO_BETA:-0.1}"
DPO_MICRO_BS="${DPO_MICRO_BS:-2}"          # lower to 1 (and raise DPO_ACCUM to 8) if CUDA OOM
DPO_ACCUM="${DPO_ACCUM:-4}"
OPT_RMS="${OPT_RMS:-gold outcome process_mc process_outlabel}"   # add 'random' for a no-signal control
SFX=""; [ "$SEED" != "0" ] && SFX="_s$SEED"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

NGPU=$(python -c "import torch; print(max(torch.cuda.device_count(),1))" 2>/dev/null || echo 1)
echo "GPUs: $NGPU | ROOT=$ROOT | SEED=$SEED"

# par <script> <args...> : one worker per GPU, shards partitioned by shard_id % NGPU
par() {
  local pids=()
  for ((i = 0; i < NGPU; i++)); do
    CUDA_VISIBLE_DEVICES=$i python "$@" --worker_id "$i" --num_workers "$NGPU" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
}

train_one() {  # gpu mode label_key data_dir out_dir [extra args...]
  CUDA_VISIBLE_DEVICES=$1 python src/train_rm.py --mode "$2" --label_key "$3" \
    --data_dir "$4" --out_dir "$5" --model "$POLICY" --seed "$SEED" "${@:6}"
}
score_one() {  # gpu mode rm_dir out [data_dir]
  CUDA_VISIBLE_DEVICES=$1 python src/score_pool.py --mode "$2" --rm_dir "$3" \
    --data_dir "${5:-$ROOT/eval/traj}" --out "$4" --model "$POLICY"
}

# score_names <out_subdir> <data_dir> <rm names...> : round-robin over GPUs, skips missing RMs
score_names() {
  local sub="$1" data="$2"; shift 2
  mkdir -p "$ROOT/$sub"
  local i=0 pids=() nm mode
  for nm in "$@"; do
    [ -d "$ROOT/rm/$nm$SFX" ] || { echo "skip $nm$SFX (no trained RM)"; continue; }
    mode=process; [ "$nm" = outcome ] && mode=outcome
    score_one $((i % NGPU)) "$mode" "$ROOT/rm/$nm$SFX" "$ROOT/$sub/$nm$SFX.jsonl" "$data" &
    pids+=($!)
    i=$((i + 1))
    if [ $((i % NGPU)) -eq 0 ]; then
      for p in "${pids[@]}"; do wait "$p"; done
      pids=()
    fi
  done
  for p in "${pids[@]:-}"; do [ -n "$p" ] && wait "$p"; done
  return 0
}
ALL_RMS=(outcome process_mc process_judge process_outlabel process_mc_matched)

# run_jobs <cmd...> : each arg is a shell command string; NGPU jobs at a time, job i gets GPU i % NGPU
run_jobs() {
  local i=0 pids=() cmd p
  for cmd in "$@"; do
    ( export CUDA_VISIBLE_DEVICES=$((i % NGPU)); eval "$cmd" ) &
    pids+=($!)
    i=$((i + 1))
    if [ $((i % NGPU)) -eq 0 ]; then
      for p in "${pids[@]}"; do wait "$p"; done
      pids=()
    fi
  done
  for p in "${pids[@]:-}"; do [ -n "$p" ] && wait "$p"; done
  return 0
}

# eval_ckpt <run> <ckpt> : sample from a policy, estimate KL, score with its RM. Fully resumable.
#   run = base | gold | random | outcome | process_mc | process_outlabel
eval_ckpt() {
  local run="$1" ck="$2" name d adapter nm mode rms
  name="$run"; [ "$run" != base ] && name="$run$SFX"
  d="$ROOT/$PDIR/evals/${name}__${ck}"
  mkdir -p "$d" "$ROOT/tmp"
  adapter="$ROOT/$PDIR/dpo/$name/$ck"; [ "$run" = base ] && adapter=none
  python src/eval_policy.py --base_model "$POLICY" --adapter "$adapter" --out_dir "$d/traj" \
    --n_problems "$PEVAL_PROBLEMS" --n_samples "$PEVAL_SAMPLES" --tmp_dir "$ROOT/tmp/${name}__${ck}"
  [ -f "$d/kl.json" ] || python src/kl_estimate.py --base_model "$POLICY" --adapter "$adapter" \
    --traj_dir "$d/traj" --out "$d/kl.json"
  rms="$run"; [ "$run" = base ] && rms="outcome process_mc process_outlabel"
  for nm in $rms; do
    case "$nm" in outcome|process_mc|process_outlabel) ;; *) continue ;; esac
    [ -d "$ROOT/rm/$nm$SFX" ] || continue
    [ -f "$d/scores_$nm$SFX.jsonl" ] && continue
    mode=process; [ "$nm" = outcome ] && mode=outcome
    python src/score_pool.py --mode "$mode" --rm_dir "$ROOT/rm/$nm$SFX" --data_dir "$d/traj" \
      --out "$d/scores_$nm$SFX.jsonl" --model "$POLICY"
  done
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
    train_one 0 outcome mc "$ROOT/train/mc" "$ROOT/rm/outcome$SFX" &
    local p1=$!
    train_one 1 process mc "$ROOT/train/mc" "$ROOT/rm/process_mc$SFX" &
    local p2=$!
    wait "$p1"; wait "$p2"
  else
    train_one 0 outcome mc "$ROOT/train/mc" "$ROOT/rm/outcome$SFX"
    train_one 0 process mc "$ROOT/train/mc" "$ROOT/rm/process_mc$SFX"
  fi
  train_one 0 process judge "$ROOT/train/judge" "$ROOT/rm/process_judge$SFX"
}
# v2: the two controls that decompose the process-RM gain
#   process_outlabel   : same prefix inputs as process_mc, but every prefix labelled with the FINAL outcome
#   process_mc_matched : MC labels, but randomly subsampled to the outcome RM's number of sequences
stage_train_controls() {
  local n_out
  n_out=$(python -c "import json;print(json.load(open('$ROOT/rm/outcome/train_log.json'))['n_train'])")
  echo "outcome RM used $n_out training sequences -> matched control uses the same number"
  if [ "$NGPU" -ge 2 ]; then
    train_one 0 process outcome "$ROOT/train/mc" "$ROOT/rm/process_outlabel$SFX" &
    local p1=$!
    train_one 1 process mc "$ROOT/train/mc" "$ROOT/rm/process_mc_matched$SFX" --max_seqs "$n_out" &
    local p2=$!
    wait "$p1"; wait "$p2"
  else
    train_one 0 process outcome "$ROOT/train/mc" "$ROOT/rm/process_outlabel$SFX"
    train_one 0 process mc "$ROOT/train/mc" "$ROOT/rm/process_mc_matched$SFX" --max_seqs "$n_out"
  fi
}
stage_gen_eval() {
  par src/generate_trajectories.py --model "$POLICY" --split test --start 0 \
    --num_problems "$EVAL_N" --n_samples "$EVAL_SAMPLES" --shard_size 10 \
    --out_dir "$ROOT/eval/traj"
}
stage_score()      { score_names eval/scores "$ROOT/eval/traj" "${ALL_RMS[@]}"; }
stage_make_diag()  {
  python src/make_corruptions.py --eval_dir "$ROOT/eval/traj" --out_dir "$ROOT/diag/traj"
}
stage_score_diag() { score_names diag/scores "$ROOT/diag/traj" "${ALL_RMS[@]}"; }
# ---------------------------------------------------------------- v3 stages
stage_exploits() {   # CPU only: what do the RMs reward besides correctness?
  mkdir -p "$RESULTS"
  local specs=() f nm
  for f in "$ROOT"/eval/scores/*.jsonl; do nm=$(basename "$f" .jsonl); specs+=("$nm=$f"); done
  python src/analyze_exploits.py --traj_dir "$ROOT/eval/traj" --out_dir "$RESULTS" --scores "${specs[@]}"
}
stage_gen_policy_pool() {
  par src/generate_trajectories.py --model "$POLICY" --split train --start "$POLICY_START" \
    --num_problems "$POLICY_PROMPTS" --n_samples "$POLICY_SAMPLES" --shard_size 25 \
    --out_dir "$ROOT/$PDIR/pool_traj"
}
stage_score_policy_pool() {
  score_names "$PDIR/pool_scores" "$ROOT/$PDIR/pool_traj" outcome process_mc process_outlabel
}
stage_build_pairs() {
  mkdir -p "$ROOT/$PDIR/pairs"
  local nm
  for nm in $OPT_RMS; do
    python src/build_pairs.py --pool_dir "$ROOT/$PDIR/pool_traj" --name "$nm" \
      --score_file "$ROOT/$PDIR/pool_scores/$nm$SFX.jsonl" \
      --out "$ROOT/$PDIR/pairs/$nm$SFX.jsonl" --seed "$SEED"
  done
}
stage_train_dpo() {
  local jobs=() nm
  for nm in $OPT_RMS; do
    jobs+=("python src/train_dpo.py --pairs '$ROOT/$PDIR/pairs/$nm$SFX.jsonl' --out_dir '$ROOT/$PDIR/dpo/$nm$SFX' --model '$POLICY' --beta $DPO_BETA --lr $DPO_LR --epochs $DPO_EPOCHS --micro_bs $DPO_MICRO_BS --accum $DPO_ACCUM --n_ckpts $N_CKPTS --seed $SEED")
  done
  run_jobs "${jobs[@]}"
}
stage_eval_policy() {
  run_jobs "eval_ckpt base ckpt_0000"
  local jobs=() nm ck cks
  for nm in $OPT_RMS; do
    cks=$(python -c "import json,sys;print(' '.join(c['name'] for c in json.load(open(sys.argv[1]))))" \
          "$ROOT/$PDIR/dpo/$nm$SFX/ckpts.json")
    for ck in $cks; do jobs+=("eval_ckpt $nm $ck"); done
  done
  run_jobs "${jobs[@]}"
}

stage_analyze() {
  mkdir -p "$RESULTS"
  local specs=() f nm
  for f in "$ROOT"/eval/scores/*.jsonl; do
    nm=$(basename "$f" .jsonl); specs+=("$nm=$f")
  done
  python src/analyze_bon.py --out_dir "$RESULTS" --scores "${specs[@]}"
  specs=()
  for f in "$ROOT"/diag/scores/*.jsonl; do
    [ -e "$f" ] || continue
    nm=$(basename "$f" .jsonl); specs+=("$nm=$f")
  done
  if [ "${#specs[@]}" -gt 0 ]; then
    python src/analyze_diag.py --out_dir "$RESULTS" --scores "${specs[@]}" \
      --bon_csv "$RESULTS/bon_results.csv"
  fi
  stage_exploits
  if [ -d "$ROOT/$PDIR/evals" ]; then
    python src/analyze_policy.py --evals_dir "$ROOT/$PDIR/evals" --out_dir "$RESULTS" \
      --bon_csv "$RESULTS/bon_results.csv"
  fi
  for d in "$ROOT"/rm/*/; do
    nm=$(basename "$d")
    cp "$d/train_log.json" "$RESULTS/train_log_$nm.json" 2>/dev/null || true
  done
  echo "results in $RESULTS"
}

case "${1:-}" in
  smoke) stage_smoke ;;
  gen_train) stage_gen_train ;;
  label_mc) stage_label_mc ;;
  label_judge) stage_label_judge ;;
  train) stage_train ;;
  train_controls) stage_train_controls ;;
  gen_eval) stage_gen_eval ;;
  score) stage_score ;;
  make_diag) stage_make_diag ;;
  score_diag) stage_score_diag ;;
  analyze) stage_analyze ;;
  exploits) stage_exploits ;;
  gen_policy_pool) stage_gen_policy_pool ;;
  score_policy_pool) stage_score_policy_pool ;;
  build_pairs) stage_build_pairs ;;
  train_dpo) stage_train_dpo ;;
  eval_policy) stage_eval_policy ;;
  v3) stage_gen_policy_pool; stage_score_policy_pool; stage_build_pairs; stage_train_dpo
      stage_eval_policy; stage_analyze ;;
  v2) stage_train_controls; stage_score; stage_make_diag; stage_score_diag; stage_analyze ;;
  all) stage_gen_train; stage_label_mc; stage_label_judge; stage_train
       stage_train_controls; stage_gen_eval; stage_score; stage_make_diag
       stage_score_diag; stage_gen_policy_pool; stage_score_policy_pool; stage_build_pairs
       stage_train_dpo; stage_eval_policy; stage_analyze ;;
  *) echo "usage: $0 {smoke|gen_train|label_mc|label_judge|train|train_controls|gen_eval|score|make_diag|score_diag|analyze|v2|exploits|gen_policy_pool|score_policy_pool|build_pairs|train_dpo|eval_policy|v3|all}"; exit 1 ;;
esac
