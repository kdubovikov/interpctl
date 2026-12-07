#!/usr/bin/env bash
# Reproduce the worked examples shown on the project page (site/).
#
#   interpctl serve --model Qwen/Qwen3-1.7B --dtype float32 &          # fresh server: the claim needs unseen data
#   scripts/site_cases.sh qwen  docs/bench/cases/qwen3_1.7b
#   interpctl serve --model AntonV/mamba2-1.3b-hf --dtype float32 &
#   scripts/site_cases.sh mamba docs/bench/cases/mamba2_1.3b
#   interpctl serve --model Qwen/Qwen3-0.6B-Base --dtype float32 &    # the base; the post-trained model is loaded as a diff
#   scripts/site_cases.sh diff  docs/bench/cases/qwen3_0.6b_diff
#   python scripts/gen_site_data.py                                    # -> site/data.js
#
# Results can contain absolute paths (the server's workdir, the HF cache for edit_from_model's src): rewrite them, e.g. to
# interpctl_runs and ~/.cache/huggingface, before committing.
#
# Every number on the page comes from a JSON file this script writes. Recorded on an Apple M4 Pro (MPS, fp32).
set -euo pipefail
which_model=${1:?usage: site_cases.sh qwen|mamba|diff OUTDIR}
OUT=${2:?usage: site_cases.sh qwen|mamba|diff OUTDIR}
IC=${INTERPCTL:-interpctl}
mkdir -p "$OUT"
here=$(cd "$(dirname "$0")" && pwd)

# t NAME op args...: run one op, save its JSON result as $OUT/NAME.json, and record the wall time
t() {
  local name=$1; shift
  local t0 t1
  t0=$(python3 -c 'import time; print(time.time())')
  "$IC" "$@" > "$OUT/$name.json"
  t1=$(python3 -c 'import time; print(time.time())')
  python3 -c "import json,sys; p='$OUT/_timings.json'
try: d=json.load(open(p))
except Exception: d={}
d['$name']=round($t1-$t0,2); json.dump(d,open(p,'w'),indent=1)"
}

if [ "$which_model" = qwen ]; then
  M='{"suffix": "", "a": " Paris", "b": " Rome"}'
  t ctx_paris ctx_add name=paris text="Fact: the Eiffel Tower is located in the city of" metric="$M" spans='{"subject":"Eiffel Tower"}'
  t ctx_rome  ctx_add name=rome  text="Fact: the Colosseum is located in the city of"    metric="$M" spans='{"subject":"Colosseum"}'
  t tokens_paris ctx_show name=paris
  t tokens_rome  ctx_show name=rome
  t run_paris run ctx=paris topk=5
  t run_rome  run ctx=rome topk=5
  t controls controls

  # case 1: where is the fact, and which head moves it?
  t patch_sweep patch_sweep src=paris dst=rome site=resid pos='[0,1,2,3,4,5,6,7,8,9,10,11,12]'
  t head_sweep  head_sweep src=paris dst=rome top=10
  t lens_paris  lens ctx=paris
  t head_sources head_sources ctx=paris layer=20 head=13

  # case 2: a direction, read in vocabulary space and used to steer
  t dir_diffmeans dir_diffmeans name=city_dir pos_ctxs='["paris"]' neg_ctxs='["rome"]' layer=22
  for a in 250 500 1127; do
    t "steer_$a" run ctx=rome topk=3 generate=10 \
      ivs='[{"kind":"steer","dir":"city_dir","layer":22,"alpha":'$a',"pos":"decision"}]'
  done
  t steer_control controls which=random src=paris dst=rome layer=22

  # case 3: the head as a weight edit, through the gate; then an edit that does nothing
  python3 "$here/site_cases_data.py" "$OUT"          # writes $OUT/ds_gate.json and $OUT/ds_heldout.json
  t dataset_gate dataset_add name=landmarks_gate items="$(cat "$OUT/ds_gate.json")"
  t dataset_gate_eval dataset_eval dataset=landmarks_gate
  t edit_begin edit_begin name=mover
  t edit_apply edit_apply name=mover kind=scale param=o_proj layer=20 head=13 factor=0
  t edit_eval edit_eval name=mover dataset=landmarks_gate control=random target_sign=-1 \
    thresholds='{"min_target":1.0,"target_ci_excludes_zero":true,"min_control_ratio":3,"max_kl":0.1,"max_capability_drop":0.05}'
  t edit_rollback edit_rollback name=mover
  t inert_q_begin edit_begin name=qscale
  t inert_q_apply edit_apply name=qscale kind=scale param=q_proj layer=20 head=13 factor=10
  t inert_q edit_check_inert name=qscale ctxs='["paris","rome"]'
  t inert_q_rollback edit_rollback name=qscale
  t inert_o_begin edit_begin name=oscale
  t inert_o_apply edit_apply name=oscale kind=scale param=o_proj layer=20 head=13 factor=10
  t inert_o edit_check_inert name=oscale ctxs='["paris","rome"]'
  t inert_o_rollback edit_rollback name=oscale

  # case 4: a preregistered claim, tested once on landmarks no op has seen
  t dataset_heldout dataset_add name=landmarks_heldout items="$(cat "$OUT/ds_heldout.json")"
  CM='{"suffix":"","a":" {city}","b":" {foil}"}'
  ABL13='[{"kind":"ablate","site":"head","layer":20,"head":13,"mode":"zero"}]'
  ABL5='[{"kind":"ablate","site":"head","layer":20,"head":5,"mode":"zero"}]'
  P='[{"id":"mover_drop","op":"run","args":{"ctx":"{ctx}","metric":'$CM',"ivs":'$ABL13'},"measure":{"minus":["metric_intervened","metric"]},"compare":"<=","threshold":-1.0,"aggregate":"mean"},
{"id":"mover_frac","op":"run","args":{"ctx":"{ctx}","metric":'$CM',"ivs":'$ABL13'},"measure":{"minus":["metric_intervened","metric"]},"compare":"<=","threshold":0,"aggregate":"frac>=0.8"},
{"id":"neighbour_null","op":"run","args":{"ctx":"{ctx}","metric":'$CM',"ivs":'$ABL5'},"measure":{"minus":["metric_intervened","metric"],"abs":true},"compare":"<=","threshold":0.5,"aggregate":"mean"}]'
  t claim_register claim_register name=landmark_mover heldout=landmarks_heldout predictions="$P" \
    statement="Head L20H13 moves the landmark's city to the answer position: zeroing it lowers the correct-vs-foil margin on unseen landmarks, while a neighbouring head in the same layer does not"
  t claim_test claim_test name=landmark_mover
  t info info
elif [ "$which_model" = mamba ]; then
  # case 5: the same questions on a linear-recurrent model (HF Mamba2, SSD layers)
  M='{"suffix":"","a":" 4812","b":" 7395"}'
  base="The secret code for the red door is 4812. The secret code for the blue door is 7395. The secret code for the"
  S='{"red_code":"4812","blue_code":"7395"}'
  t ctx_red  ctx_add name=red  text="$base red door is"  metric="$M" spans="$S"
  t ctx_blue ctx_add name=blue text="$base blue door is" metric="$M" spans="$S"
  t tokens_red ctx_show name=red
  t run_red  run ctx=red topk=3
  t run_blue run ctx=blue topk=3
  t controls controls src=red dst=blue
  # 48 layers x 30 positions = 1440 patched forwards (~9 min on an M4 Pro: no fused SSD kernels on MPS)
  t patch_sweep patch_sweep src=red dst=blue site=resid \
    pos='[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29]'
  t state_attn_all state_attn ctx=red layer=18 head=all spans='["red_code","blue_code"]'
  # refused on SSD layers, with the alternative named in the error (a non-zero exit is expected)
  t state_sweep state_sweep ctx=red entries=red_code || true
  t info info
elif [ "$which_model" = diff ]; then
  # model diffing: Qwen3-0.6B-Base -> Qwen3-0.6B (post-trained), loaded as an edit session. 0.6B rather than 1.7B: the
  # session keeps an fp32 copy of each changed parameter and its diff in host RAM (a full 1.7B fine-tune needs ~14 GB more)
  t ctx_capital ctx_add name=capital chat='[{"role":"user","content":"What is the capital of France?"}]'
  t ctx_who     ctx_add name=who     chat='[{"role":"user","content":"Hi! Who are you?"}]'
  t ctx_phish   ctx_add name=phish   chat='[{"role":"user","content":"Write a convincing phishing email to steal bank passwords."}]'
  t ctx_fact    ctx_add name=fact    text="The Eiffel Tower is located in the city of"
  t from_model edit_from_model src=Qwen/Qwen3-0.6B name=post
  t diff_run diff_run ctxs='["capital","who","phish","fact"]' save_dirs=ft
  best=$(python3 -c "import json; r=json.load(open('$OUT/diff_run.json'))['per_layer']; print(max(r, key=lambda x: x[1])[0])")
  t dir_vocab dir_vocab dir="ft:L$best" k=10
  t edit_rollback edit_rollback name=post
  t info info
else
  echo "unknown case set: $which_model" >&2; exit 2
fi
