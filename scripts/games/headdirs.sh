#!/bin/bash
# headdirs.sh SERVER SPLITFILE POSKEY NEGKEY PREFIX "l h" ...: per head, z-space and resid-space diff-of-means directions
IC=./$1; SPL=$2; PK=$3; NK=$4; PFX=$5; shift 5
P=$(python3 -c "import json;print(json.dumps(json.load(open('$SPL'))['$PK']))"); N=$(python3 -c "import json;print(json.dumps(json.load(open('$SPL'))['$NK']))")
for lh in "$@"; do set -- $lh
  z=$($IC edit_head_dir name=${PFX}z_$1_$2 layer=$1 head=$2 pos_ctxs="$P" neg_ctxs="$N" space=z | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('z_norm', d.get('error')))")
  r=$($IC edit_head_dir name=${PFX}r_$1_$2 layer=$1 head=$2 pos_ctxs="$P" neg_ctxs="$N" space=resid | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('norm', d.get('error')), json.dumps(d.get('vocab'))[:160])")
  echo "$1 $2 $z $r"
done
