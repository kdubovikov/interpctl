#!/bin/bash
# reflect.sh SERVER SESSION PREFIX DIRSFILE K SCALE: rank-1 reflection W_O <- W_O (I - SCALE zz^T/|z|^2) on the first K heads of DIRSFILE
IC=./$1; SES=$2; PFX=$3; F=$4; K=$5; SC=${6:-2}
$IC edit_begin name=$SES > /dev/null
head -n $K $F | while read -r l h z rest; do
  a=$(python3 -c "print(-$SC/($z**2))")
  $IC edit_apply name=$SES kind=rank1 param=o_proj layer=$l head=$h u=${PFX}r_${l}_${h} v=${PFX}z_${l}_${h} alpha=$a | python3 -c "import json,sys; d=json.load(sys.stdin); print('L$l H$h', d.get('rel_fro', d.get('fro', d.get('error'))))"
done
