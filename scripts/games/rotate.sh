#!/bin/bash
# rotate.sh SERVER SESSION K R G: on the first K heads of x_dirs.txt/y_dirs.txt, W_O <- W_O + G*[(W_O y^)x^T - (W_O x^)y^T] - R*[(W_O x^)x^T + (W_O y^)y^T]
# = remove the head's own x/y write (R=1: fully) and write it back rotated 90 degrees counter-clockwise (x -> up, y -> left).
IC=./$1; SES=$2; K=$3; R=$4; G=$5
$IC edit_begin name=$SES > /dev/null
paste -d' ' <(head -n $K x_dirs.txt | cut -d' ' -f1-3) <(head -n $K y_dirs.txt | cut -d' ' -f3) | while read -r l h zx zy; do
  k=${l}_${h}
  for spec in "yr xz $(python3 -c "print($G/($zx*$zy))")" "xr yz $(python3 -c "print(-$G/($zx*$zy))")" "xr xz $(python3 -c "print(-$R/($zx**2))")" "yr yz $(python3 -c "print(-$R/($zy**2))")"; do
    set -- $spec
    $IC edit_apply name=$SES kind=rank1 param=o_proj layer=$l head=$h u=${1}_$k v=${2}_$k alpha=$3 | python3 -c "import json,sys; d=json.load(sys.stdin); 'error' in d and print('ERR', d['error'])"
  done; echo "L$l H$h"
done
