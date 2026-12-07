#!/bin/bash
# field.sh SERVER DATASET OUT: per item, margin of each move over the best other move (metrics mv_<move>)
IC=./$1; DS=$2; OUT=$3
for m in up down left right; do $IC dataset_eval dataset=$DS metric=mv_$m > _f_$m.json; done
python3 -c "
import json; print(json.dumps({m: [[p[1],p[3]] for p in json.load(open('_f_'+m+'.json'))['per_item']] for m in ['up','down','left','right']}))" > $OUT
