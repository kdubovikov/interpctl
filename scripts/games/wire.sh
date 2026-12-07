#!/bin/bash
# wire.sh SERVER SESSION BETA [PROBE_SUFFIX]: lm_head row of each move token -= BETA * (that direction's wall probe)
IC=./$1; SES=$2; B=$3; SUF=${4:-_L35}
$IC edit_begin name=$SES > /dev/null
for p in "up 705" "down 1495" "left 2115" "right 1290"; do set -- $p
  $IC edit_apply name=$SES kind=rank1 param=lm_head.weight rows=$2 u='[1.0]' v=w$1$SUF alpha=-$B > /dev/null
done
