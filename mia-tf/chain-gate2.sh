#!/bin/bash
# After the dgpp suite: the v2 pack fidelity gate (fixed overlay: wqkv parts across shards) on spark-dell3.
L=~/research/ergo-sparks/mia-tf/logs; T=~/research/ergo-sparks/tools
until grep -q "COMPARE DONE" $L/compare-run4.log 2>/dev/null; do sleep 20; done
echo "gate start $(date +%T); tune md5 before $(ssh spark-dell3 md5sum ergo/tune/coop_autotune_v1.bin | cut -c1-12)"
$T/gate-pair.sh spark-dell3 ergo-11t-exl3-25bpw-mul1 miav2 gate-miav2-both ref-heldout.pt ref-mw.pt
echo "tune md5 after $(ssh spark-dell3 md5sum ergo/tune/coop_autotune_v1.bin | cut -c1-12)"
echo "GATE CHAIN DONE $(date +%T)"
