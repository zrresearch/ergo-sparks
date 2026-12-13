#!/bin/bash
# After compare-run3: offline fidelity gate of Mia's v2 pack on spark-dell3 (pack over the NFS volume, shared autotune
# cache), then bi11 with her BF16 drafter (bench + exact).
L=~/research/ergo-sparks/mia-tf/logs; T=~/research/ergo-sparks/tools
until grep -q "COMPARE DONE" $L/compare-run3.log; do sleep 20; done
echo "gate start $(date +%T); tune md5 before $(ssh spark-dell3 md5sum ergo/tune/coop_autotune_v1.bin | cut -c1-12)"
$T/gate-pair.sh spark-dell3 ergo-11t-exl3-25bpw-mul1 miav2 gate-miav2-both ref-heldout.pt ref-mw.pt
echo "tune md5 after $(ssh spark-dell3 md5sum ergo/tune/coop_autotune_v1.bin | cut -c1-12)"
RUN=c ~/research/ergo-sparks/mia-tf/compare2.sh se:bi11bf16d:bench,exact
echo "CHAIN DONE $(date +%T)"
