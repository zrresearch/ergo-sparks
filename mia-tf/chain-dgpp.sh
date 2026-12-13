#!/bin/bash
# After chain-gate.sh: dgpp (HBP 3.08, drafts on, template settings) with the same suite (bench, prefill, exact).
L=~/research/ergo-sparks/mia-tf/logs
until grep -q "CHAIN DONE" $L/chain-gate.log 2>/dev/null; do sleep 20; done
RUN=d ~/research/ergo-sparks/mia-tf/compare3.sh dg:-:bench,prefill,exact
