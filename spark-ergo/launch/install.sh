#!/bin/bash
# Install the spark-ergo launcher files: render the 4 rank commands (profile tp4-ring-exl3-250, nodes.fabsw1.json),
# apply the review conditions (make-run-scripts.py), put run-rN.sh on each rank's node and the start/stop scripts on
# spark-max ~/spark-ergo. Makes the API key once (spark-max ~/spark-ergo/api-key.env, 0600, VLLM_API_KEY=...; a root-only
# copy at ~/.config/spark-ergo/api-key.env for the test clients). The key is never printed.
set -euo pipefail
R=~/research/ergo-sparks/third_party/spark-ergo-run; H=~/research/ergo-sparks/spark-ergo/launch
O=$(mktemp -d)
(cd $R && ./bin/spark-ergo render --nodes ~/research/ergo-sparks/spark-ergo/nodes.fabsw1.json --image spark-ergo-exl3:d7f8397 --json) > $O/render.json
python3 $H/make-run-scripts.py $O/render.json $O 10.0.0.11 >/dev/null
cp $O/render.json $O/run-r*.sh $H/rendered/ 2>/dev/null || { mkdir -p $H/rendered; cp $O/render.json $O/run-r*.sh $H/rendered/; }
declare -A NODE=([0]=spark-max [1]=spark-dell1 [2]=spark-dell3 [3]=spark-dell2)
for r in 0 1 2 3; do scp -q $O/run-r$r.sh ${NODE[$r]}:spark-ergo/run-r$r.sh; ssh ${NODE[$r]} "chmod +x spark-ergo/run-r$r.sh; bash -n spark-ergo/run-r$r.sh && echo ${NODE[$r]} run-r$r.sh ok"; done
scp -q $H/sparkman-start.sh $H/sparkman-stop.sh spark-max:spark-ergo/
install -d -m 700 ~/.config/spark-ergo
if [ ! -s ~/.config/spark-ergo/api-key.env ]; then (umask 077; echo "VLLM_API_KEY=$(openssl rand -hex 24)" > ~/.config/spark-ergo/api-key.env); fi
ssh spark-max 'umask 077; cat > spark-ergo/api-key.env; chmod 600 spark-ergo/api-key.env' < ~/.config/spark-ergo/api-key.env
ssh spark-max 'ls -l spark-ergo/api-key.env | cut -d" " -f1,3'
rm -rf $O
echo INSTALL DONE
