#!/bin/bash
# Undo the 18:2x rank-0 container rename (spark-ergo-r0b) once the stale dockerd reservation is gone.
set -euo pipefail
cd ~/research/ergo-sparks/spark-ergo/launch
python3 - <<'P'
for p in ('sparkman-start.sh', 'sparkman-stop.sh'):
    s = open(p).read()
    lines = [l for l in s.split('\n') if not l.startswith('cn() {')]
    s = '\n'.join(lines).replace('$(cn $r)', 'spark-ergo-r$r')
    open(p, 'w').write(s)
P
sed -i -E 's/spark-ergo-r0b/spark-ergo-r0/g' rendered/run-r0*.sh rendered/variants/run-r0*.sh
bash -n sparkman-start.sh && bash -n sparkman-stop.sh
scp -q sparkman-start.sh sparkman-stop.sh spark-max:spark-ergo/
ssh spark-max 'cd ~/spark-ergo && sed -i -E "s/spark-ergo-r0b/spark-ergo-r0/g" run-r0*.sh && grep -l "spark-ergo-r0b" run-r0*.sh sparkman-*.sh | wc -l'
git -C ~/research/ergo-sparks diff --stat -- spark-ergo/launch/sparkman-start.sh spark-ergo/launch/sparkman-stop.sh
