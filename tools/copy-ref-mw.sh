#!/bin/bash
# Copy ~/ergo/runs/ref-mw.pt from spark-dell2 to spark-dell1 and spark-dell3 in one stream, relayed by spark-max over the fabric
# (dell2 cannot ssh to the other Dells; spark-max reaches all three). Free-space guard: each target keeps >= 15 GB after.
# Written as .tmp, renamed after the sha256 matches the source.
set -uo pipefail
F=ergo/runs/ref-mw.pt
SRC=10.0.9.13; D1=10.0.9.11; D3=10.0.9.12
ssh user@spark-max "
  need=\$(( \$(ssh user@$SRC 'stat -c %s ~/$F') / 1000000000 + 15 ))
  for t in $D1 $D3; do a=\$(ssh user@\$t 'df -BG --output=avail ~ | tail -1 | tr -dc 0-9'); echo \"\$t free \${a}G need \${need}G\"; [ \$a -ge \$need ] || { echo ABORT disk \$t; exit 1; }; done
  ssh user@$SRC 'cat ~/$F' | tee >(ssh user@$D1 'cat > ~/$F.tmp') | ssh user@$D3 'cat > ~/$F.tmp'
  sleep 5
  s=\$(ssh user@$SRC 'sha256sum ~/$F' | cut -c1-64); echo \"src \$s\"
  for t in $D1 $D3; do d=\$(ssh user@\$t 'sha256sum ~/$F.tmp' | cut -c1-64); echo \"\$t \$d\"
    [ \"\$s\" = \"\$d\" ] && ssh user@\$t 'mv ~/$F.tmp ~/$F && df -BG --output=avail ~ | tail -1' || echo \"MISMATCH \$t\"; done
"
echo "COPY-REF-MW DONE $(date '+%F %T')"
