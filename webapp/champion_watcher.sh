#!/bin/bash
# Champion auto-refresh watcher: polls the Spark trainer's champion_elo every
# POLL_SECS and, whenever it differs from the last-refreshed marker by more than
# DELTA, pulls the fresh champion.pt and restarts the webapp server on 9171.
#
# Detached launch (survives Claude/terminal restarts):
#   powershell Start-Process 'C:\Program Files\Git\bin\bash.exe' \
#     -ArgumentList '/h/Quoridor/webapp/champion_watcher.sh' -WindowStyle Hidden
set -u
SPARK=user@trainer-host
LOCAL=/h/Quoridor
MARKER=$LOCAL/webapp/last_refresh_elo.txt
POLL_SECS=30
DELTA=50

echo "watcher start $(date) (poll ${POLL_SECS}s, delta ${DELTA})"
while true; do
  elo=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$SPARK" \
        "tail -1 ~/Quoridor/runs/prod3/metrics.jsonl 2>/dev/null" 2>/dev/null \
        | grep -oE '"champion_elo":[-0-9.]+' | cut -d: -f2)
  if [ -n "$elo" ]; then
    last=$(cat "$MARKER" 2>/dev/null || echo "")
    [ -z "$last" ] && last=-99999
    trigger=$(awk -v a="$elo" -v b="$last" 'BEGIN{d=a-b; if(d<0)d=-d; print (d>'"$DELTA"')?1:0}')
    if [ "$trigger" = "1" ]; then
      echo "$(date +%H:%M:%S) refresh: elo $last -> $elo"
      # HOT RELOAD path: pull the fresh net, then ask the RUNNING server to swap
      # evaluators in place (a running game keeps going on the new net). Full
      # restart only as a fallback when the server isn't answering.
      if scp -q -o BatchMode=yes "$SPARK:Quoridor/runs/prod3/champion.pt" "$LOCAL/webapp/champion.pt"; then
        if curl -s -m 60 -X POST "http://localhost:9171/api/reload_model" | grep -q '"ok":true'; then
          echo "$elo" > "$MARKER"
          echo "$(date +%H:%M:%S) hot-reloaded in place (marker=$elo)"
        else
          echo "$(date +%H:%M:%S) hot reload failed -> full restart fallback"
          powershell.exe -NoProfile -Command "
            \$old = Get-Content H:\\Quoridor\\webapp\\server.pid -ErrorAction SilentlyContinue;
            if (\$old) { Stop-Process -Id \$old -Force -ErrorAction SilentlyContinue };
            Start-Sleep 2;
            \$env:LIBTORCH_USE_PYTORCH='1';
            \$env:PATH='C:\\Users\\Liam\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\torch\\lib;'+\$env:PATH;
            \$env:QUORIDOR_CHECKPOINT='H:\\Quoridor\\webapp\\champion.pt';
            \$env:QUORIDOR_NSIMS='400'; \$env:QUORIDOR_PORT='9171'; \$env:QUORIDOR_DEVICE='gpu';            Set-Location H:\\Quoridor;
            \$p = Start-Process -FilePath 'H:\\Quoridor\\target\\release\\webserve.exe' -RedirectStandardOutput 'H:\\Quoridor\\webapp\\server.log' -RedirectStandardError 'H:\\Quoridor\\webapp\\server.err' -WindowStyle Hidden -PassThru;
            \$p.Id | Set-Content 'H:\\Quoridor\\webapp\\server.pid'" >/dev/null 2>&1
          echo "$elo" > "$MARKER"
          echo "$(date +%H:%M:%S) restarted (marker=$elo)"
        fi
      else
        echo "$(date +%H:%M:%S) scp failed; will retry next poll"
      fi
    fi
  fi
  sleep $POLL_SECS
done
