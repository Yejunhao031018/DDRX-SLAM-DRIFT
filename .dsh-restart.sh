#!/bin/sh
LOG=/home/yjh/fast_livo2_ws/.dsh-restart.log
exec >>"$LOG" 2>&1
echo "=== restart requested $(date -Is) old_pid=62603"
sleep 8
kill -TERM 62603 2>/dev/null
i=0
while kill -0 62603 2>/dev/null && [ "$i" -lt 40 ]; do sleep 1; i=$((i+1)); done
if kill -0 62603 2>/dev/null; then echo "TERM timed out, sending KILL"; kill -KILL 62603 2>/dev/null; sleep 3; fi
echo "old instance exited at $(date -Is)"
setsid nohup /snap/bin/dsh-linux >/dev/null 2>&1 &
echo "relaunch issued, launcher pid $!"
sleep 25
echo "--- running dsh-linux procs:"
ps -eo pid,etime,args | grep '/snap/dsh-linux/1/dsh-linux --no-sandbox' | grep -v grep | head -3
echo "--- web port:"
(ss -ltnp 2>/dev/null || netstat -ltnp 2>/dev/null) | grep 43120 | head -3
echo "=== restart finished $(date -Is)"
