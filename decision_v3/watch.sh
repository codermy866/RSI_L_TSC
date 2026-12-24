source v3.env
for i in $(seq 1 120);do
 n=$(grep -c ',success,' "$OUT/TASK_STATUS.csv")
 if [ "$n" -ge "$1" ] || grep -Eq ',(blocked|failed),' "$OUT/TASK_STATUS.csv" || ! tmux -L tscv3 has-session 2>/dev/null; then break;fi
 sleep 15
done
date
cut -d, -f6 "$OUT/TASK_STATUS.csv"|sort|uniq -c
grep -E 'running|blocked|failed' "$OUT/TASK_STATUS.csv" |head
for k in 0 1;do tail -4 "$OUT/logs/worker$k";done
tail -8 "$OUT/logs/resources"
