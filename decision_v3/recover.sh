set -e
source v3.env
while tmux -L tscv3 has-session -t =train 2>/dev/null;do sleep 4;done
cp "$OUT/TASK_STATUS.csv" "$OUT/private/pre_resume.csv"
python -u -m decision_v3.cli resume >>"$OUT/logs/runner" 2>&1
