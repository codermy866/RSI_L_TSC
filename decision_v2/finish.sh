set -eu
source v2.env
while tmux -L decisionv2 has-session -t readers 2>/dev/null;do sleep 5;done
python -m decision_v2.reader_summary >"$LOG/summary" 2>&1
python -m decision_v2.figures >"$LOG/figures" 2>&1
