set -eu
source v2.env
python -m unittest discover -s tests >"$LOG/old_tests" 2>&1
python -m unittest decision_v2.test_readers >"$LOG/reader_tests" 2>&1
CUDA_VISIBLE_DEVICES=0 python -m decision_v2.readers pilot >"$LOG/pilot" 2>&1
python - <<'PY'
from decision_v2.common import *
d=pd.read_csv(work/'pilot/enshi_17/predictions.csv.gz')
assert len(d)==63*80 and set(d.split)=={'confirm'} and 'enshi' not in set(d.center)
assert d.p.between(0,1).all() and d.groupby(['reader','weight','policy','calibration']).id.nunique().eq(63).all()
PY
CUDA_VISIBLE_DEVICES=0 python -m decision_v2.readers 0 >>"$LOG/card0" 2>&1 &
p0=$!
CUDA_VISIBLE_DEVICES=1 python -m decision_v2.readers 1 >>"$LOG/card1" 2>&1 &
p1=$!
wait "$p0"
wait "$p1"
