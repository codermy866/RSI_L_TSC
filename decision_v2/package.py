"""Validate the final aggregates. Exclude local predictions, archives, models and logs."""
from .common import *
from PIL import Image
import zipfile,re
assert len(list((work/'readers').glob('*/DONE')))==15
assert len(list((out/'figures').glob('*.pdf')))==len(list((out/'figures').glob('*.png')))==6
d=pd.read_csv(out/'reader_comparison.csv')
assert len(d)==588 and np.isfinite(d.select_dtypes('number')).all().all()
r=d.query("center=='macro' and policy in ['fixed_order','random']").groupby(['reader','weight','calibration'])[['logloss','weighted','auroc','brier','ece','utility']].mean()
s=pd.read_csv(out/'source_selection.csv').groupby(['reader','weight','calibration'])[['loss','chosen']].mean()
r.join(s).to_csv(out/'reader_partial.csv')
base=pd.read_csv(out/'utility_decomposition.csv')
ref=base.query("stage=='solver' and scenario=='original' and method in ['fixed_order','random','initial_only','all_evidence']").sort_values(['center','method'])
repeat=d.query("reader=='R0' and weight==1 and calibration=='raw'").sort_values(['center','policy'])
for k in ['logloss','weighted','utility','auroc','auprc','brier']:
    np.testing.assert_allclose(ref[k],repeat[k],atol=1e-7)
files=sorted(p for folder in [out,out/'figures'] for p in folder.iterdir() if p.is_file() and p.suffix in ['.csv','.pdf','.png','.md','.json'])
for p in files:
    if p.suffix=='.csv':
        assert not {'id','patient_id','trace','patient','prediction'}.intersection(pd.read_csv(p,nrows=0).columns)
    if p.suffix=='.md':
        assert all((out/k).exists() for k in re.findall(r'\]\((.*?)\)',p.read_text()))
    if p.suffix=='.png':Image.open(p).verify()
    if p.suffix=='.pdf':assert p.read_bytes().rstrip().endswith(b'%%EOF')
dest=out.parent/'decision_world_v2_aggregate.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p,p.relative_to(out.parent))
with zipfile.ZipFile(dest) as z:assert z.testzip() is None
print('Verified',len(files),'files',dest)
