"""Rerun the Python forecast in a fresh temporary directory and compare to the shipped files.
Also verify all 3600 predictions using a second method (cumulative sums, manual quantiles, QR).
"""
from pathlib import Path
import tempfile,subprocess,sys,json
import numpy as np
import pandas as pd
from math import erfc,sqrt

base=Path(__file__).resolve().parents[1]
ref=base/'results'
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable,str(base/'src'/'replicate.py'),'--out',tmp],check=True,stdout=subprocess.DEVNULL)
    for f in sorted(ref.glob('*.csv')):
        if not (Path(tmp)/f.name).is_file(): raise FileNotFoundError(f.name)
        pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(Path(tmp)/f.name),check_exact=False,atol=1e-9,rtol=1e-10)
        print('PASS',f.name)
    for p in [ref,Path(tmp)]:
        rec=json.loads((p/'audit.json').read_text())
        for key in ['python','numpy','pandas']: rec.pop(key,None)
        if p==ref: expected=rec
        elif rec!=expected: raise ValueError('Audit mismatch')
# Independent check. Build period means from the cumulative sum of the raw series.
f=pd.read_csv(base/'data/raw/SSEC_OxfordMan_all.csv')
f=f.loc[f.Symbol.eq('SSEC')&f.Var1.str[:10].between('2005-01-04','2019-12-31')].sort_values('Var1')
v=f.rv5.to_numpy()*10000
t=f.Var1.str[:10].to_numpy()
s=np.r_[0,np.cumsum(v)]
x=np.column_stack([v[21:],(s[22:]-s[17:-5])/5,(s[22:]-s[:-22])/22])
pred=pd.read_csv(ref/'predictions.csv')
np.testing.assert_array_equal(t[-900:],pred.target_date)
np.testing.assert_array_equal(t[-901:-1],pred.origin_date)
np.testing.assert_allclose(v[-900:],pred.actual,atol=1e-12,rtol=0)
def quant(ordered,q):
    h=q*len(ordered)-0.5
    j=int(h)
    return ordered[j]+(h-j)*(ordered[j+1]-ordered[j])
independent=[]
for start in range(900):
    h=x[start:start+2722]
    r=np.sort(h,axis=0)
    q1,q3,q95=[quant(r,q) for q in [.25,.75,.95]]
    row=[]
    for c in [np.inf,q95,h.mean(0)+2*h.std(0,ddof=1),q3+1.5*(q3-q1)]:
        z=np.minimum(h,c)
        A=np.c_[np.ones(2721),z[:-1]]
        Q,R=np.linalg.qr(A,mode='reduced')
        beta=np.linalg.solve(R,Q.T@z[1:,0])
        row.append(np.r_[1,z[-1]]@beta)
    independent.append(row)
saved=pred[['HAR','TR1','TR2','TR3']].to_numpy()
np.testing.assert_allclose(independent,saved,rtol=0,atol=1e-9)
print('PASS 3600 forecasts | max abs difference (QR):',np.max(np.abs(independent-saved)))
d=pd.read_csv(ref/'daily_detail.csv')
np.testing.assert_allclose(d.b0+d.bD*d.live_D+d.bW*d.live_W+d.bM*d.live_M,d.forecast,rtol=0,atol=1e-10)
np.testing.assert_allclose(d.last_label,d.live_D,atol=1e-12,rtol=0)
np.testing.assert_array_equal(d.history_start,t[:900].repeat(4))
np.testing.assert_array_equal(d.last_label_date,t[-901:-1].repeat(4))
print('PASS dates, training cutoffs and coefficients')
