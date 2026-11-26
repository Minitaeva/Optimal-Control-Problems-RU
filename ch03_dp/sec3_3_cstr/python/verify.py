"""Проверка сгущения сетки, согласия траекторий и сведений об окружении."""
import csv, json, platform, subprocess
from pathlib import Path
import numpy as np
import cstr_dp as model

out=Path(__file__).resolve().parents[1]/'results'
base=out/'cstr_python.csv'
ref=np.genfromtxt(base,delimiter=',',names=True)
for language in ('julia','csharp'):
    other=np.genfromtxt(out/f'cstr_{language}.csv',delimiter=',',names=True)
    assert len(ref)==len(other)
    for name in ref.dtype.names:
        assert np.max(np.abs(ref[name]-other[name])) < 1e-12, (language,name)
print('Cross-platform trajectories agree to 1e-12.')

records=[]
for n,dt in ((41,.05),(61,.05),(81,.05),(61,.025)):
    model.N=n; model.DT=dt; model.H=round(6/dt)
    model.DC=(model.C1-model.C0)/(n-1);model.DTH=(model.T1-model.T0)/(n-1)
    v=model.solve();rows,reached=model.rollout(v)
    value=float(model.interp(v[0],np.array(.9),np.array(1.0)))
    records.append((n,dt,value,reached,rows[-1][0],rows[-1][1],rows[-1][2]))
    print('refinement',records[-1])
with (out/'cstr_refinement.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(('nodes_each_axis','dt','initial_value','goal_reached','goal_time','final_c','final_T'));w.writerows(records)
metadata={'platform':platform.platform(),'machine':platform.machine(),'processor':platform.processor(),'python':platform.python_version(),'numpy':np.__version__,'julia':subprocess.check_output(['julia','--version'],text=True).strip(),'dotnet':subprocess.check_output(['dotnet','--version'],text=True).strip()}
(out/'environment.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
