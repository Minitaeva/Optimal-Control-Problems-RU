"""Измерение прогретых расчётов C# и Julia с числом работников от одного до двадцати четырёх.

Копия для host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических ядра; сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1: он вызывает _h2-копии (parallel_benchmark_h2.py для Python отдельно, cstr_dp_h2.jl для Julia, csharp_h2/bin/Release/net10.0/CstrDpH2.dll для C#), SHA-сравнивает _h2-grid-CSV между числами воркеров и записывает cstr_parallel_julia_h2.csv и cstr_parallel_csharp_h2.csv."""
import csv, hashlib, os, re, statistics, subprocess
from pathlib import Path
base=Path(__file__).resolve().parents[1]; out=base/'results'
programs={'julia':['julia'], 'csharp':['dotnet',str(base/'csharp_h2'/'bin'/'Release'/'net10.0'/'CstrDpH2.dll')]}
for language,command in programs.items():
    rows=[];reference=None;grid_hash=None
    for workers in (1,2,4,8,12,16,20,24):
        timings=[]
        for repeat in range(3):
            env=os.environ.copy();env['CSTR_WORKERS']=str(workers)
            cmd=command+([f'--threads={workers}',str(base/'julia'/'cstr_dp_h2.jl')] if language=='julia' else [])+[str(out)]
            result=subprocess.check_output(cmd,env=env,text=True)
            checksum=float(re.search(r'value_sum=([^ ]+)',result).group(1))
            time_s=float(re.search(r'solve_seconds=([^ \n]+)',result).group(1))
            reference=checksum if reference is None else reference
            assert abs(checksum-reference)<1e-10
            digest=hashlib.sha256((out/f'cstr_{language}_h2_grid.csv').read_bytes()).hexdigest()
            grid_hash=digest if grid_hash is None else grid_hash
            assert digest==grid_hash, (language,workers,repeat)
            timings.append(time_s)
        median=statistics.median(timings);rows.append((workers,median,*timings))
        print(language,workers,median,flush=True)
    with (out/f'cstr_parallel_{language}_h2.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(('workers','median_seconds','speedup','sample1','sample2','sample3'))
        for workers,median,*samples in rows:w.writerow((workers,median,rows[0][1]/median,*samples))
