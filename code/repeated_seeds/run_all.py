import sys,subprocess,concurrent.futures
from pathlib import Path
root=Path(__file__).resolve().parent
seeds=list(range(42,52))
workbook=sys.argv[1]
def run(seed):
 out=root/'runs'/str(seed); out.mkdir(parents=True,exist_ok=True)
 with open(out/'run.log','w') as f:
  subprocess.run([sys.executable,str(root/'run_pressure_pilot.py'),workbook,'--seeds',str(seed),'--out',str(out)],stdout=f,stderr=subprocess.STDOUT,check=True)
 print('completed',seed,flush=True)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex: list(ex.map(run,seeds))
