"""Run the complete project from any working directory."""
import sys,subprocess,argparse
from pathlib import Path
base=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--workers',type=int,default=4)
p.add_argument('--out',type=Path,default=base/'rerun')
p.add_argument('--scores-only',action='store_true')
a=p.parse_args()
out=a.out.resolve()
if out==(base/'results').resolve():raise ValueError('Please keep the delivered results intact and select a different output folder.')
out.mkdir(parents=True,exist_ok=True)
if a.scores_only:
    import shutil
    for f in ['predictions.csv','first_window.csv','windows.csv','trees.npz','environment.json']:
        shutil.copyfile(base/'results'/f,out/f)
else:
    subprocess.run([sys.executable,str(base/'src/rolling.py'),'--out',str(out),'--workers',str(a.workers)],check=True)
subprocess.run([sys.executable,str(base/'src/compare.py'),'--out',str(out)],check=True)
subprocess.run([sys.executable,str(base/'workflow/verify.py'),'--out',str(out),'--refit'],check=True)
