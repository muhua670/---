"""One command for a full rerun, or rebuild only the statistical summaries."""
from pathlib import Path
import argparse,subprocess,sys
base=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--workers',type=int,default=4)
p.add_argument('--out',type=Path,default=base/'rerun')
p.add_argument('--scores-only',action='store_true',help='Use results/trees.npz. Regenerate summaries in another folder.')
args=p.parse_args()
out=args.out.resolve()
if out==(base/'results').resolve():raise ValueError('Choose a new output directory.')
out.mkdir(parents=True,exist_ok=True)
if args.scores_only:
    import shutil
    for name in ['trees.npz','design.csv','environment.json']:
        shutil.copyfile(base/'results'/name,out/name)
else:
    subprocess.run([sys.executable,str(base/'src/fit.py'),'--workers',str(args.workers),'--out',str(out)],check=True)
subprocess.run([sys.executable,str(base/'src/summarize.py'),'--out',str(out)],check=True)
subprocess.run([sys.executable,str(base/'workflow/verify.py'),'--out',str(out),'--refit'],check=True)
subprocess.run([sys.executable,str(base/'src/inspect_nodes.py'),'--out',str(out)],check=True)
subprocess.run([sys.executable,str(base/'src/diagnostics.py'),str(out)],check=True)
subprocess.run([sys.executable,str(base/'src/explore.py'),str(out),str(out/'compare.html')],check=True)
