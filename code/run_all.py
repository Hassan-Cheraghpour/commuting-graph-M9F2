"""Launch the full Problem 10.4 search (M_9(F_2)) on all cores. Usage: python run_all.py [NWORKERS]
Resumable: just run it again after an interruption. Output: out_*.txt (NOPAIR lines = candidates), ckpt_*.json, progress.log"""
import os, sys, subprocess, time
here=os.path.dirname(os.path.abspath(__file__)); os.chdir(here)
nw=int(sys.argv[1]) if len(sys.argv)>1 else max(1,(os.cpu_count() or 2)-1)
parts=['A0','A1','A2','A3','A4','A5','BC']
def worker_cmd(w):
    return [sys.executable,'-c',
      "import subprocess,sys\n"
      f"for p in {parts!r}:\n"
      f"    subprocess.run([sys.executable,'driver_fast.py',p,'{w}','{nw}'],check=True)"]
log=open('progress.log','a'); log.write(f'start {time.ctime()} workers={nw}\n'); log.flush()
procs=[subprocess.Popen(worker_cmd(w),stdout=log,stderr=log) for w in range(nw)]
for p in procs: p.wait()
rcs=[p.returncode for p in procs]
log.write(f'finished {time.ctime()} returncodes={rcs}\n')
if any(rc!=0 for rc in rcs):
    msg=f'INCOMPLETE: worker failed, return codes {rcs}. No RESULT.txt written; fix the error and run start_search.cmd again.'
    log.write(msg+'\n'); log.close(); print(msg); sys.exit(1)
log.close()
bad=[l for f in os.listdir('.') if f.startswith('out_') for l in open(f) if l.startswith('NOPAIR')]
print('DONE. NOPAIR candidates:',len(bad)); open('RESULT.txt','w').write(f'NOPAIR candidates: {len(bad)}\n'+''.join(bad))
