"""Read-only snapshot. Run from the experiment root on the host running dispatch."""
import datetime, json, os, subprocess, time
from pathlib import Path as P

def read(path):
    return json.loads(P(path).read_text()) if P(path).is_file() else {}

def tail(path):
    if not P(path).is_file():return []
    with P(path).open('rb') as f:
        f.seek(max(0,os.fstat(f.fileno()).st_size-24000))
        for line in reversed(f.read().splitlines()):
            try:yield json.loads(line)
            except ValueError:pass

def jobinfo(name):
    records=list(tail(f'logs/{name}.log'))
    tr=next((x for x in records if x.get('event')=='train'),None)
    if not tr:
        print(' ',name,str(records[0] if records else 'starting')[:180]);return
    n=tr['steps']; m=tr['step']
    print(' ',name,f"{m}/{n} ({m/n:.1%}) {tr['examples_per_s']:.0f} windows/s, "
          f"{tr['peak_GB']:.1f} GB, loss={tr['loss']:.5g}, log age={int(time.time()-tr['time'])}s")
    dev=next((x for x in records if x.get('event')=='dev'),None)
    if dev:print('   last dev',dev)

print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),flush=True)
subprocess.run(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.free,power.draw','--format=csv'],check=False)
snapshots=[read('run/queue_status.json'),read(P(os.environ.get('HYPER_JEPA_CACHE','/dev/shm/hj27'))/'queue_status.json')]
q=max(snapshots,key=lambda r:r.get('time',''))
if q:
    age=time.time()-datetime.datetime.fromisoformat(q['time']).timestamp()
    if age>120:print('Stale snapshot, last update',int(age),'seconds ago. Check logs/dispatch.log before relying on active PIDs.')
    if q.get('low_disk') or q.get('storage_error'):print('Storage warning',q.get('storage_error','low free space'))
    if q.get('retries'):print('Retries',q['retries'])
    print('Queue',q['pid'],'alive',P('/proc',str(q['pid'])).is_dir(),q['time'],'ready',q['ready'],
          'done',len(q['done']),'of',q['total'],'free GiB',q['free_GiB'],'paused',q['paused'],'stopping',q['stopping'])
    print('Active',q['active'],'failed',q['failed'],'skipped',q['skipped'])
    for name in q['active']:jobinfo(name)
    if q['coverage_reversed_forward']:print('Coverage/reverse/forward',q['coverage_reversed_forward'])
for name in ('cube','scene'):
    audit=read('eval/'+name+'_audit.ok')
    if audit: print(name,'replay check',audit)
for f in sorted(P('eval').glob('*/summary.json')):
    s=read(f)
    print(f.parent.name,'dev',s['successes'],'/',s['evaluated'],'initially met',s['initial_successes'],
          'unsolved subset rate',s['nontrivial_success_rate'],'complete',s['complete'])
for k in ('noisy','clean'):
    print('grid',k,sorted(f.parent.name for f in P('run').glob(k+'_*/DONE')))
    for f in P('run').glob(k+'_*'):
        if f.is_dir() and not (f/'DONE').exists():jobinfo(f.name)
for f in sorted(P('data').glob('visual*')):
    if f.stat().st_size>0:print(f.name,f.stat().st_size,'bytes')
