"""Finite dev queue. Run on Linux in the experiment root. No test split access."""
import argparse, datetime, fcntl, json, os, shutil, subprocess, sys, time, zipfile
import errno, tempfile
from pathlib import Path as P
from dataclasses import dataclass
import numpy as np

DATA = {'cube':'data/visual-cube-single-play-v0.npz','scene':'data/visual-scene-play-v0.npz'}
CACHE = os.environ.get('HYPER_JEPA_CACHE','/dev/shm/hj27')
LOCK_DIR = P(os.environ['HYPER_JEPA_LOCK_DIR']) if os.environ.get('HYPER_JEPA_LOCK_DIR') else None
SIM = os.environ.get('HYPER_JEPA_SIM_PYTHON',sys.executable)
RUN = P('run')
GB = 1 << 30

def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

def emit(**fields):
    line=json.dumps(dict(time=stamp(),**fields))
    try:
        print(line,flush=True)
    except OSError as e:
        if e.errno not in (errno.ENOSPC,errno.EDQUOT):raise
        with P(CACHE,'dispatch_fallback.log').open('a') as f:print(line,file=f)

def put(path,obj):
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix=path.name+'.',delete=False) as f:
        tmp=P(f.name)
        try:
            f.write(json.dumps(obj,indent=2)+'\n')
            f.flush()
            os.fsync(f.fileno())
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp,path)

def job_log(name):
    # A full CFS can leave a writeback error attached to a particular inode.
    # Preserve every attempt, including the truncated one, then use a fresh file.
    log=P('logs',name+'.log')
    if log.is_file():
        log.rename(log.with_suffix(f'.{time.time_ns()}.previous'))
    return log.open('x')

def save_status(state):
    try:
        put(RUN/'queue_status.json',state)
    except OSError as e:
        if e.errno not in (errno.ENOSPC,errno.EDQUOT):raise
        put(P(CACHE,'queue_status.json'),dict(state,storage_error=str(e)))

def held(path):
    if not path.exists():return False
    with path.open('rb') as f:
        try: fcntl.flock(f,fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False

def devices():
    cmd=['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits']
    data=subprocess.check_output(cmd,text=True,timeout=15)
    return {int(i):int(free) for i,free in (line.split(',') for line in data.splitlines())}

@dataclass
class Job:
    name:str
    kind:str
    args:list
    target:P
    deps:tuple=()
    def done(self):
        if not self.target.is_file(): return False
        if self.kind=='eval':return json.loads(self.target.read_text())['complete']
        return True
    def minimum(self):
        return {'train':43000,'labels':17500,'eval':12000,'audit':6000}[self.kind]

def schedule(seeds,epochs=10):
    jobs=[]
    for task,file in DATA.items():
        jobs.append(Job(task+'_audit','audit',['engine/env_eval.py',file,'--task',task,
            '--cache-dir',CACHE,'--count','50','--output',f'eval/{task}_audit.jsonl'],
            P(f'eval/{task}_audit.ok')))
    for j,seed in enumerate(seeds):
        for arm in ('warm','labels','hyp_time','hyp_graph','euc_time','euc_graph','hyp_drop','hyp_filter'):
            if j and arm in ('hyp_drop','hyp_filter'):continue
            for task,file in DATA.items():
                warm=f'{task}_w{seed}'
                lab=f'{task}{seed}_labels'
                labels=f'run/{task}{seed}.npz'
                if arm=='labels':
                    jobs.append(Job(lab,'labels',['engine/make_labels.py','--data',file,'--ckpt',
                        f'run/{warm}/last.pt','--cache-dir',CACHE,'--features',f'run/{task}{seed}_features.npz',
                        '--out',labels,'--count','50000','--max-nodes','5000','--seed',str(seed)],P(labels),(warm,)))
                    continue
                name=warm if arm=='warm' else f'{task}{seed}_{arm}'
                train=['engine/train.py','--task',task,'--data',file,'--arm',arm,'--out',f'run/{name}',
                       '--seed',str(seed),'--batch','128','--size','224','--epochs',str(epochs),'--save-every','1000',
                       '--cache-dir',CACHE]
                if arm!='warm':
                    train+=['--init',f'run/{warm}/last.pt','--labels',labels]
                jobs.append(Job(name,'train',train,P(f'run/{name}/DONE'),() if arm=='warm' else (warm,lab)))
                ev=['engine/plan_eval.py','--ckpt',f'run/{name}/last.pt','--data',file,'--cache-dir',CACHE,
                    '--out',f'eval/{name}','--task',task,'--split','dev','--preset','dev','--count','50',
                    '--env-batch','4','--device','cuda','--cost','l2' if arm=='warm' else 'trajectory']
                jobs.append(Job(name+'_dev','eval',ev,P(f'eval/{name}/summary.json'),(name,task+'_audit')))
    return jobs

def audit(job):
    path=P(job.args[-1])
    records=[json.loads(s) for s in path.read_text().splitlines()]
    replay=[r for r in records if r['policy']=='replay']
    if len(records)!=100 or len(replay)!=50:raise ValueError('short audit')
    hard=[r for r in replay if not r['initial_success']]
    rate=np.mean([r['success'] for r in hard]) if hard else 0.
    info=dict(replay=sum(int(r['success']) for r in replay),n_hard=len(hard),
              hard_replay=float(rate),reset_mae=float(np.mean([r['reset_mae'] for r in replay])))
    emit(audit=job.name,**info)
    if not hard or rate<.5 or info['reset_mae']>15:
        raise ValueError('inspect restoration, goals and native replay before ranking planners')
    put(job.target,info)

def main():
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--hours',type=float,default=24.)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,1337,3407])
    p.add_argument('--gpus',type=int,nargs='+',default=[0,1,2,3],help='physical GPU indices allocated to this process')
    p.add_argument('--dry-run',action='store_true')
    cfg=p.parse_args()
    jobs=schedule(cfg.seeds)
    lookup={j.name:j for j in jobs}
    assert len(lookup)==len(jobs)
    for j in jobs: assert set(j.deps)<=lookup.keys()
    if cfg.dry_run:
        print(len(jobs),[j.name for j in jobs]);return
    for d in ('run','eval','logs'):P(d).mkdir(exist_ok=True)
    P(CACHE).mkdir(exist_ok=True,parents=True)
    lock=(RUN/'dispatch.lock').open('a+b')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=time.monotonic()+3600*cfg.hours
    active={}; failed={}; skipped={}; results=set(); seen=set(); coverage={}; retries={}
    emit(event='dispatcher_start',pid=os.getpid(),seeds=cfg.seeds,count=len(jobs))
    while True:
        for card,(j,proc) in list(active.items()):
            code=proc.poll()
            if code is None:continue
            del active[card]
            if code and code!=75 and retries.get(j.name,0)<2:
                with P('logs',j.name+'.log').open('rb') as f:
                    f.seek(max(0,os.fstat(f.fileno()).st_size-4096))
                    tail=f.read()
                low=shutil.disk_usage('.').free<40*GB or b'No space left on device' in tail
                changed=j.kind=='labels' and b'changed during extraction' in tail
                if low or changed:
                    retries[j.name]=retries.get(j.name,0)+1
                    emit(event='retry',job=j.name,attempt=retries[j.name],low_disk=low,changed=changed)
                    continue
            try:
                if code:raise RuntimeError(f'exit {code}, see logs/{j.name}.log')
                if j.kind=='audit':audit(j)
                if not j.done():raise ValueError('exit without completion marker')
                results.add(j.name)
            except Exception as exc: failed[j.name]=str(exc)
            emit(event='exit',gpu=card%10,job=j.name,code=code,error=failed.get(j.name))
        # An atomically renamed NPZ is the only signal of a complete upload.
        for task,file in DATA.items():
            if task not in seen and P(file).is_file() and zipfile.is_zipfile(file):
                with zipfile.ZipFile(file) as z:
                    size=z.getinfo('observations.npy').file_size
                if size>18*GB:raise RuntimeError('oversized RGB cache, check device memory')
                seen.add(task);emit(event='data_ready',task=task,bytes=size)
        for j in jobs:
            if j.name not in failed and j.name not in results and j.done():
                results.add(j.name)
            if j.kind=='labels' and j.name in results and j.name not in coverage:
                with np.load(j.target,allow_pickle=False) as f:
                    y=f['labels']
                    coverage[j.name]=[float(np.mean(y!=0)),int(np.sum(y<0)),int(np.sum(y>0))]
                emit(event='coverage',job=j.name,coverage_reversed_forward=coverage[j.name])
        pending=[]
        for j in jobs:
            name=j.name
            if name in results or name in failed or name in skipped or any(k.name==name for k,_ in active.values()):continue
            if any(d in failed or d in skipped for d in j.deps):
                skipped[name]='dependency unavailable';continue
            if not set(j.deps)<=results or not any(name.startswith(t) for t in seen):continue
            if j.kind=='train' and len(j.deps)==2:
                cov,neg,pos=coverage[j.deps[-1]]
                if not name.endswith('_time') and (cov<.02 or pos<500):
                    skipped[name]='insufficient graph labels';continue
                if name.endswith('_filter') and not neg:
                    skipped[name]='identical to graph';continue
            pending.append(j)
        stopping=P('STOP').exists() or time.monotonic()>deadline
        free=shutil.disk_usage('.').free//GB
        used={};avail={}
        if pending and not stopping and not P('PAUSE').exists() and free>=40:
            pending.sort(key=lambda j:0 if j.kind=='train' and (j.target.parent/'last.pt').is_file() else 1)
            try:avail=devices()
            except (subprocess.SubprocessError,OSError) as exc:emit(event='nvidia_retry',error=str(exc))
            for card,mb in sorted(avail.items(),key=lambda item:-item[1]):
                if card not in cfg.gpus or card in active or (LOCK_DIR and held(LOCK_DIR/f'gpu{card}.lock')):continue
                if card==1 and (held(RUN/'grid_queue.lock') or held(RUN/'grid_extra.lock')):continue
                # A short EGL audit may run alongside one training process.
                for j in list(pending):
                    if P('STOP').exists() or P('PAUSE').exists():break
                    if mb-used.get(card,0)<j.minimum():continue
                    if j.kind=='audit' and any(k.kind=='audit' for k,_ in active.values()):continue
                    if j.kind=='labels' and any(k.kind=='labels' for k,_ in active.values()):continue
                    if j.kind=='audit' and P(j.args[-1]).exists():
                        src=P(j.args[-1]); src.rename(src.with_suffix(f'.{time.time_ns()}.partial'))
                    sim=j.kind in ('audit','eval')
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(card),CUDA_DEVICE_ORDER='PCI_BUS_ID',
                             OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='3',MKL_NUM_THREADS='3')
                    if sim:env.update(PYTHONPATH=str(P('env').resolve()),MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=str(card))
                    cmd=[SIM if sim else sys.executable,'-Bu',*j.args]
                    try:
                        log=job_log(j.name)
                        with log:
                            print(json.dumps(dict(time=stamp(),gpu=card,argv=cmd)),file=log,flush=True)
                            os.fsync(log.fileno())
                            proc=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                                  pass_fds=(lock.fileno(),))
                    except OSError as exc:
                        if exc.errno not in (errno.ENOSPC,errno.EDQUOT):raise
                        emit(event='storage_wait',job=j.name,error=str(exc))
                        break
                    slot=card+10 if j.kind=='audit' else card
                    if slot in active:raise AssertionError('oversubscribed')
                    active[slot]=(j,proc);used[card]=used.get(card,0)+j.minimum()
                    emit(event='start',gpu=card,job=j.name,pid=proc.pid,free_MiB=mb)
                    pending.remove(j)
                    if j.kind!='audit':break
        finished=len(results)+len(skipped)+len(failed)==len(jobs)
        state=dict(time=stamp(),pid=os.getpid(),ready=sorted(seen),total=len(jobs),done=sorted(results),
                   active={j.name:dict(gpu=slot%10,pid=proc.pid) for slot,(j,proc) in active.items()},
                   failed=failed,skipped=skipped,free_GiB=free,stopping=stopping,finished=finished,
                   paused=P('PAUSE').exists(),low_disk=free<40,retries=retries,coverage_reversed_forward=coverage)
        save_status(state)
        if not active and (stopping or finished):break
        time.sleep(9)
    emit(event='dispatcher_end',**{k:state[k] for k in ('failed','skipped','finished')})

if __name__=='__main__':main()
