"""Tidy completed JEPA pilots only. Dry run unless --apply is specified."""
import argparse, datetime, fcntl, hashlib, json, os, re, shutil, tempfile
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SHM = Path('/dev/shm/hj27')
RUN = ROOT/'run'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):h.update(buf)
    return h.hexdigest()

def check(p):
    base=ROOT if p.is_relative_to(ROOT) else SHM
    if not p.is_relative_to(base) or p.resolve()!=p or not p.is_file() or p.stat().st_nlink!=1:
        raise ValueError(p)
    if str(p) in in_use:
        raise ValueError(f'file in use {p}')

def measure(p):
    s=p.stat()
    return dict(dev=s.st_dev, ino=s.st_ino, mtime=s.st_mtime_ns, bytes=s.st_size, allocated=s.st_blocks*512)

def record(row):
    if apply:
        with manifest.open('a') as f:
            print(json.dumps(row),file=f,flush=True)
            os.fsync(f.fileno())
    records.append(row)

def discard(p,kind):
    check(p)
    old=measure(p)
    if apply:
        if old!=measure(p):raise ValueError('file changed')
        p.unlink()
    record(dict(path=str(p),kind=kind,old=old,saved=old['bytes'],allocated=old['allocated']))

def compact(task,arm):
    folder=RUN/(task+'_'+arm)
    p=folder/'last.pt'
    check(p)
    before=measure(p)
    ck=torch.load(p,map_location='cpu',weights_only=True)
    if 'optimizer' not in ck:return
    assert task in ('clean','noisy') and ck['meta']['task']==task and ck['meta']['seed']==42
    assert ck['meta']['out']==str(folder.relative_to(ROOT))
    assert ck['meta']['arm']==('warm' if arm=='w42' else arm)
    assert ck['step']==int((folder/'DONE').read_text())==980
    if not apply:
        print('eligible',folder.name,before['bytes']);return
    orig=sha(p)
    slim={k:ck[k] for k in ('meta','state','step')}
    slim['original_sha256']=orig
    with tempfile.NamedTemporaryFile(dir=folder,delete=False,prefix='inference.') as f:
        tmp=Path(f.name)
        torch.save(slim,f)
        f.flush();os.fsync(f.fileno())
    new=torch.load(tmp,map_location='cpu',weights_only=True)
    assert new['state'].keys()==ck['state'].keys() and ck['meta']==new['meta'] and new['step']==ck['step']
    for k,x in ck['state'].items():
        y=new['state'][k]
        assert x.dtype==y.dtype and x.shape==y.shape and torch.equal(x,y)
    assert measure(p)==before and 0<tmp.stat().st_size<before['bytes']
    after=measure(tmp)
    new_hash=sha(tmp)
    os.replace(tmp,p)
    record(dict(path=str(p),kind='grid_optimizer',old=before,old_sha256=orig,new_sha256=new_hash,
                tensors=len(new['state']),saved=before['bytes']-after['bytes'],
                allocated=before['allocated']-after['allocated']))

def run():
    for key,label_name in [
        ('clean','clean'),('noisy','noisy'),('cube_smoke','cube_smoke_labels'),
        ('scene_smoke','scene_smoke_labels'),('cube42','cube42'),('scene42','scene42'),
        ('cube1337','cube1337'),('scene1337','scene1337'),('cube3407','cube3407'),('scene3407','scene3407')]:
        feature=RUN/(key+'_features.npz')
        label=RUN/(label_name+'.npz')
        if not feature.exists() or not label.exists():continue
        if key+'_labels' in status['active']:continue
        check(label)
        with np.load(label,allow_pickle=False) as lab, np.load(feature,allow_pickle=False) as cache:
            assert np.array_equal(lab['starts'],cache['starts'])
            assert len(lab['starts'])==len(lab['labels'])>0
            assert np.isin(lab['labels'],[0,1,-1]).all()
            assert all(lab[k].item()==cache[k].item() for k in ('seed','task','goal_offset','split_seed'))
            assert lab['task'].item() in ['cube','scene','clean','noisy']
            assert key.startswith(lab['task'].item())
        discard(feature,'feature_cache')
    for task in ('clean','noisy'):
        arms=grid[task]['models']
        assert not grid[task]['pending'] and len(arms)==(11 if task=='clean' else 12)
        for arm in sorted(arms):
            if not re.fullmatch('w42|(?:euc|hyp)_(?:time|graph|drop|filter|none)(?:_local)?',arm):raise ValueError(arm)
            compact(task,arm)
    for task in ('cube','scene'):
        assert (ROOT/'data'/(task+'_meta.npz')).is_file()
        assert (ROOT/'data'/('visual-'+('cube-single' if task=='cube' else 'scene')+'-play-v0.npz')).stat().st_size>10**9
        for model in (ROOT/'eval').glob(task+'_smoke_*/summary.json'):
            assert json.loads(model.read_text())['complete']
    for p in SHM.iterdir():
        if re.fullmatch(r'(?:cube_smoke|scene_smoke)\.npz|(?:cube_smoke|scene_smoke|clean|noisy)\.(?:observations|qpos|qvel|button_states)\.[a-f0-9]{16}\.npy',p.name):
            discard(p,'shm_pilot')
    for task in ('cube-single','scene'):
        for variant in ('','-val'):
            p=ROOT/'data'/f'visual-{task}-play-v0{variant}.npz.part'
            if p.exists() and p.stat().st_size==0:discard(p,'empty_transfer')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--apply',action='store_true')
    apply=parser.parse_args().apply
    os.umask(0o077)
    assert Path.cwd()==ROOT==ROOT.resolve() and SHM.resolve()==SHM and __debug__
    assert shutil.disk_usage(ROOT).free>50*1024**3
    records=[]; locks=[]
    for name in ('grid_queue','grid_extra','cube_smoke','scene_smoke','compact_pilots'):
        f=(RUN/(name+'.lock')).open('a+b')
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
    in_use=set()
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            for fd in (proc/'fd').iterdir():
                try:in_use.add(os.readlink(fd))
                except OSError:pass
            for line in (proc/'maps').read_text().splitlines():
                if str(SHM) in line or str(RUN) in line:in_use.add(line.split()[-1])
        except OSError:pass
    status=json.loads((RUN/'queue_status.json').read_text())
    grid=json.loads((RUN/'grid_scores.json').read_text())['conditions']
    manifest=RUN/('cleanup_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.jsonl')
    run()
    for k in sorted({r['kind'] for r in records}):
        rows=[r for r in records if r['kind']==k]
        print(k,len(rows),sum(r['saved'] for r in rows),sum(r['allocated'] for r in rows))
    if apply:print('manifest',manifest)
