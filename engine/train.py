"""Standalone action-conditioned JEPA. Raw RGB and action input, no simulator state."""
import argparse, json, math, os, time, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from geometry import GeometryLoss
from ogdata import OGDataset


def log(event, **kw):
    print(json.dumps(dict(time=time.time(),event=event,**kw)),flush=True)


class Block(nn.Module):
    def __init__(self, d, heads, mlp, conditioned=False):
        super().__init__()
        self.heads=heads
        width=heads*64
        self.n1=nn.LayerNorm(d)
        self.n2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,width*3)
        self.proj=nn.Linear(width,d)
        self.ff=nn.Sequential(nn.Linear(d,mlp),nn.GELU(),nn.Linear(mlp,d))
        self.ada=nn.Sequential(nn.SiLU(),nn.Linear(d,6*d)) if conditioned else None

    def forward(self,x,a=None):
        b,t,d=x.shape
        y=self.n1(x)
        if a is not None:
            m,s,g,n,h,l=self.ada(a).chunk(6,-1)
            y=y*(1+s)+m
        q,k,v=self.qkv(y).view(b,t,3,self.heads,64).permute(2,0,3,1,4).unbind()
        z=F.scaled_dot_product_attention(q,k,v,is_causal=a is not None)
        z=self.proj(z.transpose(1,2).reshape(b,t,-1))
        x=x+(z if a is None else F.dropout(z*g,.1,self.training))
        y=self.n2(x)
        if a is None:return x+self.ff(y)
        return x+F.dropout(l*self.ff(y*(1+h)+n),.1,self.training)


class BlockActionEncoder(nn.Module):
    """Conv1d acts on channels within each packed action block, never across time."""
    def __init__(self, channels, width=192):
        super().__init__()
        self.mix = nn.Conv1d(channels, 10, 1)
        self.readout = nn.Sequential(nn.Linear(10, 4*width), nn.SiLU(), nn.Linear(4*width, width))

    def forward(self, actions):
        mixed = self.mix(actions.transpose(1, 2))
        return self.readout(mixed.transpose(1, 2))


def epoch_lr(base, epoch, epochs, ramp):
    """Epoch is zero-based. Keep the rate constant within the epoch."""
    if not (0 < ramp < epochs and 0 <= epoch < epochs):
        raise ValueError("invalid warmup or epoch")
    if epoch < ramp:
        return base * (epoch+1) / ramp
    return base * .5 * (1 + math.cos(math.pi*(epoch-ramp)/(epochs-ramp)))


class World(nn.Module):
    def __init__(self,adim,arm='warm',size=224,depth=12,pdepth=6,action_encoder='mlp'):
        super().__init__()
        d=192
        patch=14 if size%14==0 else 8
        self.size=size
        self.patch=nn.Conv2d(3,d,patch,stride=patch)
        self.register_buffer('rgb_mu',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('rgb_sd',torch.tensor([.229,.224,.225]).view(1,3,1,1))
        self.register_buffer('amu',torch.zeros(adim))
        self.register_buffer('asd',torch.ones(adim))
        self.pos=nn.Parameter(torch.randn(1,(size//patch)**2+1,d)*.02)
        self.cls=nn.Parameter(torch.randn(1,1,d)*.02)
        self.vit=nn.Sequential(*[Block(d,3,768) for _ in range(depth)])
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2048),nn.BatchNorm1d(2048),nn.GELU(),nn.Linear(2048,d))
        self.time=nn.Parameter(torch.randn(1,3,d)*.02)
        if action_encoder == 'conv':
            self.act = BlockActionEncoder(5*adim, d)
        elif action_encoder == 'mlp':
            self.act=nn.Sequential(nn.Linear(5*adim,d),nn.SiLU(),nn.Linear(d,d))
        else:
            raise ValueError("unknown action encoder")
        self.pred=nn.ModuleList([Block(d,16,2048,True) for _ in range(pdepth)])
        self.post=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2048),nn.GELU(),nn.Linear(2048,d))
        self.crit=GeometryLoss(geometry='hyperbolic' if arm.startswith('hyp') else 'euclidean')

    def encode(self,rgb):
        x=rgb.permute(0,3,1,2).float()/255.
        if x.shape[-2:]!=(self.size,self.size):
            x=F.interpolate(x,(self.size,self.size),mode='bilinear',align_corners=False)
        y=self.patch((x-self.rgb_mu)/self.rgb_sd).flatten(2).transpose(1,2)
        tokens=torch.cat((self.cls.expand(len(y),-1,-1),y),1)+self.pos
        return self.head(self.vit(tokens)[:,0]).float()

    def predict(self,z,a):
        x=z+self.time[:,:z.shape[1]]
        a=self.act(((a.reshape(len(a),-1,len(self.amu))-self.amu)/self.asd).reshape_as(a))
        for block in self.pred:x=block(x,a)
        return self.post(x[:,-1]).float()


def action_rank(model, history, actions, target):
    """D07. Compare two actions from the same context against the logged next frame.

    A different block can have an equivalent outcome. Ignore near-identical
    actions, and treat this as a surrogate, never as a simulator failure label.
    """
    if len(actions) < 2 or actions.ndim != 3 or actions.shape[1] != 3:
        raise ValueError("action ranking needs a batch of three-block histories")
    logged = actions[:, -1:]
    donor = logged.roll(shifts=1, dims=0)
    gap = (logged - donor).float().square().mean((1, 2)).sqrt()
    active = gap >= 0.1
    # Both branches see identical pixels, past actions and dropout-free
    # dynamics. Preserve the RNG stream of the original training loss.
    other = torch.cat((actions[:, :-1], donor), dim=1)
    training = model.pred.training
    try:
        model.pred.eval()
        with torch.autocast(device_type=history.device.type, dtype=torch.bfloat16,
                            enabled=history.is_cuda):
            preds = model.predict(torch.cat((history, history)), torch.cat((actions, other)))
    finally:
        model.pred.train(training)
    with torch.no_grad():
        goal = model.crit.project(target.detach())
    true, alt = model.crit.project(preds).chunk(2)
    delta = model.crit._distance(alt, goal) - model.crit._distance(true, goal)
    n = active.float().sum().clamp_min(1)
    loss = (F.softplus(-delta / 0.15) * active).sum() / n
    return dict(action_rank=loss, action_coverage=active.float().mean(),
                action_gap=(delta.detach() * active).sum() / n,
                action_accuracy=((delta.detach() > 0) & active).float().sum() / n)


def sigreg(z,n):
    # Gaussian characteristic-function test over random unit projections.
    z=z.float()
    dirs=F.normalize(torch.randn(z.shape[-1],n,device=z.device),dim=0)
    t=torch.linspace(0,3,17,device=z.device)
    g=torch.exp(-.5*t*t)
    phase=(z@dirs).unsqueeze(-1)*t
    err=(phase.cos().mean(0)-g).square()+phase.sin().mean(0).square()
    return len(z)*torch.trapezoid(err*g,t).mean()


def restore(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def load_model(path,device):
    entry=restore(path)
    meta=entry['meta']
    model=World(**{k:meta[k] for k in ('adim','arm','size','depth','pdepth')},
                action_encoder=meta.get('action_encoder', 'mlp'))
    model.load_state_dict(entry['state'])
    return model.to(device).eval(),meta


def save(out,model,opt,meta,step):
    tmp=out/'last.tmp'
    torch.save(dict(meta=meta,state=model.state_dict(),optimizer=opt.state_dict(),
                    step=step,cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()),tmp)
    os.replace(tmp,out/'last.pt')


def run(a):
    encoder = getattr(a, 'action_encoder', 'mlp')
    ramp = getattr(a, 'epoch_warmup', 0)
    if ramp and (a.steps or not 0 < ramp < a.epochs):
        raise ValueError("epoch warmup requires a fixed epoch schedule with a shorter warmup")
    if not ramp:
        vars(a).pop('epoch_warmup', None)
    if encoder == 'mlp':
        vars(a).pop('action_encoder', None)
    rank_weight = getattr(a, "action_rank_weight", 0.)
    if not math.isfinite(rank_weight) or rank_weight < 0 or (rank_weight and a.arm == 'warm'):
        raise ValueError("use a finite, nonnegative rank weight only for geometry arms")
    if not rank_weight:
        vars(a).pop('action_rank_weight', None)  # preserve D01 resume metadata
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'DONE').exists():return
    assert torch.cuda.is_available()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.set_num_threads(2)
    goal=50 if a.task=='scene' else 25
    ds=OGDataset(a.data,split='train',goal_offset=goal,stride=a.stride,cache_dir=a.cache_dir)
    dev=OGDataset(a.data,split='dev',goal_offset=goal,stride=a.stride,cache_dir=a.cache_dir)
    tr=ds.starts
    directions=np.ones(len(tr),dtype=np.int8)
    if a.labels:
        with np.load(a.labels,allow_pickle=False) as lab:
            for key,wanted in dict(task=a.task,seed=a.seed,split_seed=ds.seed,
                                   goal_offset=goal,arm='warm').items():
                if lab[key].item()!=wanted:
                    raise ValueError(f'wrong {key} for labels {a.labels}')
            tr=lab['starts'].astype(np.int64)
            if (tr.ndim!=1 or len(np.unique(tr))!=len(tr) or
                    not np.isin(tr,ds.starts).all() or
                    not np.array_equal(lab['triples'],tr[:,None]+[0,10,goal]) or
                    lab['labels'].shape!=tr.shape or not np.isin(lab['labels'],[-1,0,1]).all()):
                raise ValueError('invalid label windows')
            if 'graph' in a.arm or 'drop' in a.arm or 'filter' in a.arm:
                directions=lab['labels'].astype(np.int8)
                if 'drop' in a.arm:
                    directions=np.random.default_rng(a.seed+111).permutation((directions!=0).astype(np.int8))
                if 'filter' in a.arm:directions=(directions>0).astype(np.int8)
            else:directions=np.ones(len(tr),dtype=np.int8)
    elif any(s in a.arm for s in ('graph','drop','filter')):raise ValueError('labels required')
    if a.arm=='hyp_none':directions=np.zeros(len(tr),dtype=np.int8)
    assert len(tr)>=a.batch and len(tr)==len(directions)
    meta={**vars(a),'adim':int(ds.action_dim)}
    model=World(ds.action_dim,a.arm,a.size,a.depth,a.pdepth,action_encoder=encoder)
    ok=np.isin(ds.episode,ds.episode_ids)&(ds.step<ds.ends[ds.episode]-ds.begins[ds.episode])
    model.amu.copy_(torch.as_tensor(ds.actions[ok].mean(0)))
    model.asd.copy_(torch.as_tensor(ds.actions[ok].std(0)).clamp_min(.01))
    if a.init:
        prev=restore(a.init)
        assert prev['meta']['task']==a.task and prev['meta']['seed']==a.seed and prev['meta']['arm']=='warm'
        model.load_state_dict(prev['state'])
        del prev
    model.cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.001,fused=True)
    start=0
    if (out/'last.pt').exists():
        entry=restore(out/'last.pt')
        assert entry['meta']==meta,'resume config mismatch'
        model.load_state_dict(entry['state'])
        opt.load_state_dict(entry['optimizer'])
        start=entry['step']
        torch.set_rng_state(entry['cpu_rng'])
        torch.cuda.set_rng_state(entry['gpu_rng'])
        del entry
    log('init',meta=meta,n=len(tr),dev=len(dev),resume=start,coverage=float(np.mean(directions!=0)),
        neg=float(np.mean(directions<0)),params=sum(p.numel() for p in model.parameters()))
    # Cache raw 64x64 RGB once on device. Only split-specific row IDs enter a batch.
    images=torch.from_numpy(ds.observations).to('cuda')
    acts=torch.as_tensor(ds.actions,device='cuda')
    row=torch.as_tensor(tr,device='cuda')
    dd=torch.as_tensor(directions,device='cuda')
    off=torch.tensor([-10,-5,0,5,10,goal],device='cuda')
    if a.arm=='warm':off=off[:4]
    ao=torch.arange(-10,5,device='cuda')
    def encode(t):
        rgb=images[t[:,None]+off]
        ar=acts[t[:,None]+ao].reshape(len(t),3,-1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=model.encode(rgb.flatten(0,1)).reshape(len(t),len(off),-1)
            pred=model.predict(z[:,:3],ar)
        return z,pred
    devrows=np.random.default_rng(617).choice(dev.starts,size=min(512,len(dev)),replace=False)
    @torch.no_grad()
    def evaluate(step):
        model.eval()
        metrics=[]
        for t in torch.as_tensor(devrows,device='cuda').split(a.batch):
            z,pred=encode(t)
            y=z[:,3]
            d=torch.cdist(pred,y)
            dm=d if a.arm=='warm' else model.crit._distance(
                model.crit._project(pred),model.crit._project(y),pairwise=True)
            hit=(images[t[dm.argmin(1)]+5]==images[t+5]).flatten(1).all(1).float().mean()
            metrics.append(torch.stack(((pred-y).square().mean(),
                       (z[:,2]-y).square().mean(),y.std(0,unbiased=False).mean(),
                       (d.argmin(1)==torch.arange(len(t),device='cuda')).float().mean(),hit)))
        vals=torch.stack(metrics).mean(0).tolist()
        log('dev',step=step,mse=vals[0],copy_mse=vals[1],std=vals[2],retrieval=vals[3],
            metric_rgb_retrieval=vals[4])
        model.train()
    model.train()
    epoch_steps=len(tr)//a.batch
    steps=a.steps or a.epochs*epoch_steps
    log('ready',steps=steps,epoch_steps=epoch_steps,shape=list(images.shape))
    t0=time.monotonic()
    last=start
    totals=None
    warm=max(1,min(500,steps//10))
    for i in range(start,steps):
        if i%epoch_steps==0 or i==start:
            gen=torch.Generator(device='cuda').manual_seed(a.seed+100003*(i//epoch_steps))
            perm=torch.randperm(len(tr),generator=gen,device='cuda')
        if ramp:
            lr=epoch_lr(a.lr,i//epoch_steps,a.epochs,ramp)
        else:
            lr=a.lr*min((i+1)/warm,.5+.5*math.cos(math.pi*max(0,i-warm)/max(1,steps-warm)))
        opt.param_groups[0]['lr']=lr
        idx=perm[(i%epoch_steps)*a.batch:((i%epoch_steps)+1)*a.batch]
        opt.zero_grad(set_to_none=True)
        z,pred=encode(row[idx])
        if a.arm=='warm':
            terms={'loss':F.mse_loss(pred,z[:,3])}
        else:
            terms=model.crit(pred,z[:,3],z[:,2],z[:,4],z[:,5],dd[idx])
            if rank_weight:
                blocks = acts[row[idx, None]+ao].reshape(len(idx),3,-1)
                extra = action_rank(model, z[:, :3], blocks, z[:, 3])
                terms.update(extra)
                terms['loss'] = terms['loss'] + rank_weight * extra['action_rank']
            if a.arm.endswith('_local'):
                # Competing hypothesis. A 2-block label alone may be insufficient
                # for a 1-block decision. Compare both lags at fixed total weight.
                local=model.crit._cone(model.crit._project(z[:,2]),model.crit._project(z[:,3]),
                                       model.crit._project(z[:,5]),torch.ones_like(dd[idx]))
                terms['loss']=terms['loss']+.5*model.crit.cone_weight*(local['cone']-terms['cone'])
                terms['local_cone']=local['cone']
        # Per-frame tests avoid mixing temporal distributions.
        reg=sigreg(z[:,2],a.projections)
        loss=terms['loss']+.06*reg
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        vals={**terms,'total':loss,'sigreg':reg,'grad':grad}
        stat=torch.stack([v.detach() for v in vals.values()])
        totals=stat if totals is None else totals+stat
        step=i+1
        save_now=step%a.save_every==0 or step==steps
        if step in (1,10) or step%50==0 or save_now:
            metrics=(totals/(step-last)).tolist()
            if not all(math.isfinite(v) for v in metrics):raise FloatingPointError(metrics)
            elapsed=time.monotonic()-t0
            log('train',step=step,steps=steps,lr=lr,window_s=elapsed,examples_per_s=(step-last)*a.batch/elapsed,
                peak_GB=torch.cuda.max_memory_allocated()/1e9,**dict(zip(vals,metrics)))
            last=step
            totals=None
            if (out/'STOP').exists() or Path('STOP').exists():
                save(out,model,opt,meta,step)
                raise SystemExit(75)
            if save_now:
                evaluate(step)
                save(out,model,opt,meta,step)
            t0=time.monotonic()
    (out/'DONE').write_text(str(steps))
    log('done',step=steps)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('task','data','arm','out'):p.add_argument('--'+k,required=True)
    for k,v in dict(seed=42,size=224,depth=12,pdepth=6,batch=128,epochs=10,
                    steps=0,save_every=1000,projections=1024,stride=5).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--lr',type=float,default=3e-5)
    p.add_argument('--action-rank-weight',type=float,default=0.)
    p.add_argument('--action-encoder',choices=('mlp','conv'),default='mlp')
    p.add_argument('--epoch-warmup',type=int,default=0,help='positive enables epoch-level warmup and cosine')
    p.add_argument('--cache-dir',default='/dev/shm/hj27')
    p.add_argument('--init')
    p.add_argument('--labels')
    run(p.parse_args())
