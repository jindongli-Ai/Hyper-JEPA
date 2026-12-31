"""Prepare an independently verified 100-episode smoke test during full-file transfer.
Only trusted, locally ZIP-verified public files supply the episode digest and controls.
No checkpoint or graph produced here is used to initialize a full experiment.
"""
import argparse, hashlib, struct, zipfile, zlib, os
from pathlib import Path
import numpy as np
from ogdata import _select

def digest(x):return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()

def prepare(path, output):
    dev = _select(path,"dev",1000,42,.1)
    train = _select(path,"train",1000,42,.1)
    ids = np.empty(100, np.int64)
    ids[_select(path,"dev",100,42,.1)] = dev[:10]
    ids[_select(path,"train",100,42,.1)] = train[:90]
    n = 1001
    rows = (ids[:,None]*n+np.arange(n)).ravel()
    with np.load(path, allow_pickle=False) as f:
        assert np.array_equal(np.flatnonzero(f["terminals"]),np.arange(n-1,1001000,n))
        data = {k:f[k][rows] for k in f.files if k!="observations"}
    hashes={}
    with zipfile.ZipFile(path) as z, z.open('observations.npy') as f:
        assert np.lib.format.read_magic(f)==(1,0)
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        assert shape==(1001000,64,64,3) and not fortran and dtype==np.uint8
        for i in range(int(ids.max())+1):
            raw=f.read(n*64*64*3)
            if i in ids:hashes[i]=hashlib.sha256(raw).hexdigest()
    np.savez_compressed(output,ids=ids,hashes=np.array([hashes[i] for i in ids]),**data)
    print(output,ids.max(),digest(data["actions"]),flush=True)

def build(path, meta, output):
    with np.load(meta, allow_pickle=False) as f:
        ids=f["ids"]; hashes=f["hashes"]
        data={k:f[k] for k in f.files if k not in ('hashes','ids')}
    for split in ['train','dev']:
        assert np.isin(ids[_select(path,split,100,42,.1)],_select(path,split,1000,42,.1)).all()
    n=1001
    x=np.empty((100,n,64,64,3),np.uint8)
    with path.open('rb') as f:
        assert f.read(4)==b'PK\x03\x04'
        header=f.read(26)
        assert struct.unpack_from('<H',header,4)[0]==8
        namelen,extra=struct.unpack_from('<HH',header,22)
        assert f.read(namelen)==b'observations.npy'
        f.read(extra)
        decoder=zlib.decompressobj(-15)
        buf=bytearray()
        def take(count):
            while len(buf)<count:
                chunk=f.read(128*1024)
                if not chunk:raise EOFError("prefix not available yet")
                buf.extend(decoder.decompress(chunk))
            raw=buf[:count];del buf[:count];return raw
        assert take(8)==b'\x93NUMPY\x01\x00'
        take(int.from_bytes(take(2),'little'))
        for i in range(int(ids.max())+1):
            raw=take(n*64*64*3)
            if i not in ids:continue
            j=np.flatnonzero(ids==i).item()
            if hashlib.sha256(raw).hexdigest()!=hashes[j]:raise IOError(f'bad RGB digest at episode {i}')
            x[j]=np.frombuffer(raw,dtype=np.uint8).reshape(n,64,64,3)
    tmp=output.with_suffix('.tmp')
    with tmp.open('xb') as f:np.savez(f,observations=x.reshape(-1,64,64,3),source_episode_ids=ids,**data)
    os.replace(tmp,output)
    print(output,len(ids),'episodes checked, action hash:',digest(data['actions']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','build'])
    p.add_argument('source',type=Path)
    p.add_argument('meta',type=Path)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.mode=='prepare':prepare(args.source,args.meta)
    else:build(args.source,args.meta,args.out)
