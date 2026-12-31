"""Fetch an official OGBench file with verified, restartable HTTP ranges."""
import concurrent.futures as cf, pathlib, sys, time, subprocess, re, zipfile
name=sys.argv[1]
assert name in ('visual-cube-single-play-v0.npz','visual-scene-play-v0.npz',
                'visual-cube-single-play-v0-val.npz','visual-scene-play-v0-val.npz')
url='https://rail.eecs.berkeley.edu/datasets/ogbench/'+name
root=pathlib.Path(__file__).resolve().parent/'downloads'
d=root/(name+'.parts')
d.mkdir(exist_ok=True,parents=True)
cmd=['curl.exe','-fsSL','--connect-timeout','15','--max-time','135']
hd=subprocess.check_output(cmd+['--retry','4','-I',url]).decode()
n=int(re.findall('(?im)^content-length: *(\\d+)',hd)[-1])
print(name,n,flush=True)
chunk=8*1024*1024
def fetch(start):
    end=min(n,start+chunk)-1
    path=d/str(start)
    if path.exists() and path.stat().st_size==end-start+1: return path
    tmp=d/(str(start)+'.tmp')
    for attempt in range(6):
        r=subprocess.run(cmd+['--range',f'{start}-{end}','-D','-','-o',str(tmp),url],stdout=subprocess.PIPE)
        if r.returncode==0 and f'content-range: bytes {start}-{end}/{n}' in r.stdout.decode().lower() and tmp.stat().st_size==end-start+1:
            tmp.replace(path)
            return path
        time.sleep(2+attempt)
    raise RuntimeError(start)
with cf.ThreadPoolExecutor(6) as pool:
    parts=[]
    for path in pool.map(fetch,range(0,n,chunk)):
        parts.append(path)
        if len(parts)%10==0:print('received',len(parts),'parts',flush=True)
final=root/(name+'.verified')
with final.open('wb') as f:
    for path in parts:f.write(path.read_bytes())
assert final.stat().st_size==n and zipfile.ZipFile(final).testzip() is None
print('Verified',final,flush=True)
