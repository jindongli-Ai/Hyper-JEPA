"""Write a reproducible dev snapshot. Only completely evaluated plans are compared."""
import datetime, hashlib, json, os
from pathlib import Path
from compare_dev import compare

def save(dest,data):
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(tmp,dest)

def summary():
    result=dict(time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                implementations={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                                 for f in sorted(Path('engine').glob('*.py'))},tasks={})
    for task in ('cube','scene'):
        for suffix in ('smoke','42','1337','3407'):
            small=suffix=='smoke'
            k=task+'_smoke' if small else task+suffix
            audit=Path('eval',task+('_smoke' if small else '')+'_audit.jsonl')
            if not audit.is_file():continue
            if len(audit.read_text().splitlines())!=(40 if small else 100):continue
            warm=Path('eval',k+'_w42' if small else task+'_w'+suffix)
            def ready(path):
                s=path/'summary.json'
                return s.exists() and json.loads(s.read_text())['complete']
            models=[Path('eval',k+'_'+arm) for arm in ('hyp_time','hyp_graph','euc_time','euc_graph',
                                                        'hyp_drop','hyp_filter','hyp_none')]
            models=[m for m in models if ready(m)]
            row={}
            for name,paths in [('warm',[warm] if ready(warm) else []),('geometry',models)]:
                if not paths and name=='geometry':continue
                report=compare(paths,audit=audit,reps=10000,seed=42)
                row[name]=report
                print(k,name,{a:v["wins"] for a,v in report['audit_windows']['all']['arms'].items()},
                      'initially unsolved:',{a:v["wins"] for a,v in
                      report['audit_windows']['initially_unsolved'].get('arms',{}).items()})
            lab=Path('logs',k+'_labels.log')
            if lab.exists():
                for s in lab.read_text().splitlines():
                    if not s.startswith('{'):continue
                    record=json.loads(s)
                    if record.get('stage')=='labels_written':
                        row['labels']=record
            result['tasks'][k]=row
    return result

if __name__=='__main__':
    save(Path('run/paired_dev.json'),summary())
