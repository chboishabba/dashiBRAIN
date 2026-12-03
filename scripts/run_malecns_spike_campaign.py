"""Resumable native spike episode supervisor. Each child is hard bounded;
completed state+emission shards remain immutable. No background work.
"""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
import torch
from scripts.run_malecns_e8_teacher import sha

def publish(p,v):
    temp=p.with_name(p.name+".partial")
    with temp.open("x") as f:
        json.dump(v,f,allow_nan=False,indent=2);f.flush();os.fsync(f.fileno())
    os.link(temp,p);temp.unlink()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--timeout",type=float,default=90.);p.add_argument("--max-ticks",type=int,default=10000)
    p.add_argument("--max-children",type=int,default=4);a=p.parse_args()
    if not 10<=a.timeout<=90 or not 1<=a.max_children<=128 or not 1<=a.max_ticks<=10000:
        raise ValueError("registered child budget")
    m=a.manifest.resolve();ms=sha(m);d=a.directory.resolve();d.mkdir(parents=True,exist_ok=True)
    with (d/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        reg=dict(manifest_sha=ms,timeout=a.timeout,max_ticks=a.max_ticks)
        if (d/"registration.json").exists():
            if json.loads((d/"registration.json").read_bytes())!=reg:raise ValueError("registration changed")
        else:
            if any(x.name!="lock" for x in d.iterdir()):raise ValueError("unregistered output")
            publish(d/"registration.json",reg)
        parent=None;prev=None;end=0;final=None;chain=[];start=time.monotonic();new=0
        for i in range(100000):
            dest=d/f"shard_{i:06d}.pt";receipt=dest.with_suffix(".json")
            if receipt.exists():
                r=json.loads(receipt.read_bytes())
                if r["sha256"]!=sha(dest) or r["parent_sha"]!=parent or r["begin"]!=end or r["manifest_sha"]!=ms:
                    raise ValueError("changed shard receipt")
            else:
                if dest.exists():raise ValueError("orphan checkpoint; preserve and inspect")
                if new>=a.max_children:break
                cmd=[sys.executable,"-m","scripts.run_malecns_spike_source","run","--manifest",str(m),
                     "--manifest-sha",ms,"--output",str(dest),"--max-ticks",str(a.max_ticks),
                     "--soft-seconds",str(min(65.,a.timeout*.7))]
                if prev:cmd+=["--parent",str(prev),"--parent-sha",parent]
                subprocess.run(cmd,check=True,timeout=a.timeout);new+=1
                q=torch.load(dest,map_location="cpu",weights_only=True,mmap=True)
                if q["schema"]!="malecns.spike-shard.v1" or q["manifest_sha"]!=ms or q["parent_sha"]!=parent or q["begin"]!=end or not end<=q["end"]<=q["final"] or (q["end"]==end and q.get("refinement_required") is None):
                    raise ValueError("child chain identity")
                r=dict(manifest_sha=ms,parent_sha=parent,begin=end,end=q["end"],final=q["final"],sha256=sha(dest),refinement_required=q.get("refinement_required"));del q
                publish(receipt,r)
            if final is None:final=r["final"]
            if r.get("refinement_required") is not None:
                if not end<=r["end"]<final or r["final"]!=final:raise ValueError("refused prefix extent")
                print(json.dumps(dict(status="refinement_required",tick=r["end"],receipt=r,checkpoint=str(dest))),flush=True)
                return
            if not end<r["end"]<=final or r["final"]!=final:raise ValueError("clock extent")
            end=r["end"];parent=r["sha256"];prev=dest
            chain.append(dict(path=str(dest),sha256=parent))
            elapsed=time.monotonic()-start
            print(json.dumps(dict(tick=end,total=final,children=new,elapsed=elapsed)),flush=True)
            if end==final:
                result=dict(manifest_sha=ms,shards=chain,final=final)
                if (d/"complete.json").exists():
                    if json.loads((d/"complete.json").read_bytes())!=result:raise ValueError("completion changed")
                else:publish(d/"complete.json",result)
                break
        print(json.dumps(dict(status="complete" if final is not None and end==final else "in_progress",tick=end,total=final)),flush=True)
if __name__=="__main__":main()
