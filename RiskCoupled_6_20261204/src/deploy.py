"""Export and execute a self-contained student checkpoint with no teacher calls."""
import argparse
import csv
import json
import time

import numpy as np
import torch

from rc3kernel import ROOT,RiskComposition,SEEDS,load,draw
from student import read,SupportedChain,ScaleHead,scale_reference,summarize_prefix
from stage_train import ExtraHistory
from terminal import FrozenTerminal
from native import Native,checkpoint
from distill import chain_file
from evaluate import macro_head,table_with,setups


def export(n,seed,steps,distilled=False):
    root=ROOT/'results'
    a,x,y,ids,slot,ch=read(n,seed)
    selection=json.loads((root/f'selected_{"distilled_" if distilled else ""}{n}_{steps}.json').read_text())
    b,scale,last,arm=next(row for row in setups(n,steps,steps<12) if row[-1]==selection['winner'])
    if b!='original':
        ch.base.load_state_dict(torch.load(chain_file(n,seed,b,steps),map_location='cuda',weights_only=True))
    sc=macro_head(n,seed,x.shape[-1],scale,steps)
    state=dict(width=n,seed=seed,features=x.shape[-1],steps=steps,arm=arm,terminal=last,
               edges=torch.as_tensor(a['edges']),ids=ids.cpu(),chain=ch.base.state_dict(),scale=None if sc is None else sc.state_dict())
    if last=='native':
        state['native']=torch.load(checkpoint(n,seed,selection['native']),map_location='cpu',weights_only=True)
    else:
        term=FrozenTerminal(n,seed,x.shape[-1])
        state.update(anchor=term.anchor.state_dict(),grade=term.grade.state_dict(),tail=term.tail.state_dict())
    file=root/f'{"distilled" if distilled else "student"}_bundle_{n}_{seed}_{steps}.pt'
    torch.save(state,file)
    return file


class Deployed:
    def __init__(self,filename,device='cuda'):
        from rc3kernel import CompositionHead
        from severity import SeverityHead
        from extreme import ExtremeHead
        w=torch.load(filename,map_location=device,weights_only=True)
        n=w['width']; f=w['features']
        base=RiskComposition('composition',n,'stocks').to(device)
        base.extra_features=ExtraHistory(f-14).to(device)
        base.load_state_dict(w['chain'])
        self.chain=SupportedChain(base,w['edges'].cpu().numpy()).eval()
        self.ids=w['ids']
        self.steps=w['steps']
        self.scale=None
        if w['scale'] is not None:
            self.scale=ScaleHead(f,n).to(device).eval()
            self.scale.load_state_dict(w['scale'])
        self.style=w['terminal']
        if self.style=='native':
            self.decoder=Native(f).to(device).eval()
            self.decoder.load_state_dict(w['native'])
        else:
            self.decoder=FrozenTerminal.__new__(FrozenTerminal)
            self.decoder.anchor=CompositionHead(2,f,True).to(device).eval()
            self.decoder.grade=SeverityHead(f,'modes').to(device).eval()
            self.decoder.tail=ExtremeHead(f,'joint_tail').to(device).eval()
            for name in ('anchor','grade','tail'):
                getattr(self.decoder,name).load_state_dict(w[name])

    @torch.inference_mode()
    def sample(self,x,slot,paths,generator):
        z=self.chain.generate_prefix(x,self.ids,slot,self.steps,paths,generator)
        k=x.shape[1]
        j=table_with(self.scale,x,summarize_prefix(z),scale_reference(z[3],z[1])[0],paths)
        c=draw(j.exp().flatten(1),generator)
        m=c//k; count=c%k
        h=x[:,:-1].repeat_interleave(paths,0)
        if self.style=='native':
            _,industry=self.decoder.sample(h,self.ids[:-1],m,count,self.chain.valid[z[-1],:-1],generator)
        else:
            _,industry=self.decoder.sample(self.chain,z,h,self.ids,m,count,generator)
        return torch.cat((industry,m[:,None]),1).reshape(len(x),paths,k)


def benchmark(n,steps,paths):
    root=ROOT/'results'
    file=root/'timing.csv'
    records=[]
    if file.exists():
        with file.open(newline='',encoding='utf-8') as f:
            records=[r for r in csv.DictReader(f) if (int(r['width']),int(r['steps']))!=(n,steps)]
    for seed in SEEDS:
        export(n,seed,steps)
    model=Deployed(root/f'student_bundle_{n}_42_{steps}.pt')
    a,x,y,ids=load(n,True)
    slot=torch.as_tensor(a['slot'],device=x.device)
    val=np.flatnonzero(a['split']==1)[:8]
    rng=torch.Generator(device=x.device).manual_seed(623771)
    from strong_ar import StrongAR
    from terminal import V5
    from finance import prepare,decode_returns
    ar=StrongAR(x.shape[-1]).cuda().eval()
    ar.load_state_dict(torch.load(V5/'results'/f'arplus_{n}_42.pt',map_location='cuda',weights_only=True))
    panel,index_fit,factor_fit,tail_fit,marginals,edges,portfolios,_,volatility=prepare(n)
    cpu_rng=np.random.default_rng(24519)
    for b in (1,8):
        h=x[val[:b]]; s=slot[val[:b]]
        v=model.chain.valid[s]
        options={'student':lambda:model.sample(h,s,paths,rng),
                 'arplus':lambda:torch.cat((ar.paths(h,ids,paths//2,rng,valid=v),ar.paths(h,ids,paths-paths//2,rng,reverse=True,valid=v)),1)}
        for name,f in options.items():
            times=[]
            end_to_end=[]
            for i in range(9):
                torch.cuda.synchronize(); start=time.perf_counter(); z=f(); torch.cuda.synchronize()
                token_time=time.perf_counter()-start
                bins=z.cpu().numpy()
                losses=[]
                for j,row in enumerate(val[:b]):
                    ret=decode_returns('independent',marginals,edges,bins[j,:,:-1],bins[j,:,-1],
                                       int(panel['slot'][row]),int(volatility[row]),index_fit,factor_fit,tail_fit,cpu_rng)
                    losses.append(-ret@portfolios.T)
                if i>=2:
                    times.append(1000*token_time/b)
                    end_to_end.append(1000*(time.perf_counter()-start)/b)
                if not v[:,None].expand(-1,paths,-1,-1).gather(-1,z[...,None]).all():
                    raise RuntimeError('Illegal token during exported inference.')
            records.append(dict(width=n,steps=steps,model=name,batch=b,paths=paths,median_ms=np.median(times),
                                min_ms=np.min(times),max_ms=np.max(times),median_e2e_ms=np.median(end_to_end),
                                min_e2e_ms=np.min(end_to_end),max_e2e_ms=np.max(end_to_end),hardware=torch.cuda.get_device_name()))
            print(n,steps,name,b,round(np.median(times),2),round(np.median(end_to_end),2),flush=True)
    with file.open('w',newline='',encoding='utf-8') as handle:
        w=csv.DictWriter(handle,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('width',type=int)
    p.add_argument('--steps',type=int,nargs='+',default=[12])
    p.add_argument('--paths',type=int,default=384)
    p.add_argument('--distilled-export',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(3)
    for step in a.steps:
        if a.distilled_export:
            for seed in SEEDS:
                export(a.width,seed,step,True)
        else:
            benchmark(a.width,step,a.paths)
