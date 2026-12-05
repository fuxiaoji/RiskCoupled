"""Fit severity on generated prefixes and evaluate fixed-calendar historical forecasts."""
import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from rc3kernel import (ROOT, V3, V4, SEEDS, CompositionHead, load, read_old, rollout, terminal_cell,
                       draw, score_count, allocate)
from severity import SeverityHead, empirical_grades, severity_logprob, sample_severity


ARMS = ('legacy', 'uniform', 'empirical', 'temp', 'product', 'direct', 'factor', 'modes')
SCORES = ('joint_nll','identity_nll','severity_nll','conditional_rps','asset_brier','pair_brier',
          'extreme_pair_brier','extreme_breadth_brier','pred_extreme_breadth','observed_extreme_breadth')


def model_for(n, seed, flavor):
    panel, x, y, ids = load(n, flavor == 'rolling')
    base = read_old(n, 'composition', seed).requires_grad_(False)
    if flavor == 'rolling':
        from stage_train import apply_dense
        apply_dense(base, n, seed, x.shape[-1])
        base.requires_grad_(False)
    return panel, x, y, ids, base


def ident_model(n, seed, flavor, features, require=True):
    old = V3/'results'/f'head_{n}_{seed}_{int(n == 128)}_two_joint.pt'
    if not old.exists():
        old = V3/'results'/f'head_{min(n,64)}_{seed}_0_two_joint.pt'
    fresh = ROOT/'results'/f'identity_{n}_{seed}.pt'
    if not fresh.exists():
        fresh=V4/'results'/fresh.name
    path = fresh if flavor == 'rolling' and require else old
    anchor = CompositionHead(2, features, True).cuda().eval()
    values = torch.load(path, map_location='cuda', weights_only=True)
    for name in ('context.0.weight', 'base_delta.weight'):
        if values[name].shape[-1] < features:
            values[name] = F.pad(values[name], (0, features-values[name].shape[-1]))
    anchor.load_state_dict(values)
    return anchor


def exact_identity(odds, weights, flags):
    count = flags.sum(-1)[:, None].expand(-1, odds.shape[1])
    log_count, _ = score_count(odds, count)
    term = F.logsigmoid(torch.where(flags[:,None], odds, -odds)).sum(-1) - log_count
    return (weights + term).logsumexp(-1)


def draw_identity(odds, weights, count, generator):
    z = draw(weights.exp(), generator)
    chosen = odds[torch.arange(len(z), device=z.device), z]
    _, tree = score_count(chosen, count)
    return allocate(tree, count, generator, odds.shape[-1])


def cached(n, seed, flavor, steps, split, paths, x, y, ids, panel, base):
    file = ROOT/'results'/f'cache_{n}_{seed}_{flavor}_{steps}_{split}_{paths}.pt'
    if (V4/'results'/file.name).exists():
        return torch.load(V4/'results'/file.name, weights_only=True, map_location='cpu')
    if file.exists():
        return torch.load(file, weights_only=True, map_location='cpu')
    generator = torch.Generator(device='cuda').manual_seed(seed + 40003 + split + 19*steps)
    indices = np.flatnonzero(panel['split'] == split)
    data = {k:[] for k in ('base','old','cell')}
    with torch.no_grad():
        for start in range(0, len(indices), 48):
            batch = indices[start:start+48]
            label = y[batch].repeat_interleave(paths, 0)
            output = rollout(base, x[batch], ids, steps, paths, generator)
            b, old, _, cell, _ = terminal_cell(base, output, label[:,-1], (label[:,:-1]<2).sum(-1))
            data['base'].append(b.reshape(len(batch), paths, n, 7).half().cpu())
            data['old'].append(old.reshape(len(batch), paths, n, 7).half().cpu())
            data['cell'].append(cell.reshape(len(batch), paths).float().cpu())
    result = {k:torch.cat(v) for k,v in data.items()}
    result['index'] = torch.tensor(indices)
    torch.save(result, file)
    print('prefixes', n, seed, flavor, steps, split, paths, len(indices), flush=True)
    return result


def inputs(data, index, x, y):
    ti = data['index'][index].cuda()
    p, n = data['base'].shape[1:3]
    hist = x[ti,:-1].repeat_interleave(p,0)
    label = y[ti].repeat_interleave(p,0)
    raw = data['base'][index].reshape(-1,n,7).cuda().float()
    old = data['old'][index].reshape(-1,n,7).cuda().float()
    return ti, p, hist, label, raw, old, data['cell'][index].cuda()


def identity_parts(head, hist, ids, labels, raw, old):
    flags = labels[:,:-1] < 2
    odds, grades, mode = head(raw, old, hist, labels[:,-1], flags.sum(-1), ids)
    return exact_identity(odds, mode, flags), grades[:,0]


def fit_identity(n, seed, x, y, ids, train, val):
    dest = ROOT/'results'/f'identity_{n}_{seed}.pt'
    if dest.exists():
        return
    head = ident_model(n,seed,'rolling',x.shape[-1],False)
    opt = torch.optim.AdamW(head.parameters(), lr=.0025, weight_decay=.025)
    gen = torch.Generator().manual_seed(2785 + seed)

    def objective(data, index):
        _, p, hist, label, raw, old, cell = inputs(data,index,x,y)
        identity, grades = identity_parts(head,hist,ids,label,raw,old)
        grade = grades.gather(-1,label[:,:-1,None]).squeeze(-1).sum(-1)
        joint = (cell + (identity+grade).reshape(-1,p)).logsumexp(-1)
        iid = (cell + identity.reshape(-1,p)).logsumexp(-1)
        offset = cell.logsumexp(-1)
        return ((offset-joint) + .2*(offset-iid)).mean()/n

    best = float('inf')
    for step in range(241):
        if step % 40 == 0:
            with torch.no_grad():
                loss = float(np.mean([float(objective(val,sl)) for sl in torch.arange(len(val['index'])).split(16)]))
            if loss < best:
                best = loss
                torch.save(head.state_dict(), dest)
        if step == 240:
            break
        index = torch.randint(len(train['index']),(24,),generator=gen)
        loss = objective(train,index)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
        opt.step()
    print('identity', n, seed, best, flush=True)


def severity_data(data, head, x, y, ids):
    weights, grades = [], []
    with torch.no_grad():
        for batch in torch.arange(len(data['index'])).split(36):
            _, p, hist, label, raw, old, cell = inputs(data,batch,x,y)
            identity, ref = identity_parts(head,hist,ids,label,raw,old)
            weights.append((cell+identity.reshape(-1,p)).cpu())
            grades.append(ref.reshape(len(batch),p,len(ids)-1,7).half().cpu())
    return dict(index=data['index'],weight=torch.cat(weights),reference=torch.cat(grades))


def grade_loss(model,data,index,x,y,ids,emp):
    idx = data['index'][index].cuda()
    p = data['reference'].shape[1]
    d = len(ids)-1
    h = x[idx,:-1].repeat_interleave(p,0)
    label = y[idx].repeat_interleave(p,0)
    ref = data['reference'][index].reshape(-1,d,7).cuda().float()
    weight = data['weight'][index].cuda()
    q,g = model(h,ids[:-1],label[:,-1],label[:,:-1]<2,ref,emp)
    lp = severity_logprob(q,g,label[:,:-1]).reshape(-1,p)
    return (weight.logsumexp(-1) - (weight+lp).logsumexp(-1)).mean()/d


def fit(n, seed, flavor, grids, budget):
    model_info = model_for(n,seed,flavor)
    panel,x,y,ids,base = model_info
    cache = {}
    train_paths = 8 if flavor == 'frozen' else 6
    val_paths = 32 if n == 64 else 24
    for steps in grids:
        name = f'{n}_{seed}_{flavor}_{steps}'
        if (ROOT/'results'/f'validation_{name}.json').exists():
            continue
        to = time.perf_counter()
        tr = cached(n,seed,flavor,steps,0,train_paths,x,y,ids,panel,base)
        va = cached(n,seed,flavor,steps,1,val_paths,x,y,ids,panel,base)
        if flavor == 'rolling':
            fit_identity(n,seed,x,y,ids,tr,va)
        identity = ident_model(n,seed,flavor,x.shape[-1])
        train,val = (severity_data(v,identity,x,y,ids) for v in (tr,va))
        emp = empirical_grades(y[panel['split']==0])
        rng = torch.Generator().manual_seed(90389 + seed + steps)
        result = {}
        for arm in ARMS:
            torch.manual_seed(seed+2953)
            model = SeverityHead(x.shape[-1],arm).cuda()
            tic = time.perf_counter()
            params = sum(t.numel() for t in model.parameters())
            opt = torch.optim.AdamW(model.parameters(),lr=.0028,weight_decay=.025) if params else None
            best = float('inf')
            vals = []
            for step in range(budget+1 if opt else 1):
                if step % 40 == 0:
                    with torch.no_grad():
                        vals.append([step,float(np.mean([float(grade_loss(model,val,sl,x,y,ids,emp)) for sl in torch.arange(len(val['index'])).split(16)]))])
                    if vals[-1][1] < best:
                        best = vals[-1][1]
                        if params:
                            torch.save(model.state_dict(), ROOT/'results'/f'severity_{name}_{arm}.pt')
                if not opt or step == budget:
                    break
                batch = torch.randint(len(train['index']),(28,),generator=rng)
                loss = grade_loss(model,train,batch,x,y,ids,emp)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
            result[arm] = dict(best=best, curve=vals, parameters=params, seconds=time.perf_counter()-tic)
            print('severity',name,arm,best,flush=True)
        (ROOT/'results'/f'validation_{name}.json').write_text(json.dumps(result,indent=2))
        print('Fit', name, round(time.perf_counter()-to,1),flush=True)


def select(n, flavor, steps, seeds):
    stats = [json.loads((ROOT/'results'/f'validation_{n}_{seed}_{flavor}_{steps}.json').read_text()) for seed in seeds]
    ranking = {a:float(np.mean([s[a]['best'] for s in stats])) for a in ARMS}
    arm = min(ranking,key=ranking.get)
    target = ROOT/'results'/f'selected_{n}_{flavor}_{steps}.json'
    target.write_text(json.dumps(dict(arm=arm,validation=ranking),indent=2))
    return arm


def load_severity(n, seed, flavor, steps, features, arm):
    if arm=='shared':
        file=ROOT/'results'/f'shared_{n}_{seed}_{flavor}.pt'
        if not file.exists():
            file=V4/'results'/file.name
        ckpt=torch.load(file,weights_only=True,map_location='cuda')
        h=SeverityHead(features,ckpt['kind']).cuda().eval()
        h.load_state_dict(ckpt['model'])
        return h
    h = SeverityHead(features,arm).cuda().eval()
    if next(h.parameters(),None) is not None:
        file=ROOT/'results'/f'severity_{n}_{seed}_{flavor}_{steps}_{arm}.pt'
        if not file.exists():
            file=V4/'results'/file.name
        h.load_state_dict(torch.load(file,weights_only=True,map_location='cuda'))
    return h


def brier_events(flags, grades, y, weights):
    n,p,d = flags.shape
    w = weights / weights.sum(-1,keepdim=True)
    yflag = y[:,:-1]<2
    extreme = grades == 0
    yext = y[:,:-1]==0
    thresh = (d+7)//8
    i,j = torch.triu_indices(d,d,1,device=y.device)
    def pairs(z, h):
        z = z.float()
        pp = ((z*w[...,None]).transpose(1,2)@z)[:,i,j]
        return (pp - (h[:,i]&h[:,j]).float()).square().mean(1)
    b = ((flags.float()*w[...,None]).sum(1)-yflag.float()).square().mean(1)
    ep = pairs(extreme,yext)
    pex = ((extreme.sum(-1)>=thresh)*w).sum(1)
    yex = (yext.sum(-1)>=thresh).float()
    return b,pairs(flags,yflag),ep,(pex-yex).square(),pex,yex


@torch.inference_mode()
def evaluate(n, seed, flavor, steps, paths, variants):
    name = f'{n}_{seed}_{flavor}_{steps}_{paths}'
    prefix='sharedscore' if variants==('shared',) else 'score'
    file = ROOT/'results'/f'{prefix}_{name}.npz'
    if file.exists():
        return
    panel,x,y,ids,base = model_for(n,seed,flavor)
    anchor = ident_model(n,seed,flavor,x.shape[-1])
    get_kind=lambda a: a.removeprefix('warm_')
    models = {a:load_severity(n,seed,flavor,steps,x.shape[-1],get_kind(a)) for a in variants}
    warmed = ident_model(n,seed,flavor,x.shape[-1],False) if any(k.startswith('warm_') for k in models) else None
    emp = empirical_grades(y[panel['split']==0])
    gen = torch.Generator(device='cuda').manual_seed(95523 + seed + 101*steps)
    terminal_gen = torch.Generator(device='cuda').manual_seed(6477 + seed)
    idx = np.flatnonzero(panel['split']==2)
    data = {a:[] for a in variants}
    batch_size = max(1,min(6,2048//paths) // (2 if n>64 else 1))
    start = time.perf_counter()
    for at in range(0,len(idx),batch_size):
        index = idx[at:at+batch_size]
        history,label = x[index],y[index]
        t = label.repeat_interleave(paths,0)
        m,flags = t[:,-1],t[:,:-1]<2
        h = history[:,:-1].repeat_interleave(paths,0)
        c = flags.sum(-1)
        output = rollout(base,history,ids,steps,paths,gen)
        raw,old,row,jcell,_ = terminal_cell(base,output,m,c)
        odds,grades,weights = anchor(raw,old,h,m,c,ids)
        p_f = exact_identity(odds,weights,flags)
        log_f = (jcell+p_f).reshape(-1,paths).logsumexp(-1)
        log_cell = jcell.reshape(-1,paths).logsumexp(-1)
        row_count = draw(row,terminal_gen)
        identity_seed=terminal_gen.get_state()
        od,gr,pi = anchor(raw,old,h,m,row_count,ids)
        sampled = draw_identity(od,pi,row_count,terminal_gen)
        row = row.reshape(-1,paths,n+1)
        p_count = row.mean(1)
        p_count = p_count/p_count.sum(-1,keepdim=True)
        c_real = (label[:,:-1]<2).sum(-1)
        true = c_real[:,None] <= torch.arange(n,device=y.device)
        rps = (p_count.cumsum(-1)[:,:-1]-true.double()).square().mean(-1)
        scenario_seed = terminal_gen.get_state()
        for arm,model in models.items():
            terminal_gen.set_state(scenario_seed)
            ref=grades[:,0]
            sampleref=gr[:,0]
            ident_mass=p_f
            ident_score=log_f
            identity_sample=sampled
            if arm.startswith('warm_'):
                oo,gg,ww=warmed(raw,old,h,m,c,ids)
                ident_mass=exact_identity(oo,ww,flags)
                ident_score=(jcell+ident_mass).reshape(-1,paths).logsumexp(-1)
                od0,gr0,pi0=warmed(raw,old,h,m,row_count,ids)
                terminal_gen.set_state(identity_seed)
                identity_sample=draw_identity(od0,pi0,row_count,terminal_gen)
                ref,sampleref=gg[:,0],gr0[:,0]
                terminal_gen.set_state(scenario_seed)
            q,w = model(h,ids[:-1],m,flags,ref,emp)
            g = severity_logprob(q,w,t[:,:-1])
            log_y = (jcell+ident_mass+g).reshape(-1,paths).logsumexp(-1)
            q,w = model(h,ids[:-1],m,identity_sample,sampleref,emp)
            sample = sample_severity(q,w,terminal_gen).reshape(-1,paths,n)
            bs = brier_events(identity_sample.reshape(-1,paths,n),sample,label,row.sum(-1).float())
            all_scores = torch.stack(((np.log(paths)-log_y)/n,(log_cell-ident_score)/n,(ident_score-log_y)/n,rps,*bs),-1)
            data[arm].append(all_scores.cpu().numpy())
    np.savez_compressed(file, dates=panel['dates'][idx], slot=panel['slot'][idx], metrics=SCORES,
                        elapsed=time.perf_counter()-start, **{a:np.concatenate(v) for a,v in data.items()})
    print('Test',name,variants,round(time.perf_counter()-start,1),flush=True)


def fit_shared(n,seed,flavor,grids,budget,kind):
    panel,x,y,ids,base=model_for(n,seed,flavor)
    prior=ident_model(n,seed,flavor,x.shape[-1])
    emp=empirical_grades(y[panel['split']==0])
    folds=[]
    for grid in grids:
        t=cached(n,seed,flavor,grid,0,8 if flavor=='frozen' else 6,x,y,ids,panel,base)
        v=cached(n,seed,flavor,grid,1,32 if n==64 else 24,x,y,ids,panel,base)
        folds.append(tuple(severity_data(v0,prior,x,y,ids) for v0 in (t,v)))
    torch.manual_seed(seed+442)
    h=SeverityHead(x.shape[-1],kind).cuda()
    opt=torch.optim.AdamW(h.parameters(),lr=.0028,weight_decay=.025)
    g=torch.Generator().manual_seed(9221+seed)
    best=float('inf')
    hist=[]
    for step in range(budget+1):
        if step%60==0:
            with torch.no_grad():
                vals=[float(np.mean([grade_loss(h,v,i,x,y,ids,emp).item() for i in torch.arange(len(v['index'])).split(16)])) for _,v in folds]
            item=float(np.mean(vals))
            hist.append(dict(step=step,scores=dict(zip(grids,vals))))
            if item<best:
                best=item
                torch.save(dict(kind=kind,model=h.state_dict()),ROOT/'results'/f'shared_{n}_{seed}_{flavor}.pt')
        if step==budget:
            break
        train=folds[step%len(grids)][0]
        batch=torch.randint(len(train['index']),(28,),generator=g)
        opt.zero_grad(set_to_none=True)
        grade_loss(h,train,batch,x,y,ids,emp).backward()
        torch.nn.utils.clip_grad_norm_(h.parameters(),2.)
        opt.step()
    (ROOT/'results'/f'shared_{n}_{seed}_{flavor}.json').write_text(json.dumps(hist,indent=2))
    print('Shared',n,seed,kind,best,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('fit','evaluate','shared'))
    parser.add_argument('width',type=int)
    parser.add_argument('flavor',choices=('frozen','rolling'))
    parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    parser.add_argument('--grids',type=int,nargs='+',default=[12])
    parser.add_argument('--budget',type=int,default=240)
    parser.add_argument('--paths',type=int,default=384)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--shared',action='store_true')
    parser.add_argument('--selected-only',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.action == 'fit':
        for seed in args.seeds:
            fit(args.width,seed,args.flavor,args.grids,args.budget)
    elif args.action == 'shared':
        for seed in args.seeds:
            fit_shared(args.width,seed,args.flavor,args.grids,args.budget,'modes')
    else:
        for steps in args.grids:
            chosen = select(args.width,args.flavor,steps,args.seeds)
            arms = ARMS if args.full else tuple(dict.fromkeys(['legacy','product','factor','modes',chosen]))
            if args.selected_only:
                arms=tuple(dict.fromkeys(('legacy',chosen)))
            if args.shared:
                arms=('shared',)
            elif args.flavor=='rolling':
                arms=tuple(dict.fromkeys([*arms,'warm_'+chosen]))
            for seed in args.seeds:
                evaluate(args.width,seed,args.flavor,steps,args.paths,arms)


if __name__ == '__main__':
    main()
