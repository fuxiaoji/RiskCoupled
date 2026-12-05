"""Paper replication adapters for the frozen Phase 3/5/6/7 model families."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
for stage in (1,3,5,6,7):
    sys.path.insert(0, str(ROOT/'source_snapshot'/f'riskdifflm_phase{stage}'/'src'))

from models7 import FinanceModel, draw
from coupling5 import coupled_kl, joint_table, sample_coupled
from bridges6 import bridge_components, GRIDS
from controls7 import ConditionalGenerator

N, D, K, T = 12, 13, 7, 12
DIFFUSION = ('product', 'matched', 'market_count', 'all_count', 'mixture2')

class PaperBridge(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.model = FinanceModel(99, D, 'd3pm')
        self.span = nn.Embedding(T+1, 48)
        nn.init.zeros_(self.span.weight)
        if name != 'product':
            self.token = self.model.net.head
            self.model.net.head = nn.Identity()
            self.extra = nn.Linear(48,91)
            nn.init.zeros_(self.extra.weight)
            nn.init.zeros_(self.extra.bias)
            if name == 'mixture2':
                self.extra.bias.data[0] = .4
        q = self.model.q
        jumps = q.new_zeros((T+1,T+1,K,K))
        for stop in range(T):
            product = torch.eye(K)
            for t in range(stop+1,T+1):
                product = product @ q[t-1]
                jumps[stop,t] = product
        self.register_buffer('jumps', jumps, persistent=False)

    def readout(self, ctx, state, stop, step):
        body = self.model.net
        hidden = ctx + self.span(step-stop)[:,None]
        if self.name == 'product':
            return body.forward_from_ctx(hidden, state, step.float()/T).float(), None
        # Preserve the dependency-free token head; the joint branch sees the same hidden states.
        hidden = body.forward_from_ctx(hidden,state,step.float()/T)
        logits = self.token(hidden).float()
        factor = self.extra(hidden.mean(1)).float()
        if self.name == 'matched':
            return logits + factor.reshape(-1,D,K), None
        if self.name == 'mixture2':
            offsets = factor[:,1:79]
            # The remaining 12 channels contribute to the gate; equal trainable head budget.
            gate = factor[:,0] + factor[:,79:].mean(1)
            return logits, torch.cat((gate[:,None],offsets),1)
        table = factor.reshape(-1,K,N+1)
        gate = .65*F.one_hot(state[:,N],K).float() + .35/K
        count = (gate[:,:,None]*table).sum(1,keepdim=True)
        count = 4*torch.tanh((count-count.mean(-1,keepdim=True))/4)
        if self.name == 'all_count':
            return logits, count
        centered = table - table.mean(1,keepdim=True)
        centered = centered - centered.mean(2,keepdim=True)
        interaction = 2*torch.tanh(centered/2)
        interaction = interaction - interaction.mean(1,keepdim=True)
        return logits, count + interaction - interaction.mean(2,keepdim=True)

    def loss(self, history, target, gen, kl_gen):
        from mixture5 import mixture_kl
        dev, batch = target.device, len(target)
        grid = torch.tensor([1,2,4],device=dev)[torch.randint(3,(batch,),device=dev,generator=gen)]
        s = torch.randint(T,(batch,),device=dev,generator=gen)//grid*grid
        t = s+grid
        x = draw(self.model.cumul[t][torch.arange(batch,device=dev)[:,None],target],gen)
        logits, factor = self.readout(self.model.net.encode_history(history),x,s,t)
        logp = logits.log_softmax(-1)
        bridges = bridge_components(self.model.cumul,self.jumps,x,s,t)
        q = bridges.gather(2,target[:,:,None,None].expand(-1,-1,1,K)).squeeze(2)
        base = (logp.exp()[...,None]*bridges).sum(-2)
        if self.name == 'mixture2':
            kl = mixture_kl(q,base,factor,kl_gen)
        elif factor is None:
            kl = (q*(q.clamp_min(1e-30).log()-base.clamp_min(1e-30).log())).sum((-1,-2))
        else:
            kl = coupled_kl(q,base,factor,fast=True)
        aux = -logp.gather(2,target[...,None]).mean((1,2))
        return ((T/grid)*kl/D+.01*aux).mean()

    def forecast(self, history, n, gen, calls):
        from mixture5 import sample_mixture, mixture_table
        ctx = self.model.net.encode_history(history).repeat_interleave(n,0)
        state = torch.randint(K,(len(ctx),D),device=ctx.device,generator=gen)
        tile = GRIDS[calls]
        for step, stop in zip(tile,tile[1:]):
            t = torch.full((len(ctx),),step,device=ctx.device,dtype=torch.long)
            logits, factor = self.readout(ctx,state,torch.full_like(t,stop),t)
            base = logits.softmax(-1)
            if stop:
                bridge = bridge_components(self.model.cumul,self.jumps,state,torch.full_like(t,stop),t)
                base = (base[...,None]*bridge).sum(-2)
            if self.name == 'mixture2':
                out = sample_mixture(base,factor,gen)
                if stop == 0:
                    table = mixture_table(base,factor)
            elif factor is None:
                out = draw(base,gen)
                if stop == 0:
                    table,_ = joint_table(base,base.new_zeros((1,N+1)),fast=True)
            else:
                out = sample_coupled(base,factor,gen,fast=True)
                if stop == 0:
                    table,_ = joint_table(base,factor,fast=True)
            state = out
        return table.reshape(len(history),n,K,N+1).mean(1), state.reshape(len(history),n,D)

class PaperControl(ConditionalGenerator):
    def __init__(self,name):
        super().__init__(name)
        if name == 'structured':
            self.emissions[-1] = nn.Linear(24,3*N*K)

    def factors(self, h, market, count):
        context = self.condition(torch.cat((h,self.market_emb(market),self.count_emb(count)),-1))
        weights = self.regimes(context).log_softmax(-1)
        allocation = 5*torch.tanh(self.allocation(context).reshape(-1,3,N)/5)
        return weights, allocation, self.emissions(context).reshape(-1,3,N,K)

    def forecast(self, history, n, gen, calls):
        h = self.history(history)
        table = self.table_from_hidden(h).exp()
        states = None if self.mode=='direct91' else self.sample(h,n,gen)
        return table, states

class PaperAR(FinanceModel):
    def __init__(self):
        super().__init__(99,D,'ar')

    def forecast(self, history, n, gen, calls):
        context = self.net.encode_history(history).repeat_interleave(n,0)
        shift = torch.full((len(context),D),K,device=context.device,dtype=torch.long)
        count = torch.zeros(len(context),device=context.device,dtype=torch.long)
        for j in range(D):
            law = self.net.forward_from_ctx(context,shift)[:,j].float().softmax(-1)
            token = draw(law,gen)
            if j < N:
                shift[:,j+1] = token
                count += token < 2
        table = (law[:,:,None] * F.one_hot(count,N+1)[:,None,:]).reshape(len(history),n,K,N+1).mean(1)
        scenario = torch.cat((shift[:,1:],token[:,None]),1).reshape(len(history),n,D)
        return table, scenario

def model(name):
    if name in DIFFUSION:
        return PaperBridge(name)
    if name == 'ar':
        return PaperAR()
    return PaperControl(name)

