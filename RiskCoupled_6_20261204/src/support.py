"""Per-session categorical supports used by teachers, diffusion, scoring and decoding."""
import numpy as np
import torch


def legal_edges(edges):
    return np.concatenate((np.full((*edges.shape[:-1],1),-np.inf),edges),-1)<np.concatenate((edges,np.full((*edges.shape[:-1],1),np.inf)),-1)


def legal_panel(a,device):
    support=legal_edges(a['edges'])
    if not np.take_along_axis(support[a['slot']],a['y'][...,None],axis=-1).all():
        raise ValueError('Observed token outside the original bin support.')
    return torch.as_tensor(support,device=device)[torch.as_tensor(a['slot'],device=device)]


def restrict(law,valid):
    out=law.masked_fill(~valid,0)
    return out/out.sum(-1,keepdim=True).clamp_min(1e-35)
