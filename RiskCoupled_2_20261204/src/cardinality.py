"""Balanced count polynomials and exact count-conditioned emissions."""
from functools import lru_cache

import torch
from torch.nn.functional import pad


@lru_cache(maxsize=None)
def indices(width, device):
    parent = torch.arange(2 * width - 1, device=device)
    left = torch.arange(width, device=device)
    right = parent[None, :] - left[:, None]
    return torch.where((right >= 0) & (right < width), right, width)


def count_tree(law, distress=2):
    """Independent count laws. Deterministic zero leaves pad to a power of two."""
    size = law.shape[-2]
    leaves = torch.stack((law[..., distress:].sum(-1), law[..., :distress].sum(-1)), -1)
    width = 1 << (size - 1).bit_length()
    if width > size:
        empty = leaves.new_zeros((*leaves.shape[:-2], width - size, 2))
        empty[..., 0] = 1
        leaves = torch.cat((leaves, empty), -2)
    levels = [leaves]
    while levels[-1].shape[-2] > 1:
        current = levels[-1]
        left, right = current[..., ::2, :], current[..., 1::2, :]
        width = current.shape[-1]
        right = pad(right, (0, 1))[..., indices(width, law.device)]
        parent = torch.matmul(left.unsqueeze(-2), right).squeeze(-2)
        levels.append(parent)
    return levels


def count_mass(levels, size):
    return levels[-1][..., 0, :size + 1]


def draw(law, gen):
    cdf = law.cumsum(-1)
    uniform = torch.rand((*law.shape[:-1], 1), device=law.device, dtype=law.dtype, generator=gen)
    return (uniform * cdf[..., -1:] >= cdf[..., :-1]).sum(-1)


def allocate(levels, count, gen, size):
    """Draw every split of a level in parallel conditional on its parent count."""
    needed = count[..., None]
    for children in reversed(levels[:-1]):
        left, right = children[..., ::2, :], children[..., 1::2, :]
        right_index = needed[..., None] - torch.arange(left.shape[-1], device=left.device)
        supported = (right_index >= 0) & (right_index < right.shape[-1])
        weights = left * right.gather(-1, right_index.clamp(0, right.shape[-1]-1)) * supported
        take_left = draw(weights, gen)
        needed = torch.stack((take_left, needed - take_left), -1).flatten(-2)
    return needed[..., :size].bool()


def emit(law, levels, count, gen, distress=2):
    flag = allocate(levels, count, gen, law.shape[-2])
    low = torch.arange(law.shape[-1], device=law.device) < distress
    return draw(law * (flag[..., None] == low), gen)


def log_probability(law, target):
    return law.gather(-1, target[..., None]).squeeze(-1).log()


def log_joint(base, potential, precise=False):
    industries, market = base[:, :-1], base[:, -1]
    industries = industries.double() if precise else industries
    tree = count_tree(industries)
    mass = count_mass(tree, industries.shape[-2])
    if precise:
        score = market.double().log()[..., None] + mass.log()[:, None, :] + potential
        return score - score.logsumexp((-1, -2), keepdim=True), mass, tree
    weight = market[..., None] * mass[:, None, :] * potential.exp()
    return weight / weight.sum((-1, -2), keepdim=True), mass, tree


def variational_kl(q, base, potential, conditioned=None):
    """Exact KL from a product training posterior to the structured bridge."""
    n = q.shape[-2] - 1
    q = q.double()
    qi, qm = q[:, :-1], q[:, -1]
    count_q = count_mass(count_tree(qi), n)
    log_j, mass, _ = log_joint(base, potential, precise=True)
    stat_q = qm[..., None] * count_q[:, None, :]
    entropy = torch.special.xlogy(q, q).sum((-1, -2))
    stat_term = (stat_q * log_j).sum((-1, -2))
    if conditioned is None:
        comp_term = (qi * base[:, :-1].double().log()).sum((-1, -2)) - (count_q * mass.log()).sum(-1)
    else:
        conditioned = conditioned.double()
        bm = count_mass(count_tree(conditioned), n)
        categorical = (qi[:, None] * conditioned.log()).sum((-1, -2))
        count_normalizer = (count_q[:, None] * bm.log()).sum(-1)
        comp_term = (qm * (categorical - count_normalizer)).sum(-1)
    return (entropy - stat_term - comp_term).to(base.dtype)

