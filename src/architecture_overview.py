"""Draw the RiskCoupled architecture and its alternative composition."""

import argparse
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import _mathtext
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INK, BLUE, TEAL, RED, AMBER = '#182839', '#305783', '#12665e', '#922f40', '#9a4c17'
MUTED, RULE = '#4b6072', '#cedbe1'
PALE_BLUE, PALE_TEAL, PALE_RED, PALE_AMBER = '#f3f7fb', '#f1f8f6', '#f8e9ed', '#fcf6ee'
STATES = ((1, 1, 0, 1, 0, 0, 0, 0), (1, 0, 1, 1, 0, 0, 0, 0),
          (0, 1, 1, 0, 0, 1, 0, 0), (0, 0, 1, 0, 1, 0, 0, 1))

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                     'font.size': 7, 'mathtext.fontset': 'dejavusans',
                     'pdf.fonttype': 42, 'svg.fonttype': 'none', 'svg.hashsalt': 'RiskCoupled-ASOC'})
# Preserve the visual hierarchy while keeping embedded indices legible at print size.
_mathtext.SHRINK_FACTOR = .86


def canvas(width, height):
    fig = plt.figure(figsize=(width / 100, height / 100), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0), frame_on=False)
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, value, size=7, *, color=INK, align='left', bold=False, **kwargs):
    return ax.text(x, y, value, va='center', ha=align, fontsize=max(7, size), color=color,
                   fontweight='bold' if bold else 'normal', zorder=6, **kwargs)


def rect(ax, x, y, w, h, fill='white', edge=RULE, lw=.55):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=lw))


def line(ax, a, b, color=RULE, style='-', lw=.65):
    ax.plot((a[0], b[0]), (a[1], b[1]), color=color, ls=style, lw=lw,
            solid_capstyle='round', zorder=3)


def arrow(ax, a, b, color=TEAL, style='-', lw=.9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=7,
                                 color=color, ls=style, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=4))


def panel(ax, x, y, w, h, letter, title, color, fill):
    rect(ax, x, y, w, h, fill)
    rect(ax, x, y, 3, h, color, color, 0)
    if letter:
        label(ax, x + 12, y + 15, letter, 8.5, color=color, bold=True)
    label(ax, x + (30 if letter else 12), y + 15, title, 8.5, bold=True)


def heat(ax, x, y, data, step, color):
    rgb = np.asarray(to_rgb(color))
    for row, col in np.ndindex(data.shape):
        fill = tuple(1 - (.10 + .84 * data[row, col]) * (1 - rgb))
        rect(ax, x + col * step, y + row * step, step, step, fill, 'white', .25)


def grades(ax, x, y, box=16):
    for value in range(7):
        x1 = x + value * (box + 2)
        rect(ax, x1, y, box, 16, PALE_RED if value < 2 else 'white', RED if value < 2 else RULE)
        label(ax, x1 + box / 2, y + 8, str(value), 7, align='center', color=RED if value < 2 else BLUE)


def flags(ax, x, y, state, step=8, size=6):
    for i, bit in enumerate(state):
        ax.add_patch(Circle((x + step * i, y), size / 2, facecolor=RED if bit else 'white',
                            edgecolor=RED if bit else BLUE, linewidth=.65, zorder=4))


def spark(ax, x, y, w, h, values, color, lw=.8):
    ax.plot(np.linspace(x, x + w, len(values)), y + (1 - np.asarray(values)) * h,
            color=color, lw=lw, solid_capstyle='round', zorder=4)


def representation(ax):
    panel(ax, 5, 23, 222, 160, 'A', 'Financial representation', BLUE, PALE_BLUE)
    for i, t in enumerate(((.44,.61,.39,.6,.7,.55), (.72,.73,.57,.66,.54,.49), (.26,.47,.59,.53,.37,.45))):
        spark(ax, 18, 49 + 10 * i, 53, 9, t, (BLUE, TEAL, MUTED)[i])
    arrow(ax, (76, 64), (92, 64), BLUE, ':')
    label(ax, 98, 56, r'Eligible history $H$', 7.2, bold=True)
    label(ax, 98, 71, 'Returns, volatility, volume', 6.8)
    label(ax, 18, 86, r'Train-only future $x_0=(m,\mathbf{y})$', 7, color=BLUE)
    grades(ax, 18, 100)
    label(ax, 18, 127, r'Distress $y_i<2$', 7, color=RED)
    label(ax, 18, 145, 'Mask zero-width bins', 6.9)
    label(ax, 18, 163, 'Training-only cut points', 6.9)
    idx = np.arange(7)
    distance = np.abs(idx[:, None] - idx)
    heat(ax, 168, 91, np.where(distance == 0, .91, np.where(distance == 1, .49, .10)), 6.25, BLUE)
    label(ax, 190, 144, r'Ordered $Q_t$', 6.7, align='center', color=BLUE)
    label(ax, 184, 158, 'Adjacent moves', 7, align='center')
    label(ax, 184, 170, 'Uniform refresh', 7, align='center')


def scale(ax):
    panel(ax, 242, 23, 473, 160, 'B', 'Scale  /  Market–count coupled reverse bridge', TEAL, PALE_TEAL)
    arrow(ax, (227, 64), (241, 64), BLUE, ':')
    label(ax, 252, 58, r'$x_t, H, t$', 7.8, color=BLUE)
    arrow(ax, (294, 58), (315, 58), BLUE)
    rect(ax, 318, 47, 102, 21, 'white')
    label(ax, 369, 58, 'Ordinal Transformer', 6.8, align='center')
    arrow(ax, (422, 58), (440, 58), BLUE)
    label(ax, 448, 57, r'Product $K_0=p_m\prod_i p_i$', 7.8, color=BLUE)
    rect(ax, 615, 47, 91, 21, 'white', '#a7c6c0')
    label(ax, 660.5, 58, 'Industry panels', 7, color=TEAL, align='center', bold=True)
    label(ax, 252, 82, r'Distress mass $a_i$', 7, color=BLUE)
    arrow(ax, (338, 82), (360, 82), BLUE)
    label(ax, 369, 82, r'Poisson-binomial $B(c)=[u^c]\prod_i(1-a_i+a_i u)$', 7.3)
    market = np.array([.28, .50, .88, .79, .62, .45, .27])
    count = np.array([1.])
    for risk in [.11, .22, .34, .49, .63, .75]:
        count = np.convolve(count, [1 - risk, risk])
    base = np.outer(market / market.sum(), count)
    tilt = np.exp(-((np.indices((7, 7)).sum(0) - 6) / 2.3) ** 2)
    joint = base * tilt
    joint /= joint.sum()
    step = 5.45
    for x, data, color, title in ((268, base / base.max(), BLUE, r'$J_0=p_m B$'),
                                   (398, tilt, TEAL, r'Learned $e^\phi$'),
                                   (551, joint / joint.max(), TEAL, r'Joint $J_\theta$')):
        heat(ax, x, 97, data, step, color)
        label(ax, x + 19, 143, title, 7.1, align='center', color=color)
    label(ax, 259, 110, r'$m$', 6.7, align='center')
    label(ax, 311, 125, r'$c$', 6.7)
    label(ax, 360, 111, r'$\times$', 10.3, color=TEAL, align='center')
    label(ax, 504, 105, r'$\div Z_\theta$', 8.1, color=TEAL, align='center')
    arrow(ax, (454, 118), (541, 118))
    label(ax, 500, 131, r'$Z_\theta=\sum J_0e^\phi$', 6.6, align='center')
    arrow(ax, (597, 113), (620, 113))
    label(ax, 628, 105, r'Draw $(m,c)$', 6.8, color=TEAL)
    label(ax, 628, 121, r'Sample $x_{t-1}$', 6.6)
    label(ax, 628, 135, r'given $(m,c)$', 6.55)
    rect(ax, 250, 151, 457, 28, '#e6f1f0', '#a7c6c0')
    label(ax, 258, 159, 'Wide panels · 64 or 128 stocks', 7, color=TEAL, bold=True)
    label(ax, 258, 172, r'Scale prefix $x_{12}\ \rightarrow\ \cdots\ \rightarrow\ x_1$', 7.1, color=TEAL)
    arrow(ax, (411, 170), (439, 170))
    label(ax, 449, 159, 'Frozen endpoint scale head', 7, bold=True)
    label(ax, 449, 172, r'Mean over 64 prefixes  →  draw $(m,c)$', 7)


def tree(ax):
    rect(ax, 469, 233, 231, 134, 'white', '#aecdc6', .65)
    label(ax, 481, 246, 'Exact polynomial-tree sampler', 7.5, color=TEAL, bold=True)
    root = (552, 276)
    children = ((517, 302), (588, 302))
    leaves = ((494, 326), (534, 326), (570, 326), (610, 326))
    for parent, a, b in ((root, *children), (children[0], *leaves[:2]), (children[1], *leaves[2:])):
        for child in (a, b):
            line(ax, (parent[0], parent[1] + 7), (child[0], child[1] - 7), '#85aba4')
    for i, (x, y) in enumerate((*leaves, *children, root)):
        text = (r'$L_1$', r'$L_2$', r'$L_3$', r'$L_4$', r'$A$', r'$B$', r'$[u^k]$')[i]
        rect(ax, x - 13, y - 7, 26, 14, PALE_TEAL, '#86aba4', .65)
        label(ax, x, y, text, 7, align='center', color=TEAL)
    arrow(ax, (624, 322), (624, 274), BLUE, ':', .8)
    arrow(ax, (635, 274), (635, 322), TEAL, '-', .8)
    label(ax, 642, 274, 'Quota $k$', 7)
    label(ax, 642, 298, 'Convolve', 7)
    label(ax, 642, 320, 'Split counts', 7)
    label(ax, 480, 345, r'Leaf $(1-p_i)+p_i u$   ·   Split mass $A_j B_{k-j}$', 7)
    label(ax, 480, 358, 'Leaf counts give the legal subset.', 6.65)


def identity(ax):
    panel(ax, 5, 198, 710, 180, 'C', 'Identity  /  Quota-preserving discrete diffusion', TEAL, PALE_TEAL)
    arrow(ax, (665, 183), (665, 197))
    label(ax, 14, 236, r'Fixed $(m,c)$, $\sum F_i=c$   ·   Free quota $k=c-|I_1|$', 7.25)
    label(ax, 453, 235, '8 assets, 3 distressed (illustrative)', 6.65, align='right')
    xs = [53, 164, 275, 386]
    for n, x in enumerate(xs):
        label(ax, x, 266, rf'$F_{n}$', 7.4, align='center', color=TEAL)
        flags(ax, x - 28, 282, STATES[n])
    for start, stop, title in zip(xs, xs[1:], ('Swap example', 'Block redraw example', 'Uniform reset')):
        label(ax, (start + stop) / 2, 249, title, 6.45, align='center', color=MUTED)
        arrow(ax, (start + 20, 258), (stop - 20, 258), MUTED, '--', .78)
        arrow(ax, (stop - 28, 298), (start + 28, 298))
    label(ax, 386, 313, r'Prior $F_3\sim\mathrm{Unif}(\Omega_c)$', 6.9, color=TEAL, align='center')
    label(ax, 15, 313, r'$F_t,m,c,H,t$', 7.1, color=BLUE)
    arrow(ax, (81, 313), (99, 313), BLUE, ':')
    rect(ax, 102, 302, 151, 22, 'white', '#9abdb6')
    label(ax, 177.5, 313, 'Bidirectional asset attention', 6.8, align='center')
    arrow(ax, (175, 325), (175, 334))
    label(ax, 17, 343, r'Mode weights $\pi_z$ and per-asset log-odds $\ell_{zi}$', 7.1)
    label(ax, 371, 328, r'Draw mixture mode $z$', 6.65, color=TEAL, align='center')
    arrow(ax, (283, 343), (468, 343), TEAL)
    label(ax, 17, 361, r'$w_{zi}=\exp(\ell_{zi})$,  $K_z(F)\propto\prod w_{zi}$ over selected optional assets', 7.1)
    tree(ax)


def severity(ax):
    panel(ax, 5, 393, 421, 133, 'D', 'Severity  /  Shared-mode grades', AMBER, PALE_AMBER)
    arrow(ax, (70, 378), (70, 392))
    label(ax, 16, 428, r'Fixed identities $F_0$; input $H,m,c$', 7.1)
    label(ax, 17, 452, r'$Z\sim\mathrm{Cat}(\pi)$', 7.3, color=AMBER)
    line(ax, (17, 466), (86, 466), '#c7aa91')
    for x in (108, 169, 230):
        arrow(ax, (x, 466), (x, 456), AMBER, '-', .55)
    for k, (a, b, values) in enumerate(((0,2,[.84,.42]), (2,7,[.38,.83,.56,.27,.12]), (0,2,[.55,.75]))):
        x = 109 + k * 61
        label(ax, x + 21, 441, rf'$g_{{Z,{k+1}}}$', 6.9, color=AMBER, align='center')
        for j in range(7):
            if a <= j < b:
                ht = 15 * values[j - a]
                rect(ax, x + j * 6, 464 - ht, 4.5, ht, RED if j < 2 else '#c17938', 'none', 0)
            else:
                rect(ax, x + j * 6, 462, 4.5, 2, '#e8e0d5', 'none', 0)
    line(ax, (86, 466), (230, 466), '#c7aa91')
    label(ax, 18, 484, 'Single structured draw within each legal class', 6.8)
    label(ax, 18, 506, r'Primary tilt $e^{\eta(S)}$  ·  $S$ counts grade-0 names', 6.75, color=RED)
    rect(ax, 285, 421, 129, 94, 'white', '#d8bfac')
    label(ax, 295, 433, 'Equal-marginal test', 6.8, bold=True)
    label(ax, 295, 450, r'Shared $Z$ / separate $Z_i$', 7, color=AMBER)
    label(ax, 295, 466, r'Each stock: $P(0)=.25$', 6.55)
    label(ax, 295, 483, r'Joint: $.25$ vs $.0625$', 7, color=RED)
    label(ax, 295, 501, 'Two-stock illustration', 6.4)


def outputs(ax):
    panel(ax, 441, 393, 274, 133, 'E', 'Financial scenarios', BLUE, PALE_BLUE)
    arrow(ax, (426, 449), (440, 449))
    label(ax, 453, 428, r'$(m,\mathbf{y})$  →  empirical within-bin decoder', 7.0, color=BLUE)
    label(ax, 453, 445, 'Returns across assets', 6.4)
    label(ax, 600, 445, 'Portfolio loss', 6.4)
    for values, color in (((.47,.31,.57,.40,.55,.34,.51), TEAL), ((.8,.68,.75,.48,.60,.71,.4), BLUE),
                          ((.32,.46,.3,.60,.27,.53,.65), RED)):
        spark(ax, 454, 450, 91, 23, values, color)
    arrow(ax, (553, 466), (579, 466), BLUE)
    for i, val in enumerate((3, 8, 16, 22, 17, 10, 5, 3)):
        rect(ax, 586 + 11 * i, 478 - val, 7, val, BLUE if i < 6 else RED, 'none', 0)
    label(ax, 703, 485, 'Illustrative draws', 6.4, color=MUTED, align='right')
    label(ax, 453, 499, 'Portfolio CRPS  ·  VaR / ES', 7.1)
    label(ax, 453, 514, 'Joint tail risk  ·  Conditional stress testing', 6.9)


def selected():
    fig, ax = canvas(720, 577)
    label(ax, 6, 10, 'INFERENCE', 6.9, color=TEAL, bold=True)
    label(ax, 74, 10, r'$H$  →  scale  →  identity  →  severity  →  returns', 7.1)
    for x, color, style, title in ((343, BLUE, ':', 'History'), (435, MUTED, '--', 'Forward'),
                                    (522, TEAL, '-', 'Reverse / draw'), (630, AMBER, '-.', 'Supervision')):
        arrow(ax, (x, 10), (x + 17, 10), color, style, .8)
        label(ax, x + 21, 10, title, 6.7)
    representation(ax)
    scale(ax)
    identity(ax)
    severity(ax)
    outputs(ax)
    rect(ax, 5, 536, 710, 36, '#f9f8f6', RULE)
    label(ax, 15, 547, 'TRAIN SEPARATELY', 6.5, color=AMBER, bold=True)
    label(ax, 15, 561, 'Use true future labels', 6.5)
    for x, short, detail in ((126, 'Scale bridge', 'Ordinal posterior + variational KL'),
                              (320, 'Identity bridge', 'Path ELBO + generated-prefix NLL'),
                              (522, 'Severity head', 'Within-class likelihood → freeze')):
        arrow(ax, (x, 556), (x + 13, 556), AMBER, '-.', .8)
        label(ax, x + 19, 547, short, 6.8, bold=True)
        label(ax, x + 19, 561, detail, 6.65)
    return fig


def quota_detail():
    fig, ax = canvas(720, 224)
    panel(ax, 5, 6, 710, 212, '', 'Exact draw from one reverse mixture component', TEAL, PALE_TEAL)
    label(ax, 18, 41, r'Four optional assets, remaining quota $k=2$ (illustrative)', 7.5)
    p = [.20, .50, .40, .60]
    leaves = [np.array([1 - a, a]) for a in p]
    a = np.convolve(leaves[0], leaves[1])
    b = np.convolve(leaves[2], leaves[3])
    q = (a * b[::-1]) / np.convolve(a, b)[2]
    assert np.isclose(q.sum(), 1)

    def node(x, y, width, name, coeffs):
        rect(ax, x - width / 2, y - 9, width, 18, 'white', '#96bcb5')
        numbers = ', '.join(f'{value:.2f}' for value in coeffs)
        label(ax, x, y, f'{name}  [{numbers}]', 7.15, align='center')

    line(ax, (21, 134), (478, 134), '#c9ded9')
    for i, (x, coeff) in enumerate(zip((72, 185, 298, 411), leaves), 1):
        node(x, 69, 101, rf'$L_{i}$', coeff)
        parent = 128.5 if i <= 2 else 354.5
        arrow(ax, (x, 79), (parent + 11 * (-1 if i % 2 else 1), 103), BLUE, ':', .75)
    node(128.5, 114, 151, r'$A=L_1L_2$', a)
    node(354.5, 114, 151, r'$B=L_3L_4$', b)
    for x in (128.5, 354.5):
        arrow(ax, (x, 126), (241.5 + (x - 241.5) * .22, 151), BLUE, ':', .75)
    rect(ax, 130, 153, 223, 23, 'white', '#96bcb5')
    label(ax, 241.5, 164.5, rf'Root mass $[u^2]\,AB={np.convolve(a,b)[2]:.3f}$', 7.6, align='center', color=TEAL)
    label(ax, 20, 195, 'Upward pass: convolve coefficients from the leaves.', 7.2, color=BLUE)
    rect(ax, 487, 48, 213, 152, 'white', '#96bcb5')
    label(ax, 497, 62, 'Downward pass from quota 2', 7.5, bold=True, color=TEAL)
    label(ax, 497, 81, r'$P(j\mid 2)\propto A_j B_{2-j}$', 7.6)
    for j, value in enumerate(q):
        y = 101 + 20 * j
        label(ax, 498, y, f'({j}, {2-j})', 7)
        rect(ax, 535, y - 3.5, value * 145, 7, TEAL, 'none', 0)
        label(ax, 649, y, f'{value:.3f}', 7)
    arrow(ax, (592, 149), (592, 161))
    label(ax, 497, 174, 'Recurse with each assigned count.', 7)
    label(ax, 497, 189, 'Selected leaves form the subset.', 7)
    return fig


def alternative():
    fig, ax = canvas(720, 436)
    label(ax, 12, 16, 'Alternative layout · horizontal inference with vertically split training', 9.3, bold=True)
    label(ax, 12, 40, 'TRAINING ON OBSERVED FUTURE LABELS', 7.7, bold=True, color=AMBER)
    label(ax, 705, 151, 'HISTORY-ONLY INFERENCE', 7.7, bold=True, color=TEAL, align='right')
    rect(ax, 8, 174, 703, 247, '#f8fbfb')
    specs = [
        ('A', 12, 114, 'Tokens', BLUE, PALE_BLUE, 'Train-only cut points', 'Seven ordered bins', 'Distress $y_i<2$'),
        ('B', 137, 130, 'Scale bridge', TEAL, PALE_TEAL, 'D3PM posterior KL', 'Poisson-binomial DP', r'$J_0e^\phi/Z$'),
        ('C', 279, 163, 'Identity diffusion', TEAL, PALE_TEAL, 'Path ELBO + prefix NLL', 'Uniform legal prior', 'Exact tree sampling'),
        ('D', 454, 130, 'Severity', AMBER, PALE_AMBER, 'Within-class likelihood', 'Shared $Z$ + count tilt', 'Respect class support'),
        ('E', 596, 110, 'Scenarios', BLUE, PALE_BLUE, None, 'Within-bin decode', 'Portfolio loss'),
    ]
    for i, (letter, x, w, title, color, fill, loss, short, detail) in enumerate(specs):
        panel(ax, x, 187, w, 215, letter, title, color, fill)
        label(ax, x + 12, 349, short, 7.0)
        label(ax, x + 12, 374, detail, 7.0)
        if loss:
            rect(ax, x, 57, w, 36, 'white', '#d6bfa9')
            label(ax, x + w / 2, 75, loss, 7.15, align='center')
            arrow(ax, (x + w / 2, 95), (x + w / 2, 185), AMBER, '-.')
        if i:
            arrow(ax, (specs[i-1][1] + specs[i-1][2], 276), (x, 276))
    for i, t in enumerate(((.44,.61,.39,.6,.7,.55), (.72,.73,.57,.66,.54,.49))):
        spark(ax, 26, 234 + 12 * i, 75, 16, t, (BLUE, TEAL)[i])
    label(ax, 40, 299, '0  1', 7, color=RED, align='center')
    label(ax, 84, 299, '2  3  4  5  6', 7, color=BLUE, align='center')
    line(ax, (27, 309), (52, 309), RED)
    line(ax, (57, 309), (112, 309), BLUE)
    for x, color in ((149, BLUE), (211, TEAL)):
        heat(ax, x, 251, np.eye(5) * .65 + .19, 7.5, color)
    arrow(ax, (189, 269), (208, 269))
    for i, state in enumerate(STATES):
        flags(ax, 323, 230 + i * 22, state, step=10)
        label(ax, 306, 230 + i * 22, rf'$F_{i}$', 7, align='center')
    arrow(ax, (408, 232), (408, 296), MUTED, '--')
    arrow(ax, (420, 296), (420, 232))
    label(ax, 518, 231, r'$Z$', 9.2, color=AMBER, align='center')
    for x in (477, 518, 560):
        arrow(ax, (518, 242), (x, 277), AMBER)
        label(ax, x, 290, r'$y_i$', 8.2, align='center')
    for i, h in enumerate((9, 19, 34, 57, 49, 26, 15, 7)):
        rect(ax, 606 + i * 11, 309 - h, 8, h, BLUE if i < 6 else RED, 'none', 0)
    label(ax, 14, 410, 'State paths and charts are illustrative.', 6.8, color=MUTED)
    return fig


def export(fig, out, stem):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f'{stem}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(out / f'{stem}.png', dpi=600)
    path = out / f'{stem}.svg'
    fig.savefig(path, metadata={'Date': None})
    # Mark font sizes as SVG user units. The viewBox defines their physical scale.
    svg = path.read_text(encoding='utf-8')
    svg = re.sub(r'<!DOCTYPE svg[^>]+>\n', '', svg, count=1)
    svg = re.sub(r'(<(?:text|tspan)\b[^<>]*?)style="([^"]*?)font-size: ([\d.]+)px;\s*([^"]*)"',
                 r'\1font-size="\3" style="\2\4"', svg)
    path.write_text(svg, encoding='utf-8')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'figures')
    parser.add_argument('--alternative', action='store_true')
    args = parser.parse_args()
    assert all(len(f) == 8 and sum(f) == 3 for f in STATES)
    export(selected(), args.output, 'architecture_overview')
    export(quota_detail(), args.output, 'quota_tree_detail')
    if args.alternative:
        export(alternative(), args.output / 'design', 'architecture_alternative')


if __name__ == '__main__':
    main()
