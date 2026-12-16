"""Keep full tensors in the calculation, store only labelled windows for the reader."""
import math
import torch

torch.set_num_threads(min(6, torch.get_num_threads()))
torch.set_grad_enabled(False)


def indices(n, picked):
    if n <= 6:
        return list(range(n))
    base = [0, 1, n-1] if picked is None else sorted(set(picked))
    assert all(0 <= i < n for i in base), (n, base)
    result = []
    for i in base:
        if i > (result[-1] + 1 if result else 0):
            result.append(None)
        result.append(i)
    if base[-1] != n-1:
        result.append(None)
    return result


def window(name, shape, at, rows=None, cols=None, note=''):
    h, w = ([1, 1] + shape)[-2:]
    r, c = indices(h, rows), indices(w, cols)
    vals = []
    for i in r:
        line = []
        for j in c:
            if i is None or j is None:
                line.append('⋱' if i is j else '⋮' if i is None else '⋯')
            else:
                a = at(i, j)
                line.append('−∞' if a == -math.inf else a)
        vals.append(line)
    labels = [note]
    for key, axis in [('列', r), ('欄', c)]:
        if None in axis:
            labels.append(key + ','.join(str(x) for x in axis if x is not None))
    return dict(name=name, shape=shape, at=' · '.join(filter(None, labels)), v=vals)


def m(name, x, rows=None, cols=None, note=''):
    a = torch.as_tensor(x)
    shape = list(a.shape)
    if a.ndim <= 1:
        a = a.reshape(1, -1)
    while a.ndim > 2:
        a = a[0]
    return window(name, shape, lambda i,j: a[i,j].item(), rows, cols, note)


class Book:
    def __init__(self):
        self.chapters, self.facts = {}, {}
        self.layer = 1

    def group(self, step, op, title, note):
        layers = self.chapters.setdefault(step, [])
        while len(layers) < self.layer:
            layers.append([])
        self.lines = []
        layers[self.layer-1].append(dict(op=op, title=title, note=note, lines=self.lines))

    def eq(self, *parts):
        self.lines.append(parts)


def linear(b, x, width, edges, name, rows, bias=None):
    """Edges are (input,output,weight). Evaluate X·W using just W's nonzero support."""
    w = {(i,j): v for i,j,v in edges}
    assert len(w) == len(edges)
    src, dst = [sorted({pair[k] for pair in w}) for k in (0,1)]
    kernel = torch.tensor([[w.get((i,j), 0.) for j in dst] for i in src], dtype=x.dtype)
    y = x.new_zeros(len(x), width)
    y[:,dst] = x[:,src] @ kernel
    if b:
        # Every contributing row of W is shown, even if only a few columns fit.
        shown = dst if len(dst)<=4 else dst[:3]+dst[-1:]
        weight = window('W'+name, [x.size(1), width], lambda i,j:w.get((i,j),0), src, shown)
        b.eq(m('X',x,rows,src),'·',weight,'=',m(name if bias is None else 'XW',y,rows,shown))
    if bias is not None:
        offset = torch.zeros(1, width)
        for j,v in bias.items():
            offset[0,j] = v
        z = y + offset
        if b:
            b.eq(m('XW',y,rows,shown),'+',m('b',offset,None,shown),'=',m(name,z,rows,shown))
        return z
    return y


def norm(b, x, rows, cols, rms=False):
    mean = None if rms else x.mean(-1, keepdim=True)
    a = x if rms else x - mean
    sq = a.square()
    var = sq.mean(-1,keepdim=True)
    den = (var+1e-5).sqrt()
    y = a / den
    if b:
        t = lambda k,v: m(k,v,rows,cols)
        if not rms:
            b.eq(t('X',x),'→ 平均',m('μ',mean,rows))
            b.eq(t('X',x),'−',m('μ',mean,rows),'=',t('D',a))
        b.eq(t('X' if rms else 'D',a),'平方',t('平方值',sq),'→ 平均',m('u',var,rows))
        b.eq('√(',m('u',var,rows),'+',m('ε',1e-5),') =',m('分母',den,rows))
        b.eq(t('X' if rms else 'D',a),'÷',m('分母',den,rows),'=',t('Z',y))
        parts = [t('Z',y),'⊙',m('γ',torch.ones(1,x.size(1)),None,cols)]
        if not rms:
            parts.extend(['+',m('β',torch.zeros(1,x.size(1)),None,cols)])
        b.eq(*parts,'=',t('Y',y))
    return y


def probabilities(b, scores, rows, cols, note=''):
    p = scores.softmax(-1)
    torch.testing.assert_close(p.sum(-1), torch.ones_like(p[...,0]), rtol=2e-6, atol=2e-6)
    if b:
        # Reconstruct the first displayed head's stable softmax using all keys.
        s = scores[0] if scores.ndim == 3 else scores
        peak = s.amax(-1,keepdim=True)
        shifted = s-peak
        ex = shifted.exp()
        den = ex.sum(-1,keepdim=True)
        torch.testing.assert_close(ex/den, p[0] if scores.ndim==3 else p, rtol=1e-5,atol=1e-6)
        b.eq(m('S',s,rows,cols,note),'−',m('列最大值',peak,rows),'=',m('D',shifted,rows,cols))
        b.eq('exp',m('D',shifted,rows,cols),'=',m('E',ex,rows,cols),'→ Σ',m('列和',den,rows))
        b.eq(m('E',ex,rows,cols),'÷',m('列和',den,rows),'=',m('P',p,rows,cols,note))
    return p
