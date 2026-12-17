"""Take indexed windows *after* full-size operations, preserving original shapes."""
import torch
import torch.nn.functional as F


def axis(n, focus):
    if n <= 6:
        return list(range(n))
    return sorted({0, *focus, n-1}) if focus else [0, 1, n-1]


def mat(name, value, rows=(), cols=(), at=None):
    a = torch.as_tensor(value)
    shape = list(a.shape)
    if at is None:
        at = [0] * max(0, a.ndim-2)
    assert len(at) == max(0, a.ndim-2)
    plane = a[tuple(at)].reshape(([1, 1]+shape)[-2:])
    ri, ci = axis(plane.size(0), rows), axis(plane.size(1), cols)
    return dict(name=name, shape=shape, at=at, rows=ri, cols=ci, v=plane[ri][:, ci].tolist())


class Book:
    def __init__(self):
        self.chapters = {}

    def chapter(self, name, rows):
        self.chapter_data = self.chapters[name] = dict(groups=[])
        self.rows = rows

    def group(self, op, title, note):
        self.lines = []
        self.chapter_data['groups'].append(dict(op=op, title=title, note=note, lines=self.lines))

    def eq(self, *items):
        self.lines.append(list(items))

    def x(self, name, value, cols=()):
        return mat(name, value, self.rows, cols)

    def linear(self, name, x, weight, bias=None, cols=(), src='X'):
        # Weight stored as [out,in]. Show right multiplication by its transpose.
        y = x @ weight.T
        self.eq(self.x(src, x), '·', mat('W'+name, weight.T, cols=cols),
                '=', self.x(name if bias is None else 'XW', y, cols))
        if bias is not None:
            self.eq(self.x('XW', y, cols), '+', mat('b'+name, bias, cols=cols),
                    '=', self.x(name, y+bias, cols))
            y = y+bias
        return y

    def norm(self, x, weights, prefix):
        var, mean = torch.var_mean(x, -1, correction=0, keepdim=True)
        delta = x - mean
        sd = (var + 1e-6).sqrt()
        gamma, beta = weights[prefix+'.weight'], weights[prefix+'.bias']
        normalized = delta / sd
        out = F.layer_norm(x, (x.size(-1),), gamma, beta, 1e-6)
        m = self.x
        self.eq('mean 欄', m('X', x), '=', m('μ', mean))
        self.eq(m('X', x), '−', m('μ', mean), '=', m('Δ', delta))
        self.eq(m('Δ', delta), '⊙', m('Δ', delta), '=', m('Δ²', delta.square()))
        self.eq('Σ 欄', m('Δ²', delta.square()), '÷', str(x.size(-1)), '=', m('σ²', var))
        self.eq('√(', m('σ²', var), '+ 10⁻⁶ ) =', m('s', sd))
        self.eq(m('Δ', delta), '÷', m('s', sd), '=', m('Z', normalized))
        self.eq(m('Z', normalized), '⊙', mat('γ', gamma), '=', m('Zγ', normalized*gamma))
        self.eq(m('Zγ', normalized*gamma), '+', mat('β', beta), '=', m('LN', out))
        return out
