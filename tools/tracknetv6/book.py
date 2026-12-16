"""Extract labelled slices only after evaluating full CPU tensors."""
import torch


def point(h, w):
    # Only the reader's crop follows frame 2. The model never sees this coordinate.
    return int(165 * h / 288), int(244 * w / 512)


def span(i, size):
    start = max(0, min(size - 3, i - 1))
    return list(range(start, min(size, start + 3)))


def matrix(name, x, rows=None, cols=None, note='', channel=1):
    """Show dimensions before slicing and zero-based coordinates of the excerpt."""
    shape = list(x.shape)
    if x.ndim == 4:
        c = min(x.shape[1]-1, channel)
        x = x[0, c]
        y, u = point(*x.shape)
        rows = rows if rows is not None else span(y, x.shape[0])
        cols = cols if cols is not None else span(u, x.shape[1])
        note = f'b=0, c={c} ' + note
    elif x.ndim == 3:
        x = x[0]
        note = 'b=0 ' + note
    elif x.ndim == 1:
        x = x[None]
    h, w = x.shape
    if rows is None:
        rows = list(range(h)) if h <= 6 else [0, 1, 2, h-1]
    if cols is None:
        cols = list(range(w)) if w <= 6 else [0, 1, 2, w-1]
    out = dict(name=name, shape=shape, v=x[rows][:, cols].tolist())
    if h != len(rows):
        note += '列 ' + ','.join(map(str, rows)) + ' '
    if w != len(cols):
        note += '欄 ' + ','.join(map(str, cols))
    if note.strip():
        out['at'] = note.strip()
    return out


class Book:
    def __init__(self):
        self.chapters = {}
        self.facts = {}
        self.maps = {}

    def group(self, key, title, hint):
        self.lines = []
        self.chapters.setdefault(key, []).append(dict(title=title, hint=hint, lines=self.lines))

    def eq(self, *items):
        self.lines.append(items)

    def picture(self, key, x):
        self.maps[key] = x.detach().numpy().copy()

    def convolution(self, name, x, weight, y, stride, padding, dilation, depthwise, bias):
        out, ci, k, _ = weight.shape
        h, w = y.shape[-2:]
        r, c = point(h, w)
        # Only materialize three rows of im2col, never the gigantic unfolded image.
        cols = span(c, w)
        group = 1 if depthwise else 0
        a = x[:,group:group+ci]
        if padding:
            a = torch.nn.functional.pad(a, [padding]*4)
        size = (k - 1)*dilation + 1
        start = r*stride
        patches = torch.stack([a[0,:,start:start+size:dilation,
                              j*stride:j*stride+size:dilation].flatten() for j in cols])
        kernels = weight[1:2] if depthwise else weight
        b = kernels.flatten(1).T
        ic = min(b.shape[1]-1, 1)
        idx = torch.nonzero(b[:,ic]).flatten().tolist()
        if not idx:
            idx = [0]
        idx = sorted(set(idx + [0, len(b)-1]))
        dest = [ic]
        z = patches @ b[:, dest]
        # Recheck the visible values independently of the im2col explanation.
        actual = y[0, group+ic,r,cols].view(-1,1)
        torch.testing.assert_close(z, actual, atol=2e-6, rtol=1e-5)
        where = '列 ' + ','.join(str(r*w+j) for j in cols)
        left = matrix('P', patches, cols=idx, note=where+' ')
        left['shape'] = [h*w, len(b)]
        right = matrix('W', b, rows=idx, cols=dest, note='組 1 ' if depthwise else '')
        prod = matrix('P·W', actual, note=where+f' 欄 {ic}')
        prod['shape'] = [h*w, b.shape[1]]
        info = f'{name}　核 [{out}×{ci}×{k}×{k}]，步幅 {stride}，補邊 {padding}，膨脹率 {dilation}'
        if depthwise:
            info += '。逐通道獨立計算，這裡看第 1 組'
        self.eq(info, matrix('輸入', x), '展開', left, '·', right, '=', prod, '排回', matrix(name, y))
        if bias is not None:
            self.eq(matrix(name,y), '+', matrix('b',bias), '=', matrix(name+' + b',y+bias[None,:,None,None]))
