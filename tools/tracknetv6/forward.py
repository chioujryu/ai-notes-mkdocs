"""Full-size TrackNetV6 Beta inference with fixed, sparse teaching parameters.

Reference revision 9a6e4b0443abe11edb52cf3a0297f49dafc17f11. This implementation
does not fetch a checkpoint. Operations on the image are always full tensor ops.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from book import matrix as m, point, span

torch.set_num_threads(4)
SMOOTH = torch.outer(torch.tensor([1., 2., 1.]), torch.tensor([1., 2., 1.])) / 16
EPS = 1e-5
H = torch.tensor([[1.,1.], [1.,-1.]]) / 2**.5


def haar(x):
    # Orthonormal analysis: LL, high along height, high along width, HH.
    a, b = x[..., ::2, ::2], x[..., ::2, 1::2]
    c, d = x[..., 1::2, ::2], x[..., 1::2, 1::2]
    return torch.cat([a+b+c+d, a+b-c-d, a-b+c-d, a-b-c+d], dim=1) / 2


def spatial_gate(s, book=None):
    peak, avg = s.amax(-1), s.mean(-1)
    t = (peak+avg)/8
    gate = t.softmax(-1).view(1,1,18,32)
    if book:
        i = 32*10+15
        idx = span(i,576)
        def v(name,x):
            return m(name,x,cols=idx)
        book.eq(v('列最大',peak), '+', v('列平均',avg), '÷ 8（先相加）=', v('t',t))
        shift = t-t.amax(-1,keepdim=True)
        book.eq(v('t',t), '−', m('全域最大',t.amax(-1,keepdim=True)), '=', v('u',shift))
        book.eq(v('exp(u)',shift.exp()), '÷', m('Σ exp(u)',shift.exp().sum(-1,keepdim=True)),
                '=', v('α',gate.flatten(1)), '排回', m('空間權重',gate))
        book.facts.setdefault('attention', []).append(dict(row=s[0,i].tolist(),
            scores=t[0].tolist(), alpha=gate.flatten().tolist()))
        book.picture('gate'+str(len(book.facts['attention'])),gate[0,0])
    return gate


def locate(p):
    mask = (p > .5).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    boxes = [cv2.boundingRect(c) for c in contours]
    x,y,w,h = max(boxes, key=lambda b:b[2]*b[3])
    center = [int(x+w/2), int(y+h/2)]
    return dict(box=[x,y,w,h], center=center, original=[int(z*2.5) for z in center],
                peak=float(p.max()), count=int(mask.sum()))


def diagonal(out, inp, k=1, gain=1., smooth=0.):
    weights = torch.zeros(out, inp, k, k)
    idx = torch.arange(min(out,inp))
    weights[idx,idx,k//2,k//2] = gain*(1-smooth)
    if smooth:
        weights[idx,idx] += gain*smooth*SMOOTH
    return weights


def conv(x, weight, name, book, *, bias=False, stride=1, dilation=1, depth=False):
    k = weight.size(-1)
    padding = dilation if k==3 else 0
    b = torch.zeros(weight.size(0)) if bias is True else (bias if torch.is_tensor(bias) else None)
    y = F.conv2d(x,weight,stride=stride,padding=padding,dilation=dilation,
                 groups=x.size(1) if depth else 1)
    if book:
        book.convolution(name,x,weight,y,stride,padding,dilation,depth,b)
    return y if b is None else y+b[None,:,None,None]


def norm(x, book, act='ReLU'):
    n = x.size(1)
    zero, one = torch.zeros(n), torch.ones(n)
    var = one-EPS
    z = F.batch_norm(x,zero,var,one,zero,training=False,eps=EPS)
    y = {'ReLU': F.relu, 'GELU': F.gelu, None:lambda t:t}[act](z)
    if book:
        book.eq(m('X',x),'−',m('μ',zero),'=',m('X−μ',x))
        book.eq(m('σ²',var),'+ 0.00001，開根號 =',m('分母',(var+EPS).sqrt()))
        book.eq(m('X−μ',x),'÷',m('分母',(var+EPS).sqrt()),'⊙',m('γ',one),
                '+',m('β',zero),'=',m('BN',z))
        if act:
            book.eq(m('BN',z), '→ '+act+' →', m('輸出',y))
    return y


def encode(x, book):
    features = []
    for j,(channels,repeat) in enumerate(zip([64,128,256,512,512],[2,2,3,3,3]),1):
        if j>1:
            pooled = F.max_pool2d(x,2,2)
            if book:
                book.group(f'e{j}',f'池化 {j-1} · 取每塊最大值','每兩格跨一步。第一個 2×2 方塊的最大值，會落在右側第一格。')
                r,c = point(*pooled.shape[-2:])
                book.eq(m('池化前',x,list(range(2*r,2*r+4)),list(range(2*c,2*c+4))),
                        'MaxPool 2×2',m('池化後',pooled,[r,r+1],[c,c+1]))
            x = pooled
        for i in range(1,repeat+1):
            first = (j,i)==(1,1)
            weight = diagonal(channels,x.size(1),3,smooth=1 if (j,i)==(1,2) else 0)
            if first:
                weight.zero_()
                for t in range(3):
                    for u in range(3):
                        weight[t,3*u:3*u+3,1,1] = torch.tensor([.25,.5,.25])*(1 if u==t else -.5)
            if book:
                book.group(f'e{j}',f'卷積 {j}.{i} · {x.size(1)} → {channels}',
                           '同一位置跨三幀比較亮度。' if first else
                           '把周圍的亮點平滑，減少單點雜訊。' if j==1 else
                           '這層的教學核只保留同通道中心，方便看清楚池化造成的變化。')
                if (j,i)==(1,2):
                    book.eq(m('W[1,1]',SMOOTH),'空間平滑')
            x = norm(conv(x,weight,f'C{j}.{i}',book,bias=not first),book)
        features.append(x)
        if book:
            book.picture(f'e{j}',x[0,1])
    return features


def wavelet(e, i, book):
    if book:
        book.group('haar',f'E{5-i} · 小波分支 g{i}','先投影到 64 通道，再找出對應球附近的 2×2 區域。')
    x = conv(e,diagonal(64,e.size(1)),'投影',book,bias=True)
    d = haar(x)
    if book:
        r,c = point(*d.shape[-2:])
        patch = x[0,1,2*r:2*r+2,2*c:2*c+2]
        book.eq(m(f'A ({2*r},{2*c})',patch),'·',m('Hᵀ',H.T),'=',m('B',patch@H.T))
        book.eq(m('H',H),'·',m('B',patch@H.T),'=',m('HAHᵀ',H@patch@H.T))
        book.eq(*[m(t,p) for t,p in zip(['LL','LH','HL','HH'],d.chunk(4,1))], '拼接', m('D',d))
        for t,p in zip(['LL','LH','HL','HH'],d.chunk(4,1)):
            book.picture(f'g{i}{t}',p[0,1])
        book.group('wave',f'g{i} · 合併頻帶與捷徑','低頻保留底色。三個細節頻帶都保留正負兩路響應。')
    w = torch.zeros(64,256,3,3)
    for j in range(3):
        w[j,j,1,1] = .25
        for b in range(3):
            w[3+6*b+j,64*(b+1)+j,1,1] = 1
            w[6+6*b+j,64*(b+1)+j,1,1] = -1
    u = conv(d,w,'頻帶卷積',book,bias=True)
    v = F.leaky_relu(u,.01)
    if book:
        book.eq(m('主路',u),'LeakyReLU 0.01',m('細節',v))
    skip = conv(x,diagonal(64,64,3,.5),'捷徑',book,bias=True,stride=2)
    y = v+skip
    if book:
        book.eq(m('細節',v),'+',m('捷徑',skip),'=',m('殘差和',y))
    if i>1:
        down = torch.eye(64)[:,:,None,None].expand(64,64,2,2)/4
        y = conv(y,down,'對齊',book,stride=2 if i==2 else 4)
    return y


def fusion(features,book):
    if book:
        book.group('fusion','E5 · 全景線索','最深層先做兩次卷積，接著用全域平均整理每個通道。')
    e5 = conv(features[-1],diagonal(64,512),'E5 投影',book,bias=True)
    orig = norm(conv(e5,diagonal(64,64,3),'全景卷積',book,bias=True),book)
    g1,g2,g3 = [wavelet(features[-i-1],i,book) for i in (1,2,3)]
    cat = torch.cat([g3,g1,g2],1)
    if book:
        book.group('fusion','192 → 64 · 混合三路特徵','每路佔 64 個通道。用小幅度的權重把粗尺度線索帶進解碼器。')
        book.eq(m('g₃',g3),m('g₁',g1),m('g₂',g2),'拼接',m('G',cat))
    w = torch.zeros(64,192,1,1)
    for t in range(3):
        for base in [0,64,128]:
            w[t,base+t] = .01
            w[t,base+3+t:base+21:3] = .002
    fused = conv(cat,w,'F',book,bias=True)
    avg = F.adaptive_avg_pool2d(orig,1)
    if book:
        book.group('fusion','仿射調節 · 產生 y₁','縮放量和偏移量由 E5 算出，每張通道圖共用一組數字。')
        book.eq(m('全景',orig),'平均 576 格',m('GAP',avg))
    z = conv(avg,diagonal(64,64),'隱層',book,bias=True)
    if book:
        book.eq(m('隱層',z),'ReLU',m('正值',z.relu()))
    v = conv(z.relu(),torch.cat([diagonal(64,64),diagonal(64,64,gain=.05)]),'參數',book,bias=True)
    scale,shift = v.chunk(2,1)
    y = fused*(1+scale)+shift
    if book:
        book.eq(m('參數',v),'切開',m('ω',scale),m('β',shift))
        book.eq(m('F',fused),'⊙',m('1+ω',1+scale),'=',m('縮放',fused*(1+scale)))
        book.eq(m('縮放',fused*(1+scale)),'+',m('β',shift),'=',m('y₁',y))
    return y

def resize(x, size=None, book=None, name='上採樣', corners=False):
    size = size or tuple(2*n for n in x.shape[-2:])
    y = F.interpolate(x, size=size, mode='bilinear', align_corners=corners)
    if book:
        h,w = x.shape[-2:]
        r,c = point(*size)
        a,b = [i*(n-1)/(m0-1) if corners else (i+.5)*n/m0-.5
               for i,n,m0 in zip((r,c),(h,w),size)]
        top,left = int(a), int(b)
        dy,dx = a-top,b-left
        patch = x[0,1,top:top+2,left:left+2]
        weights = torch.outer(torch.tensor([1-dy,dy]),torch.tensor([1-dx,dx]))
        book.eq(f'{name} · 對齊角點{"開" if corners else "關"}，輸出 (y,x)=({r},{c}) 回查 ({a:.6f},{b:.6f})',
                m('X',x), '取四鄰', m('鄰格',patch),'⊙',m('權重',weights),'=',m('加權',weights*patch),
                '加總', m('該點',y[0,1,r:r+1,c:c+1]),'放回',m('Y',y))
    return y


def dsconv(x,rate,book,last=False):
    k = SMOOTH.repeat(64,1,1,1)
    d = norm(conv(x,k,'逐通道',book,dilation=rate,depth=True),book)
    z = conv(d,diagonal(64,64,gain=.25),'逐點',book)
    return norm(z,book,act=None if last else 'ReLU')


def projection(x, name, book):
    z = F.layer_norm(x,(64,),eps=EPS)
    w = torch.eye(64)*.5
    b = torch.zeros(64)
    out = z@w+b
    if book:
        idx = [334,335,336] if name=='Q' else [0,5,31]
        def part(label, t):
            return m(label,t,rows=idx)
        mu = x.mean(-1,keepdim=True)
        delta = x-mu
        var = delta.square().mean(-1,keepdim=True)
        book.eq(part('輸入',x),'−',part('列平均',mu),'=',part('差值',delta))
        book.eq(part('差值²',delta.square()),'取平均',part('變異數',var),
                '+ 0.00001 開根號',part('分母',(var+EPS).sqrt()))
        book.eq(part('差值',delta),'÷',part('分母',(var+EPS).sqrt()),'⊙',m('γ',torch.ones(64)),
                '+',m('β',b),'=',part('LN',z))
        book.eq(part('LN',z),'·',m('W',w),'=',part('投影',z@w))
        book.eq(part('投影',z@w),'+',m('b',b),'=',part(name,out))
    return out


def project_feature(e,stage,book):
    gain = [1/16,1/8,1/4,1][stage-1]
    return conv(e,diagonal(64,e.size(1),gain=gain),f'X{6-stage} 投影',book,bias=True)


def predict(e, y, stage, book):
    prefix = f'第 {stage} 階 · '
    if book:
        book.group('cscp',prefix+'把兩份線索放在一起','同尺度的編碼器特徵投影到 64 通道，加上目前解碼狀態。')
    x = project_feature(e,stage,book)
    feat = x+y
    if book:
        book.eq(m('X',x),'+',m('y',y),'=',m('F',feat))
        book.group('cscp',prefix+'查詢端','把空間大小統一到 18×32，讓每一階都只問 576 個位置。')
    low = resize(feat,(18,32),book,'縮小') if stage>1 else feat
    base = norm(conv(low,diagonal(64,64,3),'查詢卷積',book,bias=True),book)
    query = base.flatten(2).transpose(1,2)
    if book:
        book.eq(m('查詢特徵',base),'換軸',m('查詢列',query,rows=[334,335,336]))
        book.group('keys',prefix+'建立參考特徵','在本階解析度加入鄰近像素的訊息。')
    local = conv(feat,diagonal(64,64,3,gain=.25,smooth=1),'局部',book,bias=True)
    origin = local+feat
    if book:
        book.eq(m('局部',local),'+',m('F',feat),'=',m('D',origin))
    paths = []
    for d in (1,2,4,8):
        source = origin if not paths else origin+paths[-1]
        if book:
            book.group('keys',prefix+f'膨脹率 {d}','逐通道 3×3 看空間，再透過 1×1 混合通道。')
            if paths:
                book.eq(m('D',origin),'+',m('前一路',paths[-1]),'=',m('輸入',source))
        paths.append(dsconv(source,d,book))
    if book:
        book.group('keys',prefix+'融合與池化','四路相加、融合後加回 D。三種網格各自取最大值。')
        book.eq(m('d₁',paths[0]),'+',m('d₂',paths[1]),'+',m('d₄',paths[2]),'+',m('d₈',paths[3]),'=',m('合計',sum(paths)))
    fused = dsconv(sum(paths),1,book,last=True)
    pools = [F.adaptive_max_pool2d(fused+origin,s) for s in (1,3,6)]
    keys = torch.cat([p.flatten(2) for p in pools],2).transpose(1,2)
    if book:
        book.eq(m('融合',fused),'+',m('D',origin),'=',m('參考特徵',fused+origin))
        book.eq(*[m(f'{s}×{s}',p,rows=list(range(s)),cols=list(range(s))) for s,p in zip((1,3,6),pools)],
                '攤平、拼接、轉置',m('參考列',keys,rows=[0,5,31]))
        book.group('scores',prefix+'Q 和 K','每一列先獨立做 LayerNorm，再經過線性投影。')
    q = projection(query,'Q',book)
    k = projection(keys,'K',book)
    s = q@k.transpose(1,2)
    if book:
        book.group('scores',prefix+'576 個位置 × 46 份參考','每格分數都有 64 項相乘相加。找第 335 列，這裡靠近第二幀的球。')
        book.eq(m('Q',q,rows=[334,335,336]),'·',m('Kᵀ',k.transpose(1,2),cols=[0,5,31]),
                '=',m('S',s,rows=[334,335,336],cols=[0,5,31]))
        book.facts.setdefault('products',[]).append([q[0,335].tolist(),k[0,31].tolist(),float(s[0,335,31])])
        book.group('gate',prefix+'跨位置的權重','先沿 46 欄合併，再沿 576 個位置做 softmax。')
    gate = spatial_gate(s,book)
    weighted = gate*base
    if book:
        book.eq(m('α',gate),'⊙',m('查詢特徵',base),'=',m('加權特徵',weighted))
        book.group('gate',prefix+'還原解析度','兩次卷積之間把空間尺寸對回這一階，再把結果加回 F。')
    z = norm(conv(weighted,diagonal(128,64,3,gain=4),'升維',book),book,'GELU')
    if stage>1:
        z = resize(z,feat.shape[-2:],book)
    z = norm(conv(z,diagonal(64,128,3,gain=4),'降維',book),book,'GELU')
    pred = feat+z
    f = -y+pred
    if book:
        book.eq(m('F',feat),'+',m('細節',z),'=',m('CSCP',pred))
        book.eq(m('CSCP',pred),'−',m('y',y),'=',m(f'f{stage}',f))
    return f


def correct(e, pre, stage, book):
    prefix = f'第 {stage} 階 · '
    if book:
        book.group('pcc',prefix+'對齊並拼接','預測狀態先卷積再放大，和下一個尺度的特徵排在一起。')
    a = project_feature(e,stage+1,book)
    u = resize(conv(pre,diagonal(64,64,3),'預測投影',book),book=book)
    cat = torch.cat([a,u],1)
    if book:
        book.eq(m('A',a),m('U',u),'拼接',m('C',cat))
    main = norm(conv(cat,diagonal(64,128,gain=.5),'主路',book),book)
    for j in range(3):
        if book:
            book.group('pcc',prefix+f'RepVGG {j+1}','3×3 平滑鄰域，1×1 保留當前位置，兩者各取一半。')
        left = norm(conv(main,diagonal(64,64,3,.5,1),'空間路',book),book)
        right = norm(conv(main,diagonal(64,64,gain=.5),'逐點路',book),book)
        main = (left+right).relu()
        if book:
            book.eq(m('左路',left),'+',m('右路',right),'=',m('和',left+right),'ReLU',m('主路',main))
    if book:
        book.group('correct',prefix+'捷徑與校正量','讓高解析度的特徵和預測一起通過捷徑，最後扣除原預測。')
    w = torch.cat([diagonal(64,64,gain=.5),diagonal(64,64,gain=.75)],1)
    skip = norm(conv(cat,w,'捷徑',book),book)
    out = main+skip
    if book:
        book.eq(m('主路',main),'+',m('捷徑',skip),'=',m('PCC',out))
        book.eq(m('PCC',out),'−',m('U',u),'=',m('預估斜率',out-u))
    return -u+out

# Slope lists always run from the newest value back to the oldest one.
AB = [([1],4), ([3,-1],8), ([23,-16,5],48), ([55,-59,37,-9],96)]
AM = [([1,1],8), ([5,8,-1],48), ([9,19,-5,1],96)]


def advance(y, terms, rule, labels, book):
    coeffs, denom = rule
    weighted = [c*t for c,t in zip(coeffs,terms,strict=True)]
    numerator = sum(weighted)
    delta = numerator/denom
    result = y+delta
    if book:
        for a,c,t,p in zip(labels,coeffs,terms,weighted,strict=True):
            book.eq(m(a,t),f'× ({c}) =',m(str(c)+a,p))
        book.eq(*[item for a,c,p in zip(labels,coeffs,weighted) for item in ['+',m(str(c)+a,p)]][1:],
                '=',m('分子',numerator))
        book.eq(m('分子',numerator),f'÷ {denom} =',m('增量',delta))
        book.eq(m('原狀態',y),'+',m('增量',delta),'=',m('新狀態',result))
    return result


def decode(features, y, book):
    history = []
    heads = []
    for i,key in enumerate(['am2','am3','am4','ab4']):
        stage = i+1
        f = predict(features[-stage],y,stage,book)
        if book:
            book.group(key,f'AB{stage} · 預測','各階斜率由新到舊排列。步長 1/4 已算入分母。')
        history.insert(0,f)
        labels = [f'f{j}' for j in range(stage,0,-1)]
        pre = advance(y,history,AB[i],labels,book)
        if stage<4:
            future = correct(features[-stage-1],pre,stage,book)
            if book:
                book.group(key,'把歷史斜率放大兩倍','只有特徵圖的寬、高加倍。斜率的大小按雙線性插值計算。')
            history = [resize(t,book=book,name='對齊 '+name) for name,t in zip(labels,history)]
            large = resize(y,book=book,name='對齊 y')
            if book:
                book.group(key,f'AM{stage+1} · 校正','第一項來自下一個尺度預估的斜率，接下來才是歷史斜率。')
            y = advance(large,[future]+history,AM[i],['預估']+labels,book)
        else:
            y = pre
        if book:
            book.group('heads',f'第 {stage} 階 · 輸出頭索引 {(i-1)%4}','把 64 通道壓到 3，再插值回每張照片的模型尺寸。')
        raw = conv(y,diagonal(3,64),'三通道',book,bias=True)
        head = resize(raw,(288,512),book,'回到模型大小',True)
        heads.append(head)
        if book:
            book.picture('stage'+str(stage),head[0,1])
    inputs = torch.cat(heads[::-1],1)
    if book:
        book.group('heat','12 → 3 · 融合四個尺度','照第四、三、二、一階的順序拼接。每幀都有四個來源。')
        book.eq(*[m(f'第 {4-i} 階',head) for i,head in enumerate(heads[::-1])],'逆序拼接',m('Z',inputs))
    w = torch.cat([diagonal(3,3,gain=v) for v in (18.,6.,2.,1.)],dim=1)
    bias = torch.full((3,),-4.)
    logits = conv(inputs,w,'總分',book,bias=bias)
    maps = torch.sigmoid(logits)
    if book:
        r,c = point(288,512)
        row = inputs[0,:,r,c].view(1,-1)
        weights = w[:,:,0,0].T
        book.eq(m('Z 單點',row,cols=list(range(12))),'·',m('W',weights,rows=list(range(12))),'=',m('三幀',row@weights))
        book.eq(m('三幀',row@weights),'+',m('b',bias),'=',m('logits',row@weights+bias))
        book.group('heat','Sigmoid · 逐格轉成 0 到 1','每張圖分開判斷，三張圖的分數不用加到 1。')
        z = torch.exp(-logits)
        book.eq(m('總分',logits),'取負、exp',m('指數',z),'+ 1 =',m('分母',1+z))
        book.eq('1 ÷',m('分母',1+z),'=',m('熱圖',maps))
        book.facts['probe'] = dict(row=row[0].tolist(),weights=weights.tolist(),bias=bias.tolist(),
                                   scores=logits[0,:,r,c].tolist(),p=maps[0,:,r,c].tolist())
    return maps


@torch.inference_mode()
def run(images, book=None):
    small = [cv2.resize(img,(512,288)) for img in images]
    raw = torch.from_numpy(np.stack(small))
    packed = (raw.float()/255).permute(0,3,1,2).contiguous().view(1,9,288,512)
    if book:
        for i,x in enumerate(small):
            book.picture(f'frame{i+1}',torch.from_numpy(x))
            book.group('input',f'第 {i+1} 幀 · 放進通道 {3*i} 至 {3*i+2}','取同一塊位置，從藍、綠、紅三張數字表看這個像素。')
            for j,name in enumerate('BGR'):
                patch = torch.from_numpy(images[i][413:415,610:612,j])
                weights = torch.tensor([[3.,9.],[1.,3.]])/16
                book.eq(m(name+' 原圖鄰格',patch),'⊙',m('權重',weights),'=',m('加權',patch*weights),
                        '加總',m('插值',(patch*weights).sum().view(1,1)),'取整數',m('像素',raw[i,165:166,244:245,j]))
                src = raw[i,:,:,j]
                book.eq(m(name,src,[164,165,166],[243,244,245]),'÷ 255 =',m('X',packed,channel=i*3+j))
        book.facts['colors'] = raw[:,165,244].tolist()
    e = encode(packed,book)
    return decode(e,fusion(e,book),book)[0].numpy()
