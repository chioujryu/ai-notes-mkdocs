"""ViT-L/14@336 with explicit sparse teaching weights, full sequence, width and depth."""
import torch
import torch.nn.functional as F
import scene
from workbook import linear, m, norm, probabilities

PATCH = [294, 305]
LED = [295, 306]  # account for CLS
PIXEL = [105, 301, 497]  # (7,7) in each 14 × 14 plane


def patches(rgb, b):
    pad, small, image = scene.preprocess(rgb)
    b.facts['rgb'] = small[175,[91,245]].tolist()
    b.group('input','rgb','相機給的整數','每列是一盞燈中心，先左後右。原圖座標以 (x,y) 表示。')
    b.eq(m('原圖 R',rgb[:,:,0],[238],[182,490]), '→', m('兩個 RGB',rgb[238,[182,490]]))
    b.group('input','pad','補成正方形','各色乘 255 再向下取整，上下各補 (672−448) ÷ 2 = 112 列，圖中物件不拉長。')
    b.eq(m('μ',scene.MEAN),'×',m('倍率',255),'→ 取整',m('填色',pad[0,0]))
    b.eq(m('原圖 R',rgb[:,:,0],[0,238],[182,490]),'→',m('補邊 R',pad[:,:,0],[0,112,350],[182,490]))
    b.group('input','resize','雙三次縮小','抗鋸齒雙三次插值，每邊縮成 1/2。燈中心的取樣範圍是均色區，濾波後仍是同一種顏色。中央裁切沒有再切掉像素。')
    b.eq(m('正方形 R',pad[:,:,0],[350,351],[182,183]),'→',m('縮圖 R',small[:,:,0],[175],[91,245]))
    # Separable cubic a=-0.5 with support widened by 2 for downsampling.
    # Show every value for the selected interior pixel.
    t = (torch.arange(8)-3.5).abs()/2
    kernel = torch.where(t<1, 1.5*t**3-2.5*t**2+1, -.5*t**3+2.5*t**2-4*t+2)/2
    crop = torch.tensor(pad[347:355,179:187,0],dtype=torch.float32)
    along_x = crop @ kernel[:,None]
    pixel = kernel[None,:] @ along_x
    assert pixel.round().item() == small[175,91,0]
    full = lambda name,t: m(name,t,list(range(t.shape[0])),list(range(t.shape[1])))
    b.eq(full('左燈 R 鄰域',crop),'·',full('橫向權重',kernel[:,None]),'=',full('中間值',along_x))
    b.eq(full('縱向權重',kernel[None,:]),'·',full('中間值',along_x),'=',m('左燈 R',pixel))
    x = torch.tensor(b.facts['rgb'])
    u = x.float()/255
    d = u-torch.tensor(scene.MEAN)
    b.facts['normalizedRed'] = image[0,0,175,91].item()
    b.group('input','normalize','把兩個像素的三色都算一遍','先把 0～255 換成 0～1，逐色減平均再除以標準差。交換軸後補 batch。')
    b.eq(m('RGB',x),'÷',m('倍率',255),'=',m('U',u))
    b.eq(m('U',u),'−',m('μ',scene.MEAN),'=',m('D',d))
    b.eq(m('D',d),'÷',m('σ',scene.STD),'=',m('N',d/torch.tensor(scene.STD)))
    b.eq(m('像素',d/torch.tensor(scene.STD)),'放回',m('I',image,[175],[91,245],'b=0，R'))
    tiled = image[0].reshape(3,24,14,24,14).permute(1,3,0,2,4).reshape(576,3,14,14)
    p = tiled.flatten(1)
    b.group('patch','split','一張變成 24 × 24 格','格子先由左到右，再由上往下。第 294 塊覆蓋 x=84…97、y=168…181。')
    b.eq(m('I',image,[168,175,181],[84,91,97],'b=0，R'),'切塊',m('第 294 塊',tiled[294],[0,7,13],[0,7,13],'R'))
    b.group('patch','flatten','三個色版依序攤平','先 R 再 G 再 B，色版內 y 優先排成列。中心偏移量 7×14+7=105，每換一色再加 196。')
    b.eq(m('塊中心',tiled[PATCH,:,7,7]),'→',m('P',p,PATCH,PIXEL))
    return p


def position(p, b):
    b.group('embed','embed','卷積寫成一次矩陣乘法','步幅等於邊長，無偏置。教學卷積只讀每塊中心的三色，其餘權重為 0。')
    r,g,blue = PIXEL
    h = linear(b,p,1024,[(r,0,1),(g,0,-1),(r,1,-1),(g,1,1),(blue,2,1),(blue,3,-1)],'E',PATCH)
    cls = torch.zeros(1,1024)
    cls[0,2:4] = torch.tensor([1.,-1.])
    joined = torch.cat([cls,h])
    b.group('pos','cls','第一列留給 CLS','CLS 是一列可學參數，加入後第 294 塊位在第 295 列。')
    b.eq(m('CLS',cls,None,[0,1,2,3]),'接上',m('E',h,PATCH,[0,1,2,3]),'=',m('X',joined,[0]+LED,[0,1,2,3]))
    # The fixed positional table encodes two socket locations, never their colors.
    pe = torch.zeros_like(joined)
    n = torch.arange(576)
    def bump(cx):
        return (-2*((n%24-cx)**2 + (n//24-12)**2)).float().exp()
    pe[1:,4] = 3*(bump(6)-bump(17))
    pe[:,5] = -pe[:,4]
    pe[:,6:8] = torch.tensor([4.,-4.])
    u = joined + pe
    b.group('pos','pos','把座標寫入特徵','位置表的第 4 欄是左右兩個鐘形函數的差乘 3，第 5 欄取反號。第 6、7 欄是固定參考值。')
    for cols in ([0,1,2,3],[4,5,6,7]):
        b.eq(m('X',joined,[0]+LED,cols),'+',m('位置表',pe,[0]+LED,cols),'=',m('U',u,[0]+LED,cols))
    b.group('pos','ln','Pre-LayerNorm','對每列 1024 個值算母體變異數。此處把 γ 全設成 1、β 全設成 0。')
    return norm(b,u,LED,[0,1,4,5])


def vit_block(x, b, layer):
    b.layer = layer
    cols = [0,1,4]
    snap = lambda k,t: m(k,t,LED,cols)
    b.group('vq','ln','進注意力前先做 LayerNorm','每一層有自己的正規化，輸入另留一份走殘差支線。')
    u = norm(b,x,LED,cols)
    heads = []
    for name, scale, purpose in [('Q',.13,'我想找什麼'),('K',.13,'我有哪些線索'),('V',.24,'我要交出去的內容')]:
        b.group('vq',name.lower(),name+' 投影',purpose+'。只保留三條對角線元素，第 0 欄有小偏置。')
        a = linear(b,u,1024,[(i,i,scale) for i in cols],name,LED,{0:.01})
        heads.append(a.reshape(577,16,64).transpose(0,1))
    b.group('vq','heads','先拆頭，再把頭移到前面','577×1024 → 577×16×64 → 16×577×64。示範權重只啟用第 0 頭，其餘頭的 V 為 0。')
    for k,t in zip('QKV',heads):
        b.eq(m(k,t.transpose(0,1).reshape(577,1024),LED,cols),'→',m(k+'₀',t,LED,cols,'頭 0'))
    q,k,v = heads
    dot = q@k.transpose(-2,-1)
    s = dot/8
    b.group('va','score','圖塊兩兩比對','圖塊可看整張圖。每頭 64 維，除以 √64=8。')
    b.eq(m('Q₀',q,LED,cols,'頭 0'),'·',m('K₀ᵀ',k.transpose(-2,-1),cols,LED,'頭 0'),'=',m('QKᵀ',dot,LED,LED,'頭 0'))
    b.eq(m('QKᵀ',dot,LED,LED,'頭 0'),'÷',m('√d',8),'=',m('S',s,LED,LED,'頭 0'))
    b.group('va','softmax','每列變成 577 個權重','包含 CLS 和所有圖塊。減去最大值可讓指數運算穩定。')
    p = probabilities(b,s,LED,LED,'頭 0')
    ctx = p@v
    b.group('va','context','把其他位置的內容收進來','乘法沿著 577 個位置加權。下方矩陣只印兩個燈的位置。')
    b.eq(m('P',p,LED,LED,'頭 0'),'·',m('V',v,LED,cols,'頭 0'),'=',m('PV',ctx,LED,cols,'頭 0'))
    cat = ctx.transpose(0,1).reshape(577,1024)
    b.group('va','out','合併 16 頭後輸出投影','每個位置的 16 組 64 維排回一列。')
    b.eq(m('PV',ctx,LED,cols,'頭 0'),'併頭',snap('C',cat))
    o = linear(b,cat,1024,[(i,i,.012) for i in cols],'O',LED,{0:.001})
    r = x+o
    b.group('va','res1','第一次殘差','加回進入這一層時的特徵。')
    b.eq(snap('X',x),'+',snap('O',o),'=',snap('R',r))
    b.group('va','ln2','第二次 LayerNorm','現在算的是加完注意力的 R。')
    u = norm(b,r,LED,cols)
    b.group('va','fc1','擴成 4096 維','對每個位置使用相同的權重。')
    h = linear(b,u,4096,[(i,i,.08) for i in cols],'H',LED,{0:.02})
    b.group('va','quickgelu','QuickGELU','逐元素算 σ(t)=1/(1+exp(−t))，再乘回 H。')
    z = 1.702*h
    a = z.sigmoid()
    b.eq(snap('H',h),'×',m('係數',1.702),'=',snap('t',z),'→ σ',snap('σ(t)',a))
    b.eq(snap('H',h),'⊙',snap('σ(t)',a),'=',snap('A',h*a))
    b.group('va','fc2','縮回 1024 維','回到跟殘差相同的寬度。')
    y = linear(b,h*a,1024,[(i,i,.015) for i in cols],'Y',LED,{0:.001})
    b.group('va','res2','第二次殘差','這個結果會送進下一層，也會留在 hidden states。')
    b.eq(snap('R',r),'+',snap('Y',y),'=',snap('X′',r+y))
    return r+y


def encode(rgb,b):
    x = position(patches(rgb,b),b)
    for layer in range(1,25):
        x = vit_block(x,b,layer)
        if layer == 23:
            chosen = x
    b.layer = 1
    b.facts['tap'] = 23
    b.facts['colorInputs'] = chosen[LED,0].tolist()
    b.group('select','select','取倒數第二份輸出','保留第 23 層完成的狀態。第 24 層也有算，但投影器不讀它。')
    b.eq(m('第 24 層',x,LED,[0,1,4]),'回看',m('第 23 層',chosen,LED,[0,1,4]))
    h = chosen[1:]
    b.group('select','drop','移除 CLS','原本第 295、306 列搬回第 294、305 列。')
    b.eq(m('H₂₃',chosen,[0]+LED,[0,1,4]),'去掉列 0',m('Z',h,PATCH,[0,1,4]))
    b.group('proj1','fc1','把 1024 欄投影成 4096 欄','保留一對互為反號的顏色差、位置差，讓下一層能還原方向。')
    a = linear(b,h,4096,[(0,0,.1),(0,1,-.1),(4,2,.1),(4,3,-.1)],'A',PATCH,{0:.02,1:-.02})
    b.group('proj1','gelu','精確 GELU','Φ 為標準常態累積分布。Φ(a) = (1 + erf(a/√2)) ÷ 2。')
    g = F.gelu(a)
    view = lambda n,t:m(n,t,PATCH,[0,1,2,3])
    b.eq(view('A',a),'÷ √2 → erf',view('erf',torch.erf(a/2**.5)),'→',view('Φ',torch.special.ndtr(a)))
    b.eq(view('A',a),'⊙',view('Φ',torch.special.ndtr(a)),'=',view('G',g))
    b.group('proj2','fc2','組合成語言模型要讀的列','第 0 欄取 G₀−G₁，第 1 欄取 G₂−G₃。第 8 欄固定加 1，作為尺度參考。')
    z = linear(b,g,4096,[(0,0,1),(1,0,-1),(2,1,1),(3,1,-1),(6,8,1)],'Zᵥ',PATCH,{8:1})
    b.facts['projected'] = z[PATCH,:2].tolist()
    return z
