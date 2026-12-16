"""Full-width Vicuna decoder. Teaching weights depend on vocabulary IDs, never the image name."""
import hashlib
from pathlib import Path
import sentencepiece
import torch
from workbook import Book, linear, m, norm, probabilities, window

ROOT = Path(__file__).resolve().parents[2]
PREFIX = ("A chat between a curious human and an artificial intelligence assistant. "
          "The assistant gives helpful, detailed, and polite answers to the human's questions. USER: ")
SUFFIX = "\nWhat color is the light on the {} charging dock? Answer in one lowercase word. ASSISTANT:"
RED, GREEN, EOS = 2654, 7933, 2


def tokenizer():
    data = (ROOT/'.venv/llava-tokenizer.model').read_bytes()
    assert hashlib.sha256(data).hexdigest() == '9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347'
    sp = sentencepiece.SentencePieceProcessor(model_proto=data)
    assert (sp.vocab_size(), sp.bos_id(),sp.eos_id()) == (32000,1,EOS)
    assert sp.encode('red')==[RED] and sp.encode('green')==[GREEN]
    return sp


# The shared token table has a constant reference column and just five special rows.
SPECIAL = {2175:{2:1,3:1}, 1492:{2:1,3:-1}, 29901:{4:1}, RED:{7:1}, GREEN:{7:1}}


def embed(ids):
    x = torch.zeros(len(ids),4096)
    x[:,8] = 1
    for i,token in enumerate(ids):
        for j,value in SPECIAL.get(token,{}).items():
            x[i,j] = value
    return x


def fuse(z, sp, side, b):
    first = [sp.bos_id()] + sp.encode(PREFIX)
    second = sp.encode(SUFFIX.format(side))
    tokens = first+[-200]+second
    ids = first+second
    start = len(first)
    direction = ids.index(sp.encode(side)[0])+len(z)
    b.facts.update(ids=tokens, pieces=[sp.id_to_piece(i) if i>=0 else '<image>' for i in tokens],
                   start=start, direction=direction, prompt=PREFIX+'<image>'+SUFFIX.format(side))
    b.group('text','tokenize','以 <image> 為界，分兩段切詞','只有開頭加一次 BOS。−200 由程式插入，沒有對應詞向量。完整對照表在下方。')
    b.eq(m('前段',first), '接上',m('佔位',-200),'再接',m('後段',second,None,[0,1,9,25]),'=',m('輸入 ID',tokens,None,[0,start,direction-575,len(tokens)-1]))
    b.group('text','lookup','查詞嵌入表','抽出兩段文字再查表。此例方向詞在第 2、3 欄有值，冒號在第 4 欄有值。')
    t = embed(ids)
    i = direction-576
    cols = [2,3,4,8]
    rows = [0,i,len(ids)-1]
    b.eq(m('文字 ID',ids,None,rows),'查表',
         window('E',[32000,4096],lambda i,j:1 if j==8 else SPECIAL.get(i,{}).get(j,0),[ids[k] for k in rows],cols),
         '=',m('T',t,rows,cols))
    x = torch.cat([t[:start],z,t[start:]])
    b.facts.update(length=len(x), focus=[start+294,start+305], attention=[])
    b.group('merge','merge','接合前文、576 個圖塊、後文','沿著序列方向接。保留圖塊順序，文字欄寬維持 4096。')
    cols = [0,1,3,4]
    b.eq(m('前段',t[:start],[0,start-1],cols),'接',m('Zᵥ',z,[294,305],cols),'接',m('後段',t[start:],[i-start,len(second)-1],cols))
    b.eq('=',m('X',x,[start-1,start+294,start+305,direction,len(x)-1],cols))
    b.eq('位置編號',m('p',torch.arange(len(x)),None,[0,start,start+575,direction,len(x)-1]))
    return x


def rotate(q,k,pos,b,rows):
    inv = 1./(10000**(torch.arange(64)/64))
    angles = pos[:,None]*inv
    cos,sin = angles.cos(), angles.sin()
    b.eq(m('位置',pos[:,None],rows),'·',m('頻率',inv[None,:],None,[0,63]),'=',m('θ',angles,rows,[0,63]))
    b.eq('cos',m('θ',angles,rows,[63]),'=',m('c',cos,rows,[63]))
    b.eq('sin',m('θ',angles,rows,[63]),'=',m('s',sin,rows,[63]))
    def turn(name,t):
        a,d = t.chunk(2,-1)
        u = a*cos-d*sin
        v = a*sin+d*cos
        out = torch.cat([u,v],-1)
        def show(label,x):
            return m(label,x,rows,[63],'頭 0' if x.ndim==3 else '')
        b.eq(show(name+'a',a),'⊙',show('c',cos),'−',show(name+'b',d),'⊙',show('s',sin),'=',show('u',u))
        b.eq(show(name+'a',a),'⊙',show('s',sin),'+',show(name+'b',d),'⊙',show('c',cos),'=',show('v',v))
        b.eq('接成',m(name+'′',out,rows,[63,127],'頭 0'))
        return out
    return turn('Q',q), turn('K',k)


def block(x, b, layer, past):
    b.layer = layer
    cached = past is not None
    offset = past[0].shape[1] if cached else 0
    n = len(x)
    direction = b.facts['direction']
    led = b.facts['focus']
    rows = [0] if cached else [*led,direction,n-1]
    keys = [*led,direction,offset+n-1]
    channels = [0,1,4,5] if layer==1 else [0,1,5,6]
    if cached:
        channels = [5,6,7,8]
    def group(step,op,title,note):
        if cached:
            if op in ('out','res1'):
                op = 'decode'
            elif op!='append':
                op = {'lq':'project','la':'attention','ffn':'decode'}[step]
            step = 'cache'
        b.group(step,op,title,note)
    show = lambda name,v:m(name,v,rows,channels)
    if cached:
        b.group('cache','kv','讀出這一層的快取','上一輪留下了 637 個位置的 K、V。每層只讀取自己的那一份。')
        b.eq(m('K',past[0],keys[:-1],[63,127],'頭 0'),m('V',past[1],keys[:-1],[0],'頭 0'))
    group('lq','rms','RMSNorm','逐列平方、平均、加 ε、開根號。原值除以分母再乘 γ，這裡 γ=1。')
    u = norm(b,x,rows,channels,True)
    # Layer 1 transfers the direction word to the answer position. Later
    # layers compare that direction with each patch's positional component.
    if layer==1:
        qi,ki,vi,out = 4,2,3,5
    else:
        qi,ki,vi,out = 5,1,0,6
    parts = []
    for name,i,j,scale in [('Q',qi,63,.36),('K',ki,63,.36),('V',vi,0,.03)]:
        group('lq',name.lower(),name+' 投影與拆頭','先做無偏置線性投影，再把每列的 4096 個數分給 32 個頭。')
        a = linear(b,u,4096,[(i,j,scale)],name,rows)
        t = a.reshape(n,32,128).transpose(0,1)
        b.eq(m(name,a,rows,[j]),'→',m(name+'₀',t,rows,[j],'頭 0'))
        parts.append(t)
    q,k,v = parts
    group('lq','rope','RoPE 旋轉 Q 和 K','每頭前後兩半配對。第 i 對角度為 p × 10000^(−i/64)，追蹤第 63 和 127 欄，V 保持原樣。')
    pos = torch.arange(offset,offset+n)
    q,k = rotate(q,k,pos,b,rows)
    if cached:
        group('la','append','接到上一輪的 K、V 後面','K 已經旋轉過。只追加新列，過去的位置不再旋轉。')
        merged = []
        for name,old,new,c in zip('KV',past,[k,v],[[63,127],[0]]):
            t = torch.cat([old,new],1)
            b.eq(m('舊 '+name,old,[offset-1],c,'頭 0'),'接',m('新 '+name,new,[0],c,'頭 0'),'=',m(name,t,[offset-1,offset],c,'頭 0'))
            merged.append(t)
        k,v = merged
    group('la','score','相關分數與縮放','每個頭的寬度是 128。旋轉後的 Q 和 K 先作內積，再除以 √128。')
    dot = q@k.transpose(-1,-2)
    s = dot/(128**.5)
    cut = lambda key,x:m(key,x,rows,keys,'頭 0')
    b.eq(m('Q′',q,rows,[63,127],'頭 0'),'·',m('K′ᵀ',k.transpose(-2,-1),[63,127],keys,'頭 0'),'=',cut('QKᵀ',dot))
    b.eq(cut('QKᵀ',dot),'÷',m('√128',128**.5),'=',cut('S',s))
    group('la','mask','把未來的位置遮住','只允許 key 位置 ≤ query 位置。新的一列在最後面，能看到全部歷史。')
    future = torch.arange(n+offset)[None,:] > pos[:,None]
    mask = torch.zeros_like(future,dtype=x.dtype).masked_fill_(future,-torch.inf)
    scores = s + mask
    b.eq(cut('S',s),'+',m('M',mask,rows,keys),'=',cut('S′',scores))
    del dot,s
    group('la','softmax','逐列 Softmax','−∞ 對應的 exp 是 0。每個分母都用該列全部可見位置計算。')
    p = probabilities(b,scores,rows,keys,'頭 0','S′')
    assert not p.triu(1+offset).any()
    if not cached:
        b.facts['attention'].append(p[0,-1,keys].tolist())
    group('la','context','從所有可見位置讀取 V','第 0 頭是本例承載訊號的頭，其他頭的 V 都為 0。')
    context = p@v
    b.eq(cut('P',p),'·',m('V',v,keys,[0],'頭 0'),'=',m('PV',context,rows,[0],'頭 0'))
    group('la','out','合併所有頭再做輸出投影','第一層把方向寫入第 5 欄。第二層起把讀到的顏色加入第 6 欄，後續各層只微調。')
    flat = context.transpose(0,1).reshape(n,4096)
    b.eq(m('PV',context,rows,[0],'頭 0'),'併頭',m('C',flat,rows,[0]))
    att = linear(b,flat,4096,[(0,out,1. if layer<=2 else .004)],'O',rows)
    group('la','res1','加回輸入','讓原來的詞向量和這次讀到的線索同時留下來。')
    r = x+att
    b.eq(show('X',x),'+',show('O',att),'=',show('R',r))
    group('ffn','rms2','第二次 RMSNorm','這次使用第一次殘差之後的 R。')
    u = norm(b,r,rows,channels,True)
    cols = [5,6,7,8]
    f = lambda name,t:m(name,t,rows,cols)
    group('ffn','gate','Gate 投影','每列各自變成 11008 維。示範時讓共同的參考值控制四條通路。')
    gate = linear(b,u,11008,[(8,i,.024) for i in cols],'G',rows)
    group('ffn','silu','SiLU','先算 σ(G)=1/(1+exp(−G))，再把原值乘回去。')
    sigmoid = gate.sigmoid()
    b.eq(f('G',gate),'→ σ',f('σ(G)',sigmoid))
    a = sigmoid*gate
    b.eq(f('G',gate),'⊙',f('σ(G)',sigmoid),'=',f('SiLU',a))
    group('ffn','up','Up 投影','輸入也是正規化後的向量，和 Gate 平行。')
    up = linear(b,u,11008,[(i,i,.025) for i in cols],'U',rows)
    group('ffn','mul','逐元素相乘','每一格乘對應位置的門值。')
    h = a*up
    b.eq(f('SiLU',a),'⊙',f('U',up),'=',f('H',h))
    group('ffn','down','Down 投影','從 11008 欄回到 4096 欄。')
    d = linear(b,h,4096,[(i,i,.003) for i in cols],'D',rows)
    group('ffn','res2','第二次殘差','加回 R，交給下一層。最後一層接最終 RMSNorm。')
    b.eq(f('R',r),'+',f('D',d),'=',f('X′',r+d))
    return r+d,(k,v)


def decode(x,b,cache=None,save=False):
    next_cache = []
    for layer in range(1,33):
        x, kv = block(x,b,layer,cache[layer-1] if cache else None)
        if save:
            next_cache.append(kv)
    b.layer = 1
    def output(op,title,note):
        b.group('cache' if cache else 'norm' if op=='norm' else 'head',
                'eos' if cache else op,title,note)
    output('norm','最後一次 RMSNorm','每列各算各的。注意看最後一列第 6、7 欄。')
    cols = [5,6,7,8]
    rows = [len(x)-1] if cache else [b.facts['direction'],len(x)-1]
    u = norm(b,x,rows,cols,True)
    output('last','取序列末列','這一列負責預測下一個 token。前面的列已在注意力中參與計算。')
    z = u[-1:]
    b.eq(m('H',u,rows,cols),'取末列',m('h',z,[0],cols))
    output('logits','用獨立的語言輸出頭打分','第 6 欄正、負方向分別給 red 和 green。顏色詞回填後，第 7 欄會替結束符號打分。其餘欄權重皆為 0。')
    logits = linear(b,z,32000,[(6,RED,.48),(6,GREEN,-.48),(7,EOS,.38)],'logits',[0])
    output('softmax','32,000 個詞一起競爭','其餘 31,997 個詞的 logit 都是 0，各自貢獻 exp(0)=1，不能從分母刪掉。')
    prob = probabilities(b,logits.double(),[0],[EOS,RED,GREEN],name='logits')
    output('argmax','選出最大機率的位置','使用貪婪解碼。將索引交回原分詞表查名稱。')
    token = prob.argmax().item()
    b.eq('argmax',m('P',prob,[0],[EOS,RED,GREEN]),'=',m('詞 ID',token))
    slots = [RED,GREEN,EOS]
    b.facts['rounds'].append(dict(token=token, logits=logits[0,slots].tolist(), p=prob[0,slots].tolist()))
    if cache:
        # Final norm and LM head always read layer 32, whichever cache layer is inspected.
        last = b.chapters['cache'][0]
        tail = [g for g in last if g['op']=='eos']
        for items in b.chapters['cache'][1:]:
            items.extend(tail)
    return token, next_cache, logits


def answer(z,b,sp,side='left',check=False):
    x = fuse(z,sp,side,b)
    b.facts['rounds'] = []
    word, cache, _ = decode(x,b,save=True)
    new = embed([word])
    for layer in range(1,33):
        b.layer = layer
        b.group('cache','token','把選中的詞送回去','取第一輪的輸出 ID 查同一張嵌入表。新詞在序列尾端，影像不用再編碼。')
        b.eq(m('ID',word),'→',m('詞向量',new,[0],[5,6,7,8]))
    stop, _, step_logits = decode(new,b,cache=cache)
    del cache
    if check:
        ref = Book()
        ref.facts.update(direction=b.facts['direction'],focus=b.facts['focus'],attention=[],rounds=[])
        _,_,full = decode(torch.cat([x,new]),ref)
        torch.testing.assert_close(step_logits,full,rtol=2e-5,atol=1e-5)
        b.facts['maxError'] = (full-step_logits).abs().max().item()
    b.facts['word'] = sp.decode([word])
    b.facts['stop'] = sp.id_to_piece(stop)
    return [word,stop]
