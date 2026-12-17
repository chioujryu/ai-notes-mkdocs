"""One pre-LN block for both halves of the masked autoencoder."""
import torch
import torch.nn.functional as F
from workbook import mat


def transformer(x, params, book, stage, layer, indices):
    _, n, width = x.shape
    heads = width//64
    encoder = stage == 'encoder'
    query = 70 if encoder else 767
    rows = [70] if encoder else [70, 767]
    book.chapter(f'{stage}{layer}', rows)
    eq, group, m = book.eq, book.group, book.x
    group('ln1', '進入注意力前，先整理每一列', f'橫著看一個位置的 {width} 個特徵。各列自己算平均和變異數，再用這一層學到的 γ、β 調整尺度。')
    z = book.norm(x, params, 'layernorm_before')
    group('qkv', '同一份特徵，做出三種用途', 'Q 是這格想找的線索，K 讓別格判斷它是否相關，V 才是要傳過來的內容。Q 和 V 有偏置，K 沒有。')
    a = 'attention.attention.'
    q, k, v = [book.linear(label, z, params[a+key+'.weight'], params.get(a+label.lower()+'_bias'), src='LN')
               for label, key in zip('QKV', ('query','key','value'))]

    group('split', '切出平行的注意力頭', f'每一列分成 {heads} 段，每段 64 欄。把頭的軸移到位置軸前面，讓每個頭各算一張關聯表。下列切片看第 0 頭。')
    def split(name, tensor):
        divided = tensor.reshape(1,n,heads,64)
        result = divided.transpose(1,2)
        eq(m(name,tensor), 'reshape →', mat(name+'分頭', divided, at=[0,query]),
           '交換軸 1、2 →', m(name+'ₕ', result))
        return result
    q, k, v = [split(name, t) for name,t in zip('QKV', (q,k,v))]
    group('score', '一格和哪些位置有關？', '每個頭都把 Q 除以 √64 = 8，再乘上 K 的轉置。縮放可以避免內積太大，讓下一步的權重過於集中。')
    eq(m('Qₕ',q), '÷ 8 =', m('Q′',q/8))
    eq(m('Kₕ',k), '轉置 →', mat('Kᵀ',k.transpose(-2,-1),cols=rows))
    scores = (q/8) @ k.transpose(-2,-1)
    eq(m('Q′',q/8), '·', mat('Kᵀ',k.transpose(-2,-1),cols=rows), '=', m('S',scores,rows))

    group('softmax', '把相似分數變成比例', f'每一列先減掉自己的最大值，避免指數溢位。分母要加完全部 {n:,} 欄，不能只加畫面上的幾欄。')
    peak = scores.amax(-1,keepdim=True)
    exps = (scores-peak).exp()
    total = exps.sum(-1,keepdim=True)
    prob = scores.softmax(-1)
    eq('max 欄',m('S',scores,rows),'=',m('最大值',peak))
    eq(m('S',scores,rows),'−',m('最大值',peak),'=',m('S′',scores-peak,rows))
    eq('exp',m('S′',scores-peak,rows),'=',m('E',exps,rows))
    eq('Σ 欄',m('E',exps,rows),'=',m('分母',total))
    eq(m('E',exps,rows),'÷',m('分母',total),'=',m('A',prob,rows))
    eq('Σ 欄',m('A',prob,rows),'=',m('列和',prob.sum(-1,keepdim=True)))
    torch.testing.assert_close(prob.sum(-1),torch.ones_like(prob[...,0]),atol=1e-6,rtol=1e-6)
    heat = [None]*1568
    for i, value in zip(indices.tolist(),prob[0,0,query].tolist()):
        heat[i] = value
    book.chapter_data['heat'] = [[heat[i:i+14] for i in range(t,t+196,14)] for t in range(0,1568,196)]
    del scores, exps

    group('mix', '依權重收集各處的內容', f'第 {query} 列的每個權重都會乘上相應的 V。沿著位置加總，最後留下 64 個數。')
    context = prob @ v
    eq(m('A',prob,rows),'·',m('Vₕ',v),'=',m('H',context))
    group('merge', '把各頭拼回同一列', '先把位置軸移回來，接著按頭的順序並排。第 63 欄和第 64 欄剛好跨過兩個頭。')
    merged = context.transpose(1,2).reshape(1,n,width)
    eq(m('H',context),'交換軸 1、2 →',mat('H′',context.transpose(1,2),at=[0,query]),
       '合併末兩軸 →',m('拼接',merged,[63,64]))
    group('out', '重新混合每個頭帶回的資訊', '投影矩陣把各頭的特徵一起考慮，輸出寬度和進入這層時相同。')
    projected = book.linear('O',merged,params['attention.output.dense.weight'],params['attention.output.dense.bias'],src='拼接')
    group('add1', '第一次殘差相加', '原來的位置資訊仍有一條直達路徑。這裡接回的是進入第一個 LayerNorm 之前的 X。')
    y = x+projected
    eq(m('X',x),'+',m('O',projected),'=',m('Y',y))
    group('ln2', '再做一次逐列標準化', '注意力已改變每列的數值分布。這裡用另一組 γ、β，幫接下來的特徵轉換準備輸入。')
    z = book.norm(y,params,'layernorm_after')
    group('fc1', '讓每一格有更多特徵組合', f'所有位置共用同一組權重。寬度從 {width} 擴到 {4*width}，位置數量保持不變。')
    h = book.linear('U',z,params['intermediate.dense.weight'],params['intermediate.dense.bias'],src='LN')
    group('gelu', 'GELU 讓強弱訊號有不同通過率', '逐元素算標準常態累積機率 Φ。erf 是誤差函數。乘回 U 時，小的負數仍可能留下一點訊號。')
    r = h / (2**.5)
    phi = (1+r.erf())/2
    hidden = F.gelu(h)
    eq(m('U',h),'÷ √2 =',m('u',r))
    eq('erf',m('u',r),'=',m('e',r.erf()))
    eq('( 1 +',m('e',r.erf()),') ÷ 2 =',m('Φ',phi))
    eq(m('U',h),'⊙',m('Φ',phi),'=',m('G',hidden))
    group('fc2', '把寬度收回來', '把剛才打開的特徵組合投影回原來的寬度，才能和殘差支線逐格相加。')
    f = book.linear('F', hidden,params['output.dense.weight'],params['output.dense.bias'],src='G')
    group('add2', '第二次殘差相加', '把 Y 和轉換後的 F 相加。這一列接著送進下一層，最後一層則交給輸出端。')
    eq(m('Y',y),'+',m('F',f),'=',m('本層輸出',y+f))
    return y+f
