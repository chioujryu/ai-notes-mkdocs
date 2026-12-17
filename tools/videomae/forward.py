"""Reproduce MCG-NJU's original VideoMAE-B with the converted HF weights."""
import torch
from safetensors.torch import load_file

from block import transformer
from clip import MEAN, STD, WEIGHTS, cube_rows, position, tube_mask, verify
from workbook import Book, mat

torch.set_num_threads(4)
LOCAL = [384,385,386]         # RGB at (dt,dy,dx) = (0,8,0) in token 678
BOTH = LOCAL+[429,430,431]    # plus the last pixel of the same row in 677


def load_weights():
    verify(WEIGHTS, 'sha256', 'bc053ca2840a038b1068269a4eec06ca569689e9a1ed9376a5b2b8a111be5290')
    return load_file(str(WEIGHTS), device='cpu')


def embed(rgb, w, b):
    eq, group = b.eq, b.group
    b.chapter('input', [104])
    group('rgb', '把相鄰的兩個像素換到 0～1', '幀 6 的 y = 104，取 x = 95 和 96。兩列分屬相鄰兩塊，欄位依序是 R、G、B。')
    raw = torch.from_numpy(rgb)
    pair = raw[6,104,95:97]
    scaled = pair.float()/255
    eq(mat('RGB',pair),'÷ 255 =',mat('顏色',scaled))
    group('scale','每個顏色有自己的基準', '兩列都減去同一組 ImageNet 平均值，再逐欄除以標準差。負值表示低於該色的平均值。')
    center = scaled-MEAN.flatten()
    eq(mat('顏色',scaled),'−',mat('μ',MEAN.flatten()),'=',mat('差',center))
    eq(mat('差',center),'÷',mat('σ',STD.flatten()),'=',mat('標準化',center/STD.flatten()))
    group('layout','把通道搬到前面，補上批次軸', '讀影片時顏色排在最後。Conv3D 要先看通道，再看時間和空間。右邊固定批次 0、紅色通道、樣本 6。')
    norm = (raw/255-MEAN.flatten())/STD.flatten()
    x = norm.permute(3,0,1,2).unsqueeze(0).contiguous()
    eq(mat('THWC',norm,[95,96],at=[6,104]),'→',mat('BCTHW',x,[104],[95,96],at=[0,0,6]))

    b.chapter('tube',[677,678])
    group('fold','把兩幀的同一塊排在一起', '先切時間，再切高和寬。每個像素的三個顏色排在一起，接著向右、向下，最後才進第二幀。')
    rows = cube_rows(x)
    cubes = rows.reshape(1,1568,2,16,16,3)
    points = rows.reshape(1,1568,512,3)
    eq(mat('X',x,[104],[95,96],at=[0,0,6]),'切塊 →',mat('時空塊',cubes,[0,1],at=[0,678,0,8]))
    for token, row in [(677,143),(678,128)]:
        eq(mat('時空塊',cubes,[0,15],at=[0,token,0,8]),'合併塊內時、高、寬 →',
           mat('像素',points,[row],at=[0,token]))
    eq(mat('像素',points,[128],at=[0,678]),'合併像素與顏色 →',b.x('P',rows,BOTH))
    b.chapter('project',[677,678])
    key = 'videomae.embeddings.patch_embeddings.projection.'
    kernel, bias = w[key+'weight'], w[key+'bias']
    weight = kernel.permute(2,3,4,1,0).reshape(1536,768)
    group('kernel','把卷積核排成右乘矩陣', '官方權重先列出 768 個輸出，再列通道、時間、高、寬。重排成與 P 相同的像素順序，每一欄對應一個輸出特徵。')
    eq(mat('K',kernel,[8],[0,15],at=[0,0,0]),'依序 dt、dy、dx、c、輸出 →',mat('W',weight,BOTH))
    group('multiply','用同一組權重讀完 1,568 塊','每一個輸出都用到全部 1,536 個輸入。現在把每塊轉成 768 欄，再各自加上偏置。')
    product = rows @ weight
    tokens = product + bias
    eq(b.x('P',rows,BOTH),'·',mat('W',weight,BOTH),'=',b.x('PW',product))
    eq(b.x('PW',product),'+',mat('b',bias),'=',b.x('E',tokens))
    eq(mat('Conv3D 輸出',tokens.transpose(1,2).reshape(1,768,8,14,14),[6],[5,6],at=[0,0,3]),
       '展平時間和空間，交換軸 →',b.x('E',tokens))

    b.chapter('pos',[677,678])
    group('angle','先把位置變成角度', '每對欄位共用一個頻率。取前兩對，看相鄰兩格怎麼得到不同的 sin、cos 數值。')
    places = torch.tensor([[677.],[678.]],dtype=torch.float64)
    exponents = torch.tensor([[0.,2/768]],dtype=torch.float64)
    scales = 10000**exponents
    angles = places/scales
    eq('10000 的冪',mat('2i / 768',exponents),'=',mat('分母',scales))
    eq(mat('位置',places),'÷',mat('分母',scales),'=',mat('θ',angles))
    eq('sin',mat('θ',angles),'=',mat('偶數欄',angles.sin()))
    eq('cos',mat('θ',angles),'=',mat('奇數欄',angles.cos()))
    group('encode','把每一塊的地址加回去','依原本的順序配對，讓 677 和 678 即使外觀一樣，也能靠位置分開。')
    pos = position(768)
    full = tokens+pos
    eq(b.x('E',tokens),'+',b.x('位置',pos,[1,2,3]),'=',b.x('Z',full))
    b.chapter('mask',[677,678])
    mask = tube_mask()
    visible, hidden = torch.where(~mask)[0], torch.where(mask)[0]
    group('tube','同一張空間遮罩，沿時間重複 8 次','0 留下，1 遮住。固定隨機種子 42。第 6 列的第 5 欄留下，第 6 欄遮住。')
    eq(mat('空間遮罩',mask[:196].int().view(14,14),[6],[5,6]),'展平並重複 →',mat('M',mask.int().view(1,-1),cols=[677,678]))
    group('keep','只帶走 160 列','保留位置依原始編號由小到大排序。原本的第 677 列現在排到 70，678 在另一張清單的第 607 格。')
    eq('where M = 0 →',mat('可見索引',visible,cols=[69,70,71]))
    eq('where M = 1 →',mat('遮罩索引',hidden,cols=[606,607,608]))
    eq(b.x('Z',full),'選出可見列 →',mat('Encoder 輸入',full[:,visible],[70]))
    return x, full[:,visible], visible, hidden


def assemble(encoded, visible, hidden, w, b):
    b.chapter('bridge',[70])
    b.group('norm','整理第 12 層的輸出','最後再對每列做一次 LayerNorm，讓即將交給解碼器的特徵有一致的尺度。')
    norm = b.norm(encoded,w,'videomae.layernorm')
    b.group('project','從 768 欄壓到 384 欄','每一個可見位置各自投影，沒有偏置。位置數仍然是 160。')
    narrow = b.linear('D',norm,w['encoder_to_decoder.weight'],src='LN')
    b.chapter('join',[70])
    pos = position(384)
    b.group('position','用原始序號找地址','重新用 384 欄計算位置表，公式和步驟 4 相同，冪次的分母改成 384。用原始序號 677 取值，不能用新列號 70。')
    known = narrow+pos[:,visible]
    b.eq(mat('位置表',pos,[677,678]),'選出可見列 →',b.x('Pᵥ',pos[:,visible]))
    b.eq(b.x('D',narrow),'+',b.x('Pᵥ',pos[:,visible]),'=',b.x('已知',known))
    b.group('mask','空位用同一個學來的向量','遮罩向量沿著 1,408 列廣播。加上各自的位置之後，才分得出每一列要補哪裡。')
    empty = w['mask_token']+pos[:,hidden]
    b.eq(mat('Mask',w['mask_token']),'+',mat('Pₘ',pos[:,hidden],[607]),'=',mat('待補',empty,[607]))
    b.group('cat','先放可見列，再放待補列','沿位置軸上下接起來。這個順序還沒排回影片，所以第 607 個待補位置對應到列號 767。')
    result = torch.cat((known,empty),1)
    b.eq(b.x('已知',known),'接上',mat('待補',empty,[607]),'=',mat('Decoder 輸入',result,[70,159,160,767]))
    return result


def compare(x, decoded, hidden, w, b):
    b.chapter('head',[607])
    eq, group = b.eq, b.group
    group('tail','只取最後 1,408 列','前 160 列已經看過。從列 160 開始切，待補位置 767 就落到輸出的 607。')
    eq(mat('Decoder 輸出',decoded,[70,160,767]),'取 160 起的列 →',b.x('待補列',decoded[:,160:]))
    group('norm','最後一次整理特徵','一列只在自己的 384 欄內正規化。先取出要預測的列，可以省去處理其餘位置的開銷。')
    norm = b.norm(decoded[:,160:],w,'decoder.norm')
    group('predict','每個位置交出 1,536 個預測','這些數字可以大於 1，也可以是負的。第 384 到 386 欄是第一幀第 8 排最左像素的 RGB 預測，編號從 0 起算。')
    pred = b.linear('預測',norm,w['decoder.head.weight'],w['decoder.head.bias'],cols=LOCAL,src='LN')
    group('pixel','拉近看球上的一點','把預測第 607 列改排回 512 個 RGB 三元組。第 128 點就是要找的球面像素。')
    eq(b.x('預測',pred,LOCAL),'reshape →',mat('預測 RGB',pred.reshape(1,1408,512,3),[128],at=[0,607]))
    eq('取第 128 點 →',mat('預測值',pred[0,607,384:387]))

    b.chapter('target',[128])
    group('undo','先還原顏色尺度','左邊固定樣本 6、像素 (104,96)。只在準備答案時使用尚未遮罩的影片。')
    pixel = x[0,:,6,104,96]
    rescaled = x*STD
    unnorm = rescaled+MEAN
    eq(mat('標準化像素',pixel),'⊙',mat('σ',STD.flatten()),'=',mat('乘積',rescaled[0,:,6,104,96]))
    eq(mat('乘積',rescaled[0,:,6,104,96]),'+',mat('μ',MEAN.flatten()),'=',mat('RGB',unnorm[0,:,6,104,96]))
    raw = cube_rows(unnorm).reshape(1,1568,512,3)
    avg = raw.mean(2,keepdim=True)
    diff = raw-avg
    var = raw.var(2,correction=1,keepdim=True)
    sd = var.sqrt()+1e-6
    z = diff/sd
    def pixels(name,t):
        return mat(name,t,[128],at=[0,678])
    group('center','一塊算三個平均','固定第 678 塊。分別把 512 個紅、綠、藍數值加總後除以 512。')
    eq(mat('還原影片',unnorm,[104],[96],at=[0,0,6]),'依步驟 2 重排 →',pixels('RGB 塊',raw))
    eq('Σ 像素',pixels('RGB 塊',raw),'÷ 512 =',pixels('各色平均',avg))
    eq(pixels('RGB 塊',raw),'−',pixels('各色平均',avg),'=',pixels('偏差',diff))
    group('std','用每個顏色的起伏當單位','這裡用樣本變異數，所以分母是 511。標準差開完根號才加 ε，和 Transformer 裡的 LayerNorm 不一樣。')
    eq(pixels('偏差',diff),'⊙',pixels('偏差',diff),'=',pixels('偏差²',diff.square()))
    eq('Σ 像素',pixels('偏差²',diff.square()),'÷ 511 =',pixels('變異數',var))
    eq('√',pixels('變異數',var),'+ 10⁻⁶ =',pixels('分母',sd))
    eq(pixels('偏差',diff),'÷',pixels('分母',sd),'=',pixels('標準化塊',z))
    group('select','只留下遮住的答案','每個像素都按 RGB 排列。用步驟 5 相同的遮罩順序篩選，才能讓這一列對到正確的預測。')
    target = z.flatten(2)[:,hidden]
    eq(pixels('標準化塊',z),'展平 →',mat('全片答案',z.flatten(2),[678],LOCAL))
    eq(mat('全片答案',z.flatten(2),[678],LOCAL),'選出遮罩列 →',mat('目標',target,[607],LOCAL))

    b.chapter('loss',[607])
    group('point','先算球上這一點','一次讀出紅、綠、藍的誤差。平方讓正負誤差無法互相抵銷。')
    delta = pred-target
    sq = delta.square()
    def spot(name,t):
        return mat(name,t[0,607,384:387])
    eq(spot('預測',pred),'−',spot('目標',target),'=',spot('差',delta))
    eq(spot('差',delta),'⊙',spot('差',delta),'=',spot('平方差',sq))
    eq('Σ',spot('平方差',sq),'÷ 3 =',mat('單點 MSE',sq[0,607,384:387].mean()))
    group('all','把所有待補位置算進來','分母只算遮罩區域。共 1,408 塊，每塊有 512 個像素，每點 3 色。')
    eq(b.x('預測',pred,LOCAL),'−',b.x('目標',target,LOCAL),'=',b.x('差',delta,LOCAL))
    eq(b.x('差',delta,LOCAL),'⊙',b.x('差',delta,LOCAL),'=',b.x('平方差',sq,LOCAL))
    eq('Σ 全部',b.x('平方差',sq,LOCAL),'=',mat('總平方差',sq.sum()))
    eq(mat('總平方差',sq.sum()),'÷ 2,162,688 =',mat('MSE',sq.mean()))
    return dict(pred=pred,target=target,mse=sq.mean(),avg=avg[:,hidden],sd=sd[:,hidden])


@torch.inference_mode()
def run(rgb,weights):
    book = Book()
    x, signal, visible, hidden = embed(rgb,weights,book)
    layers = []
    for stage, depth, root in [('encoder',12,'videomae.encoder.layer'), ('decoder',4,'decoder.decoder_layers')]:
        order = visible
        if stage == 'decoder':
            signal = assemble(signal,visible,hidden,weights,book)
            order = torch.cat((visible,hidden))
        for i in range(depth):
            prefix = f'{root}.{i}.'
            params = {k.removeprefix(prefix):v for k,v in weights.items() if k.startswith(prefix)}
            signal = transformer(signal,params,book,stage,i+1,order)
            layers.append(signal)
    scores = compare(x,signal,hidden,weights,book)
    return dict(**scores, layers=layers, chapters=book.chapters)
