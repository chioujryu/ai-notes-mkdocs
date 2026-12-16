// Research extension. Fixed teaching weights, independent of the viewer's choice.
import {
  seq, tr, map, add, scale, cat, sub, mm, sigmoid, tanhGelu,
  weights, recorder, project, norm, softmax,
} from '../../javascripts/lesson-math.js';

function features(log, hidden, events) {
  log('從 4B 取出七列', '7×2560',
    '每段單獨送進 4B，取最後一個有效輸入位置的向量。依 E01 到 E07 排好，先別把正解餵進去。',
    ['H',hidden]);
  const content = project(log,'壓縮片段內容','7×2560 · 2560×512 → 7×512',
    hidden,weights(4,4,704,.57),weights(1,4,705,.1));
  const stamps = events.map(({start,end})=>[start,end,end-start]);
  const times = log('原片上的相對位置','7×3',
    '三欄依序是起點、終點、時長。E03 的 194、199、5 都除以原片長度 520 秒。',
    ['原片秒數',stamps],'÷',['全長',[[520]]],'=',['T',scale(stamps,1/520)]);
  const timing = project(log,'把時間投影到同一寬度','7×3 · 3×512 → 7×512',
    times,weights(3,4,706,.75));
  return log('讓編碼器同時看見內容與時間','7×512',
    '同一句話在開場和結尾，可能有不同作用。相加後還是每個片段一列。',
    ['內容',content],'+',['時間嵌入',timing],'=',['X₀',add(content,timing)]);
}

function encoderLayer(log, x, layer) {
  const label = '第 '+layer+' 層 · ';
  const seed = 800 + 10*layer;
  const n = norm(log,label+'注意力前的 LayerNorm','7×512',x,'ln');
  const qkv = project(log,label+'同時計算 Q、K、V','7×512 · 512×1536 → 7×1536',
    n,weights(4,12,seed,.53),weights(1,12,seed+1,.06));
  const heads = seq(2,h=>{
    const name = label+'頭 '+(h+1)+' · ';
    const [q,k,v] = seq(3,i=>sub(qkv,4*i+2*h,2));
    log(name+'拆出三組欄位','每頭 Q、K、V 各 7×64',
      '提案用 8 頭，每頭 64 維。手算改成 2 頭，各從 Q、K、V 取 2 欄。',
      ['Q',q],['K',k],['V',v]);
    const scores = log(name+'前後都能看','7×64 · 64×7 → 7×7',
      '剪輯時已拿到整支原片。E03 可以參考後來的翻牌，但還不能把答案寫進按鈕。',
      ['Q',q],'·',['Kᵀ',tr(k)],'=',['分數',mm(q,tr(k))]);
    const scaled = log(name+'縮放','7×7',
      '除以每頭維度的平方根。提案除以 √64 = 8，手算除以 √2。',
      ['分數',scores],'÷',['√d',[[Math.sqrt(2)]]],'=',['縮放後',scale(scores,1/Math.sqrt(2))]);
    const p = softmax(log,name+'各段的參考比例','7×7',scaled);
    return log(name+'加權讀取','7×7 · 7×64 → 7×64',
      '每一列用剛才的比例讀取七段內容。',
      ['P',p],'·',['V',v],'=',['PV',mm(p,v)]);
  });
  const joined = log(label+'並排各頭','7×512',
    '七段的順序維持不變，把同一段從兩頭讀到的線索接在一起。',
    ['頭 1',heads[0]],['頭 2',heads[1]],'→',['串接',cat(...heads)]);
  const attention = project(log,label+'輸出投影','7×512 · 512×512 → 7×512',
    joined,weights(4,4,seed+2,.46),weights(1,4,seed+3,.06));
  const u = log(label+'第一次殘差','7×512','原來的線索加上前後文。',
    ['X',x],'+',['注意力輸出',attention],'=',['U',add(x,attention)]);
  const normalized = norm(log,label+'前饋網路前的 LayerNorm','7×512',u,'ln');
  const wide = project(log,label+'前饋升維','7×512 · 512×2048 → 7×2048',
    normalized,weights(4,8,seed+4,.47),weights(1,8,seed+5,.05));
  const activated = log(label+'GELU','7×2048',
    '這裡假設中間寬度 2048，手算寬度 8。每格代入 0.5x × [1 + tanh(√(2/π) × (x + 0.044715x³))]。',
    ['x',wide],'→',['GELU(x)',map(wide,tanhGelu)]);
  const out = project(log,label+'前饋降維','7×2048 · 2048×512 → 7×512',
    activated,weights(8,4,seed+6,.41),weights(1,4,seed+7,.05));
  return log(label+'第二次殘差','7×512',
    layer===1?'把七列完整送入第二層。':'同一份 Z 同時交給三個預測頭。',
    ['U',u],'+',['前饋輸出',out],'=',[layer===1?'X₁':'Z',add(u,out)]);
}

function predictBounds(log, z, events) {
  const raw = project(log,'替每段算三個數字','7×512 · 512×3 → 7×3',
    z,weights(4,3,901,.45),weights(1,3,902,.09));
  const offsets = log('起點和終點各往哪裡移？','7×2',
    '前兩欄取 tanh(x) = (exp(2x) − 1) ÷ (exp(2x) + 1)。這裡設計成最多移動一秒，負值提早、正值延後。',
    ['前兩欄',sub(raw,0,2)],'→',['偏移秒數',map(sub(raw,0,2),Math.tanh)]);
  const saliency = log('這一段有多值得留？','7×1',
    '第三欄取 σ(x) = 1 ÷ (1 + exp(−x))，得到 0 到 1 之間的顯著度。',
    ['末欄',sub(raw,2,1)],'→',['顯著度',map(sub(raw,2,1),sigmoid)]);
  const seconds = events.map(({start,end})=>[start,end]);
  log('把建議切點對回原片','7×2',
    '逐列加回原片秒數。要先確認沒有切掉半句話，再用較高幀率核對。分鏡重播仍採用人工確認的時間。',
    ['起訖秒數',seconds],'+',['偏移秒數',offsets],'=',['建議起訖',add(seconds,offsets)]);
  return log('合成三欄','7×3','每列都是起點偏移、終點偏移、顯著度。',
    ['偏移秒數',offsets],['顯著度',saliency],'→',['預測',cat(offsets,saliency)]);
}

function predictRoles(log, z) {
  const logits = project(log,'每段對七種角色各打一個分數','7×512 · 512×7 → 7×7',
    z,weights(4,7,903,.66),weights(1,7,904,.08));
  log('讀懂欄位','7×7',
    '欄位依序為鋪陳、規則、轉折、細節、揭曉、反應、收尾。這組權重沒受過訓練，最高分可能跟剪輯師的標註不同。',
    ['角色分數',logits]);
  return softmax(log,'挑一個主要角色','7×7',logits);
}

function compatibility(log, z) {
  const from = project(log,'現在這段怎麼結束？','7×512 · 512×64 → 7×64',
    z,weights(4,2,905,.56));
  const to = project(log,'下一段怎麼開始？','7×512 · 512×64 → 7×64',
    z,weights(4,2,906,.56));
  const raw = log('兩個方向，兩套權重','7×64 · 64×7 → 7×7',
    '這裡把配對向量設成 64 維，手算用 2 維。第 i 列、第 j 欄代表 i 接 j 的內積。兩段互換，分數也可能改變。',
    ['離開',from],'·',['進入ᵀ',tr(to)],'=',['S',mm(from,tr(to))]);
  // Explicit editorial constraints for the seven verified clips, not learned labels.
  const next = [[2],[3],[4,5],[6],[6],[7],[]];
  const mask = map(raw,(_,i,j)=>next[i].includes(j+1) ? 0 : -Infinity);
  const scores = log('先套用剪輯規則','7×7',
    '編輯指定共同開場與結尾，中間只能放一段八秒的證據。E03 接 E04 或 E05 皆可，E04 再接 E05 就違規。禁止的位置加上 −∞。',
    ['S',raw],'+',['遮罩',mask],'=',['合法分數',add(raw,mask)]);
  const rows = softmax(log,'只對有後繼的前六列做 Softmax','6×7',scores.slice(0,6));
  const stop = [Array(7).fill(0)];
  const probs = log('最後一幕停下來','7×7',
    'E07 整列都禁止，直接補一列 0。若把七個 −∞ 一起送進 Softmax，就會算到 0 ÷ 0。',
    ['E01～E06',rows],['E07',stop],'→',['接續機率',[...rows,...stop]]);
  return {scores,probs};
}

function findRoutes(log, probs, events) {
  const durations = events.map(({start,end})=>end-start);
  const numberedPaths = candidates=>candidates.map(({path})=>path.map(i=>i+1));
  let beam = [{path:[0],seconds:durations[0],prob:1}];
  for (let step=1; step<=5 && beam.length; step++) {
    const expanded = [];
    for (const {path,seconds,prob} of beam) {
      probs[path.at(-1)].forEach((p,j)=>{
        if (p>0) expanded.push({
          path:[...path,j], seconds:seconds+durations[j], prob:prob*p,
          previous:prob, edge:p, elapsed:seconds,
        });
      });
    }
    const column = key => expanded.map(candidate=>[candidate[key]]);
    const last = expanded.map(({path})=>[durations[path.at(-1)]]);
    log('第 '+step+' 次接片',expanded.length+'×'+(step+1)+'，每列一條路',
      '以 1 代表 E01，依此類推。把機率沿路相乘，秒數沿路相加。超過 40 秒的路先刪掉，其餘按機率保留前兩條。',
      ['片段編號',numberedPaths(expanded)],'↵',
      ['原機率',column('previous')],'⊙',['接續機率',column('edge')],'=',['累積機率',column('prob')],'↵',
      ['已播秒數',column('elapsed')],'+',['新增秒數',last],'=',['總秒數',column('seconds')]);
    beam = expanded.filter(c=>c.seconds<=40).sort((a,b)=>b.prob-a.prob).slice(0,2);
  }
  // Keep button order independent of model confidence: the tag (E05) is A.
  const cuts = beam.filter(c=>c.seconds===40 && c.path.at(-1)===6)
    .sort((a,b)=>b.path[3]-a.path[3]);
  if (cuts.length) {
    log('留下剛好 40 秒、走到 E07 的路徑',cuts.length+'×6',
      '有兩條路時，先列 A 的翻牌，再列 B 的評語。這是模型在規則限制下算的機率，觀眾點哪個按鈕還要另外量。',
      ['片段編號',numberedPaths(cuts)],['秒數',cuts.map(c=>[c.seconds])],['機率',cuts.map(c=>[c.prob])]);
  }
  return cuts.map(c=>c.path.map(i=>events[i].id));
}

export function temporal(hidden, events) {
  const book = {};
  const x = features(recorder(book,'feature'),hidden,events);
  const log = recorder(book,'encoder');
  const z = encoderLayer(log,encoderLayer(log,x,1),2);
  const bounds = predictBounds(recorder(book,'boundary'),z,events);
  const roles = predictRoles(recorder(book,'role'),z);
  const {scores,probs} = compatibility(recorder(book,'compatibility'),z);
  const routes = findRoutes(recorder(book,'search'),probs,events);
  return {book,roles,bounds,scores,probs,routes};
}
