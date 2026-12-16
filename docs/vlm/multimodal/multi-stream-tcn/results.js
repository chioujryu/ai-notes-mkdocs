import {unpack, range} from './tensors.js';

const zh = [
  '在酒吧','參加派對','在餐廳','在家','在工作地點','在學校','在健身房','洗澡','騎單車','打掃','用電腦工作',
  '烹飪','洗衣','穿衣','飲酒','乘車','開車','進食','搭電梯','運動','梳洗','在車裡','上課中','開會中','室內',
  '做實驗','躺著','搭公車','在海灘','戶外','手機在包裡','手機拿在手上','手機在口袋','手機放桌上',
  '跑步','購物','唱歌','坐著','睡覺','下樓梯','上樓梯','站立','散步','瀏覽網頁','說話','上廁所','走路',
  '洗碗','看電視','和同事在一起','和朋友在一起'
];
const talking = 44, walking = 46;
export function scores({labels,head},fmt) {
  const runs = ['A','B'].map(key=>unpack(head,key).y);
  const bars = [walking,talking].map(j=>`<div class="duo"><b>${zh[j]} <span>${labels[j]}</span></b>`+
    runs.map((p,i)=>`<div class="score" data-run="${i?'B':'A'}">
      <b>${i?'B':'A'}</b><div><i style="width:${100*p.at(0,j)}%"></i></div><span>${fmt(p.at(0,j))}</span>
    </div>`).join('')+'</div>').join('');
  const rows = labels.map((label,j)=>`<tr data-label="${label}">
    <th scope="row"><span>${j}　${zh[j]}</span><small lang="en">${label}</small></th>
    ${runs.map((p,i)=>`<td data-run="${i?'B':'A'}">${fmt(p.at(0,j))}</td>`).join('')}</tr>`).join('');
  return {bars,table:`<table><caption>兩次輸出 p 的 shape 各為 [1 × 51]，依照論文圖 5 排列。</caption>
    <thead><tr><th>索引與標籤</th><th>A 安靜</th><th>B 聊天</th></tr></thead><tbody>${rows}</tbody></table>`};
}

export function sigmoidSteps({z,y},fmt) {
  const names = ['Z','−Z','exp(−Z)','1 + exp(−Z)','p = 1 ÷ 分母'];
  const steps = [talking,walking].map(j=>{
    const logit = z.at(0,j), exp = Math.exp(-logit);
    return [logit,-logit,exp,1+exp,y.at(0,j)];
  });
  return `<table><caption>各步 shape 均為 [1 × 51]，節錄第 44、46 欄</caption>
    <thead><tr><th>運算</th><th>說話</th><th>走路</th></tr></thead>
    <tbody>${names.map((name,i)=>`<tr><th>${name}</th>${steps.map(col=>`<td>${fmt(col[i])}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

export function trace(id,layer,fmt) {
  if (id==='fc1'||id==='fc2') {
    const pair = x=>range(2).map(i=>fmt(x.at(0,i))).join('，');
    return `把前兩欄連起來看。乘積 M 是 [${pair(layer.m)}]，加偏置後變成 [${pair(layer.z)}]，ReLU 留下 [${pair(layer.y)}]。三個張量的完整 shape 都是 [1 × ${layer.y.shape[1]}]。`;
  }
  const read = x=>fmt(x.at(0,0,0));
  return `追蹤第 0 個時間點、第 0 通道。逐通道卷積得到 ${read(layer.d)}，混合通道後是 ${read(layer.m)}。再加上偏置 ${fmt(layer.bias.at(0))}，得到 ${read(layer.z)}。ReLU 最後留下 ${read(layer.y)}。`;
}
