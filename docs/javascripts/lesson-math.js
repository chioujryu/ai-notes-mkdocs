// Numerical steps shared by the two interactive Qwen lessons.
const seq = (n, f) => Array.from({length:n}, (_,i) => f(i));
const grid = (m,n,f) => seq(m, i => seq(n,j => f(i,j)));
const tr = x => grid(x[0].length, x.length, (i,j) => x[j][i]);
const sum = a => a.reduce((s,v) => s+v,0);
const dot = (a,b) => sum(a.map((v,j) => v*b[j]));
const map = (x,f) => x.map((r,i) => r.map((v,j) => f(v,i,j)));
const add = (x,y) => map(x,(v,i,j) => v+y[i][j]);
const mul = (x,y) => map(x,(v,i,j) => v*y[i][j]);
const scale = (x,c) => map(x,v => v*c);
const cat = (...xs) => xs[0].map((_,i) => xs.flatMap(x => x[i]));
const sub = (x,start,n) => x.map(r => r.slice(start,start+n));

// Show a dot product at checkpoint dimensions without allocating a billion weights.
// Repeat the small matrices, sharing each coefficient across its copies along K.
// The viewer sees a few entries, but every displayed output sums all K terms.
function productPreview({real,items}) {
  if(items[1]!=='·'||items[0][0]==='one-hot') return null;
  const match=/^(m|\d+)×(\d+) · (\d+)×(\d+) →/.exec(real);
  if(!match)return null;
  const a=items[0][1], b=items[2][1];
  const m=match[1]==='m'?a.length:Number(match[1]), k=Number(match[2]), n=Number(match[4]);
  if(k!==Number(match[3])||k<b.length) throw Error('原尺寸內積維度不符');
  const left=(i,j)=>a[i%a.length][j%b.length];
  function right(i,j) {
    const source=i%b.length;
    const copies=1+Math.floor((k-1-source)/b.length);
    return b[source][j%b[0].length]/copies;
  }
  function value(i,j) {
    let acc=0;
    for(let p=0;p<k;p++) acc+=left(i,p)*right(p,j);
    return acc;
  }
  const indices=l=>l>4?[0,1,null,l-1]:seq(l,i=>i);
  const sample=(name,r,c,f)=>[name,indices(r).map(i=>indices(c).map(j=>
    i===null?(j===null?'⋱':'⋮'):j===null?'…':f(i,j)
  )),r+'×'+c];
  return [sample('A',m,k,left),'·',sample('B',k,n,right),'=',sample('C',m,n,value)];
}
function mm(x,w) {
  if (x[0].length !== w.length) throw new Error('矩陣內側維度不同');
  const columns = tr(w);
  return x.map(r => columns.map(c => dot(r,c)));
}
const sigmoid = x => 1/(1+Math.exp(-x));
const silu = x => x*sigmoid(x);
const tanhGelu = x => x*(1+Math.tanh(Math.sqrt(2/Math.PI)*(x+0.044715*x**3)))/2;
// erf via its convergent power series for the small merger inputs in this example.
function gelu(x) {
  const z = x/Math.SQRT2;
  let term=z, s=z;
  for (let n=1;n<=45;n++) {term *= -z*z/n; s += term/(2*n+1);}
  return x*(0.5+s/Math.sqrt(Math.PI));
}
function weights(m,n,seed,gain=1) {
  // Small deterministic, rounded parameters. They do not depend on the image.
  let state = seed;
  return grid(m,n,() => {
    state = (Math.imul(1664525,state)+1013904223) >>> 0;
    return Math.round((state/2147483648-1)*gain*100)/100;
  });
}

function recorder(book,key) {
  const lines = book[key] = [];
  return (title,real,rule,...items) => {
    lines.push({title,real,rule,items});
    return items.at(-1)[1];
  };
}

function project(log,title,real,x,w,bias) {
  const y = mm(x,w);
  log(title,real,'每一橫列各做一次投影。先看中間兩個維度有沒有對上。',['X',x],'·',['W',w],'=',['XW',y]);
  if (!bias) return y;
  return log(title+' · 加偏置',real.split('→').at(-1),'每一列都加同一個 b。',['XW',y],'+',['b',bias],'=',['Y',map(y,(v,i,j) => v+bias[0][j])]);
}

function norm(log,title,real,x,mode='rms') {
  const ln = mode==='ln', l2 = mode==='l2', d=x[0].length;
  const mean = x.map(r => [sum(r)/d]);
  const centered = ln ? map(x,(v,i) => v-mean[i][0]) : x;
  if (ln) log(title+' · 先扣平均',real,'μ = 每一列的平均。',['X',x],'−',['μ',mean],'=',['X−μ',centered]);
  const squares = map(centered,v => v*v);
  const s = squares.map(r => [sum(r)/(l2?1:d)]);
  const den = map(s,v => Math.sqrt(v+1e-6));
  const y = map(centered,(v,i) => v/den[i][0]);
  const gain = [Array(d).fill(1)];
  const bias = [Array(d).fill(0)];
  log(title+' · 算分母',real,(l2?'加總平方值':'取平方值的平均')+'，加 0.000001，再開根號。',['平方',squares],'→',[l2?'平方和':'平均平方',s],'→',['分母',den]);
  return log(title+' · 除以分母',real,l2?'每個向量都除以自己的長度。':ln?'用 γ = 1、偏置 = 0。':'用有效倍率 γ = 1，讓你看清楚正規化的效果。',
    [ln?'X−μ':'X',centered],'÷',['分母',den],
    ...(!l2?['=',['標準化',y],'↵',['標準化',y],'⊙',['γ',gain]]:[]),
    ...(ln?['=',['縮放後',y],'↵',['縮放後',y],'+',['偏置',bias]]:[]),'=',['Y',y]);
}

function softmax(log,title,real,x) {
  const peak = x.map(r => [Math.max(...r)]);
  const shift = map(x,(v,i) => v-peak[i][0]);
  const exp = map(shift, Math.exp), total = exp.map(r => [sum(r)]);
  log(title+' · 移到安全範圍',real,'每列先減掉最大值，避免指數太大。',['分數',x],'−',['最大值',peak],'=',['差',shift]);
  return log(title+' · 轉成機率',real,'先取 exp，再除以同列的總和。exp(−∞) = 0。',['exp(差)',exp],'÷',['列和',total],'=',['P',map(exp,(v,i) => v/total[i][0])]);
}

function rotate(log,title,real,x,angles) {
  const half=angles[0].length, cos=map(angles,Math.cos), sin=map(angles,Math.sin);
  const a=sub(x,0,half), b=sub(x,half,half);
  const u=add(mul(a,cos),scale(mul(b,sin),-1)), v=add(mul(b,cos),mul(a,sin));
  log(title+' · 旋轉一對座標',real,'先把旋轉區切成前半 a、後半 b。角度用弧度。',['a',a],['b',b],['θ',angles],['cos θ',cos],['sin θ',sin]);
  return log(title+' · 接回原順序',real,'u = a ⊙ cos θ − b ⊙ sin θ，v = b ⊙ cos θ + a ⊙ sin θ。剩下的欄原樣接回。',['u',u],['v',v],...(x[0].length>2*half?[['不旋轉',sub(x,2*half,x[0].length)]]:[]),'→',['旋轉後',cat(u,v,sub(x,2*half,x[0].length))]);
}

export { seq, grid, tr, sum, dot, map, add, mul, scale, cat, sub, productPreview, mm, sigmoid, silu, tanhGelu, gelu, weights, recorder, project, norm, softmax, rotate };
