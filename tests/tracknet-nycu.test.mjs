import test from 'node:test';
import assert from 'node:assert/strict';
import {nycu} from '../docs/vision/tasks/assets/tracknetv5/nycu.js';
import {rally, positions} from '../docs/vision/tasks/assets/tracknetv5/rally.js';

const court = Array.from({length: 8}, (_, y) =>
  Array.from({length: 8}, () => y === 7 ? [210, 220, 210] : [85, 136, 85]));
const still = () => Array.from({length: 5}, () => structuredClone(court));
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-10, a + ' ≠ ' + b);

test('五幀中只有第三幀的一點變亮，驗算四通道幀差、門控與動態提示', () => {
  const frames = still();
  frames[2][3][3] = [153, 187, 153];
  const {motion} = nycu(frames, court);
  // (R, G, B, Δ) 的強度差 2/3 − 3/10，四段時間裡有兩段出現變化。
  const d = 11 / 60;
  const g = 1 / (1 + Math.exp(-((12 * d / 9 - 0.5) / 0.8)));
  const f = d * (1 - g) + 0.8 * d * g;
  near(motion[3][3], 1 / (1 + Math.exp(2 - 12 * f)));
  near(motion[7][3], 1 / (1 + Math.exp(2)));
});

test('從視覺卷積到三階解碼，五張熱圖會跟著輸入走，靜態白線不會被當成球', () => {
  const {frames, background} = rally();
  const {book, heatmaps} = nycu(frames, background);
  assert.deepEqual(Object.keys(book), ['a-input','a-motion','a-gate','a-r21','a-encoder',
    'a-bottle','a-decode1','a-decode2','a-decode3','a-head']);
  assert.equal(heatmaps.length, 5);
  const empty = nycu(still(), court).heatmaps;
  const mirrored = nycu(frames.map(frame => frame.map(r => [...r].reverse())), background).heatmaps;
  heatmaps.forEach((plane,t) => {
    const [x,y] = positions[t];
    assert.equal(plane.length,8);
    plane.forEach((r,i) => {
      assert.equal(r.length,8);
      r.forEach((p,j) => {
        assert.equal(p > .5, (i === y || i === y + 1) && (j === x || j === x + 1), [t,i,j,p].join(','));
        near(p,mirrored[t][i][7-j]);
        assert.ok(empty[t][i][j] < .5);
      });
    });
  });
});

test('三階 SCG 的位置權重由視覺通道算出，運動圖各自參與通道閘', () => {
  const {frames, background} = rally();
  const {book, motion} = nycu(frames, background);
  for (const [level, stride] of [4,2,1].entries()) {
    const lines = book['a-decode'+(level+1)];
    const spatial = lines.find(step => step.items.at(-1)[0] === 'g_s').items.at(-1)[1];
    const inputs = lines.find(step => step.items.at(-1)[0] === '接起來').items;
    const values = name => inputs.find(a => Array.isArray(a) && a[0] === name)[1];
    const v = values('V'), m = values('M');
    const n = 8 / stride;
    assert.equal(spatial.length, n);
    assert.equal(v.length, n*n);
    const mean = (i,j) => i < 0 || j < 0 || i >= n || j >= n ? 0 :
      v[i*n+j].reduce((a,b) => a+b,0) / 5;
    for (let i=0;i<n;i++) for(let j=0;j<n;j++) {
      const sides = mean(i-1,j) + mean(i+1,j) + mean(i,j-1) + mean(i,j+1);
      near(spatial[i][j], 1 / (1 + Math.exp(.3 - 3*mean(i,j) - sides/4)));
      const region = motion.slice(i*stride,(i+1)*stride)
        .flatMap(row => row.slice(j*stride,(j+1)*stride));
      near(m[i][j], Math.max(...region));
    }
    const joint = values('接起來')[0];
    assert.equal(joint.length,6);
    near(joint.at(-1),m.flat().reduce((a,b) => a+b,0) / (n*n));
  }
});
