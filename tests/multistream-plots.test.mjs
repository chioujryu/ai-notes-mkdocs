import test from 'node:test';
import assert from 'node:assert/strict';
import {plot} from '../docs/vlm/multimodal/multi-stream-tcn/plots.js';

const fixed = n => n.toFixed(4);
const input = (op, source) => plot('input', op, source, {[op]:source}, fixed);

test('三個方向各有一條實測曲線，角速度和加速度的單位不同', () => {
  const signal = {shape:[1,800,3], at:(_,t,c)=> t/1000 + c};
  const acc = input('acc', signal);
  assert.match(acc, /m\/s²/);
  assert.match(input('gyro', signal), /rad\/s/);
  for(const [axis, value] of [['X','0.7990'], ['Y','1.7990'], ['Z','2.7990']]) {
    assert.ok(acc.includes(axis));
    assert.ok(acc.includes(value));
  }
});

test('最末幀的聲音變化也會顯示在 MFCC 圖上，A、B 使用相同色階', () => {
  const sound = v => input('audio', {shape:[1,420,13], at:(_,t,c)=>t===419 && c===12 ? v : 0});
  const [a,b] = [sound(-3),sound(2)];
  const image = html => html.match(/<svg[\s\S]*?<\/svg>/)[0];
  assert.notEqual(image(a), image(b));
  for(const chart of [a,b]) assert.match(chart, /420 幀/);
  assert.equal(a.replace(image(a),''), b.replace(image(b),''));
});

test('34 個手機欄位中的兩個時段都能同時為 1', () => {
  const status = input('phone', {shape:[1,34], at:(_,c)=>Number([2,7,11,15,18,24,27,28].includes(c))});
  assert.match(status,/行動網路/);
  assert.match(status,/03–09/);
  assert.match(status,/06–12/);
  assert.equal((status.match(/data-bit="1"/g) ?? []).length, 8);
  assert.equal((status.match(/data-bit="0"/g) ?? []).length, 26);
});

const sample = {shape:[1,20,3],at:(_,t,c)=>t-2*c};
const stack = (values, channels) => ({shape:[1,values.length,channels],at:(_,t,c)=>values[t]+c});
const step = {
  k:{shape:[8,3], at:(i,c)=>i===c ? 1 : 0},
  d:{shape:[1,7,3],at:(_,t,c)=>2*t-c},
  w:{shape:[3,32],at:(i,j)=>j===0&&i===1 ? -0.5:0},
  m:stack([0.5,-0.5,-1.5,-2.5,-3.5,-4.5,-5.5],32),
  bias:{shape:[32],at:()=>1},
  z:stack([1.5,0.5,-0.5,-1.5,-2.5,-3.5,-4.5],32),
  y:stack([1.5,0.5,0,0,0,0,0],32),
};

test('滑窗每次前進兩格，逐通道與跨通道投影各顯示實際數字', () => {
  const draw = op => plot('audio1',op,sample,step,fixed);
  const windows = draw('window');
  for (const span of ['0–7','2–9','4–11']) assert.ok(windows.includes(span));
  const dw = draw('dw');
  assert.match(dw,/1\.0000/);
  assert.match(dw,/0\.0000/);
  const pw = draw('pw');
  assert.ok(pw.includes('-1.0000'));
  assert.ok(pw.includes('-0.5000'));
  assert.ok(pw.includes('M[0, 0, 0] = 0.5000'));
  assert.match(pw,/通道 1/);
});

test('偏置和 ReLU 的前後波形與數值提示各自同步', () => {
  const bias = plot('audio1','bias',sample,step,fixed);
  assert.match(bias, /1\.0000/);
  const relu = plot('audio1','relu',sample,step,fixed);
  assert.match(relu, /5 個/);
  assert.notEqual(relu, bias);
});

test('GMP 標出最先出現的峰值，並反查兩個步幅到原始時間區間', () => {
  const signal = stack([0,1,2.8125,2.8125,1],64);
  const draw = op => plot('pool',op,signal,{[op]:{shape:[1,64],at:()=>2.8125}},fixed);
  const acc = draw('acc');
  assert.match(acc,/2\.8125/);
  assert.match(acc,/t = 2/);
  assert.match(acc,/8–133/);
  assert.match(draw('audio'),/8–25/);
  assert.doesNotMatch(draw('gyro'),/undefined|NaN/);
});
