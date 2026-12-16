import test from 'node:test';
import assert from 'node:assert/strict';
import {figure, caption} from '../docs/vision/tasks/assets/tracknetv6/figures.js';

const chapters = [
  ['story','input','pyramid'],
  ['e1','e2','e3','e4','e5'],
  ['haar','wave','fusion'],
  ['cscp','keys','scores','gate'],
  ['pcc','correct'],
  ['am2','am3','am4','ab4'],
  ['heads','heat','coords']
];
const steps = chapters.flat();

test('切換同章算式後，框住作用中的局部運算',()=>{
  for(const [step,index,expected] of [
    ['cscp',3,'Query'],['gate',4,'softmax'],['gate',5,'GELU'],
    ['pcc',4,'Concat'],['pcc',6,'RepVGG'],['correct',0,'校正斜率'],
    ['heads',3,'輸出頭'],['heat',0,'拼接'],['heat',1,'sigmoid'],
    ['fusion',0,'E5'],['fusion',2,'融合']
  ]){
    const links = figure(step,false,index).match(/<a [^>]+aria-current="step"[^>]*>/g);
    assert.equal(links.length,1);
    assert.ok(links[0].includes(expected),links[0]);
  }
});

test('TrackNetv6 每一張 SVG 都有對應標題，圖中的連結能被讀出', () => {
  for (const step of steps) {
    for (const overview of [false,true]) {
      const svg = figure(step,overview);
      assert.ok(svg.includes('<title') && svg.includes(caption(step,overview)));
      const links = [...svg.matchAll(/<a [^>]+>/g)].map(match => match[0]);
      for (const link of links) {
        const target = link.match(/href="#([^"]+)"/)?.[1];
        assert.ok(link.includes('data-target="'+target+'"'));
        assert.match(link,/aria-label="[^"]+"/);
      }
    }
  }
});

test('架構圖依 Beta 版的實際小波拼接順序、注意力維度及四階預測係數標示', () => {
  assert.ok(figure('fusion').includes('[g₃, g₁, g₂]'));
  const prediction = figure('scores');
  assert.ok(prediction.includes('576 × 46'));
  assert.ok(prediction.includes('沿 576 個位置'));
  assert.ok(figure('ab4').includes('(55f₄ − 59f₃ + 37f₂ − 9f₁) / 96'));
  const heads = figure('heads');
  assert.deepEqual([...heads.matchAll(/D(\d) × 3/g)].map(m => m[1]),['4','3','2','1']);
});

test('從 TrackNetv6 總圖可走進每張分圖，再點到圖內所有運算', () => {
  const overview = figure('story');
  assert.equal(new Set(chapters.map(([start]) => caption(start))).size,chapters.length);
  for (const [entry,...rest] of chapters) {
    assert.ok(overview.includes('href="#'+entry+'"'),entry);
    const detail = figure(entry);
    for (const other of rest) assert.ok(detail.includes('href="#'+other+'"'),other);
    assert.equal(caption(entry,true),caption('story'));
  }
});
