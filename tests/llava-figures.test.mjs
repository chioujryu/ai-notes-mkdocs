import assert from 'node:assert/strict';
import test from 'node:test';
import {caption, figure} from '../docs/vlm/generative/llava/figures.js';

const operations = {
  story: '', input: 'rgb pad resize normalize', patch: 'split flatten', embed: 'embed',
  pos: 'cls pos ln', vq: 'ln q k v heads',
  va: 'score softmax context out res1 ln2 fc1 quickgelu fc2 res2',
  select: 'select drop', proj1: 'fc1 gelu', proj2: 'fc2',
  text: 'tokenize lookup', merge: 'merge', lq: 'rms q k v rope',
  la: 'score mask softmax context out res1', ffn: 'rms2 gate silu up mul down res2',
  norm: 'norm', head: 'last logits softmax argmax', cache: 'token kv project append attention decode eos'
};
const anchors = svg => svg.match(/<a [^>]+>/g);

test('圖片與投影器各算式都有自己的高亮連結，ViT 不混入文字的因果遮罩', () => {
  verifyOperations('input patch embed pos vq va select proj1 proj2');
  const vision=figure('va',false,'context',23);
  assert.match(vision,/第 23 層/);
  assert.match(vision,/QuickGELU/);
  assert.doesNotMatch(vision,/因果/);
  assert.match(figure('select'),/576 × 1024/);
  assert.match(figure('proj2'),/576 × 4096/);
});

test('文字、合流、解碼與第二輪使用正確子圖，能走到 EOS', () => {
  verifyOperations('text merge lq la ffn norm head cache');
  const decoder=figure('lq',false,'rope',32);
  assert.match(decoder,/第 32 層/);
  assert.match(decoder,/因果遮罩/);
  assert.match(figure('merge'),/576/);
  assert.match(figure('ffn'),/11008/);
  assert.match(figure('head'),/32000/);
  assert.match(figure('cache'),/L \+ 1/);
  assert.match(figure('cache'),/EOS/);
});

function verifyOperations(steps) {
  for (const step of steps.split(' ')) {
    for (const op of operations[step].split(' ')) {
      const links=anchors(figure(step,false,op));
      const current=links.filter(link=>link.includes('aria-current="step"'));
      assert.equal(current.length,1,step+'.'+op);
      assert.ok(current[0].includes('data-op="'+op+'"'),current[0]);
      assert.ok(current[0].includes('href="#'+step+'"'),current[0]);
    }
  }
}

test('從 LLaVA 總圖能到每一節，切到局部圖或總圖仍只框目前章節', () => {
  const overview = figure('story');
  for (const step in operations) {
    assert.ok(overview.includes('href="#'+step+'"'), step);
    for (const full of [true,false]) {
      const svg = figure(step,full);
      assert.ok(svg.includes(caption(step,full)));
      assert.ok(svg.includes('<desc'));
      for (const link of anchors(svg)) {
        const target = link.match(/href="#(\w+)"/)[1];
        assert.ok(Object.hasOwn(operations,target),link);
        assert.ok(link.includes('data-target="'+target+'"'));
        assert.match(link,/aria-label="[^"]+"/);
      }
      const current = anchors(svg).filter(link=>link.includes('aria-current="step"'));
      assert.equal(current.length,1,step);
      assert.ok(current[0].includes('href="#'+step+'"'),step);
    }
  }
});
