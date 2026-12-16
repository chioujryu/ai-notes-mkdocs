import { test } from 'node:test';
import assert from 'node:assert/strict';
import { figure, titles } from '../docs/deepop-research/assets/figures.js';

const detail = {
  vision: ['pixels', 'patch', 'vit', 'merge', 'fusion'],
  delta: ['delta', 'memory'],
  attention: ['gated', 'ffn'],
  temporal: ['feature', 'encoder', 'boundary', 'role', 'compatibility'],
  paths: ['search', 'validation']
};
const steps = new Set(['story', 'problem', 'timeline', 'evidence', 'planner', 'choice',
  'data', 'metrics', 'refs', ...Object.values(detail).flat()]);

test('總圖與分圖都只有一個目前步驟，點擊會回到同一段推導', () => {
  for (const [name, keys] of Object.entries({ overview: [...steps], ...detail })) {
    assert.ok(titles[name]);
    for (const key of keys) {
      const svg = figure(name, key);
      const links = [...svg.matchAll(/<a [^>]+>/g)].map(match => match[0]);
      assert.equal(links.filter(link => link.includes('aria-current="step"')).length, 1, key);
      for (const link of links) {
        const target = link.match(/href="#([^"]+)"/)?.[1];
        assert.ok(steps.has(target), target);
        assert.ok(link.includes('data-target="' + target + '"'));
        if (link.includes('aria-current="step"')) assert.equal(target, key);
      }
    }
  }
});

test('切換故事分支時，路線圖跟著換到對應的原片片段', () => {
  for (const [choice, clip] of [['A', 'E05'], ['B', 'E04']]) {
    const svg = figure('paths', 'search', choice);
    assert.ok(svg.includes('路徑 ' + choice + ' 經過 ' + clip));
    assert.ok(svg.includes('00:14') && svg.includes('00:22') && svg.includes('00:40'));
  }
});
