import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const read = f => readFileSync(f,'utf8');
const root = 'docs/Xbotgo/shot/';
test('The Shot lesson can be reached from navigation and the searchable Xbotgo overview', () => {
  const nav = read('mkdocs.yml');
  assert.ok(nav.includes('  - Xbotgo:') && nav.includes('Xbotgo/README.md') && nav.includes('Xbotgo/shot/index.html'));
  const entry = read('docs/Xbotgo/README.md');
  assert.match(entry, /## .*Shot/);
  assert.ok(entry.includes('(shot/index.html)'));
  const html = read(root+'index.html');
  for (const phrase of ['lang="zh-Hant"', '4,459', '199.4','15.4','16.2','internal_val','test18','RF-DETR','ConvNeXt-Tiny','R3D-18','教學權重','射門','回傳','凍結','Precision','Recall','F1','65 個','<noscript>'])
    assert.ok(html.includes(phrase),phrase);
  assert.deepEqual([...html.matchAll(/<section id="(\w+)"/g)].map(m=>m[1]),
    'story dataset model input split ball scene action motion audio merge fusion r1 r2 r3 r4 r5 r6 head scores summary'.split(' '));
  assert.doesNotMatch(html, /\/mnt\/|codex:\/\/|remote-ssh|\b\d{18,}\b/);
});
