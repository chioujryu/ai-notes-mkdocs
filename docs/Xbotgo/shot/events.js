const hz = 4;
const clip = (x, min, max) => Math.max(min, Math.min(max, x));

export function events(scores, {threshold, gap, correct}) {
  const peaks = [];
  for (let start = 0; start < scores.length;) {
    const p = scores[start][0];
    let end = start;
    while (scores[end + 1]?.[0] === p) end++;
    if (p > (scores[start - 1]?.[0] ?? -1) && p > (scores[end + 1]?.[0] ?? -1)) {
      // Use the earlier middle sample for an even-width plateau.
      const i = Math.floor((start + end) / 2);
      const delta = scores[i][1];
      const shift = correct ? clip(delta, -0.75, 0.75) : 0;
      peaks.push({i, p, delta, time: clip(i / hz + shift, 0, (scores.length - 1) / hz)});
    }
    start = end + 1;
  }
  peaks.sort((a, b) => b.p - a.p);
  // The gap is measured between sample indices before applying the time correction.
  const accepted = [];
  for (const peak of peaks) {
    if (accepted.some(i => Math.abs(i - peak.i) < gap * hz)) {
      peak.status = 'distance';
    } else {
      accepted.push(peak.i);
      peak.status = peak.p >= threshold ? 'keep' : 'threshold';
    }
  }
  return peaks;
}

const reason = {keep: '保留', distance: '間隔太短', threshold: '低於門檻'};

function symbol(status, x, y) {
  if (status === 'keep') {
    return `<circle cx="${x}" cy="${y}" r="6" fill="#08705b" stroke="white" stroke-width="1.8"/>`;
  }
  if (status === 'distance') {
    const d = `M${x - 4} ${y - 4}l8 8m0 -8l-8 8`;
    return `<path d="${d}" stroke="white" stroke-width="5"/><path d="${d}" stroke="#8b3412" stroke-width="2.5"/>`;
  }
  return `<circle cx="${x}" cy="${y}" r="4" fill="white" stroke="#425e70" stroke-width="2"/>`;
}

function chart(a, b, variant, threshold, peaks, format) {
  const x = i => 66 + 5.5 * i;
  const y = p => 264 - 204 * p;
  const line = scores => scores.map(([p], i) => `${x(i)},${y(p).toFixed(2)}`).join(' ');
  const limit = threshold.toFixed(2);
  const title = '兩段影片的射門分數';
  const desc = `橘色實線為 A，藍色虛線為 B，紫線為門檻 ${limit}。圖中標記 ${variant} 的高點，篩選結果列於下表。`;
  const grid = [0, 0.25, 0.5, 0.75, 1].map(p => `
    <path d="M66 ${y(p)}H594" stroke="#ccdae3"/>
    <text x="52" y="${y(p) + 7}" text-anchor="end">${p}</text>`).join('');
  const times = [0, 4, 8, 12, 16, 20, 24].map(t => `
    <path d="M${x(t * hz)} 60V264" stroke="#d4e0e8"/>
    <text x="${x(t * hz)}" y="294" text-anchor="middle">${t}${t === 24 ? ' 秒' : ''}</text>`).join('');
  return `<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 640 360"
      role="img" aria-label="${title}。${desc}" fill="#142e46" font-size="22" font-weight="600"
      font-family="system-ui, 'Microsoft JhengHei', sans-serif" stroke-linejoin="round" stroke-linecap="round">
    <title>${title}</title><desc>${desc}</desc>
    <rect width="640" height="360" rx="8" fill="#f6f9fc"/>
    <rect x="66" y="60" width="528" height="204" fill="#fff"/>
    <g fill="#46647a" font-size="21">${grid}${times}</g>
    <g fill="none" stroke-width="3.4">
      <g stroke="#175990" stroke-dasharray="9 6">
        <path d="M298 25h27"/><polyline points="${line(b)}"/>
      </g>
      <g stroke="#c84916">
        <path d="M133 25h27"/><polyline points="${line(a)}"/>
      </g>
      <path d="M462 25h27M66 ${y(threshold)}H594" stroke="#754287" stroke-width="3" stroke-dasharray="2 6"/>
    </g>
    <text x="19" y="33">射門分數</text>
    <text x="171" y="33">A 射門片段</text><text x="336" y="33">B 回傳片段</text>
    <text x="500" y="33">門檻 ${limit}</text>
    ${peaks.map(({status, i, p}) =>
      `<g><title>第 ${i} 格 · ${format(p)} · ${reason[status]}</title>${symbol(status, x(i), y(p))}</g>`).join('')}
    <text x="32" y="339">${variant} 的高點</text>
    ${symbol('keep', 178, 331)}<text x="195" y="339">保留</text>
    ${symbol('distance', 286, 331)}<text x="303" y="339">間隔太短</text>
    ${symbol('threshold', 449, 331)}<text x="466" y="339">低於門檻</text>
  </svg>`;
}

function table(peaks, format) {
  const rows = peaks.map(({i, p, time, status}) =>
    `<tr data-status="${status}"><td>${i}</td><td>${format(p)}</td><td>${format(i / hz)}</td>
      <td>${format(time)}</td><td>${reason[status]}</td></tr>`);
  return `<div class="scroll" role="region" tabindex="0" aria-label="候選高點，依射門分數遞減">
    <table><thead><tr><th>格號</th><th>射門分數</th><th>原秒數</th><th>試算秒數</th><th>結果</th></tr></thead>
    <tbody>${rows.join('')}</tbody></table>
  </div>`;
}

export function renderEvents(a, b, variant, options, format) {
  const peaks = events(variant === 'A' ? a : b, options);
  const kept = peaks.filter(peak => peak.status === 'keep').sort((a, b) => a.time - b.time);
  const times = kept.length && kept.length <= 3 ? '　' + kept.map(p => format(p.time) + ' 秒').join('、') : '';
  const limit = Math.max(3, peaks.filter(p => p.p >= options.threshold).length);
  const remaining = peaks.slice(limit);
  const verdict = `<p><strong>${variant} 保留 ${kept.length} 次射門</strong>${times}</p>
    ${table(peaks.slice(0, limit), format)}
    ${remaining.length ? `<details><summary>其餘 ${remaining.length} 個候選</summary>${table(remaining, format)}</details>` : ''}`;
  return {plot: chart(a, b, variant, options.threshold, peaks, format), verdict};
}
