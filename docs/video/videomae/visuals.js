// A row of attention in original (time, row, column) order. Null means no key.
export function attention(stage, layer, heat, format = x => x.toFixed(4)) {
  const encoder = stage === 'encoder';
  const title = `${encoder ? 'Encoder' : 'Decoder'} 第 ${layer} 層 · 頭 0 · 查詢列 ${encoder ? 70 : 767}`;
  const values = heat.flat(2);
  const peak = Math.max(...values.filter(Number.isFinite));
  const index = values.indexOf(peak);
  const coord = [Math.floor(index / 196), Math.floor(index / 14) % 14, index % 14];
  const n = values.filter(Number.isFinite).length;

  // A linear palette tends to erase everything but one bright key in later layers.
  function color(value) {
    const u = Math.log1p(n * value) / Math.log1p(n * peak);
    const rgb = [255 - 117 * u * u, 249 - 210 * u, 209 - 190 * Math.sqrt(u)];
    return 'rgb(' + rgb.map(Math.round).join(',') + ')';
  }

  const maps = heat.map((slice, t) => {
    const sum = slice.flat().reduce((acc, p) => acc + (p ?? 0), 0);
    const cells = slice.map((row, y) => row.map((v, x) => v === null ? '' :
      `<rect x="${x}" y="${y}" width="1" height="1" fill="${color(v)}"><title>(${t}, ${y}, ${x})　${format(v)}</title></rect>`
    ).join('')).join('');
    return `<div>t = ${t}<svg role="img" aria-label="時間片 ${t} 的注意力分布" viewBox="0 0 14 14">${cells}</svg>
        <span>${(100 * sum).toFixed(2)}%</span></div>`;
  }).join('');
  return `<figure class="vm-fig vm-heat">
    <strong>${title}</strong>
    <div class="vm-slices">${maps}</div>
    <div class="vm-legend">0 <i style="background:linear-gradient(to right,${[0,.25,.5,.75,1].map(u =>
      color(Math.expm1(u * Math.log1p(n * peak)) / n)).join(',')})"></i> ${format(peak)}</div>
    <figcaption>每格是查詢列分給一個位置的權重，百分比是整張時間片的合計。八張圖共用對數色階，越深越大。${encoder ? '灰色代表該位置沒有進入編碼器。' : ''}
      權重最高的位置是 (t, h, w) = (${coord.join(', ')})，值為 ${format(peak)}。</figcaption>
  </figure>`;
}

function tubelets() {
  // Use the very same input pixels as the player. Each nested viewBox selects
  // either a whole sampled frame or a single patch in the four-by-four sprite.
  function crop(frame, x, y, size, column) {
    const zoom = column !== undefined;
    const sx = (frame % 4) * 224 + (zoom ? 16 * column : 0);
    const sy = Math.floor(frame / 4) * 224 + (zoom ? 16 * 6 : 0);
    const span = zoom ? 16 : 224;
    return `<svg x="${x}" y="${y}" width="${size}" height="${size}" viewBox="${sx} ${sy} ${span} ${span}" overflow="hidden">
      <image href="./frames.webp" width="896" height="896" style="image-rendering:${zoom ? 'pixelated' : 'auto'}"/>
    </svg>`;
  }
  const shots = series(2, i => `<g transform="translate(${i * 170},0)">
      <text x="79" y="20">樣本 ${6+i}</text>
      ${crop(6+i, 0, 30, 158)}
      <g transform="translate(0,30) scale(${158/224})" fill="none">
        <path d="${grid}" stroke="white" stroke-opacity=".42" stroke-width=".8"/>
        ${outlines(3)}
      </g>
    </g>`);
  const chunks = series(2, i => `<g transform="translate(${i * 170},0)" fill="${i ? '#a34510' : '#106865'}">
      <text x="79" y="20">${677+i} · ${i ? '遮住' : '可見'}</text>
      ${crop(7, 65, 32, 90, 5+i)}
      <g fill="none" stroke="${i ? '#ba4b12' : '#106865'}" stroke-width="1.5">
        <rect x="65" y="32" width="90" height="90"/>
        <path d="M3 94L65 32M93 94L155 32M93 184L155 122" stroke-dasharray="4 3"/>
      </g>
      ${crop(6, 3, 94, 90, 5+i)}
      <rect x="3" y="94" width="90" height="90" fill="none" stroke="${i ? '#ba4b12' : '#106865'}" stroke-width="2"/>
      <text x="48" y="205">16 × 16</text>
    </g>`);
  return `<figure class="vm-fig">
    <div class="vm-pair">
      <svg role="img" aria-label="樣本 6 和 7 的同一對相鄰方格" viewBox="0 0 328 212">${shots}
        <text x="164" y="209">(t, h) = (3, 6)　·　w = 5, 6</text>
      </svg>
      <svg role="img" aria-label="677 與 678 各自放大成兩層的時空塊" viewBox="0 0 328 212">${chunks}</svg>
    </div>
    <figcaption>看樣本 6，球剛好跨過兩格。把綠框沿時間疊起來，前面是樣本 6，後面是樣本 7，合起來就是 677。橘框同理，得到 678。每一塊含 2 × 16 × 16 個像素，每個像素有 R、G、B 三個值。</figcaption>
  </figure>`;
}

function packing(visible) {
  const kept = 3 * visible.length + visible.filter(j => j < 89).length;
  // Count the visible positions strictly before 678, including 677.
  const missing = 678 - (kept + 1);
  const total = visible.length * 8;
  const joined = total + missing;
  const rows = [
    ['原始序號', '1,568 個位置', 677, 678],
    ['Encoder', `${total} 個可見位置`, kept, '略過'],
    ['Decoder', '先可見，再遮罩', kept, joined],
    ['重建輸出', '只留遮罩列', '略過', missing],
  ];
  return `<figure class="vm-fig">
    <div class="vm-lanes">
      <div>從 0 開始數</div><strong>可見</strong><strong>遮住</strong>
      ${rows.map(([stage, note, a, b]) => `<div>${stage}<small>${note}</small></div>${[a,b].map(x =>
        `<span class="${x === '略過' ? 'vm-skip' : ''}">${x}</span>`).join('')}`).join('')}
    </div>
    <figcaption>沿著兩欄往下看。Decoder 先排 ${total} 個可見位置，然後才排遮罩位置。原本的 678 在遮罩裡排第 ${missing}，所以它在 Decoder 的列號是 ${total} + ${missing} = ${joined}。最後拿掉開頭的可見列，它又回到第 ${missing} 列。</figcaption>
  </figure>`;
}

function compareMasks(visible) {
  // Reproducible independent-draw example for the upper strip only. The real
  // tube mask in the lower strip comes directly from the numerical trace.
  let seed = 264;
  function draw() {
    const positions = Array.from({length: 196}, (_, i) => i);
    for (let i = positions.length - 1; i > 0; i--) {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      const j = Math.floor(seed / 2**32 * (i + 1));
      [positions[i], positions[j]] = [positions[j], positions[i]];
    }
    return positions.slice(0, visible.length);
  }

  function strip(same) {
    const marker = '<rect x="96" y="96" width="16" height="16" stroke="#ffbd63" stroke-width="3.5" fill="none"/>';
    return `<strong>${same ? 'Tube Masking · 同一張遮罩用到底' : '逐幀隨機遮罩 · 每張重抽一次（示意）'}</strong>
      <div class="vm-compare">${[5,6,7].map(i => {
        const keep = same ? visible : draw();
        return `<div><div class="vm-tile" style="${framePosition(i)}">${cover(keep, marker)}</div>
          <span>樣本 ${i} · ${keep.includes(90) ? '可見' : '遮住'}</span></div>`;
      }).join('')}</div>`;
  }

  return `<figure class="vm-fig">${strip(false)}${strip(true)}
    <figcaption>盯住橘框 (h, w) = (6, 6)。兩種做法每張都留下 20 格。上排在前後兩張露出了同一個位置，靜止的背景很容易照抄。下排把這個位置一路遮住。籃球本身會移動，所以遮住同一格不保證能一直遮到球。</figcaption>
  </figure>`;
}

const series = (n, render) => Array.from({length: n}, (_, i) => render(i)).join('');
const framePosition = i => `--vm-x:${(i % 4) * 100 / 3}%;--vm-y:${Math.floor(i / 4) * 100 / 3}%`;
const grid = series(13, i => `M${16 * (i+1)} 0v224M0 ${16 * (i+1)}h224`);
const play = '<path d="M6 3L20 12L6 21Z"/>';
const pause = '<path d="M5 4h5v16H5zM14 4h5v16h-5z"/>';

function outlines(width) {
  return `<g fill="none" stroke-width="${width}">
    <rect x="80" y="96" width="16" height="16" stroke="#60f6d4"/>
    <rect x="96" y="96" width="16" height="16" stroke="#ffaf52"/>
  </g>`;
}

// The visible patches are holes in a single opaque SVG layer over the input sprite.
function cover(visible, marker = '') {
  const holes = visible.map(j => `M${(j % 14) * 16} ${Math.floor(j / 14) * 16}h16v16h-16z`).join('');
  return `<svg aria-hidden="true" viewBox="0 0 224 224">
    <path d="M0 0H224V224H0Z${holes}" fill="#182d40" fill-rule="evenodd" shape-rendering="crispEdges"/>
    <path d="${grid}" stroke="#b3d5e6" stroke-opacity=".27" stroke-width=".65"/>
    ${marker}
  </svg>`;
}

function player(meta, results) {
  const marker = results ? '' : outlines(1.5);
  const inputs = [
    ['原始畫面', 'frames', marker ? `<svg aria-hidden="true" viewBox="0 0 224 224">${marker}</svg>` : ''],
    ['可見的 20 格', 'masked', cover(meta.visible, marker)]
  ];
  const panels = results ? [...inputs, ['重建畫面', 'restored'], ['逐像素誤差', 'error']] : inputs;
  const caption = results ?
    `重建圖保留原本可見的 20 格。其餘位置借用步驟 11 計算答案時的均值與標準差，把預測轉回 RGB 供看圖。模型預測時拿不到這些統計量。誤差圖按每個像素的三個標準化色彩值計算平均平方誤差，暗紫接近 0，亮黃是 ${meta.errorMax} 以上，黑色是未計分的可見區。` :
    '先看樣本 6，球同時落在兩個框裡。右圖保留左邊綠框的畫面，遮住右邊橘框。按播放或點縮圖，看看球離開這兩格之後，模型還能看到什麼。';
  return `<figure class="vm-fig vm-player" data-frame="6" aria-busy="true" style="${framePosition(6)}">
    <div class="vm-panels${results ? ' vm-quad' : ''}">${panels.map(([label, type, overlay = '']) =>
      `<div><strong>${label}</strong><div class="vm-tile vm-${type}" role="img" aria-label="投籃影片的${label}">${overlay}</div></div>`
    ).join('')}</div>
    <div class="vm-controls">
      <button type="button" class="vm-play"><svg aria-hidden="true" viewBox="0 0 24 24">${play}</svg><span>播放</span></button>
      <input class="vm-seek" type="range" min="0" max="15" step="1" value="6" aria-label="選擇${results ? '重建' : '投籃'}樣本">
      <span class="vm-output"></span>
    </div>
    ${results ? '' : `<div class="vm-reel" role="group" aria-label="16 張投籃畫面">${series(16,
      i => `<button type="button" data-vm-frame="${i}" aria-label="樣本 ${i}，原片第 ${meta.frames[i]} 幀" style="${framePosition(i)}"><span class="vm-tile"></span></button>`
    )}</div>`}
    <figcaption>${caption}</figcaption>
  </figure>`;
}

export function illustrations(meta) {
  return {
    film: player(meta, false),
    contrast: compareMasks(meta.visible),
    cube: tubelets(),
    order: packing(meta.visible),
    results: player(meta, true)
  };
}

function wirePlayer(figure, {frames, fps}) {
  const slider = figure.querySelector('.vm-seek');
  const output = figure.querySelector('.vm-output');
  const toggle = figure.querySelector('.vm-play');
  const thumbs = figure.querySelectorAll('[data-vm-frame]');
  let preview = true;
  let timer;
  function show(i) {
    figure.dataset.frame = i;
    figure.style.cssText = framePosition(i);
    slider.value = i;
    const desc = `樣本 ${i} · 原片第 ${frames[i]} 幀`;
    output.textContent = desc;
    slider.setAttribute('aria-valuetext', desc);
    thumbs.forEach((button, n) => button.setAttribute('aria-current', String(n === i)));
  }

  function setPlaying(on) {
    clearInterval(timer);
    timer = null;
    toggle.querySelector('svg').innerHTML = on ? pause : play;
    toggle.querySelector('span').textContent = on ? '暫停' : '播放';
    if (on && (preview || slider.valueAsNumber === 15)) show(0);
    preview = false;
    if (!on) return;
    timer = setInterval(() => {
      const next = slider.valueAsNumber + 1;
      show(next);
      if (next === 15) setPlaying(false);
    }, 1000 * (frames[1] - frames[0]) / fps);
  }

  toggle.addEventListener('click', () => setPlaying(!timer));
  slider.addEventListener('input', () => { setPlaying(false); show(slider.valueAsNumber); });
  thumbs.forEach((button, i) => button.addEventListener('click', () => {
    setPlaying(false);
    show(i);
  }));
  show(6);
}

// The reconstruction and heat map are only needed near the end of the lesson.
async function preparePlayer(figure, meta) {
  const results = figure.parentElement.id === 'results';
  const controls = figure.querySelectorAll('button,input');
  controls.forEach(el => el.disabled = true);
  try {
    const names = results ? ['frames','restored','error'] : ['frames'];
    await Promise.all(names.map(async name => {
      const image = new Image();
      image.src = './'+name+'.webp';
      await image.decode();
      if (name !== 'frames') figure.parentElement.style.setProperty('--'+name, 'url("'+image.src+'")');
    }));
    wirePlayer(figure, meta);
    controls.forEach(el => el.disabled = false);
    figure.setAttribute('aria-busy','false');
  } catch {
    figure.removeAttribute('aria-busy');
    const retry = document.createElement('button');
    retry.textContent = '畫面載入失敗，點此重試';
    retry.onclick = () => {
      retry.remove();
      figure.setAttribute('aria-busy','true');
      preparePlayer(figure, meta);
    };
    figure.prepend(retry);
  }
}

export function mountVisuals(meta) {
  const observer = new IntersectionObserver(entries=>{
    for (const entry of entries) if (entry.isIntersecting) {
      observer.unobserve(entry.target);
      preparePlayer(entry.target, meta);
    }
  }, {rootMargin:'750px 0px'});
  for (const [name, html] of Object.entries(illustrations(meta))) {
    const element = document.getElementById(name);
    element.innerHTML = html;
    const player = element.querySelector('.vm-player');
    if (player) observer.observe(player);
  }
}
