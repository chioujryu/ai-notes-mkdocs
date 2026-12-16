import {dilations} from './model.js';

const orange = '#fa5529';
const blue = '#112d55';
const gold = '#ffcf3d';

function svg(width, height, title, description, body) {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 ${width} ${height}"
    role="img" aria-label="${title}。${description}" font-family="system-ui, 'Microsoft JhengHei', sans-serif"
    font-weight="600" text-anchor="middle" stroke-linecap="round" stroke-linejoin="round">
    <title>${title}</title><desc>${description}</desc>${body}</svg>`;
}

function grass(id) {
  // 4.2 px/m. The cropped view shares the same (0.86, 0.44) goal centre in both clips.
  return `<defs>
    <linearGradient id="${id}-light" x1="0" y1="0" x2="0.85" y2="1">
      <stop stop-color="#13704f"/><stop offset=".55" stop-color="#2c9060"/><stop offset="1" stop-color="#116246"/>
    </linearGradient>
    <pattern id="${id}-mow" width="68" height="8" patternUnits="userSpaceOnUse">
      <rect width="34" height="8" fill="#093429" opacity=".13"/>
      <path d="M2 0l1 1m6 3h2m4 2l1 -1m7 -4h1m5 4h1m8 1l1 -1m6 -3h2m5 4l1 1m4 -6h1m6 3l1 1"
        stroke="#eeffc8" opacity=".09"/>
    </pattern>
    <pattern id="${id}-net" width="4" height="4" patternUnits="userSpaceOnUse">
      <path d="M0 4V0H4" stroke="#fff" fill="none"/>
    </pattern>
  </defs>
  <rect width="360" height="208" fill="url(#${id}-light)"/>
  <rect width="360" height="208" fill="url(#${id}-mow)"/>
  <rect x="309.6" width="50.4" height="208" fill="#0b352f" opacity=".35"/>
  <g transform="translate(309.6 91.52)">
    <g fill="none" stroke="#f2fff4" stroke-width="1.45" opacity=".8">
      <path d="M0 -92V117M-220.5 -92V117M0 -84.67H-69.3V84.67H0M0 -38.47H-23.1V38.47H0"/>
      <path d="M-69.3 -30.68a38.43 38.43 0 0 0 0 61.36"/>
      <circle cx="-220.5" r="38.43"/>
      <g fill="#fff"><circle cx="-46.2" r="1.15"/><circle cx="-220.5" r="1.15"/></g>
    </g>
    <rect x="1" y="-14" width="14" height="33" fill="#0c372d" opacity=".7"/>
    <rect y="-15.37" width="13" height="30.74" stroke="#fff" fill="url(#${id}-net)"/>
    <path d="M2 -15.37H-1V15.37H2" fill="none" stroke="#fff" stroke-width="2.6"/>
  </g>`;
}

function marker(colour, x, y, r = 6.7) {
  return `<circle cx="${x + 0.6}" cy="${y + 2}" r="${r + 1}" fill="#082d29" opacity=".42"/>
    <circle cx="${x}" cy="${y}" r="${r}" fill="${colour}" stroke="#fff" stroke-width="1.6"/>`;
}

// Each row is one player's position at 11.00, 12.00 and 12.50 seconds.
const squads = {
  A: [
    [blue, [255, 47], [269, 52], [276, 59]],
    [orange, [230, 73], [247, 69], [257, 72]],
    [blue, [262, 86], [266, 87], [270, 83]],
    [orange, [279, 129], [286, 121], [289, 117]],
    [blue, [249, 146], [262, 135], [267, 128]],
    [orange, [221, 160], [248, 160], [256, 154]],
    [blue, [184, 67], [207, 72], [214, 77]],
    [orange, [129, 38], [144, 44], [151, 43]],
    [orange, [90, 154], [104, 151], [112, 143]],
    [blue, [45, 82], [61, 90], [69, 93]]
  ],
  B: [
    [blue, [256, 54], [247, 49], [246, 46]],
    [blue, [250, 157], [231, 166], [218, 172]],
    [blue, [156, 47], [175, 43], [182, 42]],
    [orange, [107, 69], [127, 73], [144, 76]],
    [orange, [124, 124], [153, 120], [167, 118]],
    [blue, [60, 158], [72, 156], [77, 156]],
    [orange, [35, 94], [44, 99], [47, 106]]
  ]
};

function tag(x, y, text) {
  return `<rect x="${x - 36}" y="${y - 13}" width="72" height="26" rx="6" fill="#092a2c" opacity=".94"/>
    <text x="${x}" y="${y + 5}" fill="white" font-size="14">${text}</text>`;
}

function ball(x, y) {
  return `<circle data-ball="" cx="${x}" cy="${y}" r="5.7" stroke="#0f2931" stroke-width="1.2" fill="#fff"/>
    <path transform="translate(${x} ${y})" fill="#0f2931"
      d="M0 -2.7l2.6 1.9 -1 3h-3.2l-1 -3ZM-1.8 -5.4l1.8 1.4 1.8 -1.4M4 -1.3l1 2 0 -4M-4 -1.3l-1 2 0 -4M2 5v-1.8l2 .1M-2 5v-1.8l-2 .1"/>`;
}

const legend = `<rect y="208" width="360" height="34" fill="#102e32"/>
  ${marker(orange, 21, 225, 5.4)}${marker(blue, 100, 225, 5.4)}${marker(gold, 179, 225, 5.4)}
  <path d="M262 225h21" stroke="#ffef91" stroke-width="2" stroke-dasharray="4 4"/>
  <path d="M287 225l-7 -4v8Z" fill="#ffef91"/>
  <g fill="#fff" font-size="13" text-anchor="start">
    <text x="34" y="230">橘隊</text><text x="113" y="230">藍隊</text>
    <text x="192" y="230">守門員</text><text x="295" y="230">球路</text>
  </g>`;

export function pitch(variant, frame = 1) {
  const players = squads[variant].map(([colour, ...positions]) => [colour, ...positions[frame]]);
  players.push([gold, 300.6, 94.64]);
  const near = players.filter(([, x]) => x > 240.3).length;
  const role = variant === 'A' ? '橘隊前鋒' : '藍隊後衛';
  const [x, y] = [[178, 137], [214, 127], [222, 123]][frame];
  const [bx, by] = [[189, 126.464], [226.8, 118.56], [269.28, 104.832]][frame];
  const time = ['11.00', '12.00', '12.50'][frame];
  const path = frame === 0 ? 'M189 126.464L199.8 125.424 226.8 118.56 290 98' : 'M226.8 118.56L290 98';
  return svg(360, 242, `情境 ${variant}，${time} 秒`,
    `${role}${['準備起腳', '起腳', '已出腳'][frame]}，球路朝右側藍隊球門。門前 ${near} 人，含黃衣守門員。`,
    `${grass(`shot-${variant}-${frame}`)}
    ${players.map(p => marker(...p)).join('')}
    <path d="${path}" stroke="#133731" stroke-width="4" opacity=".6" fill="none"/>
    <path d="${path}" stroke="#ffef91" stroke-width="2.4" stroke-dasharray="5 5" fill="none"/>
    <path d="M292 97l-11 -2 3 9Z" fill="#ffef91"/>
    <path d="M${x - 40} ${y + 35}h10l24 -25M314 31V66l4 9" stroke="white" stroke-width="1.35" fill="none"/>
    ${tag(48, 23, `門前 ${near} 人`)}${tag(310, 23, '藍隊球門')}${tag(x - 45, y + 35, role)}
    <circle cx="${x}" cy="${y}" r="12.5" fill="none" stroke="#ffef91" stroke-width="2"/>
    ${marker(variant === 'A' ? orange : blue, x, y, 8.5)}
    ${ball(bx, by)}${legend}`);
}

const centre = 48;
const tick = i => 35 + 6 * i;

function bins(y, selected, colour) {
  return Array.from({length: 96}, (_, i) =>
    `<rect x="${tick(i) - 2.5}" y="${y}" width="5" height="22" rx="1"
      fill="${selected(i) ? colour : '#bacbd7'}"/>`).join('');
}

export function field(dIndex) {
  const d = dilations[dIndex - 1];
  const samples = [centre - d, centre, centre + d];
  const previous = dilations.slice(0, dIndex - 1).reduce((r, n) => r + n, 0);
  const radius = previous + d;
  const span = `${centre - radius}–${centre + radius}`;
  const count = 2 * radius + 1;
  const from = dIndex === 1 ? '融合層' : 'R' + (dIndex - 1);
  const title = `R${dIndex} 的時間卷積，中心 t = ${centre}`;
  const desc = `從${from}取樣 ${samples.join('、')}。累積涵蓋原始輸入 ${span}，共 ${count} 點，前後各 ${radius / 4} 秒。`;
  const labels = samples.map((i, j) => {
    const x = [116, tick(centre), 524][j];
    const symbol = ['t − d', 't', 't + d'][j];
    return `<rect x="${x - 78}" y="49" width="156" height="42" rx="6"
        fill="#ffedd2" stroke="#b74b16" stroke-width="2"/>
      <text x="${x}" y="78" fill="#82300b">${symbol} = ${i}</text>
      <path d="M${x} 92C${x} 110 ${tick(i)} 101 ${tick(i)} 121" fill="none" stroke="#b74b16" stroke-width="2.5"/>`;
  }).join('');
  // Each of the three previous-layer samples covers its own interval on the input.
  const fans = samples.map(i =>
    `<path d="M${tick(i) - 2.5} 143h5L${tick(i + previous) + 2.5} 192H${tick(i - previous) - 2.5}Z"
      fill="#128474" fill-opacity=".13" stroke="#18766a" stroke-opacity=".55"/>`).join('');
  return svg(640, 294, title, desc, `
    <rect width="640" height="294" rx="9" fill="#f6f9fc"/>
    <g fill="#142e46" font-size="23">
      <text x="30" y="32" text-anchor="start">R${dIndex} 從${from}取樣</text>
      <text x="610" y="32" text-anchor="end">d = ${d}　間隔 ${d / 4} 秒</text>
      ${labels}
      ${bins(121, i => samples.includes(i), '#b74b16')}
      ${fans}
      ${bins(192, i => Math.abs(i - centre) <= radius, '#08685f')}
      <g fill="#46647a" font-size="21">
        ${[0, 24, 48, 72, 95].map(i => `<text x="${tick(i)}" y="238">${i}</text>`).join('')}
      </g>
      <g fill="#075f56">
        <text x="30" y="278" text-anchor="start">原始輸入 ${span}，共 ${count} 點</text>
        <text x="610" y="278" text-anchor="end">前後各 ${radius / 4} 秒</text>
      </g>
    </g>`);
}
