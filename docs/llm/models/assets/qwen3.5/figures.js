// All four diagrams share one coordinate system. Each link covers a whole
// lesson step, including the paths and labels inside a compound operation.
const ink = "#1b3348";
const line = "#49667a";
const blue = "#e5f0fa";
const teal = "#def3ee";
const paper = "#f6f9fb";
let serial = 0;

function label(x, y, value, weight = 600, size = 14, fill = ink) {
  return `<text x="${x}" y="${y}" dy=".34em" font-size="${size}" font-weight="${weight}" fill="${fill}">${value}</text>`;
}

function box(x, y, width, height, fill, cls = "") {
  return `<rect class="${cls}" x="${x}" y="${y}" width="${width}" height="${height}" rx="3"
    fill="${fill}" stroke="${line}" stroke-width="1.15"/>`;
}

function block(cx, y, w, h, fill, ...lines) {
  return box(cx - w / 2, y, w, h, fill) +
    lines.map((v, i) => label(cx, y + h / 2 + (i - (lines.length - 1) / 2) * 18, v, i ? 500 : 600)).join("");
}

function dot(x, y) {
  return `<circle cx="${x}" cy="${y}" r="2.6" fill="${ink}"/>`;
}

function add(x, y) {
  return `<circle cx="${x}" cy="${y}" r="9" fill="white" stroke="${ink}" stroke-width="1.5"/>
    <path d="M${x - 5} ${y}h10 M${x} ${y - 5}v10" stroke="${ink}" stroke-width="1.6"/>`;
}

function canvas(id, active) {
  function arrow(d, dashed = false) {
    return `<path d="${d}" fill="none" stroke="${line}" stroke-width="1.4" stroke-linejoin="round"
      ${dashed ? 'stroke-dasharray="3 3"' : ""} marker-end="url(#${id}-tip)"/>`;
  }
  const down = (x, y, end) => arrow(`M${x} ${y}V${end - 1}`);

  function link(key, title, x, y, w, h, fill, contents, markerY = y + h / 2) {
    const current = key === active;
    return `<a href="#${key}" data-target="${key}" aria-label="${title}"${current ? ' aria-current="step"' : ""}>
      ${box(x, y, w, h, fill, "frame")}
      ${contents}
      ${current ? `<path d="M${x + 6} ${markerY - 5}l7 5-7 5z" fill="${ink}"/>` : ""}
    </a>`;
  }
  const step = (key, text, x, y, w, h, fill = blue, title = text) =>
    link(key, title, x, y, w, h, fill, label(x + w / 2, y + h / 2, text));

  function svg(title, desc, body) {
    return `<svg xmlns="http://www.w3.org/2000/svg" id="${id}" viewBox="0 0 360 470" width="100%"
      role="group" aria-labelledby="${id}-title" aria-describedby="${id}-desc" text-anchor="middle">
      <title id="${id}-title">${title}</title><desc id="${id}-desc">${desc}</desc>
      <defs>
        <marker id="${id}-tip" viewBox="0 0 7 7" refX="6.7" refY="3.5" markerUnits="userSpaceOnUse"
          markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L7 3.5 0 7Z" fill="${line}"/></marker>
      </defs>
      <style>
        #${id} { display:block; background:white; font-family:Arial,"Microsoft JhengHei","Noto Sans TC",sans-serif }
        #${id} a { cursor:pointer; text-decoration:none }
        #${id} a[aria-current] .frame { stroke:#c15a0a; stroke-width:2.8; fill:#ffedc9 }
        #${id} a:not([aria-current]):hover .frame { stroke:#096388; stroke-width:2.5 }
        #${id} a:focus-visible .frame { stroke:#12364d; stroke-width:3; stroke-dasharray:6 3 }
      </style>
      ${body}
    </svg>`;
  }
  return { id, arrow, down, step, link, svg };
}

function model({ arrow, down, step, link, svg }) {
  const rows = [1, 2, 3, 4].map((n, i) => {
    const y = 253 + i * 38;
    const mixer = n === 4 ? "Gated Attention" : "Gated DeltaNet";
    return label(36, y + 13, n, 700, 15) +
      step(n === 4 ? "attention" : `gdn${n}`, mixer, 56, y, 155, 26, n === 4 ? "#cde5f7" : blue, `組內第 ${n} 層，${mixer}`) +
      arrow(`M212 ${y + 13}h26`) +
      step(`moe${n}`, "MoE", 240, y, 96, 26, teal, `組內第 ${n} 層，混合專家`) +
      (n < 4 ? arrow(`M288 ${y + 26}v5H134v6`) : "");
  }).join("");

  // Schematic sequence. The middle run of image placeholders is abbreviated.
  const slots = [0, 1, 1, null, 1, 0, 0, null, 0].map((slot, i) => {
    const x = 199 + i * 16;
    return slot === null ? label(x + 6, 106, "…", 500)
      : box(x, 97, 12, 18, slot ? "#76bcb3" : "white");
  }).join("");

  return svg("Qwen3.5-397B-A17B 圖文模型",
    "影像經視覺編碼及合併後取代文字序列中的影像占位符。解碼器每四層一組，前三層使用 Gated DeltaNet，第四層使用門控注意力。每層都包含混合專家。",
    step("story", "這張收據已付款嗎？", 8, 5, 344, 28, paper) +
    down(90, 33, 45) + down(270, 33, 45) +
    step("pixels", "RGB · 192 × 384", 8, 45, 164, 24) + down(90, 69, 79) +
    step("patch", "投影 288 個區塊", 8, 79, 164, 24) + down(90, 103, 113) +
    step("vision", "ViT × 27 層", 8, 113, 164, 24) + down(90, 137, 147) +
    step("merge", "合併為 72 個 token", 8, 147, 164, 24) +
    link("tokens", "文字與特殊標記的嵌入", 188, 45, 164, 126, teal,
      label(270, 60, "文字與特殊標記") + label(270, 83, "72 個影像占位符", 500) + slots +
      down(270, 118, 131) + label(270, 139, "查詢嵌入表") + label(270, 158, "83 × 4096", 500), 60) +
    down(90, 171, 183) + down(270, 171, 183) +
    step("fusion", "用視覺向量替換影像占位符", 8, 183, 344, 28, teal) +
    down(180, 211, 223) +
    box(8, 223, 344, 180, paper) + label(180, 238, "解碼器　4 層 × 15 組", 700) + rows +
    arrow("M180 403v9H123v8") +
    link("output", "正規化與語言模型輸出", 8, 421, 230, 44, blue,
      label(123, 434, "RMSNorm → LM Head") + label(123, 453, "預測下一個 token", 500)) +
    arrow("M239 443h20", true) +
    step("compare", "換圖對照", 261, 421, 91, 44, paper));
}

function vision({ id, arrow, down, step, link, svg }) {
  // The image is divided into a 12 × 24 patch grid; the outlined 2 × 2
  // corner illustrates the group that will later form a single visual token.
  const grid = `<defs><pattern id="${id}-grid" width="3" height="3" patternUnits="userSpaceOnUse">
      <path d="M0 3V0H3" fill="none" stroke="#6a92ab" stroke-width="1"/></pattern></defs>
    <rect x="30" y="12" width="72" height="36" fill="url(#${id}-grid)" stroke="${line}"/>
    <rect x="30" y="12" width="6" height="6" fill="#76bcb3" stroke="${ink}" stroke-width="1.5"/>`;
  function residual(y, end, title, detail, fill) {
    const mid = (y + end) / 2;
    return dot(180, y) + down(180, y, y + 11) +
      block(180, y + 11, 162, 23, "white", "LayerNorm") +
      down(180, y + 34, y + 44) +
      block(180, y + 44, 218, 26, fill, title) +
      down(180, y + 70, end - 9) +
      arrow(`M180 ${y}H318V${mid - 12}M318 ${mid + 12}V${end}H190`) +
      label(318, mid, "殘差", 500) + add(180, end) + label(79, end, detail, 500, 13);
  }
  return svg("視覺編碼器與區塊合併",
    "每個視覺區塊先加入位置嵌入，再通過二十七層 ViT。每層都在雙向自注意力和 MLP 前做 LayerNorm，兩個分支各自加回輸入。最後每四個相鄰區塊合成一個視覺向量。",
    link("pixels", "收據像素與時間維度", 10, 5, 340, 50, blue,
      grid + label(224, 20, "RGB 收據 · 192 × 384") + label(224, 40, "靜態圖複製為 2 幀", 500)) +
    down(180, 55, 68) +
    link("patch", "區塊投影與位置嵌入", 10, 68, 340, 51, blue,
      label(180, 83, "Conv3D（2 × 16 × 16）＋ 位置嵌入") + label(180, 104, "12 × 24 個 patch　·　288 × 1152", 500)) +
    down(180, 119, 132) +
    link("vision", "視覺 Transformer 的兩條殘差路徑", 10, 132, 340, 235, paper,
      label(180, 148, "ViT 編碼器 × 27 層", 700, 15) +
      residual(163, 251, "雙向自注意力 · 空間 RoPE", "16 個注意力頭", blue) +
      `<path d="M180 260v4" stroke="${line}" stroke-width="1.4"/>` +
      residual(264, 352, "MLP · GELU（tanh 近似）", "中間維度 4304", teal), 148) +
    down(180, 367, 380) +
    link("merge", "合併相鄰的四個區塊", 10, 380, 340, 48, teal,
      label(180, 394, "LayerNorm → 2 × 2 串接 → MLP") + label(180, 414, "288 × 1152 → 72 × 4096", 500)) +
    down(180, 428, 441) + step("fusion", "72 個視覺向量送入圖文序列", 45, 441, 270, 24, paper));
}

function mixers({ arrow, down, step, link, svg }, layer) {
  function column(x, n) {
    const gdn = n !== 4;
    const name = gdn ? "Gated DeltaNet" : "Gated Attention";
    const qkv = gdn
      ? ["Q、K、V 投影", "因果卷積 + SiLU", "Q、K L2 正規化"]
      : ["Q、K、V 投影", "Q、K RMSNorm", "局部 M-RoPE"];
    const mix = gdn
      ? ["保留 α、更新 β", "更新狀態 S", "以 Q 讀出"]
      : ["因果遮罩", "softmax 加權", "彙整 V"];
    const residualX = x - 74;
    const gateX = x + 74;
    return link(gdn ? `gdn${n}` : "attention", `組內第 ${n} 層，${name}`, x - 85, 5, 170, 415, paper,
      label(x, 22, name, 700, 15) +
      label(x, 43, gdn ? "每組第 1–3 層" : "每組第 4 層", 500) +
      dot(x, 60) + down(x, 60, 73) +
      block(x, 73, 122, 26, "white", "RMSNorm") +
      dot(x, 110) + down(x, 99, 123) +
      block(x, 123, 126, 64, blue, ...qkv) + down(x, 187, 200) +
      block(x, 200, 126, 62, blue, ...mix) + down(x, 262, 275) +
      block(x, 275, 126, 25, "white", gdn ? "RMSNorm" : "合併多頭") +
      down(x, 300, 313) +
      block(x, 313, 126, 26, teal, gdn ? "⊙ SiLU(z)" : "⊙ sigmoid(gate)") +
      down(x, 339, 352) +
      block(x, 352, 126, 26, blue, "輸出投影") + down(x, 378, 393) +
      arrow(`M${x} 60H${residualX}V203M${residualX} 246V402H${x - 10}`) +
      label(residualX, 216, "殘", 500, 13) + label(residualX, 233, "差", 500, 13) +
      arrow(`M${x} 110H${gateX}V326h-10`) +
      (gdn ? dot(gateX, 231) + arrow(`M${gateX} 231h-10`) : "") +
      add(x, 402), 22) +
      down(x, 420, 435) +
      step(`moe${n}`, `第 ${n} 層 MoE`, x - 76, 435, 152, 30, teal);
  }
  return svg("解碼器的兩種序列混合方式",
    "每層只使用其中一種。Gated DeltaNet 維護遞迴狀態，用 SiLU 調節輸出。門控注意力使用因果遮罩，用 sigmoid 調節輸出。兩者都在輸出投影後加回原輸入。",
    column(90, layer === 4 ? 1 : layer) + column(270, 4));
}

function moe({ arrow, down, step, link, svg }, layer) {
  const last = layer === 4;
  const left = 99;
  const right = 247;
  const x = 171;
  return svg("混合專家的路由、共享分支與殘差",
    "每個 token 經 RMSNorm 後分成兩路。路由器選出分數最高的專家並將權重重新正規化。共享專家的輸出由獨立的 sigmoid 閘門調節。兩路結果相加，再加回原輸入。",
    step(last ? "attention" : `gdn${layer}`, `第 ${layer} 層 · ${last ? "Gated Attention" : "Gated DeltaNet"} 的輸出`, 27, 5, 306, 28) +
    down(180, 33, 46) +
    link(`moe${layer}`, `第 ${layer} 層的混合專家`, 6, 46, 348, 374, paper,
      label(180, 62, "混合專家 · 每個 token 獨立路由", 700) +
      dot(x, 79) + down(x, 79, 91) +
      block(x, 91, 154, 25, "white", "RMSNorm") + down(x, 116, 128) +
      dot(x, 129) + arrow(`M${x} 129H${left}v13`) + arrow(`M${x} 129H${right}v13`) +
      block(left, 143, 152, 62, blue, "路由器 · softmax", "原模型 512 選 10", "小例子 3 選 2") +
      down(left, 205, 218) +
      block(left, 218, 152, 29, "white", "選中權重重新正規化") +
      down(left, 247, 260) +
      block(left, 260, 152, 29, blue, "選中專家 · SwiGLU") +
      down(left, 289, 302) + block(left, 302, 152, 29, blue, "專家輸出加權求和") +
      block(right, 143, 120, 62, teal, "共享專家", "每次都啟用") +
      down(right, 205, 260) + block(right, 260, 120, 29, teal, "SwiGLU") +
      down(right, 289, 302) + block(right, 302, 120, 29, teal, "⊙ sigmoid(g)") +
      dot(right, 129) + arrow(`M${right} 129H319V316h-11`) +
      arrow(`M${left} 331V359H${x - 10}`) + arrow(`M${right} 331V359H${x + 10}`) +
      add(x, 359) + down(x, 368, 391) +
      arrow(`M${x} 79H337V400H${x + 10}`) +
      label(101, 400, "加回原輸入", 500) + add(x, 400), 62) +
    down(180, 420, 435) +
    step(last ? "output" : layer === 3 ? "attention" : `gdn${layer + 1}`,
      last ? "最後一組之後 → 輸出層" : `送入第 ${layer + 1} 層`, 45, 435, 270, 30, blue));
}

/** Render an independent, inline SVG. IDs remain unique across sidebar copies. */
export function figure(name, active) {
  const layer = active === "attention" ? 4 : Number(/^(?:moe|gdn)([1-4])$/.exec(active)?.[1] || 1);
  const draw = canvas(`qw35-fig-${++serial}`, active);
  switch (name) {
    case "vision": return vision(draw);
    case "mixers": return mixers(draw, layer);
    case "moe": return moe(draw, layer);
    default: return model(draw);
  }
}
