// Teaching crop. Indices are always [frame][row][column][RGB].
export const positions = [[0,5],[1,4],[3,3],[5,2],[6,1]];
export function rally() {
  const background = Array.from({length:8},(_,y)=>
    Array.from({length:8},()=>y===7?[210,220,210]:[85,136,85]));
  const frames = positions.map(([x,y],t)=>{
    const frame = background.map(row=>row.map(pixel=>pixel.slice()));
    for(let dy=0;dy<2;dy++) for(let dx=0;dx<2;dx++) {
      frame[y+dy][x+dx] = t===2 && dx && dy ? [125,166,125] : [153,187,153];
    }
    return frame;
  });
  return {frames,background};
}
