// Storage is row-major. Sparse weights are never expanded into huge HTML tables.
export function unpack(data, variant) {
  return Object.fromEntries(Object.entries(data).map(([name, raw]) => {
    const {shape, nz} = raw;
    const values = variant === 'B' && raw.b ? raw.b : raw.v;
    const sparse = nz && new Map(nz);
    function at(...indices) {
      const index = indices.reduce((p, i, axis) => p * shape[axis] + i, 0);
      return sparse ? sparse.get(index) ?? 0 : values[index];
    }
    return [name, {shape, at}];
  }));
}

// Each channel gets its own [number of windows, kernel width] matrix.
export function windowView(input, width) {
  const [, length, channels] = input.shape;
  return {
    shape: [channels, Math.floor((length-width)/2)+1, width],
    at: (channel, row, offset) => input.at(0, 2*row + offset, channel)
  };
}

export const range = (length, start=0) => Array.from({length}, (_, i) => start+i);
export function dimensions({shape}) {
  return [shape.at(-3) ?? 1, shape.at(-2) ?? 1, shape.at(-1)];
}
export function value(tensor, plane, row, column) {
  return tensor.at(...[plane, row, column].slice(-tensor.shape.length));
}
export function page(tensor, plane, row, column) {
  const [, height, width] = dimensions(tensor);
  const rows = range(Math.min(height-row,8), row);
  const columns = range(Math.min(width-column,6), column);
  return {rows, columns, values:rows.map(i=>columns.map(j=>value(tensor,plane,i,j)))};
}
export function format(x, digits) {
  if (Number.isInteger(x)) return String(x);
  const s = x.toFixed(digits);
  return Number(s) === 0 ? x.toExponential(digits) : s;
}

const requests = new Map();
function load(name) {
  if (!requests.has(name)) {
    const request = fetch(`./data/${name}.json`).then(response => {
      if (!response.ok) throw Error(`${name} HTTP ${response.status}`);
      return response.json();
    }).catch(error => {
      requests.delete(name);
      throw error;
    });
    requests.set(name, request);
  }
  return requests.get(name);
}

export const branches = ['acc','gyro','audio'];
export function dependencies(id) {
  if (id === 'input') return [id];
  if (id === 'pool') return [...branches.map(b=>b+'2'),id];
  if (id === 'merge') return ['pool','phone',id];
  if (id === 'scores') return ['head','labels'];
  const previous = {phone:'input',fc1:'merge',fc2:'fc1',head:'fc2'};
  return [previous[id] ?? (id.endsWith('1') ? 'input' : id.slice(0,-1)+'1'),id];
}
export async function fetchSection(id) {
  const names = dependencies(id);
  const values = await Promise.all(names.map(load));
  return Object.fromEntries(names.map((name,i)=>[name,values[i]]));
}
