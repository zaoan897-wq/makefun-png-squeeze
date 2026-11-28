// png-squeeze-01 entry: a lossless PNG recompressor for 1280x720 RGBA screenshots.
//
// For each screenshot it screens every lossless form the checker accepts — palette (colour
// type 3, several palette orders), grey (0), grey+alpha (4), RGB (2), RGBA (6), with a tRNS
// key where a single transparent value allows one — and, for each form, several row-filter
// strategies (fixed filters, minimum-sum, minimum-entropy and a per-row deflate brute force
// against the stream written so far). Each candidate's filtered data is weighed by zlib at
// level 6; the best few are re-weighed at level 9 under a few deflate settings, and the
// smallest PNG wins. All choices are fixed rules over the pixels: no clock, no randomness,
// so two executions write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync, inflateSync } from 'node:zlib';
import { optDeflate } from './opt.mjs';

// ---------------------------------------------------------------- PNG writing

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

function pngOf(chunks) {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    for (let i = 0; i < 4; i++) out[at + 4 + i] = type.charCodeAt(i);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8; // bit depth
  d[9] = colourType;
  return d;
}

// ---------------------------------------------------------------- PNG reading

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

/** Decode a PNG of bit depth 8 (any accepted colour type, no interlace) to RGBA bytes. */
function decodePng(bytes) {
  let width = 0, height = 0, colourType = 6;
  let plte = null, trns = null;
  const idat = [];
  let idatLen = 0;
  for (let at = 8; at + 8 <= bytes.length;) {
    const len = new DataView(bytes.buffer, bytes.byteOffset + at).getUint32(0);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    if (type === 'IHDR') {
      const v = new DataView(bytes.buffer, bytes.byteOffset + at + 8);
      width = v.getUint32(0);
      height = v.getUint32(4);
      colourType = data[9];
    } else if (type === 'PLTE') plte = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') { idat.push(data); idatLen += len; }
    else if (type === 'IEND') break;
    at += 12 + len;
  }
  const joined = new Uint8Array(idatLen);
  let off = 0;
  for (const part of idat) { joined.set(part, off); off += part.length; }
  const raw = inflateSync(joined);
  const ch = CHANNELS[colourType];
  const stride = width * ch;
  const samples = new Uint8Array(stride * height);
  let pos = 0;
  for (let y = 0; y < height; y++) {
    const f = raw[pos++];
    const rowAt = y * stride;
    const upAt = rowAt - stride;
    for (let x = 0; x < stride; x++) {
      const v = raw[pos++];
      const left = x >= ch ? samples[rowAt + x - ch] : 0;
      const up = y > 0 ? samples[upAt + x] : 0;
      const upLeft = y > 0 && x >= ch ? samples[upAt + x - ch] : 0;
      let out;
      if (f === 0) out = v;
      else if (f === 1) out = v + left;
      else if (f === 2) out = v + up;
      else if (f === 3) out = v + ((left + up) >> 1);
      else out = v + paeth(left, up, upLeft);
      samples[rowAt + x] = out & 0xff;
    }
  }
  // Expand to RGBA.
  const rgba = new Uint8Array(width * height * 4);
  if (colourType === 6) return { rgba: samples, width, height };
  for (let i = 0, s = 0, d = 0; i < width * height; i++, s += ch, d += 4) {
    if (colourType === 0) {
      const g = samples[s];
      rgba[d] = g; rgba[d + 1] = g; rgba[d + 2] = g;
      rgba[d + 3] = trns !== null && g === ((trns[0] << 8) | trns[1]) ? 0 : 255;
    } else if (colourType === 2) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = trns !== null && samples[s] === trns[1] && samples[s + 1] === trns[3] && samples[s + 2] === trns[5] ? 0 : 255;
    } else if (colourType === 3) {
      const idx = samples[s];
      rgba[d] = plte[idx * 3]; rgba[d + 1] = plte[idx * 3 + 1]; rgba[d + 2] = plte[idx * 3 + 2];
      rgba[d + 3] = trns !== null && idx < trns.length ? trns[idx] : 255;
    } else { // 4
      rgba[d] = samples[s]; rgba[d + 1] = samples[s]; rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  }
  return { rgba, width, height };
}

// ---------------------------------------------------------------- analysis

function wordsOf(rgba) {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, rgba.length >>> 2);
}

/** Colour of a 32-bit word read back from its bytes (platform-order safe). */
function rgbaOfWord(w) {
  const b = new Uint8Array(Uint32Array.of(w).buffer);
  return [b[0], b[1], b[2], b[3]];
}

function analyse(rgba) {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true;
  let grey = true;
  let partialAlpha = false;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const a = rgba[d + 3];
    if (a !== 255) {
      opaque = false;
      if (a !== 0) partialAlpha = true;
    }
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  const colours = many ? null : [...counts.keys()].map((c) => {
    const [r, g, b, a] = rgbaOfWord(c);
    return { rgba: [r, g, b, a], word: c, count: counts.get(c) };
  });
  return { opaque, grey, partialAlpha, colours };
}

/** The single fully transparent value (as the samples hold it) usable as a tRNS key, or null. */
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] === 255) continue;
    if (rgba[d + 3] !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = CHANNELS[ct];
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}

// ---------------------------------------------------------------- palettes

function paletteForm(rgba, colours, order) {
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  const entries = [...colours].sort((x, y) => {
    const tx = x.rgba[3] === 255 ? 1 : 0;
    const ty = y.rgba[3] === 255 ? 1 : 0;
    if (tx !== ty) return tx - ty; // transparent entries first, so tRNS stays short
    if (tx === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word; // 'count'
  });
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const u32 = wordsOf(rgba);
  const indices = new Uint8Array(u32.length);
  for (let i = 0; i < u32.length; i++) indices[i] = index.get(u32[i]);
  return { plte, trns, indices };
}

// ---------------------------------------------------------------- filtering

/** Filter one row of samples with filter `t` into `out` (PNG filter method 0). */
function filterRow(t, cur, prev, bpp, out) {
  const n = cur.length;
  if (t === 0) { out.set(cur); return; }
  for (let x = 0; x < n; x++) {
    const left = x >= bpp ? cur[x - bpp] : 0;
    const up = prev !== null ? prev[x] : 0;
    const upLeft = prev !== null && x >= bpp ? prev[x - bpp] : 0;
    let pred = 0;
    if (t === 1) pred = left;
    else if (t === 2) pred = up;
    else if (t === 3) pred = (left + up) >> 1;
    else pred = paeth(left, up, upLeft);
    out[x] = (cur[x] - pred) & 0xff;
  }
}

function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const b = row[i];
    s += b < 128 ? b : 256 - b;
  }
  return s;
}

const LOG2 = (() => {
  const t = new Float64Array(8192);
  for (let i = 1; i < t.length; i++) t[i] = Math.log2(i);
  return t;
})();

/** Order-0 entropy of a row, times its length (lower is better). */
function entropyCost(row) {
  const hist = new Int32Array(256);
  for (let i = 0; i < row.length; i++) hist[row[i]]++;
  const logN = LOG2[row.length];
  let cost = 0;
  for (let b = 0; b < 256; b++) {
    const c = hist[b];
    if (c !== 0) cost += c * (logN - LOG2[c]);
  }
  return cost;
}

const SCREEN_OPTS = Object.freeze({ level: 6, memLevel: 8 });
const BRUTE_OPTS = Object.freeze({ level: 6, memLevel: 9 });

/**
 * The filtered stream of a form's samples under one strategy: a fixed filter number, or
 * 'minsum' / 'entropy' / 'brute' choosing per row. `raw` is the output buffer.
 */
function filteredData(samples, width, height, bpp, strategy, raw) {
  const stride = width * bpp;
  const size = height * (stride + 1);
  const out = raw !== undefined && raw.length === size ? raw : new Uint8Array(size);
  if (typeof strategy === 'number') {
    for (let y = 0; y < height; y++) {
      const at = y * (stride + 1);
      out[at] = strategy;
      filterRow(strategy, samples.subarray(y * stride, (y + 1) * stride), y === 0 ? null : samples.subarray((y - 1) * stride, y * stride), bpp, out.subarray(at + 1, at + 1 + stride));
    }
    return out;
  }
  const trials = [];
  for (let t = 0; t < 5; t++) {
    const row = new Uint8Array(stride + 1);
    row[0] = t;
    trials.push(row);
  }
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trials[t].subarray(1));
      let cost;
      if (strategy === 'minsum') cost = signedSum(trials[t].subarray(1));
      else if (strategy === 'entropy') cost = entropyCost(trials[t].subarray(1));
      else { // brute: the row's own deflate size after the stream written so far
        const from = Math.max(0, at - 32768);
        cost = deflateSync(trials[t], at === 0 ? BRUTE_OPTS : { ...BRUTE_OPTS, dictionary: out.subarray(from, at) }).length;
      }
      if (cost < best) { best = cost; type = t; }
    }
    out.set(trials[type], at);
  }
  return out;
}

// ---------------------------------------------------------------- forms

function formsOf(rgba) {
  const { opaque, grey, partialAlpha, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const order of ['count', 'luminance']) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, kind: 'palette' });
    }
    if (!grey) return forms;
  }
  const key = opaque || partialAlpha ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  forms.push({ colourType: ct, bpp: CHANNELS[ct], samples: samplesOf(rgba, ct), plte: null, trns, kind: 'channels' });
  return forms;
}

const chunkBytes = (form) => (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

const STRATEGIES = {
  palette: [0, 'minsum', 'entropy', 'brute'],
  channels: [0, 1, 2, 4, 'minsum', 'entropy'],
};

const FINAL_OPTS = [
  { level: 9 },
  { level: 9, memLevel: 9 },
];

/** The smallest PNG (bytes) of one screenshot. */
function squeeze(rgba, width, height) {
  const weighed = []; // {form, data, est}
  for (const form of formsOf(rgba)) {
    const strategies = form.kind === 'channels'
      ? (form.samples.length <= 1_200_000 ? [...STRATEGIES.channels, 'brute'] : [0, 2, 4, 'minsum', 'entropy'])
      : STRATEGIES[form.kind];
    for (const strategy of strategies) {
      const data = filteredData(form.samples, width, height, form.bpp, strategy);
      const est = deflateSync(data, SCREEN_OPTS).length + chunkBytes(form);
      weighed.push({ form, data, est });
      weighed.sort((a, b) => a.est - b.est);
      if (weighed.length > 3) weighed.length = 3; // keep only the best three streams
    }
  }
  let winner = null;
  const consider = (form, z) => {
    const total = z.length + chunkBytes(form) + 57; // signature + IHDR + IDAT + IEND overhead
    if (winner === null || total < winner.total) winner = { form, z: new Uint8Array(z), total };
  };
  for (const cand of weighed) {
    for (const opts of FINAL_OPTS) consider(cand.form, deflateSync(cand.data, opts));
  }
  // Optimal-parse deflate of the winning stream: full iterations on small streams,
  // a single DP pass on large ones (fixed work budgets, never clock-based).
  const top = weighed[0];
  const opt = top.data.length <= 1_200_000
    ? optDeflate(top.data, 256, 3, 1 << 18)
    : optDeflate(top.data, 96, 1, 1 << 18);
  if (opt !== null) consider(top.form, opt);
  const chunks = [['IHDR', ihdrOf(width, height, winner.form.colourType)]];
  if (winner.form.plte !== null) chunks.push(['PLTE', winner.form.plte]);
  if (winner.form.trns !== null) chunks.push(['tRNS', winner.form.trns]);
  chunks.push(['IDAT', winner.z]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// ---------------------------------------------------------------- main

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const inputPath = join(I, id, 'image.png');
  const outDir = join(O, id);
  mkdirSync(outDir, { recursive: true });
  const input = new Uint8Array(readFileSync(inputPath));
  try {
    const { rgba, width, height } = decodePng(input);
    writeFileSync(join(outDir, 'image.png'), squeeze(rgba, width, height));
  } catch {
    writeFileSync(join(outDir, 'image.png'), input); // never leave an instance unanswered
  }
}
