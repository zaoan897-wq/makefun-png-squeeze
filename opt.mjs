// A zopfli-style optimal-parse deflate encoder (pure JS, Node stdlib only).
// Produces a complete zlib stream for `data`, or null when it cannot beat / verify
// against the caller's fallback. Method: sweep for LZ77 matches once, estimate symbol
// costs from a greedy parse, run a backward dynamic-programming optimal parse with
// those costs (twice, re-estimating from the first parse), then emit the tokens as a
// sequence of fixed-size blocks, each with dynamic or fixed Huffman tables, whichever
// is smaller. The result is verified by inflating it and comparing bytes.
import { inflateSync } from 'node:zlib';

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

const LEN_SYM = new Int32Array(259);
const LEN_EXT = new Int32Array(259);
for (let s = 0; s < 29; s++) {
  const hi = s === 28 ? 258 : LEN_BASE[s + 1] - 1;
  for (let l = LEN_BASE[s]; l <= hi; l++) { LEN_SYM[l] = s; LEN_EXT[l] = l - LEN_BASE[s]; }
}
const DIST_SYM = new Int32Array(32769);
const DIST_EXT = new Int32Array(32769);
for (let s = 0; s < 30; s++) {
  const hi = s === 29 ? 32768 : DIST_BASE[s + 1] - 1;
  for (let d = DIST_BASE[s]; d <= hi; d++) { DIST_SYM[d] = s; DIST_EXT[d] = d - DIST_BASE[s]; }
}

// ---------------------------------------------------------- length-limited Huffman

/** Code lengths (max `limit` bits) for the symbols with freq > 0, by package-merge. */
function limitedLengths(freq, limit) {
  const lengths = new Int32Array(freq.length);
  const syms = [];
  for (let i = 0; i < freq.length; i++) if (freq[i] > 0) syms.push(i);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) { lengths[syms[0]] = 1; return lengths; }
  syms.sort((a, b) => freq[a] - freq[b]);
  const leaves = syms.map((s) => ({ w: freq[s], sym: s, left: null, right: null }));
  let list = leaves;
  for (let iter = 1; iter < limit; iter++) {
    const packs = [];
    for (let j = 0; j + 1 < list.length; j += 2) {
      packs.push({ w: list[j].w + list[j + 1].w, sym: -1, left: list[j], right: list[j + 1] });
    }
    // merge packages (sorted by w) with the leaf list (sorted by w)
    const merged = new Array(packs.length + leaves.length);
    let a = 0, b = 0;
    for (let k = 0; k < merged.length; k++) {
      if (b >= leaves.length || (a < packs.length && packs[a].w <= leaves[b].w)) merged[k] = packs[a++];
      else merged[k] = leaves[b++];
    }
    list = merged;
  }
  const take = 2 * syms.length - 2;
  const stack = [];
  for (let k = 0; k < take; k++) stack.push(list[k]);
  while (stack.length > 0) {
    const node = stack.pop();
    if (node.sym >= 0) lengths[node.sym]++;
    else { stack.push(node.left); stack.push(node.right); }
  }
  return lengths;
}

/** Canonical codes for a length array: returns [codes, maxLen]. */
function canonicalCodes(lengths) {
  const maxLen = Math.max(...lengths);
  const blCount = new Int32Array(maxLen + 1);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const nextCode = new Int32Array(maxLen + 1);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Int32Array(lengths.length);
  for (let s = 0; s < lengths.length; s++) {
    if (lengths[s] > 0) codes[s] = nextCode[lengths[s]]++;
  }
  return [codes, maxLen];
}

function reverseBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) { r = (r << 1) | (code & 1); code >>= 1; }
  return r;
}

// ---------------------------------------------------------- match finding

const HASH_BITS = 16;
const HASH_SIZE = 1 << HASH_BITS;

function hash3(data, i) {
  const v = (data[i] << 16) ^ (data[i + 1] << 8) ^ data[i + 2];
  return (Math.imul(v, 0x9e3779b1) >>> 0) >>> (32 - HASH_BITS);
}

function matchLength(data, a, b, max) {
  let l = 0;
  while (l < max && data[a + l] === data[b + l]) l++;
  return l;
}

/**
 * One forward sweep: for every position, the longest match (len1, dist1) and the
 * longest match at a strictly smaller distance (len2, dist2), 0 when none.
 */
function sweepMatches(data, maxCand) {
  const n = data.length;
  const len1 = new Int32Array(n);
  const dist1 = new Int32Array(n);
  const len2 = new Int32Array(n);
  const dist2 = new Int32Array(n);
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    if (i + 3 <= n) {
      const h = hash3(data, i);
      let cand = head[h];
      let bestLen = 0, bestDist = 0, altLen = 0, altDist = 0;
      let tried = 0;
      const maxLen = Math.min(258, n - i);
      let sinceBest = 0;
      while (cand >= 0 && tried < maxCand) {
        const d = i - cand;
        if (d > 32768) break;
        if (bestLen >= 64 && sinceBest >= 8) break;
        // A candidate can only matter if it beats bestLen, or is closer with a real match.
        if (bestLen === 0 || data[cand + bestLen] === data[i + bestLen] || d < bestDist) {
          const l = matchLength(data, cand, i, maxLen);
          if (l >= 3) {
            if (l > bestLen) {
              if (bestDist !== 0 && bestDist < d) { altLen = bestLen; altDist = bestDist; }
              bestLen = l; bestDist = d;
              sinceBest = 0;
              if (l >= maxLen) break;
            } else if (d < bestDist && l > altLen) {
              altLen = l; altDist = d;
            }
          }
        }
        cand = prev[cand];
        tried++;
        sinceBest++;
      }
      if (bestLen >= 3) {
        len1[i] = bestLen; dist1[i] = bestDist;
        if (altLen >= 3) { len2[i] = altLen; dist2[i] = altDist; }
      }
      prev[i] = head[h];
      head[h] = i;
    }
  }
  return { len1, dist1, len2, dist2 };
}

// ---------------------------------------------------------- cost model + DP parse

function costsFromFreq(freqLit, freqDist) {
  // Guarantee at least two symbols per alphabet so the length code is a complete tree.
  const fl = Int32Array.from(freqLit);
  const fd = Int32Array.from(freqDist);
  if (fl[256] === 0) fl[256] = 1;
  let usedD = 0, lastD = -1;
  for (let i = 0; i < 30; i++) if (fd[i] > 0) { usedD++; lastD = i; }
  if (usedD === 1) fd[lastD === 0 ? 1 : 0] = Math.max(fd[lastD === 0 ? 1 : 0], 1);
  const litLen = limitedLengths(fl, 15);
  const distLen = limitedLengths(fd, 15);
  const litCost = new Float64Array(286);
  for (let i = 0; i < 286; i++) litCost[i] = litLen[i] > 0 ? litLen[i] : 17;
  const distCostSym = new Float64Array(30);
  for (let i = 0; i < 30; i++) distCostSym[i] = distLen[i] > 0 ? distLen[i] : 17;
  return { litCost, distCostSym };
}

function lenCostArray(litCost) {
  const arr = new Float64Array(259);
  for (let l = 3; l <= 258; l++) arr[l] = litCost[257 + LEN_SYM[l]] + LEN_EXTRA[LEN_SYM[l]];
  return arr;
}

/** Backward DP optimal parse. Returns token list [{len, dist}] with len 0 = literal byte. */
function dpParse(data, M, litCost, distCostSym) {
  const n = data.length;
  const lenCost = lenCostArray(litCost);
  const cost = new Float64Array(n + 1);
  const choiceLen = new Int32Array(n);
  const choiceDist = new Int32Array(n);
  const { len1, dist1, len2, dist2 } = M;
  for (let i = n - 1; i >= 0; i--) {
    let best = litCost[data[i]] + cost[i + 1];
    let bl = 0, bd = 0;
    const m1 = len1[i];
    if (m1 >= 3) {
      const d1 = dist1[i];
      const dc1 = distCostSym[DIST_SYM[d1]] + DIST_EXTRA[DIST_SYM[d1]];
      const maxL = Math.min(m1, n - i);
      for (let L = 3; L <= maxL; L++) {
        const c = lenCost[L] + dc1 + cost[i + L];
        if (c < best) { best = c; bl = L; bd = d1; }
      }
      const m2 = len2[i];
      if (m2 >= 3) {
        const d2 = dist2[i];
        const dc2 = distCostSym[DIST_SYM[d2]] + DIST_EXTRA[DIST_SYM[d2]];
        const maxL2 = Math.min(m2, n - i);
        for (let L = 3; L <= maxL2; L++) {
          const c = lenCost[L] + dc2 + cost[i + L];
          if (c < best) { best = c; bl = L; bd = d2; }
        }
      }
    }
    cost[i] = best;
    choiceLen[i] = bl;
    choiceDist[i] = bd;
  }
  const tokens = [];
  for (let i = 0; i < n;) {
    const l = choiceLen[i];
    if (l === 0) { tokens.push({ pos: i, len: 0, dist: 0, byte: data[i] }); i++; }
    else { tokens.push({ pos: i, len: l, dist: choiceDist[i], byte: 0 }); i += l; }
  }
  return tokens;
}

function tokenFreqs(tokens) {
  const fl = new Int32Array(286);
  const fd = new Int32Array(30);
  for (const t of tokens) {
    if (t.len === 0) fl[t.byte]++;
    else { fl[257 + LEN_SYM[t.len]]++; fd[DIST_SYM[t.dist]]++; }
  }
  fl[256]++;
  return { fl, fd };
}

/** A greedy parse used only to seed the cost model. */
function greedyFreqs(data, M) {
  const fl = new Int32Array(286);
  const fd = new Int32Array(30);
  const n = data.length;
  for (let i = 0; i < n;) {
    const l = M.len1[i];
    if (l >= 4 || (l === 3 && M.dist1[i] <= 512)) {
      fl[257 + LEN_SYM[l]]++;
      fd[DIST_SYM[M.dist1[i]]]++;
      i += l;
    } else {
      fl[data[i]]++;
      i++;
    }
  }
  fl[256]++;
  return { fl, fd };
}

// ---------------------------------------------------------- encoding

class BitWriter {
  constructor() { this.bytes = []; this.acc = 0; this.nbits = 0; }
  bits(value, count) {
    this.acc |= value << this.nbits;
    this.nbits += count;
    while (this.nbits >= 8) {
      this.bytes.push(this.acc & 0xff);
      this.acc >>= 8;
      this.nbits -= 8;
    }
  }
  finish() {
    if (this.nbits > 0) this.bytes.push(this.acc & 0xff);
    return Uint8Array.from(this.bytes);
  }
}

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/** RLE-encode a code-length sequence; returns [{sym, extraVal, extraBits}]. */
function rleLengths(seq) {
  const out = [];
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    let run = 1;
    while (i + run < seq.length && seq[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const take = Math.min(r, 138); out.push({ sym: 18, extraVal: take - 11, extraBits: 7 }); r -= take; }
      if (r >= 3) { out.push({ sym: 17, extraVal: r - 3, extraBits: 3 }); r = 0; }
      while (r > 0) { out.push({ sym: 0, extraVal: 0, extraBits: 0 }); r--; }
    } else {
      out.push({ sym: v, extraVal: 0, extraBits: 0 });
      let r = run - 1;
      while (r >= 3) { const take = Math.min(r, 6); out.push({ sym: 16, extraVal: take - 3, extraBits: 2 }); r -= take; }
      while (r > 0) { out.push({ sym: v, extraVal: 0, extraBits: 0 }); r--; }
    }
    i += run;
  }
  return out;
}

const FIXED_LIT = (() => {
  const l = new Int32Array(286);
  for (let i = 0; i < 286; i++) l[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
  return l;
})();
const FIXED_DIST = new Int32Array(30).fill(5);

function tokenBits(tokens, litLen, distLen) {
  let bits = 0;
  for (const t of tokens) {
    if (t.len === 0) bits += litLen[t.byte];
    else bits += litLen[257 + LEN_SYM[t.len]] + LEN_EXTRA[LEN_SYM[t.len]] + distLen[DIST_SYM[t.dist]] + DIST_EXTRA[DIST_SYM[t.dist]];
  }
  return bits + litLen[256];
}

/** Encode one block; returns the bit count it took (writes into bw when given). */
function encodeBlock(bw, tokens, isFinal) {
  // Frequencies and dynamic lengths.
  const { fl, fd } = tokenFreqs(tokens);
  const litLenD = limitedLengths((() => { const f = Int32Array.from(fl); return f; })(), 15);
  let distLenD = limitedLengths(Int32Array.from(fd), 15);
  // Ensure the distance alphabet forms a complete tree even with a single used symbol.
  {
    let used = 0, last = -1;
    for (let i = 0; i < 30; i++) if (distLenD[i] > 0) { used++; last = i; }
    if (used === 0) { distLenD[0] = 1; distLenD[1] = 1; }
    else if (used === 1) { distLenD[last === 0 ? 1 : 0] = distLenD[last]; }
  }
  // Trim alphabets.
  let hlit = 286;
  while (hlit > 257 && litLenD[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLenD[hdist - 1] === 0) hdist--;
  const seq = [...litLenD.subarray(0, hlit), ...distLenD.subarray(0, hdist)];
  const rle = rleLengths(seq);
  const clFreq = new Int32Array(19);
  for (const r of rle) clFreq[r.sym]++;
  if (clFreq.reduce((a, b) => a + (b > 0 ? 1 : 0), 0) === 1) {
    clFreq[18] += clFreq[18] === 0 ? 1 : 0; // keep the length-code tree complete
    if (clFreq[18] === 0) clFreq[18] = 1;
  }
  const clLen = limitedLengths(clFreq, 7);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  let dynHeaderBits = 5 + 5 + 4 + hclen * 3;
  for (const r of rle) dynHeaderBits += clLen[r.sym] + r.extraBits;
  const dynTotal = 3 + dynHeaderBits + tokenBits(tokens, litLenD, distLenD);
  const fixTotal = 3 + tokenBits(tokens, FIXED_LIT, FIXED_DIST);
  const dynamic = dynTotal <= fixTotal;
  if (bw === null) return dynamic ? dynTotal : fixTotal;
  const litLen = dynamic ? litLenD : FIXED_LIT;
  const distLen = dynamic ? distLenD : FIXED_DIST;
  const [litCodes] = canonicalCodes(litLen);
  const [distCodes] = canonicalCodes(distLen);
  const revLit = new Int32Array(286);
  const revDist = new Int32Array(30);
  for (let i = 0; i < 286; i++) if (litLen[i] > 0) revLit[i] = reverseBits(litCodes[i], litLen[i]);
  for (let i = 0; i < 30; i++) if (distLen[i] > 0) revDist[i] = reverseBits(distCodes[i], distLen[i]);
  bw.bits(isFinal ? 1 : 0, 1);
  bw.bits(dynamic ? 2 : 1, 2);
  if (dynamic) {
    bw.bits(hlit - 257, 5);
    bw.bits(hdist - 1, 5);
    bw.bits(hclen - 4, 4);
    const [clCodes] = canonicalCodes(clLen);
    const revCl = new Int32Array(19);
    for (let i = 0; i < 19; i++) if (clLen[i] > 0) revCl[i] = reverseBits(clCodes[i], clLen[i]);
    for (let k = 0; k < hclen; k++) bw.bits(clLen[CL_ORDER[k]], 3);
    for (const r of rle) {
      bw.bits(revCl[r.sym], clLen[r.sym]);
      if (r.extraBits > 0) bw.bits(r.extraVal, r.extraBits);
    }
  }
  for (const t of tokens) {
    if (t.len === 0) {
      bw.bits(revLit[t.byte], litLen[t.byte]);
    } else {
      const ls = 257 + LEN_SYM[t.len];
      bw.bits(revLit[ls], litLen[ls]);
      if (LEN_EXTRA[LEN_SYM[t.len]] > 0) bw.bits(LEN_EXT[t.len], LEN_EXTRA[LEN_SYM[t.len]]);
      const ds = DIST_SYM[t.dist];
      bw.bits(revDist[ds], distLen[ds]);
      if (DIST_EXTRA[ds] > 0) bw.bits(DIST_EXT[t.dist], DIST_EXTRA[ds]);
    }
  }
  bw.bits(revLit[256], litLen[256]);
  return dynamic ? dynTotal : fixTotal;
}

function adler32(bytes) {
  let a = 1, b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) { a += bytes[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}



/**
 * Optimal-parse deflate of `data` as a complete zlib stream, or null on any
 * inconsistency (the caller then falls back to zlib).
 */
export function optDeflate(data, maxCand = 256, iterations = 4, BLOCK_SPAN = 1 << 19) {
  const n = data.length;
  if (n < 1024) return null;
  const M = sweepMatches(data, maxCand);
  let freqs = greedyFreqs(data, M);
  let costs = costsFromFreq(freqs.fl, freqs.fd);
  let tokens = dpParse(data, M, costs.litCost, costs.distCostSym);
  for (let it = 1; it < iterations; it++) {
    freqs = tokenFreqs(tokens);
    costs = costsFromFreq(freqs.fl, freqs.fd);
    tokens = dpParse(data, M, costs.litCost, costs.distCostSym);
  }
  // Split tokens into blocks by input span.
  const blocks = [];
  let cur = [];
  let blockEnd = BLOCK_SPAN;
  for (const t of tokens) {
    if (t.pos >= blockEnd && cur.length > 0) { blocks.push(cur); cur = []; blockEnd = (Math.floor(t.pos / BLOCK_SPAN) + 1) * BLOCK_SPAN; }
    cur.push(t);
  }
  if (cur.length > 0) blocks.push(cur);
  const bw = new BitWriter();
  blocks.forEach((blk, i) => encodeBlock(bw, blk, i === blocks.length - 1));
  const body = bw.finish();
  const out = new Uint8Array(2 + body.length + 4);
  out[0] = 0x78;
  out[1] = 0xda;
  out.set(body, 2);
  const ad = adler32(data);
  out[out.length - 4] = (ad >>> 24) & 0xff;
  out[out.length - 3] = (ad >>> 16) & 0xff;
  out[out.length - 2] = (ad >>> 8) & 0xff;
  out[out.length - 1] = ad & 0xff;
  // Verify: the stream must inflate back to exactly the input.
  try {
    const back = inflateSync(out);
    if (back.length !== n) return null;
    for (let i = 0; i < n; i++) if (back[i] !== data[i]) return null;
  } catch {
    return null;
  }
  return out;
}
