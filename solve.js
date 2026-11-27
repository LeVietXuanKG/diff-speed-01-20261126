// Exact makefun-diff 1.0.0 drop-in using Run-Collapsed Exact Kadane-Phi + Dead-Prefix/Suffix Myers.
// Dependency-free ES module exporting run({ old, new }) -> string.

const FORMAT = 'makefun-diff/1';
const CONTEXT = 3;

function tokenize(text) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const lines = new Array(parts[last] !== '' ? last + 1 : last);
  for (let i = 0; i < last; i++) lines[i] = parts[i] + '\n';
  if (parts[last] !== '') lines[last] = parts[last];
  return lines;
}

function myersExact(a, a0, a1, b, b0, b1, cntA, cntB, emitChange, state) {
  // Exact common prefix
  let cp = 0;
  while (a0 + cp < a1 && b0 + cp < b1 && a[a0 + cp] === b[b0 + cp]) cp++;
  if (cp > 0) {
    state.o += cp;
    state.p += cp;
    a0 += cp;
    b0 += cp;
  }

  // Exact O(1) dead-prefix strip
  let dpA = 0;
  while (a0 + dpA < a1 && cntB[a[a0 + dpA]] === 0) dpA++;
  let dpB = 0;
  while (b0 + dpB < b1 && cntA[b[b0 + dpB]] === 0) dpB++;
  if (dpA > 0 || dpB > 0) {
    emitChange(dpA, dpB);
    a0 += dpA;
    b0 += dpB;
  }

  // Exact O(1) dead-suffix strip (saved until after core Myers)
  let dsA = 0;
  while (a1 - dsA > a0 && cntB[a[a1 - 1 - dsA]] === 0) dsA++;
  let dsB = 0;
  while (b1 - dsB > b0 && cntA[b[b1 - 1 - dsB]] === 0) dsB++;
  a1 -= dsA;
  b1 -= dsB;

  // Second common prefix after dead-prefix strip
  let cp2 = 0;
  while (a0 + cp2 < a1 && b0 + cp2 < b1 && a[a0 + cp2] === b[b0 + cp2]) cp2++;
  if (cp2 > 0) {
    state.o += cp2;
    state.p += cp2;
    a0 += cp2;
    b0 += cp2;
  }

  const n = a1 - a0;
  const m = b1 - b0;
  if (n === 0) {
    if (m > 0) emitChange(0, m);
  } else if (m === 0) {
    emitChange(n, 0);
  } else {
    const maxD = n + m;
    const off = maxD + 1;
    const v = new Int32Array(2 * maxD + 3).fill(-2);
    const head = new Int32Array(2 * maxD + 3);
    let cap = Math.max(256, (n + m) * 4);
    let nKind = new Uint8Array(cap);
    let nCnt = new Int32Array(cap);
    let nPrev = new Int32Array(cap);
    let nLen = 1;

    function pushNode(prev, kind, cnt) {
      if (prev && nKind[prev] === kind) {
        if (nLen >= cap) {
          const nc = cap * 2;
          const k2 = new Uint8Array(nc); k2.set(nKind); nKind = k2;
          const c2 = new Int32Array(nc); c2.set(nCnt); nCnt = c2;
          const p2 = new Int32Array(nc); p2.set(nPrev); nPrev = p2;
          cap = nc;
        }
        const id = nLen++;
        nKind[id] = kind;
        nCnt[id] = nCnt[prev] + cnt;
        nPrev[id] = nPrev[prev];
        return id;
      }
      if (nLen >= cap) {
        const nc = cap * 2;
        const k2 = new Uint8Array(nc); k2.set(nKind); nKind = k2;
        const c2 = new Int32Array(nc); c2.set(nCnt); nCnt = c2;
        const p2 = new Int32Array(nc); p2.set(nPrev); nPrev = p2;
        cap = nc;
      }
      const id = nLen++;
      nKind[id] = kind;
      nCnt[id] = cnt;
      nPrev[id] = prev;
      return id;
    }

    let finalH = 0;
    let x = -1, y = -1, h = 0, c = 0;
    while (x + 1 < n && y + 1 < m && a[a0 + x + 1] === b[b0 + y + 1]) { x++; y++; c++; }
    if (c > 0) h = pushNode(h, 0, c);
    if (x + 1 >= n && y + 1 >= m) {
      finalH = h;
    } else {
      v[off] = x;
      head[off] = h;
      outer: for (let d = 1; d <= maxD; d++) {
        for (let k = -d; k <= d; k += 2) {
          const idx = off + k;
          const rx = v[idx - 1], rh = head[idx - 1];
          const ax = v[idx + 1], ah = head[idx + 1];
          v[idx - 1] = -2;
          const canR = rx !== -2 && rx + 1 < n;
          const canA = ax !== -2 && ax - k < m;
          if (!canR && !canA) { v[idx] = -2; continue; }
          const byD = canR ? rx + 1 : -2;
          const byI = canA ? ax : -2;
          let nx, nh;
          if (byD >= byI) { nx = rx + 1; nh = pushNode(rh, 1, 1); }
          else { nx = ax; nh = pushNode(ah, 2, 1); }
          let ny = nx - k, common = 0;
          while (nx + 1 < n && ny + 1 < m && a[a0 + nx + 1] === b[b0 + ny + 1]) { nx++; ny++; common++; }
          if (common > 0) nh = pushNode(nh, 0, common);
          if (nx + 1 >= n && ny + 1 >= m) { finalH = nh; break outer; }
          v[idx] = nx;
          head[idx] = nh;
        }
      }
    }

    const revK = [];
    const revC = [];
    for (let p = finalH; p !== 0; p = nPrev[p]) {
      revK.push(nKind[p]);
      revC.push(nCnt[p]);
    }
    for (let i = revK.length - 1; i >= 0; i--) {
      const kind = revK[i], cnt = revC[i];
      if (kind === 0) { state.o += cnt; state.p += cnt; }
      else if (kind === 1) emitChange(cnt, 0);
      else emitChange(0, cnt);
    }
  }

  if (dsA > 0 || dsB > 0) emitChange(dsA, dsB);
}

export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const aLines = tokenize(input.old);
  const bLines = tokenize(input.new);
  const n = aLines.length;
  const m = bLines.length;

  let pre = 0;
  while (pre < n && pre < m && aLines[pre] === bLines[pre]) pre++;
  let suf = 0;
  while (suf < n - pre && suf < m - pre && aLines[n - 1 - suf] === bLines[m - 1 - suf]) suf++;

  const N = n - pre - suf;
  const M = m - pre - suf;
  if (N === 0 && M === 0) {
    return `${FORMAT} old=${n} new=${m} hunks=0 deleted=0 inserted=0\n`;
  }

  const map = new Map();
  let nextId = 1;
  const A = new Int32Array(N);
  const B = new Int32Array(M);
  for (let i = 0; i < N; i++) {
    const s = aLines[pre + i];
    let id = map.get(s);
    if (id === undefined) { id = nextId++; map.set(s, id); }
    A[i] = id;
  }
  for (let j = 0; j < M; j++) {
    const s = bLines[pre + j];
    let id = map.get(s);
    if (id === undefined) { id = nextId++; map.set(s, id); }
    B[j] = id;
  }

  const cntA = new Uint8Array(nextId);
  const cntB = new Uint8Array(nextId);
  const posB = new Int32Array(nextId);
  for (let i = 0; i < N; i++) { const id = A[i]; if (cntA[id] < 2) cntA[id]++; }
  for (let j = 0; j < M; j++) { const id = B[j]; if (cntB[id] < 2) cntB[id]++; posB[id] = j; }

  const ui = [];
  const uj = [];
  for (let i = 0; i < N; i++) {
    const id = A[i];
    if (cntA[id] === 1 && cntB[id] === 1) { ui.push(i); uj.push(posB[id]); }
  }
  const U = ui.length;
  const tails = [];
  const tailIdx = [];
  const prevIdx = new Int32Array(U).fill(-1);
  for (let t = 0; t < U; t++) {
    const x = uj[t];
    let lo = tails.length;
    if (lo === 0 || x > tails[lo - 1]) {
      tails.push(x);
      tailIdx.push(t);
    } else {
      let l = 0, h = lo;
      while (l < h) { const mid = (l + h) >> 1; if (tails[mid] < x) l = mid + 1; else h = mid; }
      lo = l;
      tails[lo] = x;
      tailIdx[lo] = t;
    }
    if (lo > 0) prevIdx[t] = tailIdx[lo - 1];
  }
  const L = tails.length;
  const lx = new Int32Array(L);
  const ly = new Int32Array(L);
  if (L > 0) {
    let cur = tailIdx[L - 1];
    for (let k = L - 1; k >= 0; k--) {
      lx[k] = ui[cur];
      ly[k] = uj[cur];
      cur = prevIdx[cur];
    }
  }

  // Run-Collapsed Exact Kadane-Phi certification
  const wa = new Int32Array(L + 1);
  const wb = new Int32Array(L + 1);
  for (let g = 0; g <= L; g++) {
    const a0 = g === 0 ? 0 : lx[g - 1] + 1;
    const a1 = g === L ? N : lx[g];
    const b0 = g === 0 ? 0 : ly[g - 1] + 1;
    const b1 = g === L ? M : ly[g];
    let gp = 0;
    const maxLen = Math.min(a1 - a0, b1 - b0);
    while (gp < maxLen && A[a0 + gp] === B[b0 + gp]) gp++;
    let gs = 0;
    while (gs < maxLen - gp && A[a1 - 1 - gs] === B[b1 - 1 - gs]) gs++;
    let aliveA = 0;
    for (let i = a0 + gp; i < a1 - gs; i++) if (cntB[A[i]] > 0) aliveA++;
    let aliveB = 0;
    for (let j = b0 + gp; j < b1 - gs; j++) if (cntA[B[j]] > 0) aliveB++;
    wa[g] = aliveA - 1;
    wb[g] = aliveB - 1;
  }

  const cert = new Uint8Array(L);
  if (L > 0) {
    const waEnd = wa[L], wbEnd = wb[L];
    const waOrig = new Int32Array(L);
    const wbOrig = new Int32Array(L);
    for (let t = 0; t < L; t++) { waOrig[t] = wa[t]; wbOrig[t] = wb[t]; }
    for (let t = 1; t < L; t++) {
      wa[t] = (wa[t - 1] > 0 ? wa[t - 1] : 0) + wa[t];
      wb[t] = (wb[t - 1] > 0 ? wb[t - 1] : 0) + wb[t];
    }
    let rA = waEnd, rB = wbEnd;
    for (let t = L - 1; t >= 0; t--) {
      if (1 + wa[t] + rA < 0 || 1 + wb[t] + rB < 0) cert[t] = 1;
      if (t > 0) {
        rA = (rA > 0 ? rA : 0) + waOrig[t];
        rB = (rB > 0 ? rB : 0) + wbOrig[t];
      }
    }
  }

  const changes = [];
  const state = { o: pre, p: pre };
  let deleted = 0, inserted = 0;
  function emitChange(dels, ins) {
    if (dels === 0 && ins === 0) return;
    let c = changes.length > 0 ? changes[changes.length - 1] : undefined;
    if (c === undefined || c.o + c.dels !== state.o || c.p + c.ins !== state.p) {
      c = { o: state.o, p: state.p, dels: 0, ins: 0 };
      changes.push(c);
    }
    c.dels += dels;
    c.ins += ins;
    state.o += dels;
    state.p += ins;
    deleted += dels;
    inserted += ins;
  }

  let curA = 0, curB = 0;
  for (let t = 0; t <= L; t++) {
    if (t < L && !cert[t]) continue;
    const nxtA = t < L ? lx[t] : N;
    const nxtB = t < L ? ly[t] : M;
    if (nxtA > curA || nxtB > curB) {
      myersExact(A, curA, nxtA, B, curB, nxtB, cntA, cntB, emitChange, state);
    }
    if (t < L) {
      state.o += 1;
      state.p += 1;
      curA = nxtA + 1;
      curB = nxtB + 1;
    }
  }

  const hunks = [];
  for (let i = 0; i < changes.length; i++) {
    const c = changes[i];
    const h = hunks.length > 0 ? hunks[hunks.length - 1] : undefined;
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (let hi = 0; hi < hunks.length; hi++) {
    const h = hunks[hi];
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (let ci = 0; ci < h.length; ci++) {
      const c = h[ci];
      for (; at < c.o; at++) { const l = aLines[at]; out.push(l.endsWith('\n') ? `=${l}` : `=${l}\n%\n`); }
      for (let i = 0; i < c.dels; i++) { const l = aLines[c.o + i]; out.push(l.endsWith('\n') ? `-${l}` : `-${l}\n%\n`); }
      for (let i = 0; i < c.ins; i++) { const l = bLines[c.p + i]; out.push(l.endsWith('\n') ? `+${l}` : `+${l}\n%\n`); }
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) { const l = aLines[at]; out.push(l.endsWith('\n') ? `=${l}` : `=${l}\n%\n`); }
  }
  return out.join('');
}
