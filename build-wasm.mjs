// Builds v5 Overlaid-Output Zero-Cold-Page (4.75 MiB) Liftoff-Only 64B-SIMD WASM engine.
// Features:
// - Zero-TurboFan Liftoff V8 flags + inline base64 WASM (zero d.wasm disk I/O syscalls!)
// - Overlaid 1.19 MiB OUT_BASE on top of dead matching buffers -> ZERO cold output pages & 1 writeSync per case!
// - 64B SIMD128 i64-bitmask-drain JSON line scanner
// - Inlined O(1) 64-bit hash + 4B L2-HT internA (zero per-line call overhead!)
// - Unlimited 64B/16B SIMD128 Span-Sync internB (skips unchanged multi-line blocks with zero memEq/intern calls!)
// - Exact Run-Collapsed Kadane-Phi + O(1) Dead-Prefix/Suffix Lazy-Sentinel Myers + inlined writeLine patch emitter.
import { writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));

const I32 = 0x7f, I64 = 0x7e, V128 = 0x7b, VOID = 0x40;

// 4.75 MiB Zero-Cold-Page Overlaid Memory Map!
const IN_BASE = 0x000400;
const IN_CAP = 0x2c0000;          // 2.75 MiB pre-slid input window (0x000400..0x2c0400)
const OLD_OFF = 0x2c0440;         // 49153 * 4 = 192 KiB (ends 0x2f0444)
const NEW_OFF = 0x2f0450;         // 49153 * 4 = 192 KiB (ends 0x320454)
// Dead region during emitPatch: 0x320460..0x45c480 (1,264 KiB) -> Overlaid as OUT_BASE!
const ARR_A = 0x320460;           // 49152 * 2 = 96 KiB
const ARR_B = 0x338460;           // 49152 * 2 = 96 KiB
const HT_BASE = 0x350460;         // 65536 * 4 = 256 KiB (4B slot: gen8|hash8|id16)
const ID_META = 0x390460;         // 49152 * 8 = 384 KiB (8B: off24|flags8, len16, pos16)
const LX_BASE = 0x3f0460;         // 49152 * 2 = 96 KiB
const LY_BASE = 0x408460;         // 49152 * 2 = 96 KiB
const CERT_BASE = 0x420460;       // 49152 * 1 = 48 KiB
const PREV_BASE = 0x42c460;       // 49153 * 4 = 192 KiB (ends 0x45c464)
const OUT_BASE = ARR_A;           // Overlaid on dead buffers!
const OUT_CAP = 0x138000;         // 1,248 KiB (1.22 MiB) -> 0x320460..0x458460 < 0x45c480!
// Live during emitPatch:
const UI_BASE = 0x45c480;         // 49153 * 4 = 192 KiB -> CHG first half
const UJ_BASE = 0x48c4a0;         // 49153 * 4 = 192 KiB -> CHG second half (ends 0x4bc4a4 = 4.735 MiB!)
const INIT_PAGES = 76;            // 76 * 64 KiB = 4.75 MiB!

const MYERS_V = PREV_BASE;
const MYERS_H = PREV_BASE + 0x3100;
const MYERS_NODES = PREV_BASE + 0x6200;
const MYERS_MAX_D = 1536;
const MYERS_MAX_NODES = 20500;
const CHG_BASE = UI_BASE;
const MAX_LINES = 49150;
const MAX_IDS = 49000;
const MAX_CHANGES = 24500;

const REG_NEXT_IN = 0x04;
const REG_OUT_LEN = 0x08;
const REG_GEN = 0x0c;
const REG_CHG_CNT = 0x10;
const REG_CUR_O = 0x14;
const REG_CUR_P = 0x18;
const REG_TOT_DEL = 0x1c;
const REG_TOT_INS = 0x20;
const REG_NODE_LEN = 0x24;
const REG_OUT_POS = 0x28;
const REG_OLD_N = 0x2c;
const REG_NEW_M = 0x30;
const REG_ERR = 0x34;
const REG_NEXT_ID = 0x38;
const REG_PRED_A = 0x3c;
const REG_TMP_DIG = 0x60;

function uleb(out, v) {
  v = v >>> 0;
  do { let b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; out.push(b); } while (v);
}
function sleb(out, v) {
  let more = true;
  while (more) {
    let b = v & 0x7f; v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }
}
function sleb64(out, v) {
  v = BigInt.asIntN(64, BigInt(v));
  let more = true;
  while (more) {
    let b = Number(v & 0x7fn); v >>= 7n;
    if ((v === 0n && (b & 0x40) === 0) || (v === -1n && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }
}
function str(out, s) {
  uleb(out, s.length);
  for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i));
}
function sec(out, id, body) {
  out.push(id); uleb(out, body.length);
  for (let i = 0; i < body.length; i++) out.push(body[i]);
}

const OP = {
  block: (b, t = VOID) => b.push(0x02, t),
  loop: (b, t = VOID) => b.push(0x03, t),
  if_: (b, t = VOID) => b.push(0x04, t),
  else_: (b) => b.push(0x05),
  end: (b) => b.push(0x0b),
  br: (b, l) => { b.push(0x0c); uleb(b, l); },
  br_if: (b, l) => { b.push(0x0d); uleb(b, l); },
  ret: (b) => b.push(0x0f),
  call: (b, f) => { b.push(0x10); uleb(b, f); },
  get: (b, i) => { b.push(0x20); uleb(b, i); },
  set: (b, i) => { b.push(0x21); uleb(b, i); },
  tee: (b, i) => { b.push(0x22); uleb(b, i); },
  ld32: (b, off = 0, align = 2) => { b.push(0x28); uleb(b, align); uleb(b, off); },
  ld64: (b, off = 0, align = 0) => { b.push(0x29); uleb(b, align); uleb(b, off); },
  ld8u: (b, off = 0) => { b.push(0x2d, 0); uleb(b, off); },
  ld16s: (b, off = 0) => { b.push(0x2e, 0); uleb(b, off); },
  ld16u: (b, off = 0) => { b.push(0x2f, 0); uleb(b, off); },
  st32: (b, off = 0, align = 2) => { b.push(0x36); uleb(b, align); uleb(b, off); },
  st8: (b, off = 0) => { b.push(0x3a, 0); uleb(b, off); },
  st16: (b, off = 0) => { b.push(0x3b, 0); uleb(b, off); },
  i32: (b, v) => { b.push(0x41); sleb(b, v | 0); },
  i64: (b, v) => { b.push(0x42); sleb64(b, v); },
  eqz: (b) => b.push(0x45),
  eq: (b) => b.push(0x46),
  ne: (b) => b.push(0x47),
  lt_s: (b) => b.push(0x48),
  lt_u: (b) => b.push(0x49),
  gt_s: (b) => b.push(0x4a),
  gt_u: (b) => b.push(0x4b),
  le_s: (b) => b.push(0x4c),
  le_u: (b) => b.push(0x4d),
  ge_s: (b) => b.push(0x4e),
  ge_u: (b) => b.push(0x4f),
  eqz64: (b) => b.push(0x50),
  ne64: (b) => b.push(0x52),
  ctz: (b) => b.push(0x68),
  add: (b) => b.push(0x6a),
  sub: (b) => b.push(0x6b),
  div_u: (b) => b.push(0x6e),
  rem_u: (b) => b.push(0x70),
  and: (b) => b.push(0x71),
  or: (b) => b.push(0x72),
  shl: (b) => b.push(0x74),
  shr_u: (b) => b.push(0x76),
  ctz64: (b) => b.push(0x7a),
  sub64: (b) => b.push(0x7d),
  mul64: (b) => b.push(0x7e),
  and64: (b) => b.push(0x83),
  or64: (b) => b.push(0x84),
  xor64: (b) => b.push(0x85),
  shl64: (b) => b.push(0x86),
  shr64_u: (b) => b.push(0x88),
  rotl64: (b) => b.push(0x89),
  wrap32: (b) => b.push(0xa7),
  ext64u: (b) => b.push(0xad),
  mcopy: (b) => b.push(0xfc, 0x0a, 0x00, 0x00),
  mfill: (b) => b.push(0xfc, 0x0b, 0x00),
  v128_load: (b, off = 0) => { b.push(0xfd, 0x00, 0x00); uleb(b, off); },
  i8x16_splat: (b) => b.push(0xfd, 0x0f),
  i8x16_eq: (b) => b.push(0xfd, 0x23),
  v128_and: (b) => b.push(0xfd, 0x4e),
  v128_or: (b) => b.push(0xfd, 0x50),
  i8x16_bitmask: (b) => b.push(0xfd, 0x64),
};

function encodeFunc(locals, body) {
  const f = [];
  const groups = [];
  for (const t of locals) {
    if (groups.length && groups[groups.length - 1][1] === t) groups[groups.length - 1][0]++;
    else groups.push([1, t]);
  }
  uleb(f, groups.length);
  for (const [cnt, t] of groups) { uleb(f, cnt); f.push(t); }
  for (let i = 0; i < body.length; i++) f.push(body[i]);
  f.push(0x0b);
  const out = [];
  uleb(out, f.length);
  for (let i = 0; i < f.length; i++) out.push(f[i]);
  return out;
}

function buildWasmBytes() {
  const F_FLUSH = 0;
  const F_MEMEQ = 1;
  const F_FLUSH_IF = 2;
  const F_WU32 = 3;
  const F_WCOPY = 4;
  const F_WLINE = 5;
  const F_SKIPWS = 6;
  const F_SCAN = 7;
  const F_INTERN = 8;
  const F_EMIT = 9;
  const F_MYERS = 10;
  const F_INTERN_A = 11;
  const F_INTERN_B = 12;
  const F_LIS_KADANE = 13;
  const F_SOLVE_GAPS = 14;
  const F_EMIT_PATCH = 15;
  const F_PROC = 16;

  const types = [
    [[I32, I32], []],                       // 0
    [[I32, I32, I32], [I32]],               // 1
    [[I32], []],                            // 2
    [[I32, I32], [I32]],                    // 3
    [[I32, I32, I32, I32], [I32]],          // 4
    [[I32, I32, I32], []],                  // 5
  ];
  const funcTypeIdx = [
    1, // 1: memEq
    2, // 2: flushIfNeeded
    2, // 3: writeU32
    0, // 4: writeCopy
    5, // 5: writeLine (slow-path / flush handler)
    3, // 6: skipWs
    4, // 7: scanJsonStringLines (64B SIMD128 i64-bitmask-drain!)
    4, // 8: internLine
    0, // 9: emitChange
    4, // 10: myersGap
    3, // 11: internA (INLINED hash + HT probe — zero F_INTERN call overhead!)
    1, // 12: internB (64B/16B SIMD128 Span-Sync!)
    3, // 13: runLisKadane
    1, // 14: solveGaps
    5, // 15: emitPatch (inlined writeLine fast path!)
    1, // 16: processCase
  ];

  const LIT_BASE = 0x0100;
  const LIT_HEADER = 'makefun-diff/1 old=';
  const LIT_NEW = ' new=';
  const LIT_HUNKS = ' hunks=';
  const LIT_DEL = ' deleted=';
  const LIT_INS = ' inserted=';
  const LIT_NL = '\\n';
  const LIT_BARE = '\\n%\\n';
  const LIT_AT = '@ ';
  const dataStr = LIT_HEADER + LIT_NEW + LIT_HUNKS + LIT_DEL + LIT_INS + LIT_NL + LIT_BARE + LIT_AT;
  const OFF_HEADER = LIT_BASE;
  const OFF_NEW = OFF_HEADER + LIT_HEADER.length;
  const OFF_HUNKS = OFF_NEW + LIT_NEW.length;
  const OFF_DEL = OFF_HUNKS + LIT_HUNKS.length;
  const OFF_INS = OFF_DEL + LIT_DEL.length;
  const OFF_NL = OFF_INS + LIT_INS.length;
  const OFF_BARE = OFF_NL + LIT_NL.length;
  const OFF_AT = OFF_BARE + LIT_BARE.length;

  const funcs = [];

  // 1: memEq128(p1=0, p2=1, len=2) -> i32
  {
    const b = [];
    OP.get(b, 2); OP.i32(b, 16); OP.ge_u(b);
    OP.if_(b);
    OP.get(b, 0); OP.get(b, 2); OP.add(b); OP.i32(b, 16); OP.sub(b); OP.v128_load(b);
    OP.get(b, 1); OP.get(b, 2); OP.add(b); OP.i32(b, 16); OP.sub(b); OP.v128_load(b);
    OP.i8x16_eq(b); OP.i8x16_bitmask(b); OP.i32(b, 0xffff); OP.ne(b);
    OP.if_(b); OP.i32(b, 0); OP.ret(b); OP.end(b);
    OP.get(b, 2); OP.i32(b, 16); OP.sub(b); OP.set(b, 2);
    OP.block(b); OP.loop(b);
    OP.get(b, 2); OP.i32(b, 16); OP.lt_u(b); OP.br_if(b, 1);
    OP.get(b, 0); OP.v128_load(b); OP.get(b, 1); OP.v128_load(b);
    OP.i8x16_eq(b); OP.i8x16_bitmask(b); OP.i32(b, 0xffff); OP.ne(b);
    OP.if_(b); OP.i32(b, 0); OP.ret(b); OP.end(b);
    OP.get(b, 0); OP.i32(b, 16); OP.add(b); OP.set(b, 0);
    OP.get(b, 1); OP.i32(b, 16); OP.add(b); OP.set(b, 1);
    OP.get(b, 2); OP.i32(b, 16); OP.sub(b); OP.set(b, 2);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 2);
    OP.if_(b);
    OP.get(b, 0); OP.v128_load(b); OP.get(b, 1); OP.v128_load(b);
    OP.i8x16_eq(b); OP.i8x16_bitmask(b); OP.i32(b, 0xffff); OP.ne(b);
    OP.if_(b); OP.i32(b, 0); OP.ret(b); OP.end(b);
    OP.end(b);
    OP.i32(b, 1); OP.ret(b);
    OP.end(b);

    OP.get(b, 2); OP.i32(b, 8); OP.ge_u(b);
    OP.if_(b);
    OP.get(b, 0); OP.ld64(b, 0, 0); OP.get(b, 1); OP.ld64(b, 0, 0); OP.ne64(b);
    OP.if_(b); OP.i32(b, 0); OP.ret(b); OP.end(b);
    OP.get(b, 0); OP.get(b, 2); OP.add(b); OP.i32(b, 8); OP.sub(b); OP.ld64(b, 0, 0);
    OP.get(b, 1); OP.get(b, 2); OP.add(b); OP.i32(b, 8); OP.sub(b); OP.ld64(b, 0, 0); OP.ne64(b);
    OP.if_(b); OP.i32(b, 0); OP.ret(b); OP.end(b);
    OP.i32(b, 1); OP.ret(b);
    OP.end(b);
    OP.get(b, 2); OP.i32(b, 4); OP.ge_u(b);
    OP.if_(b);
    OP.get(b, 0); OP.ld32(b, 0, 0); OP.get(b, 1); OP.ld32(b, 0, 0); OP.ne(b);
    OP.if_(b); OP.i32(b, 0); OP.ret(b); OP.end(b);
    OP.get(b, 0); OP.get(b, 2); OP.add(b); OP.i32(b, 4); OP.sub(b); OP.ld32(b, 0, 0);
    OP.get(b, 1); OP.get(b, 2); OP.add(b); OP.i32(b, 4); OP.sub(b); OP.ld32(b, 0, 0); OP.ne(b);
    OP.if_(b); OP.i32(b, 0); OP.ret(b); OP.end(b);
    OP.i32(b, 1); OP.ret(b);
    OP.end(b);
    OP.block(b); OP.loop(b);
    OP.get(b, 2); OP.eqz(b); OP.br_if(b, 1);
    OP.get(b, 0); OP.ld8u(b); OP.get(b, 1); OP.ld8u(b); OP.ne(b);
    OP.if_(b); OP.i32(b, 0); OP.ret(b); OP.end(b);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.set(b, 0);
    OP.get(b, 1); OP.i32(b, 1); OP.add(b); OP.set(b, 1);
    OP.get(b, 2); OP.i32(b, 1); OP.sub(b); OP.set(b, 2);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.i32(b, 1);
    funcs.push(encodeFunc([], b));
  }

  // 2: flushIfNeeded(need=0) -> void
  {
    const b = [];
    OP.i32(b, REG_OUT_POS); OP.ld32(b); OP.tee(b, 1);
    OP.get(b, 0); OP.add(b);
    OP.i32(b, OUT_BASE + OUT_CAP - 64); OP.gt_u(b);
    OP.if_(b);
    OP.i32(b, OUT_BASE);
    OP.get(b, 1); OP.i32(b, OUT_BASE); OP.sub(b);
    OP.call(b, F_FLUSH);
    OP.i32(b, REG_OUT_POS); OP.i32(b, OUT_BASE); OP.st32(b);
    OP.end(b);
    funcs.push(encodeFunc([I32], b));
  }

  // 3: writeU32(val=0) -> void
  {
    const b = [];
    OP.i32(b, REG_OUT_POS); OP.ld32(b); OP.set(b, 2);
    OP.get(b, 0); OP.i32(b, 10); OP.lt_u(b);
    OP.if_(b);
    OP.get(b, 2); OP.i32(b, 48); OP.get(b, 0); OP.add(b); OP.st8(b);
    OP.i32(b, REG_OUT_POS); OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.st32(b);
    OP.ret(b);
    OP.end(b);
    OP.i32(b, 0); OP.set(b, 1);
    OP.block(b); OP.loop(b);
    OP.get(b, 0); OP.eqz(b); OP.br_if(b, 1);
    OP.i32(b, REG_TMP_DIG); OP.get(b, 1); OP.add(b);
    OP.i32(b, 48); OP.get(b, 0); OP.i32(b, 10); OP.rem_u(b); OP.add(b); OP.st8(b);
    OP.get(b, 0); OP.i32(b, 10); OP.div_u(b); OP.set(b, 0);
    OP.get(b, 1); OP.i32(b, 1); OP.add(b); OP.set(b, 1);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.block(b); OP.loop(b);
    OP.get(b, 1); OP.eqz(b); OP.br_if(b, 1);
    OP.get(b, 1); OP.i32(b, 1); OP.sub(b); OP.set(b, 1);
    OP.get(b, 2); OP.i32(b, REG_TMP_DIG); OP.get(b, 1); OP.add(b); OP.ld8u(b); OP.st8(b);
    OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.set(b, 2);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.i32(b, REG_OUT_POS); OP.get(b, 2); OP.st32(b);
    funcs.push(encodeFunc([I32, I32], b));
  }

  // 4: writeCopy(src=0, len=1) -> void
  {
    const b = [];
    OP.i32(b, REG_OUT_POS); OP.ld32(b); OP.tee(b, 2);
    OP.get(b, 0); OP.get(b, 1); OP.mcopy(b);
    OP.i32(b, REG_OUT_POS); OP.get(b, 2); OP.get(b, 1); OP.add(b); OP.st32(b);
    funcs.push(encodeFunc([I32], b));
  }

  // 5: writeLine(op=0, ptr=1, len=2) -> void (used only on rare buffer overflow / huge line!)
  {
    const b = [];
    OP.i32(b, REG_OUT_POS); OP.ld32(b); OP.tee(b, 3);
    OP.get(b, 2); OP.add(b); OP.i32(b, OUT_BASE + OUT_CAP - 16); OP.gt_u(b);
    OP.if_(b);
    OP.i32(b, OUT_BASE); OP.get(b, 3); OP.i32(b, OUT_BASE); OP.sub(b); OP.call(b, F_FLUSH);
    OP.i32(b, OUT_BASE); OP.set(b, 3);
    OP.get(b, 2); OP.i32(b, OUT_CAP - 16); OP.gt_u(b);
    OP.if_(b);
    OP.i32(b, OUT_BASE); OP.get(b, 0); OP.st8(b);
    OP.i32(b, OUT_BASE); OP.i32(b, 1); OP.call(b, F_FLUSH);
    OP.get(b, 1); OP.get(b, 2); OP.call(b, F_FLUSH);
    OP.get(b, 2); OP.i32(b, 2); OP.lt_u(b);
    OP.if_(b); OP.i32(b, OFF_BARE); OP.i32(b, 5); OP.call(b, F_FLUSH);
    OP.else_(b);
    OP.get(b, 1); OP.get(b, 2); OP.add(b); OP.i32(b, 2); OP.sub(b); OP.ld16u(b); OP.i32(b, 0x6e5c); OP.ne(b);
    OP.if_(b); OP.i32(b, OFF_BARE); OP.i32(b, 5); OP.call(b, F_FLUSH); OP.end(b);
    OP.end(b);
    OP.i32(b, REG_OUT_POS); OP.i32(b, OUT_BASE); OP.st32(b);
    OP.ret(b);
    OP.end(b);
    OP.end(b);

    OP.get(b, 3); OP.get(b, 0); OP.st8(b);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.tee(b, 3);
    OP.get(b, 1); OP.get(b, 2); OP.mcopy(b);
    OP.get(b, 3); OP.get(b, 2); OP.add(b); OP.set(b, 3);
    OP.get(b, 2); OP.i32(b, 2); OP.lt_u(b);
    OP.if_(b);
    OP.get(b, 3); OP.i32(b, OFF_BARE); OP.i32(b, 5); OP.mcopy(b);
    OP.get(b, 3); OP.i32(b, 5); OP.add(b); OP.set(b, 3);
    OP.else_(b);
    OP.get(b, 1); OP.get(b, 2); OP.add(b); OP.i32(b, 2); OP.sub(b); OP.ld16u(b); OP.i32(b, 0x6e5c); OP.ne(b);
    OP.if_(b);
    OP.get(b, 3); OP.i32(b, OFF_BARE); OP.i32(b, 5); OP.mcopy(b);
    OP.get(b, 3); OP.i32(b, 5); OP.add(b); OP.set(b, 3);
    OP.end(b);
    OP.end(b);
    OP.i32(b, REG_OUT_POS); OP.get(b, 3); OP.st32(b);
    funcs.push(encodeFunc([I32], b));
  }

  // 6: skipWs(p=0, end=1) -> i32
  {
    const b = [];
    OP.block(b); OP.loop(b);
    OP.get(b, 0); OP.get(b, 1); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 0); OP.ld8u(b); OP.tee(b, 2);
    OP.i32(b, 32); OP.eq(b);
    OP.get(b, 2); OP.i32(b, 10); OP.eq(b); OP.or(b);
    OP.get(b, 2); OP.i32(b, 13); OP.eq(b); OP.or(b);
    OP.get(b, 2); OP.i32(b, 9); OP.eq(b); OP.or(b);
    OP.eqz(b); OP.br_if(b, 1);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.set(b, 0);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 0);
    funcs.push(encodeFunc([I32], b));
  }

  // 7: scanJsonStringLines(p=0, end=1, offBase=2, outCntAddr=3) -> i32
  // 64B SIMD128 with i64-bitmask-drain + 16B tail + scalar tail!
  // Locals:
  //   i32: 4=offPtr, 5=lineStart, 6=mS/tmp, 7=bsPos, 8=ch, 9=bit, 10=maxOffPtr
  //   i64: 11=mask64
  //   v128: 12=vBS, 13=vQ, 14=v0, 15=v1, 16=v2, 17=v3, 18=s0, 19=s1, 20=s2, 21=s3
  {
    const b = [];
    OP.get(b, 2); OP.get(b, 0); OP.st32(b);
    OP.get(b, 2); OP.set(b, 4);
    OP.get(b, 2); OP.i32(b, MAX_LINES * 4); OP.add(b); OP.set(b, 10);
    OP.get(b, 0); OP.set(b, 5);
    OP.i32(b, 0x5c); OP.i8x16_splat(b); OP.set(b, 12);
    OP.i32(b, 0x22); OP.i8x16_splat(b); OP.set(b, 13);

    // 64-byte SIMD128 main loop!
    OP.block(b); OP.loop(b);
    OP.get(b, 0); OP.i32(b, 64); OP.add(b); OP.get(b, 1); OP.gt_u(b); OP.br_if(b, 1);
    OP.get(b, 0); OP.v128_load(b, 0); OP.tee(b, 14); OP.get(b, 12); OP.i8x16_eq(b); OP.set(b, 18);
    OP.get(b, 0); OP.v128_load(b, 16); OP.tee(b, 15); OP.get(b, 12); OP.i8x16_eq(b); OP.set(b, 19);
    OP.get(b, 0); OP.v128_load(b, 32); OP.tee(b, 16); OP.get(b, 12); OP.i8x16_eq(b); OP.set(b, 20);
    OP.get(b, 0); OP.v128_load(b, 48); OP.tee(b, 17); OP.get(b, 12); OP.i8x16_eq(b); OP.set(b, 21);

    // Check quotes across all 64B using v128.or!
    OP.get(b, 14); OP.get(b, 13); OP.i8x16_eq(b);
    OP.get(b, 15); OP.get(b, 13); OP.i8x16_eq(b); OP.v128_or(b);
    OP.get(b, 16); OP.get(b, 13); OP.i8x16_eq(b); OP.v128_or(b);
    OP.get(b, 17); OP.get(b, 13); OP.i8x16_eq(b); OP.v128_or(b);
    OP.i8x16_bitmask(b); OP.br_if(b, 1); // quote found -> exit to scalar tail!

    // Check if any backslash in all 64B!
    OP.get(b, 18); OP.get(b, 19); OP.v128_or(b);
    OP.get(b, 20); OP.v128_or(b);
    OP.get(b, 21); OP.v128_or(b);
    OP.i8x16_bitmask(b); OP.eqz(b);
    OP.if_(b);
    OP.get(b, 0); OP.i32(b, 64); OP.add(b); OP.set(b, 0);
    OP.br(b, 1);
    OP.end(b);

    // Pack 4x16-bit backslash masks into i64 mask64 (local 11)!
    OP.get(b, 18); OP.i8x16_bitmask(b); OP.ext64u(b);
    OP.get(b, 19); OP.i8x16_bitmask(b); OP.ext64u(b); OP.i64(b, 16n); OP.shl64(b); OP.or64(b);
    OP.get(b, 20); OP.i8x16_bitmask(b); OP.ext64u(b); OP.i64(b, 32n); OP.shl64(b); OP.or64(b);
    OP.get(b, 21); OP.i8x16_bitmask(b); OP.ext64u(b); OP.i64(b, 48n); OP.shl64(b); OP.or64(b);
    OP.set(b, 11);

    // Drain all backslashes in mask64!
    OP.block(b); OP.loop(b);
    OP.get(b, 11); OP.ctz64(b); OP.wrap32(b); OP.tee(b, 9);
    OP.get(b, 0); OP.add(b); OP.tee(b, 7);
    OP.i32(b, 1); OP.add(b); OP.tee(b, 8);
    OP.get(b, 1); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    OP.get(b, 8); OP.ld8u(b); OP.tee(b, 8);
    OP.i32(b, 0x6e); OP.eq(b);
    OP.if_(b);
    OP.get(b, 4); OP.get(b, 10); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
    OP.get(b, 4); OP.i32(b, 4); OP.add(b); OP.tee(b, 4);
    OP.get(b, 7); OP.i32(b, 2); OP.add(b); OP.tee(b, 5);
    OP.st32(b);
    OP.else_(b);
    OP.get(b, 8); OP.i32(b, 0x72); OP.ne(b);
    OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
    OP.end(b);
    // If bit == 63, escaped char was at p+64 -> advance p = bsPos + 2 and continue 64B loop!
    OP.get(b, 9); OP.i32(b, 63); OP.eq(b);
    OP.if_(b); OP.get(b, 7); OP.i32(b, 2); OP.add(b); OP.set(b, 0); OP.br(b, 3); OP.end(b);
    // Clear lowest set bit (since data[bsPos+1] is 'n' or 'r', bit+1 is guaranteed 0 in mask64!)
    OP.get(b, 11); OP.get(b, 11); OP.i64(b, 1n); OP.sub64(b); OP.and64(b); OP.tee(b, 11);
    OP.eqz64(b); OP.eqz(b); OP.br_if(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 0); OP.i32(b, 64); OP.add(b); OP.set(b, 0);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    // Scalar tail (handles final <64B and closing '"')
    OP.block(b); OP.loop(b);
    OP.get(b, 0); OP.get(b, 1); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 0); OP.ld8u(b); OP.tee(b, 8);
    OP.i32(b, 0x22); OP.eq(b);
    OP.if_(b);
    OP.get(b, 0); OP.get(b, 5); OP.gt_u(b);
    OP.if_(b);
    OP.get(b, 4); OP.get(b, 10); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
    OP.get(b, 4); OP.i32(b, 4); OP.add(b); OP.tee(b, 4);
    OP.get(b, 0); OP.st32(b);
    OP.end(b);
    OP.get(b, 3); OP.get(b, 4); OP.get(b, 2); OP.sub(b); OP.i32(b, 2); OP.shr_u(b); OP.st32(b);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.ret(b);
    OP.end(b);
    OP.get(b, 8); OP.i32(b, 0x5c); OP.eq(b);
    OP.if_(b);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.get(b, 1); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.ld8u(b); OP.tee(b, 8);
    OP.i32(b, 0x6e); OP.eq(b);
    OP.if_(b);
    OP.get(b, 4); OP.get(b, 10); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
    OP.get(b, 4); OP.i32(b, 4); OP.add(b); OP.tee(b, 4);
    OP.get(b, 0); OP.i32(b, 2); OP.add(b); OP.tee(b, 5); OP.set(b, 0);
    OP.get(b, 5); OP.st32(b);
    OP.br(b, 2);
    OP.end(b);
    OP.get(b, 8); OP.i32(b, 0x72); OP.eq(b);
    OP.if_(b); OP.get(b, 0); OP.i32(b, 2); OP.add(b); OP.set(b, 0); OP.br(b, 2); OP.end(b);
    OP.i32(b, -2); OP.ret(b);
    OP.end(b);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.set(b, 0);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.i32(b, -1);
    funcs.push(encodeFunc([I32, I32, I32, I32, I32, I32, I32, I64, V128, V128, V128, V128, V128, V128, V128, V128, V128, V128], b));
  }

  // Helper to emit O(1) 64-bit hash of (offLoc, lenLoc) -> hash64Loc using scratch locals (s1, s2)
  const emitHash64 = (b, offL, lenL, hL, s1, s2) => {
    OP.get(b, lenL); OP.ext64u(b); OP.i64(b, 0x9e3779b97f4a7c15n); OP.mul64(b); OP.set(b, hL);
    OP.get(b, lenL); OP.i32(b, 8); OP.ge_u(b);
    OP.if_(b);
    OP.get(b, hL); OP.get(b, offL); OP.ld64(b, 0, 0); OP.xor64(b);
    OP.i64(b, 0xbf58476d1ce4e5b9n); OP.mul64(b); OP.set(b, hL);
    OP.get(b, hL); OP.get(b, offL); OP.get(b, lenL); OP.add(b); OP.i32(b, 8); OP.sub(b); OP.ld64(b, 0, 0); OP.xor64(b);
    OP.i64(b, 0x94d049bb133111ebn); OP.mul64(b); OP.set(b, hL);
    OP.get(b, lenL); OP.i32(b, 16); OP.ge_u(b);
    OP.if_(b);
    OP.get(b, hL); OP.get(b, offL); OP.get(b, lenL); OP.i32(b, 1); OP.shr_u(b); OP.add(b); OP.i32(b, 4); OP.sub(b); OP.ld64(b, 0, 0); OP.xor64(b);
    OP.i64(b, 0x9e3779b97f4a7c15n); OP.mul64(b); OP.i64(b, 27n); OP.rotl64(b); OP.set(b, hL);
    OP.end(b);
    OP.else_(b);
    OP.get(b, lenL); OP.i32(b, 4); OP.ge_u(b);
    OP.if_(b);
    OP.get(b, hL); OP.get(b, offL); OP.ld32(b, 0, 0); OP.ext64u(b); OP.xor64(b);
    OP.i64(b, 0xbf58476d1ce4e5b9n); OP.mul64(b); OP.set(b, hL);
    OP.get(b, hL); OP.get(b, offL); OP.get(b, lenL); OP.add(b); OP.i32(b, 4); OP.sub(b); OP.ld32(b, 0, 0); OP.ext64u(b); OP.xor64(b);
    OP.i64(b, 0x94d049bb133111ebn); OP.mul64(b); OP.set(b, hL);
    OP.else_(b);
    OP.get(b, offL); OP.set(b, s1); OP.get(b, lenL); OP.set(b, s2);
    OP.block(b); OP.loop(b);
    OP.get(b, s2); OP.eqz(b); OP.br_if(b, 1);
    OP.get(b, hL); OP.get(b, s1); OP.ld8u(b); OP.ext64u(b); OP.xor64(b);
    OP.i64(b, 0x100000001b3n); OP.mul64(b); OP.set(b, hL);
    OP.get(b, s1); OP.i32(b, 1); OP.add(b); OP.set(b, s1);
    OP.get(b, s2); OP.i32(b, 1); OP.sub(b); OP.set(b, s2);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.end(b);
    OP.end(b);
    OP.get(b, hL); OP.get(b, hL); OP.i64(b, 31n); OP.shr64_u(b); OP.xor64(b);
    OP.i64(b, 0xff51afd7ed558ccdn); OP.mul64(b); OP.set(b, hL);
    OP.get(b, hL); OP.get(b, hL); OP.i64(b, 33n); OP.shr64_u(b); OP.xor64(b); OP.set(b, hL);
  };

  // 8: internLine(off=0, len=1, isB=2, idxPos=3) -> i32 (used by internB on lockstep miss!)
  {
    const b = [];
    OP.get(b, 1); OP.i32(b, 65530); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    emitHash64(b, 0, 1, 4, 11, 12);

    OP.get(b, 4); OP.wrap32(b); OP.i32(b, 0xffff); OP.and(b); OP.set(b, 5);
    OP.i32(b, REG_GEN); OP.ld32(b); OP.tee(b, 13); OP.i32(b, 8); OP.shl(b);
    OP.get(b, 4); OP.i64(b, 16n); OP.shr64_u(b); OP.wrap32(b); OP.i32(b, 0xff); OP.and(b);
    OP.or(b); OP.set(b, 6);

    OP.block(b); OP.loop(b);
    OP.i32(b, HT_BASE); OP.get(b, 5); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 7);
    OP.ld32(b); OP.tee(b, 8);
    OP.i32(b, 24); OP.shr_u(b); OP.get(b, 13); OP.ne(b);
    OP.if_(b);
    OP.i32(b, REG_NEXT_ID); OP.ld32(b); OP.tee(b, 9);
    OP.i32(b, MAX_IDS); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    OP.i32(b, REG_NEXT_ID); OP.get(b, 9); OP.i32(b, 1); OP.add(b); OP.st32(b);
    OP.get(b, 7); OP.get(b, 6); OP.i32(b, 16); OP.shl(b); OP.get(b, 9); OP.or(b); OP.st32(b);
    OP.i32(b, ID_META); OP.get(b, 9); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 10);
    OP.get(b, 0);
    OP.get(b, 2); OP.if_(b, I32); OP.i32(b, 0x10000000); OP.else_(b); OP.i32(b, 0x01000000); OP.end(b);
    OP.or(b); OP.st32(b, 0);
    OP.get(b, 10); OP.get(b, 1); OP.st16(b, 4);
    OP.get(b, 10); OP.get(b, 3); OP.st16(b, 6);
    OP.get(b, 9); OP.ret(b);
    OP.end(b);

    OP.get(b, 8); OP.i32(b, 16); OP.shr_u(b); OP.get(b, 6); OP.eq(b);
    OP.if_(b);
    OP.get(b, 8); OP.i32(b, 0xffff); OP.and(b); OP.set(b, 9);
    OP.i32(b, ID_META); OP.get(b, 9); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 10);
    OP.ld16u(b, 4); OP.get(b, 1); OP.eq(b);
    OP.if_(b);
    OP.get(b, 10); OP.ld32(b, 0); OP.i32(b, 0x00ffffff); OP.and(b);
    OP.get(b, 0); OP.get(b, 1); OP.call(b, F_MEMEQ);
    OP.if_(b);
    OP.get(b, 10); OP.ld8u(b, 3); OP.set(b, 11);
    OP.get(b, 2);
    OP.if_(b);
    OP.get(b, 11); OP.i32(b, 0x01); OP.eq(b);
    OP.if_(b);
    OP.i32(b, REG_PRED_A); OP.get(b, 10); OP.ld16u(b, 6); OP.i32(b, 1); OP.add(b); OP.st32(b);
    OP.end(b);
    OP.get(b, 10); OP.get(b, 3); OP.st16(b, 6);
    OP.get(b, 11); OP.i32(b, 0x20); OP.lt_u(b);
    OP.if_(b); OP.get(b, 10); OP.get(b, 11); OP.i32(b, 0x10); OP.add(b); OP.st8(b, 3); OP.end(b);
    OP.else_(b);
    OP.get(b, 11); OP.i32(b, 0x0f); OP.and(b); OP.i32(b, 2); OP.lt_u(b);
    OP.if_(b); OP.get(b, 10); OP.get(b, 11); OP.i32(b, 1); OP.add(b); OP.st8(b, 3); OP.end(b);
    OP.end(b);
    OP.get(b, 9); OP.ret(b);
    OP.end(b);
    OP.end(b);
    OP.end(b);

    OP.get(b, 5); OP.i32(b, 1); OP.add(b); OP.i32(b, 0xffff); OP.and(b); OP.set(b, 5);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.i32(b, -1);
    funcs.push(encodeFunc([I64, I32, I32, I32, I32, I32, I32, I32, I32, I32], b));
  }

  // 9: emitChange(dels=0, ins=1) -> void
  {
    const b = [];
    OP.get(b, 0); OP.get(b, 1); OP.or(b); OP.eqz(b);
    OP.if_(b); OP.ret(b); OP.end(b);
    OP.i32(b, REG_CUR_O); OP.ld32(b); OP.set(b, 4);
    OP.i32(b, REG_CUR_P); OP.ld32(b); OP.set(b, 5);
    OP.i32(b, REG_CHG_CNT); OP.ld32(b); OP.tee(b, 2);
    OP.if_(b);
    OP.i32(b, CHG_BASE); OP.get(b, 2); OP.i32(b, 1); OP.sub(b); OP.i32(b, 4); OP.shl(b); OP.add(b); OP.tee(b, 3);
    OP.ld32(b, 0); OP.get(b, 3); OP.ld32(b, 8); OP.add(b); OP.get(b, 4); OP.eq(b);
    OP.get(b, 3); OP.ld32(b, 4); OP.get(b, 3); OP.ld32(b, 12); OP.add(b); OP.get(b, 5); OP.eq(b);
    OP.and(b);
    OP.if_(b);
    OP.get(b, 3); OP.get(b, 3); OP.ld32(b, 8); OP.get(b, 0); OP.add(b); OP.st32(b, 8);
    OP.get(b, 3); OP.get(b, 3); OP.ld32(b, 12); OP.get(b, 1); OP.add(b); OP.st32(b, 12);
    OP.i32(b, REG_CUR_O); OP.get(b, 4); OP.get(b, 0); OP.add(b); OP.st32(b);
    OP.i32(b, REG_CUR_P); OP.get(b, 5); OP.get(b, 1); OP.add(b); OP.st32(b);
    OP.i32(b, REG_TOT_DEL); OP.i32(b, REG_TOT_DEL); OP.ld32(b); OP.get(b, 0); OP.add(b); OP.st32(b);
    OP.i32(b, REG_TOT_INS); OP.i32(b, REG_TOT_INS); OP.ld32(b); OP.get(b, 1); OP.add(b); OP.st32(b);
    OP.ret(b);
    OP.end(b);
    OP.end(b);
    OP.get(b, 2); OP.i32(b, MAX_CHANGES); OP.ge_u(b);
    OP.if_(b); OP.i32(b, REG_ERR); OP.i32(b, 1); OP.st32(b); OP.ret(b); OP.end(b);
    OP.i32(b, CHG_BASE); OP.get(b, 2); OP.i32(b, 4); OP.shl(b); OP.add(b); OP.tee(b, 3);
    OP.get(b, 4); OP.st32(b, 0);
    OP.get(b, 3); OP.get(b, 5); OP.st32(b, 4);
    OP.get(b, 3); OP.get(b, 0); OP.st32(b, 8);
    OP.get(b, 3); OP.get(b, 1); OP.st32(b, 12);
    OP.i32(b, REG_CHG_CNT); OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.st32(b);
    OP.i32(b, REG_CUR_O); OP.get(b, 4); OP.get(b, 0); OP.add(b); OP.st32(b);
    OP.i32(b, REG_CUR_P); OP.get(b, 5); OP.get(b, 1); OP.add(b); OP.st32(b);
    OP.i32(b, REG_TOT_DEL); OP.i32(b, REG_TOT_DEL); OP.ld32(b); OP.get(b, 0); OP.add(b); OP.st32(b);
    OP.i32(b, REG_TOT_INS); OP.i32(b, REG_TOT_INS); OP.ld32(b); OP.get(b, 1); OP.add(b); OP.st32(b);
    funcs.push(encodeFunc([I32, I32, I32, I32], b));
  }

  // 10: myersGap(a0=0, a1=1, b0=2, b1=3) -> i32
  {
    const b = [];
    OP.i32(b, 0); OP.set(b, 5);
    OP.block(b); OP.loop(b);
    OP.get(b, 0); OP.get(b, 1); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ID_META);
    OP.i32(b, ARR_A); OP.get(b, 0); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, 3); OP.shl(b); OP.add(b); OP.ld8u(b, 3); OP.i32(b, 16); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.set(b, 0);
    OP.get(b, 5); OP.i32(b, 1); OP.add(b); OP.set(b, 5);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 6);
    OP.block(b); OP.loop(b);
    OP.get(b, 2); OP.get(b, 3); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ID_META);
    OP.i32(b, ARR_B); OP.get(b, 2); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, 3); OP.shl(b); OP.add(b); OP.ld8u(b, 3); OP.i32(b, 15); OP.and(b); OP.br_if(b, 1);
    OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.set(b, 2);
    OP.get(b, 6); OP.i32(b, 1); OP.add(b); OP.set(b, 6);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 5); OP.get(b, 6); OP.call(b, F_EMIT);

    OP.i32(b, 0); OP.set(b, 7);
    OP.block(b); OP.loop(b);
    OP.get(b, 1); OP.get(b, 0); OP.le_u(b); OP.br_if(b, 1);
    OP.i32(b, ID_META);
    OP.i32(b, ARR_A); OP.get(b, 1); OP.i32(b, 1); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, 3); OP.shl(b); OP.add(b); OP.ld8u(b, 3); OP.i32(b, 16); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 1); OP.i32(b, 1); OP.sub(b); OP.set(b, 1);
    OP.get(b, 7); OP.i32(b, 1); OP.add(b); OP.set(b, 7);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 8);
    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.get(b, 2); OP.le_u(b); OP.br_if(b, 1);
    OP.i32(b, ID_META);
    OP.i32(b, ARR_B); OP.get(b, 3); OP.i32(b, 1); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, 3); OP.shl(b); OP.add(b); OP.ld8u(b, 3); OP.i32(b, 15); OP.and(b); OP.br_if(b, 1);
    OP.get(b, 3); OP.i32(b, 1); OP.sub(b); OP.set(b, 3);
    OP.get(b, 8); OP.i32(b, 1); OP.add(b); OP.set(b, 8);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 4);
    OP.block(b); OP.loop(b);
    OP.get(b, 0); OP.get(b, 1); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 2); OP.get(b, 3); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ARR_A); OP.get(b, 0); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, ARR_B); OP.get(b, 2); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.set(b, 0);
    OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.set(b, 2);
    OP.get(b, 4); OP.i32(b, 1); OP.add(b); OP.set(b, 4);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 4);
    OP.if_(b);
    OP.i32(b, REG_CUR_O); OP.i32(b, REG_CUR_O); OP.ld32(b); OP.get(b, 4); OP.add(b); OP.st32(b);
    OP.i32(b, REG_CUR_P); OP.i32(b, REG_CUR_P); OP.ld32(b); OP.get(b, 4); OP.add(b); OP.st32(b);
    OP.end(b);

    OP.get(b, 1); OP.get(b, 0); OP.sub(b); OP.set(b, 9);
    OP.get(b, 3); OP.get(b, 2); OP.sub(b); OP.set(b, 10);
    OP.get(b, 9); OP.eqz(b);
    OP.if_(b); OP.i32(b, 0); OP.get(b, 10); OP.call(b, F_EMIT);
    OP.else_(b);
    OP.get(b, 10); OP.eqz(b);
    OP.if_(b); OP.get(b, 9); OP.i32(b, 0); OP.call(b, F_EMIT);
    OP.else_(b);
    OP.get(b, 9); OP.i32(b, 1); OP.eq(b);
    OP.get(b, 10); OP.i32(b, 1); OP.eq(b); OP.and(b);
    OP.if_(b); OP.i32(b, 1); OP.i32(b, 1); OP.call(b, F_EMIT);
    OP.else_(b);

    OP.get(b, 9); OP.get(b, 10); OP.add(b); OP.tee(b, 11);
    OP.i32(b, MYERS_MAX_D); OP.gt_u(b);
    OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);

    OP.get(b, 11); OP.i32(b, 1); OP.add(b); OP.set(b, 12);
    OP.i32(b, MYERS_V); OP.get(b, 12); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 29);
    OP.i32(b, -1); OP.st32(b, 0);
    OP.get(b, 29); OP.i32(b, 4); OP.sub(b); OP.i32(b, -2); OP.st32(b, 0);
    OP.get(b, 29); OP.i32(b, -2); OP.st32(b, 4);
    OP.i32(b, MYERS_H); OP.get(b, 12); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.i32(b, 0); OP.st32(b);
    OP.i32(b, REG_NODE_LEN); OP.i32(b, 1); OP.st32(b);
    OP.i32(b, 0); OP.set(b, 26);

    const emitPushNode = (prevLoc, kindVal, cntCode, outLoc) => {
      OP.i32(b, REG_NODE_LEN); OP.ld32(b); OP.tee(b, 27);
      OP.i32(b, MYERS_MAX_NODES); OP.ge_u(b);
      OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
      OP.i32(b, REG_NODE_LEN); OP.get(b, 27); OP.i32(b, 1); OP.add(b); OP.st32(b);
      OP.get(b, prevLoc);
      OP.if_(b);
      OP.i32(b, MYERS_NODES); OP.get(b, prevLoc); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.ld32(b, 0); OP.tee(b, 28);
      OP.i32(b, 30); OP.shr_u(b); OP.i32(b, kindVal); OP.eq(b);
      OP.if_(b);
      OP.i32(b, MYERS_NODES); OP.get(b, 27); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 29);
      OP.get(b, 28); cntCode(); OP.add(b); OP.st32(b, 0);
      OP.get(b, 29); OP.i32(b, MYERS_NODES); OP.get(b, prevLoc); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.ld32(b, 4); OP.st32(b, 4);
      OP.else_(b);
      OP.i32(b, MYERS_NODES); OP.get(b, 27); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 29);
      OP.i32(b, kindVal << 30); cntCode(); OP.or(b); OP.st32(b, 0);
      OP.get(b, 29); OP.get(b, prevLoc); OP.st32(b, 4);
      OP.end(b);
      OP.else_(b);
      OP.i32(b, MYERS_NODES); OP.get(b, 27); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 29);
      OP.i32(b, kindVal << 30); cntCode(); OP.or(b); OP.st32(b, 0);
      OP.get(b, 29); OP.i32(b, 0); OP.st32(b, 4);
      OP.end(b);
      OP.get(b, 27); OP.set(b, outLoc);
    };

    OP.i32(b, 1); OP.set(b, 13);
    OP.block(b); OP.loop(b);
    OP.get(b, 13); OP.get(b, 11); OP.gt_s(b); OP.br_if(b, 1);
    OP.i32(b, MYERS_V); OP.get(b, 12); OP.get(b, 13); OP.sub(b); OP.i32(b, 1); OP.sub(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.i32(b, -2); OP.st32(b);
    OP.i32(b, MYERS_V); OP.get(b, 12); OP.get(b, 13); OP.add(b); OP.i32(b, 1); OP.add(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.i32(b, -2); OP.st32(b);

    OP.i32(b, 0); OP.get(b, 13); OP.sub(b); OP.set(b, 14);
    OP.block(b); OP.loop(b);
    OP.get(b, 14); OP.get(b, 13); OP.gt_s(b); OP.br_if(b, 1);

    OP.get(b, 12); OP.get(b, 14); OP.add(b); OP.set(b, 15);
    OP.i32(b, MYERS_V); OP.get(b, 15); OP.i32(b, 1); OP.sub(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 29);
    OP.ld32(b); OP.set(b, 16);
    OP.get(b, 29); OP.i32(b, -2); OP.st32(b);
    OP.i32(b, MYERS_H); OP.get(b, 15); OP.i32(b, 1); OP.sub(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.set(b, 17);
    OP.i32(b, MYERS_V); OP.get(b, 15); OP.i32(b, 1); OP.add(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.set(b, 18);
    OP.i32(b, MYERS_H); OP.get(b, 15); OP.i32(b, 1); OP.add(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.set(b, 19);

    OP.get(b, 16); OP.i32(b, -2); OP.ne(b);
    OP.get(b, 16); OP.i32(b, 1); OP.add(b); OP.get(b, 9); OP.lt_s(b); OP.and(b);
    OP.if_(b, I32); OP.get(b, 16); OP.i32(b, 1); OP.add(b);
    OP.else_(b); OP.i32(b, -2); OP.end(b); OP.set(b, 20);

    OP.get(b, 18); OP.i32(b, -2); OP.ne(b);
    OP.get(b, 18); OP.get(b, 14); OP.sub(b); OP.get(b, 10); OP.lt_s(b); OP.and(b);
    OP.if_(b, I32); OP.get(b, 18);
    OP.else_(b); OP.i32(b, -2); OP.end(b); OP.set(b, 21);

    OP.get(b, 20); OP.i32(b, -2); OP.eq(b);
    OP.get(b, 21); OP.i32(b, -2); OP.eq(b); OP.and(b);
    OP.if_(b);
    OP.i32(b, MYERS_V); OP.get(b, 15); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.i32(b, -2); OP.st32(b);
    OP.get(b, 14); OP.i32(b, 2); OP.add(b); OP.set(b, 14);
    OP.br(b, 1);
    OP.end(b);

    OP.get(b, 20); OP.get(b, 21); OP.ge_s(b);
    OP.if_(b); OP.get(b, 20); OP.set(b, 22); emitPushNode(17, 1, () => OP.i32(b, 1), 24);
    OP.else_(b); OP.get(b, 21); OP.set(b, 22); emitPushNode(19, 2, () => OP.i32(b, 1), 24); OP.end(b);

    OP.get(b, 22); OP.get(b, 14); OP.sub(b); OP.set(b, 23);
    OP.i32(b, 0); OP.set(b, 25);
    OP.block(b); OP.loop(b);
    OP.get(b, 22); OP.i32(b, 1); OP.add(b); OP.get(b, 9); OP.ge_s(b); OP.br_if(b, 1);
    OP.get(b, 23); OP.i32(b, 1); OP.add(b); OP.get(b, 10); OP.ge_s(b); OP.br_if(b, 1);
    OP.i32(b, ARR_A); OP.get(b, 0); OP.get(b, 22); OP.add(b); OP.i32(b, 1); OP.add(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, ARR_B); OP.get(b, 2); OP.get(b, 23); OP.add(b); OP.i32(b, 1); OP.add(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 22); OP.i32(b, 1); OP.add(b); OP.set(b, 22);
    OP.get(b, 23); OP.i32(b, 1); OP.add(b); OP.set(b, 23);
    OP.get(b, 25); OP.i32(b, 1); OP.add(b); OP.set(b, 25);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 25); OP.if_(b); emitPushNode(24, 0, () => OP.get(b, 25), 24); OP.end(b);

    OP.get(b, 22); OP.i32(b, 1); OP.add(b); OP.get(b, 9); OP.ge_s(b);
    OP.get(b, 23); OP.i32(b, 1); OP.add(b); OP.get(b, 10); OP.ge_s(b); OP.and(b);
    OP.if_(b); OP.get(b, 24); OP.set(b, 26); OP.br(b, 4); OP.end(b);

    OP.i32(b, MYERS_V); OP.get(b, 15); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.get(b, 22); OP.st32(b);
    OP.i32(b, MYERS_H); OP.get(b, 15); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.get(b, 24); OP.st32(b);

    OP.get(b, 14); OP.i32(b, 2); OP.add(b); OP.set(b, 14);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 13); OP.i32(b, 1); OP.add(b); OP.set(b, 13);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 13);
    OP.block(b); OP.loop(b);
    OP.get(b, 26); OP.eqz(b); OP.br_if(b, 1);
    OP.i32(b, MYERS_V); OP.get(b, 13); OP.i32(b, 2); OP.shl(b); OP.add(b);
    OP.i32(b, MYERS_NODES); OP.get(b, 26); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 29);
    OP.ld32(b, 0); OP.st32(b);
    OP.get(b, 29); OP.ld32(b, 4); OP.set(b, 26);
    OP.get(b, 13); OP.i32(b, 1); OP.add(b); OP.set(b, 13);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.block(b); OP.loop(b);
    OP.get(b, 13); OP.eqz(b); OP.br_if(b, 1);
    OP.get(b, 13); OP.i32(b, 1); OP.sub(b); OP.set(b, 13);
    OP.i32(b, MYERS_V); OP.get(b, 13); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.tee(b, 28);
    OP.i32(b, 0x3fffffff); OP.and(b); OP.set(b, 25);
    OP.get(b, 28); OP.i32(b, 30); OP.shr_u(b); OP.tee(b, 29);
    OP.eqz(b);
    OP.if_(b);
    OP.i32(b, REG_CUR_O); OP.i32(b, REG_CUR_O); OP.ld32(b); OP.get(b, 25); OP.add(b); OP.st32(b);
    OP.i32(b, REG_CUR_P); OP.i32(b, REG_CUR_P); OP.ld32(b); OP.get(b, 25); OP.add(b); OP.st32(b);
    OP.else_(b);
    OP.get(b, 29); OP.i32(b, 1); OP.eq(b);
    OP.if_(b); OP.get(b, 25); OP.i32(b, 0); OP.call(b, F_EMIT);
    OP.else_(b); OP.i32(b, 0); OP.get(b, 25); OP.call(b, F_EMIT); OP.end(b);
    OP.end(b);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.end(b);
    OP.end(b);
    OP.end(b);

    OP.get(b, 7); OP.get(b, 8); OP.call(b, F_EMIT);
    OP.i32(b, REG_ERR); OP.ld32(b);
    funcs.push(encodeFunc(new Array(26).fill(I32), b));
  }

  // 11: internA(pre=0, N=1) -> i32 (0=ok, 1=fallback)
  // Fully INLINED O(1) hash + 4B HT probe — ZERO F_INTERN function calls across 105,000+ lines!
  // Locals:
  //   2=i, 3=offPtr, 4=arrPtr, 5=off, 6=len, 7=gen8, 8=nextId, 9=slot, 10=tagHi16,
  //   11=htPtr, 12=word, 13=id, 14=meta, 15=flags, 16=s1, 17=s2, 18=h64 (I64)
  {
    const b = [];
    OP.i32(b, REG_GEN); OP.ld32(b); OP.i32(b, 1); OP.add(b); OP.tee(b, 7);
    OP.i32(b, 255); OP.ge_u(b);
    OP.if_(b);
    OP.i32(b, HT_BASE); OP.i32(b, 0); OP.i32(b, 65536 * 4); OP.mfill(b);
    OP.i32(b, 1); OP.set(b, 7);
    OP.end(b);
    OP.i32(b, REG_GEN); OP.get(b, 7); OP.st32(b);
    OP.i32(b, 1); OP.set(b, 8); // nextId kept in register!

    OP.i32(b, 0); OP.set(b, 2);
    OP.i32(b, OLD_OFF); OP.get(b, 0); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.set(b, 3);
    OP.i32(b, ARR_A); OP.set(b, 4);

    OP.block(b); OP.loop(b);
    OP.get(b, 2); OP.get(b, 1); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 3); OP.ld32(b, 0); OP.set(b, 5);
    OP.get(b, 3); OP.ld32(b, 4); OP.get(b, 5); OP.sub(b); OP.tee(b, 6);
    OP.i32(b, 65530); OP.ge_u(b);
    OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);

    emitHash64(b, 5, 6, 18, 16, 17);

    OP.get(b, 18); OP.wrap32(b); OP.i32(b, 0xffff); OP.and(b); OP.set(b, 9);
    OP.get(b, 7); OP.i32(b, 8); OP.shl(b);
    OP.get(b, 18); OP.i64(b, 16n); OP.shr64_u(b); OP.wrap32(b); OP.i32(b, 0xff); OP.and(b);
    OP.or(b); OP.set(b, 10);

    OP.block(b); OP.loop(b);
    OP.i32(b, HT_BASE); OP.get(b, 9); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 11);
    OP.ld32(b); OP.tee(b, 12);
    OP.i32(b, 24); OP.shr_u(b); OP.get(b, 7); OP.ne(b);
    OP.if_(b);
    // Empty slot!
    OP.get(b, 8); OP.i32(b, MAX_IDS); OP.ge_u(b);
    OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 8); OP.set(b, 13);
    OP.get(b, 8); OP.i32(b, 1); OP.add(b); OP.set(b, 8);
    OP.get(b, 11); OP.get(b, 10); OP.i32(b, 16); OP.shl(b); OP.get(b, 13); OP.or(b); OP.st32(b);
    OP.i32(b, ID_META); OP.get(b, 13); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 14);
    OP.get(b, 5); OP.i32(b, 0x01000000); OP.or(b); OP.st32(b, 0);
    OP.get(b, 14); OP.get(b, 6); OP.st16(b, 4);
    OP.get(b, 14); OP.get(b, 2); OP.st16(b, 6);
    OP.br(b, 2);
    OP.end(b);

    OP.get(b, 12); OP.i32(b, 16); OP.shr_u(b); OP.get(b, 10); OP.eq(b);
    OP.if_(b);
    OP.get(b, 12); OP.i32(b, 0xffff); OP.and(b); OP.set(b, 13);
    OP.i32(b, ID_META); OP.get(b, 13); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 14);
    OP.ld16u(b, 4); OP.get(b, 6); OP.eq(b);
    OP.if_(b);
    OP.get(b, 14); OP.ld32(b, 0); OP.i32(b, 0x00ffffff); OP.and(b);
    OP.get(b, 5); OP.get(b, 6); OP.call(b, F_MEMEQ);
    OP.if_(b);
    OP.get(b, 14); OP.ld8u(b, 3); OP.tee(b, 15); OP.i32(b, 2); OP.lt_u(b);
    OP.if_(b); OP.get(b, 14); OP.get(b, 15); OP.i32(b, 1); OP.add(b); OP.st8(b, 3); OP.end(b);
    OP.br(b, 4);
    OP.end(b);
    OP.end(b);
    OP.end(b);

    OP.get(b, 9); OP.i32(b, 1); OP.add(b); OP.i32(b, 0xffff); OP.and(b); OP.set(b, 9);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 4); OP.get(b, 13); OP.st16(b);
    OP.get(b, 3); OP.i32(b, 4); OP.add(b); OP.set(b, 3);
    OP.get(b, 4); OP.i32(b, 2); OP.add(b); OP.set(b, 4);
    OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.set(b, 2);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, REG_NEXT_ID); OP.get(b, 8); OP.st32(b);
    OP.i32(b, 0);
    funcs.push(encodeFunc([...new Array(16).fill(I32), I64], b));
  }

  // 12: internB(pre=0, N=1, M=2) -> i32 (0=ok, 1=fallback)
  // Unlimited 64B/16B SIMD128 Span-Sync + lockstep predA re-sync!
  // Locals:
  //   3=j, 4=predA, 5=bOffPtr, 6=bOff, 7=bLen, 8=aOffPtr, 9=aOff, 10=id, 11=meta,
  //   12=flags, 13=arrBPtr, 14=aMaxEnd, 15=bMaxEnd, 16=avail, 17=k, 18=bLim
  {
    const b = [];
    OP.i32(b, 0); OP.set(b, 3);
    OP.i32(b, 0); OP.set(b, 4);
    OP.i32(b, REG_PRED_A); OP.i32(b, 0); OP.st32(b);
    OP.i32(b, NEW_OFF); OP.get(b, 0); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.set(b, 5);
    OP.i32(b, OLD_OFF); OP.get(b, 0); OP.get(b, 1); OP.add(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.set(b, 14);
    OP.i32(b, NEW_OFF); OP.get(b, 0); OP.get(b, 2); OP.add(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.set(b, 15);
    OP.i32(b, ARR_B); OP.set(b, 13);

    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.get(b, 2); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 5); OP.ld32(b, 0); OP.set(b, 6);
    OP.get(b, 5); OP.ld32(b, 4); OP.get(b, 6); OP.sub(b); OP.set(b, 7);

    OP.get(b, 4); OP.get(b, 1); OP.lt_u(b);
    OP.if_(b);
    OP.i32(b, OLD_OFF); OP.get(b, 0); OP.get(b, 4); OP.add(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 8);
    OP.ld32(b, 0); OP.set(b, 9);

    // 1. Unlimited 64B/16B SIMD128 Span-Sync!
    OP.get(b, 14); OP.get(b, 9); OP.sub(b); OP.set(b, 16);
    OP.get(b, 15); OP.get(b, 6); OP.sub(b); OP.tee(b, 17);
    OP.get(b, 16); OP.lt_u(b); OP.if_(b); OP.get(b, 17); OP.set(b, 16); OP.end(b);

    OP.get(b, 16); OP.i32(b, 16); OP.ge_u(b);
    OP.if_(b);
    OP.get(b, 9); OP.v128_load(b); OP.get(b, 6); OP.v128_load(b);
    OP.i8x16_eq(b); OP.i8x16_bitmask(b); OP.i32(b, 0xffff); OP.eq(b);
    OP.if_(b);
    OP.i32(b, 16); OP.set(b, 17);
    // 64B stride SIMD match extension
    OP.block(b); OP.loop(b);
    OP.get(b, 17); OP.i32(b, 64); OP.add(b); OP.get(b, 16); OP.gt_u(b); OP.br_if(b, 1);
    OP.get(b, 9); OP.get(b, 17); OP.add(b); OP.v128_load(b, 0);
    OP.get(b, 6); OP.get(b, 17); OP.add(b); OP.v128_load(b, 0); OP.i8x16_eq(b);
    OP.get(b, 9); OP.get(b, 17); OP.add(b); OP.v128_load(b, 16);
    OP.get(b, 6); OP.get(b, 17); OP.add(b); OP.v128_load(b, 16); OP.i8x16_eq(b); OP.v128_and(b);
    OP.get(b, 9); OP.get(b, 17); OP.add(b); OP.v128_load(b, 32);
    OP.get(b, 6); OP.get(b, 17); OP.add(b); OP.v128_load(b, 32); OP.i8x16_eq(b); OP.v128_and(b);
    OP.get(b, 9); OP.get(b, 17); OP.add(b); OP.v128_load(b, 48);
    OP.get(b, 6); OP.get(b, 17); OP.add(b); OP.v128_load(b, 48); OP.i8x16_eq(b); OP.v128_and(b);
    OP.i8x16_bitmask(b); OP.i32(b, 0xffff); OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 17); OP.i32(b, 64); OP.add(b); OP.set(b, 17);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    // 16B tail extension
    OP.block(b); OP.loop(b);
    OP.get(b, 17); OP.i32(b, 16); OP.add(b); OP.get(b, 16); OP.gt_u(b); OP.br_if(b, 1);
    OP.get(b, 9); OP.get(b, 17); OP.add(b); OP.v128_load(b, 0);
    OP.get(b, 6); OP.get(b, 17); OP.add(b); OP.v128_load(b, 0); OP.i8x16_eq(b);
    OP.i8x16_bitmask(b); OP.i32(b, 0xffff); OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 17); OP.i32(b, 16); OP.add(b); OP.set(b, 17);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    // bLim = bOff + k; bulk-copy every complete line ending <= bLim!
    OP.get(b, 6); OP.get(b, 17); OP.add(b); OP.set(b, 18);
    OP.i32(b, 0); OP.set(b, 16); // moved flag
    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.get(b, 2); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 4); OP.get(b, 1); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 5); OP.ld32(b, 4); OP.tee(b, 17);
    OP.get(b, 18); OP.gt_u(b); OP.br_if(b, 1);
    // Verify aLineLen == bLineLen (exact invariant guard for trailing non-\n EOF line!)
    OP.get(b, 8); OP.ld32(b, 4); OP.tee(b, 12); OP.get(b, 9); OP.sub(b);
    OP.get(b, 17); OP.get(b, 6); OP.sub(b); OP.ne(b); OP.br_if(b, 1);
    // Guaranteed exact line match! Copy ID + update ID_META!
    OP.i32(b, ARR_A); OP.get(b, 4); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.set(b, 10);
    OP.get(b, 13); OP.get(b, 10); OP.st16(b);
    OP.i32(b, ID_META); OP.get(b, 10); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 11);
    OP.get(b, 3); OP.st16(b, 6);
    OP.get(b, 11); OP.ld8u(b, 3); OP.tee(b, 10); OP.i32(b, 0x20); OP.lt_u(b);
    OP.if_(b); OP.get(b, 11); OP.get(b, 10); OP.i32(b, 0x10); OP.add(b); OP.st8(b, 3); OP.end(b);
    OP.get(b, 12); OP.set(b, 9);
    OP.get(b, 17); OP.set(b, 6);
    OP.get(b, 8); OP.i32(b, 4); OP.add(b); OP.set(b, 8);
    OP.get(b, 5); OP.i32(b, 4); OP.add(b); OP.set(b, 5);
    OP.get(b, 13); OP.i32(b, 2); OP.add(b); OP.set(b, 13);
    OP.get(b, 4); OP.i32(b, 1); OP.add(b); OP.set(b, 4);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.i32(b, 1); OP.set(b, 16);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 16); OP.if_(b); OP.br(b, 4); OP.end(b);
    OP.end(b);
    OP.end(b);

    // 2. Single-line lockstep fallback (for short <16B line or last line of span!)
    OP.get(b, 8); OP.ld32(b, 4); OP.get(b, 9); OP.sub(b); OP.get(b, 7); OP.eq(b);
    OP.if_(b);
    OP.get(b, 9); OP.get(b, 6); OP.get(b, 7); OP.call(b, F_MEMEQ);
    OP.if_(b);
    OP.i32(b, ARR_A); OP.get(b, 4); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.set(b, 10);
    OP.get(b, 13); OP.get(b, 10); OP.st16(b);
    OP.i32(b, ID_META); OP.get(b, 10); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 11);
    OP.get(b, 3); OP.st16(b, 6);
    OP.get(b, 11); OP.ld8u(b, 3); OP.tee(b, 12); OP.i32(b, 0x20); OP.lt_u(b);
    OP.if_(b); OP.get(b, 11); OP.get(b, 12); OP.i32(b, 0x10); OP.add(b); OP.st8(b, 3); OP.end(b);
    OP.get(b, 4); OP.i32(b, 1); OP.add(b); OP.set(b, 4);
    OP.get(b, 5); OP.i32(b, 4); OP.add(b); OP.set(b, 5);
    OP.get(b, 13); OP.i32(b, 2); OP.add(b); OP.set(b, 13);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.br(b, 3);
    OP.end(b);
    OP.end(b);
    OP.end(b);

    // 3. Lockstep miss -> internLine + re-sync predA!
    OP.i32(b, REG_PRED_A); OP.get(b, 4); OP.st32(b);
    OP.get(b, 6); OP.get(b, 7); OP.i32(b, 1); OP.get(b, 3); OP.call(b, F_INTERN); OP.tee(b, 10);
    OP.i32(b, 0); OP.lt_s(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 13); OP.get(b, 10); OP.st16(b);
    OP.i32(b, REG_PRED_A); OP.ld32(b); OP.set(b, 4);
    OP.get(b, 5); OP.i32(b, 4); OP.add(b); OP.set(b, 5);
    OP.get(b, 13); OP.i32(b, 2); OP.add(b); OP.set(b, 13);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.i32(b, 0);
    funcs.push(encodeFunc(new Array(16).fill(I32), b));
  }

  // 13: runLisKadane(N=0, M=1) -> i32
  {
    const b = [];
    OP.i32(b, 0); OP.set(b, 3);
    OP.i32(b, 0); OP.set(b, 4);
    OP.i32(b, -1); OP.set(b, 5);
    OP.i32(b, 0); OP.set(b, 2);
    OP.block(b); OP.loop(b);
    OP.get(b, 2); OP.get(b, 0); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ID_META);
    OP.i32(b, ARR_A); OP.get(b, 2); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.ld8u(b, 3); OP.i32(b, 0x11); OP.eq(b);
    OP.if_(b);
    OP.get(b, 17); OP.ld16u(b, 6); OP.set(b, 18);
    OP.i32(b, UI_BASE); OP.get(b, 3); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.get(b, 2); OP.st16(b);
    OP.i32(b, UJ_BASE); OP.get(b, 3); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.get(b, 18); OP.st16(b);
    OP.get(b, 18); OP.get(b, 5); OP.gt_s(b);
    OP.if_(b);
    OP.get(b, 4); OP.set(b, 6);
    OP.get(b, 4); OP.i32(b, 1); OP.add(b); OP.set(b, 4);
    OP.get(b, 18); OP.set(b, 5);
    OP.else_(b);
    OP.i32(b, 0); OP.set(b, 6); OP.get(b, 4); OP.set(b, 7);
    OP.block(b); OP.loop(b);
    OP.get(b, 6); OP.get(b, 7); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 6); OP.get(b, 7); OP.add(b); OP.i32(b, 1); OP.shr_u(b); OP.set(b, 8);
    OP.i32(b, LX_BASE); OP.get(b, 8); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.get(b, 18); OP.lt_u(b);
    OP.if_(b); OP.get(b, 8); OP.i32(b, 1); OP.add(b); OP.set(b, 6);
    OP.else_(b); OP.get(b, 8); OP.set(b, 7); OP.end(b);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 6); OP.i32(b, 1); OP.add(b); OP.get(b, 4); OP.eq(b);
    OP.if_(b); OP.get(b, 18); OP.set(b, 5); OP.end(b);
    OP.end(b);
    OP.i32(b, LX_BASE); OP.get(b, 6); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.get(b, 18); OP.st16(b);
    OP.i32(b, LY_BASE); OP.get(b, 6); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.get(b, 3); OP.st16(b);
    OP.i32(b, PREV_BASE); OP.get(b, 3); OP.i32(b, 1); OP.shl(b); OP.add(b);
    OP.get(b, 6);
    OP.if_(b, I32); OP.i32(b, LY_BASE); OP.get(b, 6); OP.i32(b, 1); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.else_(b); OP.i32(b, 0xffff); OP.end(b);
    OP.st16(b);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.end(b);
    OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.set(b, 2);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 4); OP.eqz(b);
    OP.if_(b); OP.i32(b, 0); OP.ret(b); OP.end(b);

    OP.i32(b, LY_BASE); OP.get(b, 4); OP.i32(b, 1); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.set(b, 9);
    OP.get(b, 4); OP.i32(b, 1); OP.sub(b); OP.set(b, 2);
    OP.block(b); OP.loop(b);
    OP.get(b, 2); OP.i32(b, 0); OP.lt_s(b); OP.br_if(b, 1);
    OP.i32(b, LX_BASE); OP.get(b, 2); OP.i32(b, 1); OP.shl(b); OP.add(b);
    OP.i32(b, UI_BASE); OP.get(b, 9); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.st16(b);
    OP.i32(b, LY_BASE); OP.get(b, 2); OP.i32(b, 1); OP.shl(b); OP.add(b);
    OP.i32(b, UJ_BASE); OP.get(b, 9); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.st16(b);
    OP.i32(b, PREV_BASE); OP.get(b, 9); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.set(b, 9);
    OP.get(b, 2); OP.i32(b, 1); OP.sub(b); OP.set(b, 2);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 5);
    OP.i32(b, 0); OP.set(b, 6);
    OP.i32(b, 0); OP.set(b, 9);
    OP.i32(b, 0); OP.set(b, 11);
    OP.i32(b, 0); OP.set(b, 2);
    OP.block(b); OP.loop(b);
    OP.get(b, 2); OP.get(b, 4); OP.gt_u(b); OP.br_if(b, 1);
    OP.get(b, 2); OP.get(b, 4); OP.eq(b);
    OP.if_(b); OP.get(b, 0); OP.set(b, 10); OP.get(b, 1); OP.set(b, 12);
    OP.else_(b);
    OP.i32(b, LX_BASE); OP.get(b, 2); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.set(b, 10);
    OP.i32(b, LY_BASE); OP.get(b, 2); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.set(b, 12);
    OP.end(b);

    OP.get(b, 9); OP.get(b, 10); OP.eq(b);
    OP.get(b, 11); OP.get(b, 12); OP.eq(b); OP.and(b);
    OP.if_(b);
    OP.i32(b, -1); OP.set(b, 15);
    OP.i32(b, -1); OP.set(b, 16);
    OP.else_(b);
    OP.get(b, 10); OP.get(b, 9); OP.sub(b); OP.set(b, 7);
    OP.get(b, 12); OP.get(b, 11); OP.sub(b); OP.tee(b, 17);
    OP.get(b, 7); OP.lt_u(b); OP.if_(b); OP.get(b, 17); OP.set(b, 7); OP.end(b);
    OP.i32(b, 0); OP.set(b, 13);
    OP.block(b); OP.loop(b);
    OP.get(b, 13); OP.get(b, 7); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ARR_A); OP.get(b, 9); OP.get(b, 13); OP.add(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, ARR_B); OP.get(b, 11); OP.get(b, 13); OP.add(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 13); OP.i32(b, 1); OP.add(b); OP.set(b, 13);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.i32(b, 0); OP.set(b, 14);
    OP.get(b, 7); OP.get(b, 13); OP.sub(b); OP.set(b, 7);
    OP.block(b); OP.loop(b);
    OP.get(b, 14); OP.get(b, 7); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ARR_A); OP.get(b, 10); OP.i32(b, 1); OP.sub(b); OP.get(b, 14); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, ARR_B); OP.get(b, 12); OP.i32(b, 1); OP.sub(b); OP.get(b, 14); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 14); OP.i32(b, 1); OP.add(b); OP.set(b, 14);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 15);
    OP.get(b, 9); OP.get(b, 13); OP.add(b); OP.set(b, 8);
    OP.get(b, 10); OP.get(b, 14); OP.sub(b); OP.set(b, 17);
    OP.block(b); OP.loop(b);
    OP.get(b, 8); OP.get(b, 17); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ID_META);
    OP.i32(b, ARR_A); OP.get(b, 8); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, 3); OP.shl(b); OP.add(b); OP.ld8u(b, 3); OP.i32(b, 16); OP.ge_u(b);
    OP.if_(b); OP.get(b, 15); OP.i32(b, 1); OP.add(b); OP.set(b, 15); OP.end(b);
    OP.get(b, 8); OP.i32(b, 1); OP.add(b); OP.set(b, 8);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 16);
    OP.get(b, 11); OP.get(b, 13); OP.add(b); OP.set(b, 8);
    OP.get(b, 12); OP.get(b, 14); OP.sub(b); OP.set(b, 17);
    OP.block(b); OP.loop(b);
    OP.get(b, 8); OP.get(b, 17); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ID_META);
    OP.i32(b, ARR_B); OP.get(b, 8); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, 3); OP.shl(b); OP.add(b); OP.ld8u(b, 3); OP.i32(b, 15); OP.and(b);
    OP.if_(b); OP.get(b, 16); OP.i32(b, 1); OP.add(b); OP.set(b, 16); OP.end(b);
    OP.get(b, 8); OP.i32(b, 1); OP.add(b); OP.set(b, 8);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 15); OP.i32(b, 32760); OP.gt_u(b);
    OP.get(b, 16); OP.i32(b, 32760); OP.gt_u(b); OP.or(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    OP.get(b, 15); OP.i32(b, 1); OP.sub(b); OP.set(b, 15);
    OP.get(b, 16); OP.i32(b, 1); OP.sub(b); OP.set(b, 16);
    OP.end(b);

    OP.i32(b, PREV_BASE); OP.get(b, 2); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.get(b, 15); OP.st16(b, 0);
    OP.get(b, 17); OP.get(b, 16); OP.st16(b, 2);

    OP.get(b, 2); OP.get(b, 4); OP.lt_u(b);
    OP.if_(b);
    OP.get(b, 5); OP.i32(b, 0); OP.gt_s(b); OP.if_(b, I32); OP.get(b, 5); OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.get(b, 15); OP.add(b); OP.set(b, 5);
    OP.i32(b, UI_BASE); OP.get(b, 2); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.get(b, 5); OP.st32(b);
    OP.get(b, 6); OP.i32(b, 0); OP.gt_s(b); OP.if_(b, I32); OP.get(b, 6); OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.get(b, 16); OP.add(b); OP.set(b, 6);
    OP.i32(b, UJ_BASE); OP.get(b, 2); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.get(b, 6); OP.st32(b);
    OP.get(b, 10); OP.i32(b, 1); OP.add(b); OP.set(b, 9);
    OP.get(b, 12); OP.i32(b, 1); OP.add(b); OP.set(b, 11);
    OP.end(b);

    OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.set(b, 2);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 4); OP.i32(b, 1); OP.sub(b); OP.set(b, 2);
    OP.block(b); OP.loop(b);
    OP.get(b, 2); OP.i32(b, 0); OP.lt_s(b); OP.br_if(b, 1);
    OP.i32(b, CERT_BASE); OP.get(b, 2); OP.add(b);
    OP.i32(b, 1); OP.i32(b, UI_BASE); OP.get(b, 2); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.add(b);
    OP.get(b, 15); OP.add(b); OP.i32(b, 0); OP.lt_s(b);
    OP.i32(b, 1); OP.i32(b, UJ_BASE); OP.get(b, 2); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.add(b);
    OP.get(b, 16); OP.add(b); OP.i32(b, 0); OP.lt_s(b);
    OP.or(b); OP.st8(b);
    OP.get(b, 2); OP.i32(b, 0); OP.gt_s(b);
    OP.if_(b);
    OP.i32(b, PREV_BASE); OP.get(b, 2); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.set(b, 17);
    OP.get(b, 15); OP.i32(b, 0); OP.gt_s(b); OP.if_(b, I32); OP.get(b, 15); OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.get(b, 17); OP.ld16s(b, 0); OP.add(b); OP.set(b, 15);
    OP.get(b, 16); OP.i32(b, 0); OP.gt_s(b); OP.if_(b, I32); OP.get(b, 16); OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.get(b, 17); OP.ld16s(b, 2); OP.add(b); OP.set(b, 16);
    OP.end(b);
    OP.get(b, 2); OP.i32(b, 1); OP.sub(b); OP.set(b, 2);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 4);
    funcs.push(encodeFunc(new Array(17).fill(I32), b));
  }

  // 14: solveGaps(N=0, M=1, L=2) -> i32
  {
    const b = [];
    OP.i32(b, 0); OP.set(b, 4);
    OP.i32(b, 0); OP.set(b, 5);
    OP.i32(b, 0); OP.set(b, 3);
    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.get(b, 2); OP.gt_u(b); OP.br_if(b, 1);
    OP.get(b, 3); OP.get(b, 2); OP.lt_u(b);
    OP.if_(b);
    OP.i32(b, CERT_BASE); OP.get(b, 3); OP.add(b); OP.ld8u(b); OP.eqz(b);
    OP.if_(b); OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3); OP.br(b, 2); OP.end(b);
    OP.i32(b, LX_BASE); OP.get(b, 3); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.set(b, 6);
    OP.i32(b, LY_BASE); OP.get(b, 3); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.set(b, 7);
    OP.else_(b);
    OP.get(b, 0); OP.set(b, 6);
    OP.get(b, 1); OP.set(b, 7);
    OP.end(b);

    OP.i32(b, 0); OP.set(b, 8);
    OP.block(b); OP.loop(b);
    OP.get(b, 4); OP.get(b, 6); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 5); OP.get(b, 7); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ARR_A); OP.get(b, 4); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, ARR_B); OP.get(b, 5); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 4); OP.i32(b, 1); OP.add(b); OP.set(b, 4);
    OP.get(b, 5); OP.i32(b, 1); OP.add(b); OP.set(b, 5);
    OP.get(b, 8); OP.i32(b, 1); OP.add(b); OP.set(b, 8);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 8);
    OP.if_(b);
    OP.i32(b, REG_CUR_O); OP.i32(b, REG_CUR_O); OP.ld32(b); OP.get(b, 8); OP.add(b); OP.st32(b);
    OP.i32(b, REG_CUR_P); OP.i32(b, REG_CUR_P); OP.ld32(b); OP.get(b, 8); OP.add(b); OP.st32(b);
    OP.end(b);

    OP.get(b, 6); OP.get(b, 4); OP.gt_u(b);
    OP.get(b, 7); OP.get(b, 5); OP.gt_u(b); OP.or(b);
    OP.if_(b);
    OP.get(b, 4); OP.get(b, 6); OP.get(b, 5); OP.get(b, 7); OP.call(b, F_MYERS);
    OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.end(b);

    OP.get(b, 3); OP.get(b, 2); OP.lt_u(b);
    OP.if_(b);
    OP.i32(b, REG_CUR_O); OP.i32(b, REG_CUR_O); OP.ld32(b); OP.i32(b, 1); OP.add(b); OP.st32(b);
    OP.i32(b, REG_CUR_P); OP.i32(b, REG_CUR_P); OP.ld32(b); OP.i32(b, 1); OP.add(b); OP.st32(b);
    OP.get(b, 6); OP.i32(b, 1); OP.add(b); OP.set(b, 4);
    OP.get(b, 7); OP.i32(b, 1); OP.add(b); OP.set(b, 5);
    OP.end(b);

    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.i32(b, REG_ERR); OP.ld32(b);
    funcs.push(encodeFunc(new Array(6).fill(I32), b));
  }

  // 15: emitPatch(oldN=0, newM=1, isFirst=2) -> void
  // Overlaid 1.22 MiB OUT_BASE + INLINED writeLine fast path (zero F_WLINE calls on 99.99% of lines!)
  // Locals: 3=chgCnt, 4=hCount, 5=hStart, 6=hEnd, 7=i, 8=os, 9=oe, 10=ns, 11=ne,
  //         12=at, 13=cO, 14=cP, 15=cDel, 16=cIns, 17=tmp, 18=ptr, 19=k, 20=len, 21=outPos
  {
    const b = [];
    const emitFastLine = (opByte, offTable, idxExpr) => {
      OP.i32(b, offTable); idxExpr(); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 17);
      OP.ld32(b, 0); OP.set(b, 18);
      OP.get(b, 17); OP.ld32(b, 4); OP.get(b, 18); OP.sub(b); OP.set(b, 20);
      OP.get(b, 21); OP.get(b, 20); OP.add(b); OP.i32(b, OUT_BASE + OUT_CAP - 16); OP.gt_u(b);
      OP.if_(b);
      OP.i32(b, REG_OUT_POS); OP.get(b, 21); OP.st32(b);
      OP.i32(b, opByte); OP.get(b, 18); OP.get(b, 20); OP.call(b, F_WLINE);
      OP.i32(b, REG_OUT_POS); OP.ld32(b); OP.set(b, 21);
      OP.else_(b);
      OP.get(b, 21); OP.i32(b, opByte); OP.st8(b);
      OP.get(b, 21); OP.i32(b, 1); OP.add(b); OP.tee(b, 21);
      OP.get(b, 18); OP.get(b, 20); OP.mcopy(b);
      OP.get(b, 21); OP.get(b, 20); OP.add(b); OP.set(b, 21);
      OP.get(b, 20); OP.i32(b, 2); OP.lt_u(b);
      OP.if_(b);
      OP.get(b, 21); OP.i32(b, OFF_BARE); OP.i32(b, 5); OP.mcopy(b);
      OP.get(b, 21); OP.i32(b, 5); OP.add(b); OP.set(b, 21);
      OP.else_(b);
      OP.get(b, 18); OP.get(b, 20); OP.add(b); OP.i32(b, 2); OP.sub(b); OP.ld16u(b); OP.i32(b, 0x6e5c); OP.ne(b);
      OP.if_(b);
      OP.get(b, 21); OP.i32(b, OFF_BARE); OP.i32(b, 5); OP.mcopy(b);
      OP.get(b, 21); OP.i32(b, 5); OP.add(b); OP.set(b, 21);
      OP.end(b);
      OP.end(b);
      OP.end(b);
    };

    OP.i32(b, OUT_BASE); OP.set(b, 17);
    OP.get(b, 17); OP.get(b, 2); OP.if_(b, I32); OP.i32(b, 0x5b); OP.else_(b); OP.i32(b, 0x2c); OP.end(b); OP.st8(b);
    OP.get(b, 17); OP.i32(b, 0x22); OP.st8(b, 1);
    OP.i32(b, REG_OUT_POS); OP.get(b, 17); OP.i32(b, 2); OP.add(b); OP.st32(b);

    OP.i32(b, REG_CHG_CNT); OP.ld32(b); OP.tee(b, 3);
    OP.eqz(b);
    OP.if_(b); OP.i32(b, 0); OP.set(b, 4);
    OP.else_(b);
    OP.i32(b, 1); OP.set(b, 4);
    OP.i32(b, 1); OP.set(b, 7);
    OP.block(b); OP.loop(b);
    OP.get(b, 7); OP.get(b, 3); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, CHG_BASE); OP.get(b, 7); OP.i32(b, 4); OP.shl(b); OP.add(b); OP.ld32(b, 0);
    OP.i32(b, CHG_BASE); OP.get(b, 7); OP.i32(b, 1); OP.sub(b); OP.i32(b, 4); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.ld32(b, 0); OP.get(b, 17); OP.ld32(b, 8); OP.add(b); OP.sub(b);
    OP.i32(b, 6); OP.gt_s(b);
    OP.if_(b); OP.get(b, 4); OP.i32(b, 1); OP.add(b); OP.set(b, 4); OP.end(b);
    OP.get(b, 7); OP.i32(b, 1); OP.add(b); OP.set(b, 7);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.end(b);

    OP.i32(b, OFF_HEADER); OP.i32(b, LIT_HEADER.length); OP.call(b, F_WCOPY);
    OP.get(b, 0); OP.call(b, F_WU32);
    OP.i32(b, OFF_NEW); OP.i32(b, LIT_NEW.length); OP.call(b, F_WCOPY);
    OP.get(b, 1); OP.call(b, F_WU32);
    OP.i32(b, OFF_HUNKS); OP.i32(b, LIT_HUNKS.length); OP.call(b, F_WCOPY);
    OP.get(b, 4); OP.call(b, F_WU32);
    OP.i32(b, OFF_DEL); OP.i32(b, LIT_DEL.length); OP.call(b, F_WCOPY);
    OP.i32(b, REG_TOT_DEL); OP.ld32(b); OP.call(b, F_WU32);
    OP.i32(b, OFF_INS); OP.i32(b, LIT_INS.length); OP.call(b, F_WCOPY);
    OP.i32(b, REG_TOT_INS); OP.ld32(b); OP.call(b, F_WU32);
    OP.i32(b, OFF_NL); OP.i32(b, 2); OP.call(b, F_WCOPY);

    OP.i32(b, 0); OP.set(b, 5);
    OP.block(b); OP.loop(b);
    OP.get(b, 5); OP.get(b, 3); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 5); OP.set(b, 6);
    OP.block(b); OP.loop(b);
    OP.get(b, 6); OP.i32(b, 1); OP.add(b); OP.get(b, 3); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, CHG_BASE); OP.get(b, 6); OP.i32(b, 1); OP.add(b); OP.i32(b, 4); OP.shl(b); OP.add(b); OP.ld32(b, 0);
    OP.i32(b, CHG_BASE); OP.get(b, 6); OP.i32(b, 4); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.ld32(b, 0); OP.get(b, 17); OP.ld32(b, 8); OP.add(b); OP.sub(b);
    OP.i32(b, 6); OP.gt_s(b); OP.br_if(b, 1);
    OP.get(b, 6); OP.i32(b, 1); OP.add(b); OP.set(b, 6);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 128); OP.call(b, F_FLUSH_IF);
    OP.i32(b, CHG_BASE); OP.get(b, 5); OP.i32(b, 4); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.ld32(b, 0); OP.tee(b, 13);
    OP.i32(b, 3); OP.gt_s(b);
    OP.if_(b, I32); OP.get(b, 13); OP.i32(b, 3); OP.sub(b);
    OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.set(b, 8);
    OP.get(b, 17); OP.ld32(b, 4); OP.get(b, 13); OP.get(b, 8); OP.sub(b); OP.sub(b); OP.set(b, 10);

    OP.i32(b, CHG_BASE); OP.get(b, 6); OP.i32(b, 4); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.ld32(b, 0); OP.get(b, 17); OP.ld32(b, 8); OP.add(b); OP.set(b, 14);
    OP.get(b, 0); OP.get(b, 14); OP.sub(b); OP.tee(b, 15);
    OP.i32(b, 3); OP.gt_s(b); OP.if_(b); OP.i32(b, 3); OP.set(b, 15); OP.end(b);
    OP.get(b, 14); OP.get(b, 15); OP.add(b); OP.set(b, 9);
    OP.get(b, 17); OP.ld32(b, 4); OP.get(b, 17); OP.ld32(b, 12); OP.add(b); OP.get(b, 15); OP.add(b); OP.set(b, 11);

    OP.i32(b, OFF_AT); OP.i32(b, 2); OP.call(b, F_WCOPY);
    OP.get(b, 8); OP.i32(b, 1); OP.add(b); OP.call(b, F_WU32);
    OP.i32(b, REG_OUT_POS); OP.ld32(b); OP.tee(b, 17); OP.i32(b, 0x20); OP.st8(b);
    OP.i32(b, REG_OUT_POS); OP.get(b, 17); OP.i32(b, 1); OP.add(b); OP.st32(b);
    OP.get(b, 9); OP.get(b, 8); OP.sub(b); OP.call(b, F_WU32);
    OP.i32(b, REG_OUT_POS); OP.ld32(b); OP.tee(b, 17); OP.i32(b, 0x20); OP.st8(b);
    OP.i32(b, REG_OUT_POS); OP.get(b, 17); OP.i32(b, 1); OP.add(b); OP.st32(b);
    OP.get(b, 10); OP.i32(b, 1); OP.add(b); OP.call(b, F_WU32);
    OP.i32(b, REG_OUT_POS); OP.ld32(b); OP.tee(b, 17); OP.i32(b, 0x20); OP.st8(b);
    OP.i32(b, REG_OUT_POS); OP.get(b, 17); OP.i32(b, 1); OP.add(b); OP.st32(b);
    OP.get(b, 11); OP.get(b, 10); OP.sub(b); OP.call(b, F_WU32);
    OP.i32(b, OFF_NL); OP.i32(b, 2); OP.call(b, F_WCOPY);

    // Cache outPos in local 21 across the entire hunk body!
    OP.i32(b, REG_OUT_POS); OP.ld32(b); OP.set(b, 21);

    OP.get(b, 8); OP.set(b, 12);
    OP.get(b, 5); OP.set(b, 7);
    OP.block(b); OP.loop(b);
    OP.get(b, 7); OP.get(b, 6); OP.gt_u(b); OP.br_if(b, 1);
    OP.i32(b, CHG_BASE); OP.get(b, 7); OP.i32(b, 4); OP.shl(b); OP.add(b); OP.set(b, 17);
    OP.get(b, 17); OP.ld32(b, 0); OP.set(b, 13);
    OP.get(b, 17); OP.ld32(b, 4); OP.set(b, 14);
    OP.get(b, 17); OP.ld32(b, 8); OP.set(b, 15);
    OP.get(b, 17); OP.ld32(b, 12); OP.set(b, 16);

    OP.block(b); OP.loop(b);
    OP.get(b, 12); OP.get(b, 13); OP.ge_u(b); OP.br_if(b, 1);
    emitFastLine(0x3d, OLD_OFF, () => OP.get(b, 12));
    OP.get(b, 12); OP.i32(b, 1); OP.add(b); OP.set(b, 12);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 19);
    OP.block(b); OP.loop(b);
    OP.get(b, 19); OP.get(b, 15); OP.ge_u(b); OP.br_if(b, 1);
    emitFastLine(0x2d, OLD_OFF, () => { OP.get(b, 13); OP.get(b, 19); OP.add(b); });
    OP.get(b, 19); OP.i32(b, 1); OP.add(b); OP.set(b, 19);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 19);
    OP.block(b); OP.loop(b);
    OP.get(b, 19); OP.get(b, 16); OP.ge_u(b); OP.br_if(b, 1);
    emitFastLine(0x2b, NEW_OFF, () => { OP.get(b, 14); OP.get(b, 19); OP.add(b); });
    OP.get(b, 19); OP.i32(b, 1); OP.add(b); OP.set(b, 19);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 13); OP.get(b, 15); OP.add(b); OP.set(b, 12);
    OP.get(b, 7); OP.i32(b, 1); OP.add(b); OP.set(b, 7);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.block(b); OP.loop(b);
    OP.get(b, 12); OP.get(b, 9); OP.ge_u(b); OP.br_if(b, 1);
    emitFastLine(0x3d, OLD_OFF, () => OP.get(b, 12));
    OP.get(b, 12); OP.i32(b, 1); OP.add(b); OP.set(b, 12);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, REG_OUT_POS); OP.get(b, 21); OP.st32(b);
    OP.get(b, 6); OP.i32(b, 1); OP.add(b); OP.set(b, 5);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 16); OP.call(b, F_FLUSH_IF);
    OP.i32(b, REG_OUT_POS); OP.ld32(b); OP.tee(b, 17); OP.i32(b, 0x22); OP.st8(b);
    OP.i32(b, REG_OUT_LEN); OP.get(b, 17); OP.i32(b, 1); OP.add(b); OP.i32(b, OUT_BASE); OP.sub(b); OP.st32(b);
    funcs.push(encodeFunc(new Array(19).fill(I32), b));
  }

  // 16: processCase(inPos=0, inEnd=1, isFirst=2) -> i32
  {
    const b = [];
    OP.get(b, 0); OP.get(b, 1); OP.call(b, F_SKIPWS); OP.set(b, 3);
    OP.get(b, 3); OP.get(b, 1); OP.ge_u(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);

    OP.get(b, 2);
    OP.if_(b);
    OP.get(b, 3); OP.ld8u(b); OP.i32(b, 0x5b); OP.ne(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.get(b, 1); OP.call(b, F_SKIPWS); OP.set(b, 3);
    OP.get(b, 3); OP.get(b, 1); OP.ge_u(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.else_(b);
    OP.get(b, 3); OP.ld8u(b); OP.tee(b, 4); OP.i32(b, 0x5d); OP.eq(b);
    OP.if_(b); OP.i32(b, REG_NEXT_IN); OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.st32(b); OP.i32(b, 2); OP.ret(b); OP.end(b);
    OP.get(b, 4); OP.i32(b, 0x2c); OP.ne(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.get(b, 1); OP.call(b, F_SKIPWS); OP.set(b, 3);
    OP.get(b, 3); OP.get(b, 1); OP.ge_u(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.end(b);

    OP.get(b, 3); OP.ld8u(b); OP.i32(b, 0x5d); OP.eq(b);
    OP.if_(b); OP.i32(b, REG_NEXT_IN); OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.st32(b); OP.i32(b, 2); OP.ret(b); OP.end(b);

    OP.get(b, 3); OP.ld8u(b); OP.i32(b, 0x7b); OP.ne(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.i32(b, 0); OP.set(b, 5); OP.i32(b, 0); OP.set(b, 6);

    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.get(b, 1); OP.call(b, F_SKIPWS); OP.set(b, 3);
    OP.get(b, 3); OP.get(b, 1); OP.ge_u(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.ld8u(b); OP.tee(b, 4);
    OP.i32(b, 0x7d); OP.eq(b); OP.if_(b); OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3); OP.br(b, 2); OP.end(b);
    OP.get(b, 4); OP.i32(b, 0x2c); OP.eq(b); OP.if_(b); OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3); OP.br(b, 1); OP.end(b);
    OP.get(b, 4); OP.i32(b, 0x22); OP.ne(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);

    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 13); OP.get(b, 13); OP.set(b, 3);
    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.get(b, 1); OP.ge_u(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.ld8u(b); OP.tee(b, 4);
    OP.i32(b, 0x5c); OP.eq(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 4); OP.i32(b, 0x22); OP.eq(b); OP.br_if(b, 1);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 3); OP.get(b, 13); OP.sub(b); OP.set(b, 14);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.get(b, 1); OP.call(b, F_SKIPWS); OP.set(b, 3);
    OP.get(b, 3); OP.get(b, 1); OP.ge_u(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.ld8u(b); OP.i32(b, 0x3a); OP.ne(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.get(b, 1); OP.call(b, F_SKIPWS); OP.set(b, 3);
    OP.get(b, 3); OP.get(b, 1); OP.ge_u(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);

    OP.get(b, 14); OP.i32(b, 2); OP.eq(b);
    OP.get(b, 13); OP.ld16u(b); OP.i32(b, 0x6469); OP.eq(b); OP.and(b);
    OP.if_(b);
    OP.get(b, 3); OP.ld8u(b); OP.i32(b, 0x22); OP.ne(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.get(b, 1); OP.ge_u(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.ld8u(b); OP.tee(b, 4);
    OP.i32(b, 0x5c); OP.eq(b); OP.if_(b); OP.get(b, 3); OP.i32(b, 2); OP.add(b); OP.set(b, 3); OP.br(b, 1); OP.end(b);
    OP.get(b, 4); OP.i32(b, 0x22); OP.eq(b); OP.if_(b); OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3); OP.br(b, 2); OP.end(b);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.br(b, 1);
    OP.end(b);

    OP.get(b, 14); OP.i32(b, 5); OP.eq(b);
    OP.get(b, 13); OP.ld32(b, 0, 0); OP.i32(b, 0x75706e69); OP.eq(b); OP.and(b);
    OP.get(b, 13); OP.ld8u(b, 4); OP.i32(b, 0x74); OP.eq(b); OP.and(b);
    OP.eqz(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);

    OP.get(b, 3); OP.ld8u(b); OP.i32(b, 0x7b); OP.ne(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);

    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.get(b, 1); OP.call(b, F_SKIPWS); OP.set(b, 3);
    OP.get(b, 3); OP.get(b, 1); OP.ge_u(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.ld8u(b); OP.tee(b, 4);
    OP.i32(b, 0x7d); OP.eq(b); OP.if_(b); OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3); OP.br(b, 2); OP.end(b);
    OP.get(b, 4); OP.i32(b, 0x2c); OP.eq(b); OP.if_(b); OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3); OP.br(b, 1); OP.end(b);
    OP.get(b, 4); OP.i32(b, 0x22); OP.ne(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);

    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 13); OP.get(b, 13); OP.set(b, 3);
    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.get(b, 1); OP.ge_u(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.ld8u(b); OP.tee(b, 4);
    OP.i32(b, 0x5c); OP.eq(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 4); OP.i32(b, 0x22); OP.eq(b); OP.br_if(b, 1);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 3); OP.get(b, 13); OP.sub(b); OP.set(b, 14);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.get(b, 1); OP.call(b, F_SKIPWS); OP.set(b, 3);
    OP.get(b, 3); OP.get(b, 1); OP.ge_u(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.ld8u(b); OP.i32(b, 0x3a); OP.ne(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.get(b, 1); OP.call(b, F_SKIPWS); OP.set(b, 3);
    OP.get(b, 3); OP.get(b, 1); OP.ge_u(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.ld8u(b); OP.i32(b, 0x22); OP.ne(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);

    OP.get(b, 14); OP.i32(b, 3); OP.eq(b);
    OP.get(b, 13); OP.ld16u(b); OP.i32(b, 0x6c6f); OP.eq(b); OP.and(b);
    OP.get(b, 13); OP.ld8u(b, 2); OP.i32(b, 0x64); OP.eq(b); OP.and(b);
    OP.if_(b);
    OP.get(b, 3); OP.get(b, 1); OP.i32(b, OLD_OFF); OP.i32(b, REG_OLD_N); OP.call(b, F_SCAN); OP.tee(b, 3);
    OP.i32(b, -1); OP.eq(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.i32(b, -2); OP.eq(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.i32(b, 1); OP.set(b, 5); OP.br(b, 1);
    OP.end(b);

    OP.get(b, 14); OP.i32(b, 3); OP.eq(b);
    OP.get(b, 13); OP.ld16u(b); OP.i32(b, 0x656e); OP.eq(b); OP.and(b);
    OP.get(b, 13); OP.ld8u(b, 2); OP.i32(b, 0x77); OP.eq(b); OP.and(b);
    OP.if_(b);
    OP.get(b, 3); OP.get(b, 1); OP.i32(b, NEW_OFF); OP.i32(b, REG_NEW_M); OP.call(b, F_SCAN); OP.tee(b, 3);
    OP.i32(b, -1); OP.eq(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.i32(b, -2); OP.eq(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.i32(b, 1); OP.set(b, 6); OP.br(b, 1);
    OP.end(b);

    OP.i32(b, 3); OP.ret(b);
    OP.end(b); OP.end(b);

    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 5); OP.get(b, 6); OP.and(b); OP.eqz(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.i32(b, REG_NEXT_IN); OP.get(b, 3); OP.st32(b);
    OP.i32(b, REG_OLD_N); OP.ld32(b); OP.set(b, 7);
    OP.i32(b, REG_NEW_M); OP.ld32(b); OP.set(b, 8);

    // Prefix strip
    OP.i32(b, 0); OP.set(b, 9);
    OP.block(b); OP.loop(b);
    OP.get(b, 9); OP.get(b, 7); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 9); OP.get(b, 8); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, OLD_OFF); OP.get(b, 9); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.ld32(b, 0); OP.set(b, 13); OP.get(b, 17); OP.ld32(b, 4); OP.get(b, 13); OP.sub(b); OP.set(b, 14);
    OP.i32(b, NEW_OFF); OP.get(b, 9); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.ld32(b, 0); OP.set(b, 15); OP.get(b, 17); OP.ld32(b, 4); OP.get(b, 15); OP.sub(b); OP.set(b, 16);
    OP.get(b, 14); OP.get(b, 16); OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 13); OP.get(b, 15); OP.get(b, 14); OP.call(b, F_MEMEQ); OP.eqz(b); OP.br_if(b, 1);
    OP.get(b, 9); OP.i32(b, 1); OP.add(b); OP.set(b, 9);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    // Suffix strip
    OP.i32(b, 0); OP.set(b, 10);
    OP.block(b); OP.loop(b);
    OP.get(b, 10); OP.get(b, 7); OP.get(b, 9); OP.sub(b); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 10); OP.get(b, 8); OP.get(b, 9); OP.sub(b); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, OLD_OFF); OP.get(b, 7); OP.i32(b, 1); OP.sub(b); OP.get(b, 10); OP.sub(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.ld32(b, 0); OP.set(b, 13); OP.get(b, 17); OP.ld32(b, 4); OP.get(b, 13); OP.sub(b); OP.set(b, 14);
    OP.i32(b, NEW_OFF); OP.get(b, 8); OP.i32(b, 1); OP.sub(b); OP.get(b, 10); OP.sub(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.ld32(b, 0); OP.set(b, 15); OP.get(b, 17); OP.ld32(b, 4); OP.get(b, 15); OP.sub(b); OP.set(b, 16);
    OP.get(b, 14); OP.get(b, 16); OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 13); OP.get(b, 15); OP.get(b, 14); OP.call(b, F_MEMEQ); OP.eqz(b); OP.br_if(b, 1);
    OP.get(b, 10); OP.i32(b, 1); OP.add(b); OP.set(b, 10);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 7); OP.get(b, 9); OP.sub(b); OP.get(b, 10); OP.sub(b); OP.set(b, 11);
    OP.get(b, 8); OP.get(b, 9); OP.sub(b); OP.get(b, 10); OP.sub(b); OP.set(b, 12);

    OP.i32(b, REG_CHG_CNT); OP.i32(b, 0); OP.st32(b);
    OP.i32(b, REG_TOT_DEL); OP.i32(b, 0); OP.st32(b);
    OP.i32(b, REG_TOT_INS); OP.i32(b, 0); OP.st32(b);
    OP.i32(b, REG_CUR_O); OP.get(b, 9); OP.st32(b);
    OP.i32(b, REG_CUR_P); OP.get(b, 9); OP.st32(b);
    OP.i32(b, REG_ERR); OP.i32(b, 0); OP.st32(b);

    OP.get(b, 11); OP.get(b, 12); OP.or(b);
    OP.if_(b);
    OP.get(b, 11); OP.eqz(b);
    OP.if_(b); OP.i32(b, 0); OP.get(b, 12); OP.call(b, F_EMIT);
    OP.else_(b);
    OP.get(b, 12); OP.eqz(b);
    OP.if_(b); OP.get(b, 11); OP.i32(b, 0); OP.call(b, F_EMIT);
    OP.else_(b);
    OP.get(b, 9); OP.get(b, 11); OP.call(b, F_INTERN_A); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 9); OP.get(b, 11); OP.get(b, 12); OP.call(b, F_INTERN_B); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 11); OP.get(b, 12); OP.call(b, F_LIS_KADANE); OP.tee(b, 18);
    OP.i32(b, 0); OP.lt_s(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 11); OP.get(b, 12); OP.get(b, 18); OP.call(b, F_SOLVE_GAPS);
    OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.end(b);
    OP.end(b);
    OP.end(b);

    OP.i32(b, REG_ERR); OP.ld32(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 7); OP.get(b, 8); OP.get(b, 2); OP.call(b, F_EMIT_PATCH);
    OP.i32(b, 0);
    funcs.push(encodeFunc(new Array(16).fill(I32), b));
  }

  const wasm = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
  const tSec = [];
  uleb(tSec, types.length);
  for (const [ps, rs] of types) {
    tSec.push(0x60);
    uleb(tSec, ps.length); for (const p of ps) tSec.push(p);
    uleb(tSec, rs.length); for (const r of rs) tSec.push(r);
  }
  sec(wasm, 1, tSec);

  const iSec = [];
  uleb(iSec, 2);
  str(iSec, 'e'); str(iSec, 'f'); iSec.push(0x00); uleb(iSec, 0);
  str(iSec, 'e'); str(iSec, 'm'); iSec.push(0x02, 0x00); uleb(iSec, INIT_PAGES);
  sec(wasm, 2, iSec);

  const fSec = [];
  uleb(fSec, funcTypeIdx.length);
  for (const ti of funcTypeIdx) uleb(fSec, ti);
  sec(wasm, 3, fSec);

  const eSec = [];
  uleb(eSec, 1);
  str(eSec, 'p'); eSec.push(0x00); uleb(eSec, F_PROC);
  sec(wasm, 7, eSec);

  const cSec = [];
  uleb(cSec, funcs.length);
  for (const fn of funcs) for (let i = 0; i < fn.length; i++) cSec.push(fn[i]);
  sec(wasm, 10, cSec);

  const dSec = [];
  uleb(dSec, 1);
  dSec.push(0x00, 0x41); sleb(dSec, LIT_BASE); dSec.push(0x0b);
  uleb(dSec, dataStr.length);
  for (let i = 0; i < dataStr.length; i++) dSec.push(dataStr.charCodeAt(i));
  sec(wasm, 11, dSec);

  return Buffer.from(wasm);
}

const bytes = buildWasmBytes();
const b64 = bytes.toString('base64');

const runnerSrc = `'use strict';
// Generated by build-wasm.mjs — Pure-CJS 4.75MiB Overlaid Zero-Cold-Page Liftoff-Only 64B-SIMD WASM engine v5.
require('node:v8').setFlagsFromString('--liftoff-only');
const fs = require('node:fs');
const IN_BASE = ${IN_BASE}, IN_CAP = ${IN_CAP}, OUT_BASE = ${OUT_BASE}, INIT_PAGES = ${INIT_PAGES};
const REG_NEXT_IN = ${REG_NEXT_IN >> 2}, REG_OUT_LEN = ${REG_OUT_LEN >> 2};
const WASM = Buffer.from('${b64}', 'base64');

const inPath = (process.env.MAKEFUN_INPUT_DIR || '/input') + '/cases.json';
const outPath = (process.env.MAKEFUN_OUTPUT_DIR || '/output') + '/answers.json';

const mem = new WebAssembly.Memory({ initial: INIT_PAGES });
const u8 = new Uint8Array(mem.buffer);
const i32 = new Int32Array(mem.buffer);
const inFd = fs.openSync(inPath, 'r');
const outFd = fs.openSync(outPath, 'w');
const flush = (p, l) => { if (l > 0) fs.writeSync(outFd, u8, p, l); };
const proc = new WebAssembly.Instance(new WebAssembly.Module(WASM), { e: { f: flush, m: mem } }).exports.p;

let inPos = IN_BASE, inEnd = IN_BASE, eof = false, isFirst = 1, fb = false;
const n0 = fs.readSync(inFd, u8, IN_BASE, IN_CAP, null);
if (n0 > 0) inEnd = IN_BASE + n0; else eof = true;

for (;;) {
  if (!eof && inPos > IN_BASE && (inEnd - inPos) < 0x260000) {
    const rem = inEnd - inPos;
    if (rem > 0) u8.copyWithin(IN_BASE, inPos, inEnd);
    inPos = IN_BASE;
    inEnd = IN_BASE + rem;
    const got = fs.readSync(inFd, u8, inEnd, IN_CAP - rem, null);
    if (got > 0) inEnd += got; else eof = true;
  }
  const st = proc(inPos, inEnd, isFirst);
  if (st === 0) {
    const ol = i32[REG_OUT_LEN];
    if (ol > 0) fs.writeSync(outFd, u8, OUT_BASE, ol);
    inPos = i32[REG_NEXT_IN];
    isFirst = 0;
  } else if (st === 2) {
    if (isFirst) { u8[OUT_BASE] = 0x5b; u8[OUT_BASE + 1] = 0x5d; fs.writeSync(outFd, u8, OUT_BASE, 2); }
    else { u8[OUT_BASE] = 0x5d; fs.writeSync(outFd, u8, OUT_BASE, 1); }
    break;
  } else if (st === 1) {
    if (eof) { fb = true; break; }
    const rem = inEnd - inPos;
    if (rem >= IN_CAP) { fb = true; break; }
    if (rem > 0 && inPos !== IN_BASE) u8.copyWithin(IN_BASE, inPos, inEnd);
    inPos = IN_BASE;
    inEnd = IN_BASE + rem;
    const got = fs.readSync(inFd, u8, inEnd, IN_CAP - rem, null);
    if (got > 0) inEnd += got; else eof = true;
  } else {
    fb = true;
    break;
  }
}

fs.closeSync(inFd);
fs.closeSync(outFd);

if (fb) {
  import('./solve.js').then(({ run }) => {
    const cases = JSON.parse(fs.readFileSync(inPath, 'utf8'));
    const ans = new Array(cases.length);
    for (let i = 0; i < cases.length; i++) ans[i] = run(cases[i].input);
    fs.writeFileSync(outPath, JSON.stringify(ans));
  });
}
`;

writeFileSync(resolve(__dirname, 'r.cjs'), runnerSrc);
console.log('Built v5 d.wasm + r.cjs: wasmBytes=' + bytes.length + ', r.cjs bytes=' + runnerSrc.length);
