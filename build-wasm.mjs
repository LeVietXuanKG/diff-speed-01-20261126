// Builds v8.0 Pure-CJS 18B-TS 3.44MiB Zero-Cold-Page Overlaid Dynamic-Grow 128KB-u16-L2-HT + 16b-SInfo.tag + Zero-Branch-64b-Hash + Adaptive-LF/CRLF-64B-SIMD + 128B-SIMD-BlockSync + i32x4-Offsets + Packed-UIJ/LXY/Runs + LT_U-Myers Liftoff WASM engine.
import { writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));

const I32 = 0x7f, I64 = 0x7e, V128 = 0x7b, VOID = 0x40;

// 3.4375 MiB (55 pages) Zero-Cold-Page Overlaid Arena with IN_BASE at end + 64B tail guard!
const OLD_OFF    = 0x000400;       // 40961 * 4 = 160 KiB (ends 0x028404)
const NEW_OFF    = 0x028410;       // 40961 * 4 = 160 KiB (ends 0x050414)
// Live during emitPatch (160 KiB total — overlaid by UIJ_BASE during LIS & KAD_P_BASE during Kadane!):
const UIJ_BASE   = 0x050420;       // 40960 * 4 = 160 KiB packed (ui<<16)|uj (ends 0x078420)
const KAD_P_BASE = UIJ_BASE;       // 20000 * 4 = 80 KiB packed (pB<<16)|pA (2 x i16)
const CHG_BASE   = UIJ_BASE;       // 20480 * 8 = 160 KiB (4 x u16: oldStart, newStart, del, ins)
// Dead region during emitPatch: 0x078420..0x106420 (568 KiB) -> Overlaid as OUT_BASE!
const ARR_A      = 0x078420;       // 40960 * 2 = 80 KiB (ends 0x08C420)
const ARR_B      = 0x08C420;       // 40960 * 2 = 80 KiB (ends 0x0A0420)
const ID_FLAGS   = 0x0A0420;       // 40960 * 1 = 40 KiB -> L1-resident! (ends 0x0AA420)
// Scan-phase arrays (0x0AA420..0x106420 = 368 KiB), aggressively overlaid across LIS / Kadane / Myers!
const HT_BASE    = 0x0AA420;       // 65536 * 2 = 128 KiB u16 L2-resident HT (ends 0x0CA420)
const ID_SINFO   = 0x0CA420;       // 40960 * 4 = 160 KiB packed (tag16<<16)|pos (ends 0x0F2420)
const ID_POS_B   = 0x0F2420;       // 40960 * 2 = 80 KiB (ends 0x106420)
// Overlays inside dead HT + ID_SINFO + ID_POS_B:
const LXY_BASE   = 0x0AA420;       // 40960 * 4 = 160 KiB packed (ly<<16)|lx (ends 0x0D2420)
const RUNS_BASE  = 0x0AA420;       // 20000 * 8 = 160 KiB packed [lx, ly, rlen, rspan] (ends 0x0D1520)
const PREV_BASE  = 0x0D2420;       // 40960 * 2 = 80 KiB u16 (ends 0x0E6420)
const RGAP_BASE  = 0x0D2420;       // 20000 * 4 = 80 KiB (2 x i16) (ends 0x0E5CA0)
const MYERS_V    = 0x0D2420;       // 3076 * 4 = 12,304 B
const MYERS_H    = 0x0D2420 + 0x3100; // 3076 * 4 = 12,304 B
const MYERS_NODES = 0x0D2420 + 0x6200; // 188 KiB -> 23,500 nodes (ends 0x106420)!
const OUT_BASE   = ARR_A;          // 0x078420..0x106420: 568 KiB -> 1 single writeSync per case (4 total vs 12)!
const OUT_CAP    = 0x08E000;       // 568 KiB
// Input buffer at END of arena -> mem.grow extends IN_CAP in-place with ZERO fallback + 64B tail guard!
const IN_BASE    = 0x106440;
const INIT_PAGES = 56;             // 56 * 64 KiB = 3.50 MiB -> INIT_IN_CAP = 2,595,712 B (> 2,540,038 B JSON g-0003!)
const INIT_IN_CAP = INIT_PAGES * 65536 - IN_BASE - 64;

const MYERS_MAX_D = 1536;
const MYERS_MAX_NODES = 23000;
const MYERS_SENTINEL = -0x40000000; // LT_U-Myers sentinel: (SENTINEL+1)<u N and (SENTINEL-k)<u M both FALSE!
const MAX_LINES = 40956;
const MAX_IDS = 40900;
const MAX_RUNS = 19990;
const MAX_CHANGES = 20400;

const REG_NEXT_IN  = 0x04;
const REG_OUT_LEN  = 0x08;
const REG_GEN      = 0x0c;
const REG_CHG_CNT  = 0x10;
const REG_CUR_O    = 0x14;
const REG_CUR_P    = 0x18;
const REG_TOT_DEL  = 0x1c;
const REG_TOT_INS  = 0x20;
const REG_NODE_LEN = 0x24;
const REG_OUT_POS  = 0x28;
const REG_OLD_N    = 0x2c;
const REG_NEW_M    = 0x30;
const REG_ERR      = 0x34;
const REG_NEXT_ID  = 0x38;
const REG_PRED_A   = 0x3c;
const REG_IS_CRLF  = 0x40;
const REG_TMP_DIG  = 0x60;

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
  st64: (b, off = 0, align = 0) => { b.push(0x37); uleb(b, align); uleb(b, off); },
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
  eq64: (b) => b.push(0x51),
  ne64: (b) => b.push(0x52),
  ctz: (b) => b.push(0x68),
  add: (b) => b.push(0x6a),
  sub: (b) => b.push(0x6b),
  div_u: (b) => b.push(0x6e),
  rem_u: (b) => b.push(0x70),
  and: (b) => b.push(0x71),
  or: (b) => b.push(0x72),
  xor: (b) => b.push(0x73),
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
  wrap32: (b) => b.push(0xa7),
  ext64u: (b) => b.push(0xad),
  mcopy: (b) => b.push(0xfc, 0x0a, 0x00, 0x00),
  mfill: (b) => b.push(0xfc, 0x0b, 0x00),
  v128_load: (b, off = 0) => { b.push(0xfd, 0x00, 0x00); uleb(b, off); },
  v128_store: (b, off = 0) => { b.push(0xfd, 0x0b, 0x00); uleb(b, off); },
  i8x16_splat: (b) => b.push(0xfd, 0x0f),
  i32x4_splat: (b) => b.push(0xfd, 0x11),
  i8x16_eq: (b) => b.push(0xfd, 0x23),
  v128_and: (b) => b.push(0xfd, 0x4e),
  v128_andnot: (b) => b.push(0xfd, 0x4f),
  v128_or: (b) => b.push(0xfd, 0x50),
  i8x16_bitmask: (b) => b.push(0xfd, 0x64),
  i32x4_add: (b) => b.push(0xfd, 0xae, 0x01),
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
  const F_INTERN_A_TAIL = 7;
  const F_INTERN_B_MISS = 8;
  const F_EMIT = 9;
  const F_MYERS = 10;
  const F_SCAN_INTERN_A = 11;
  const F_SCAN_INTERN_B = 12;
  const F_LIS_KADANE = 13;
  const F_SOLVE_GAPS = 14;
  const F_EMIT_RANGE = 15;
  const F_EMIT_PATCH = 16;
  const F_PROC = 17;

  const types = [
    [[I32, I32], []],                       // 0
    [[I32, I32, I32], [I32]],               // 1
    [[I32], []],                            // 2
    [[I32, I32], [I32]],                    // 3
    [[I32, I32, I32, I32], [I32]],          // 4
    [[I32, I32, I32], []],                  // 5
    [[I32, I32, I32, I32, I32], []],        // 6
  ];
  const funcTypeIdx = [
    1, // 1: memEq
    2, // 2: flushIfNeeded
    2, // 3: writeU32
    0, // 4: writeCopy
    5, // 5: writeLine
    3, // 6: skipWs
    1, // 7: internATail
    1, // 8: internBMiss
    0, // 9: emitChange
    4, // 10: myersGap
    3, // 11: scanOldAndInternA
    1, // 12: scanNewAndSpanSyncB
    1, // 13: runLisKadane
    4, // 14: solveGaps
    6, // 15: emitRange
    5, // 16: emitPatch
    1, // 17: processCase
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

  // Ultra-fast 1-Branch 1-Multiply 64-bit hash -> slotL (top 16b) AND tagShiftL (high 16b = tag16 << 16)!
  // Uses 64B guard padding at end of linear memory so ld64(off) for len=1..7 is ALWAYS safe and branchless!
  const emitSlotAndTag = (b, offL, lenL, slotL, tagShiftL) => {
    OP.get(b, lenL); OP.i32(b, 8); OP.ge_u(b);
    OP.if_(b, I64);
    OP.get(b, offL); OP.ld64(b, 0, 0);
    OP.get(b, offL); OP.get(b, lenL); OP.add(b); OP.i32(b, 8); OP.sub(b); OP.ld64(b, 0, 0);
    OP.xor64(b);
    OP.get(b, lenL); OP.ext64u(b); OP.i64(b, 32n); OP.shl64(b); OP.xor64(b);
    OP.else_(b);
    // Zero-branch exact mask for len in 1..7: ld64(off) << ((8 - len) << 3) ^ len!
    OP.get(b, offL); OP.ld64(b, 0, 0);
    OP.i32(b, 8); OP.get(b, lenL); OP.sub(b); OP.i32(b, 3); OP.shl(b); OP.ext64u(b);
    OP.shl64(b);
    OP.get(b, lenL); OP.ext64u(b); OP.xor64(b);
    OP.end(b);
    OP.i64(b, 0x9e3779b97f4a7c15n); OP.mul64(b);
    // Top 32 bits hold (slot16 << 16) | tag16! Extract via one shr64_u(32) + wrap32!
    OP.i64(b, 32n); OP.shr64_u(b); OP.wrap32(b); OP.tee(b, tagShiftL);
    OP.i32(b, 16); OP.shr_u(b); OP.set(b, slotL);
    // Shift tag16 into upper 16 bits for direct comparison with (sinfo & 0xffff0000)!
    OP.get(b, tagShiftL); OP.i32(b, 16); OP.shl(b); OP.set(b, tagShiftL);
  };

  // Zero-branch <=8B, 2-load <=16B, SIMD >16B inline equality!
  const emitInlineEq = (b, p1L, p2L, lenL) => {
    OP.get(b, lenL); OP.i32(b, 8); OP.le_u(b);
    OP.if_(b, I32);
    OP.get(b, p1L); OP.ld64(b, 0, 0);
    OP.get(b, p2L); OP.ld64(b, 0, 0);
    OP.xor64(b);
    OP.i32(b, 8); OP.get(b, lenL); OP.sub(b); OP.i32(b, 3); OP.shl(b); OP.ext64u(b);
    OP.shl64(b);
    OP.eqz64(b);
    OP.else_(b);
    OP.get(b, lenL); OP.i32(b, 16); OP.le_u(b);
    OP.if_(b, I32);
    OP.get(b, p1L); OP.ld64(b, 0, 0); OP.get(b, p2L); OP.ld64(b, 0, 0); OP.eq64(b);
    OP.get(b, p1L); OP.get(b, lenL); OP.add(b); OP.i32(b, 8); OP.sub(b); OP.ld64(b, 0, 0);
    OP.get(b, p2L); OP.get(b, lenL); OP.add(b); OP.i32(b, 8); OP.sub(b); OP.ld64(b, 0, 0); OP.eq64(b);
    OP.and(b);
    OP.else_(b);
    OP.get(b, p1L); OP.get(b, p2L); OP.get(b, lenL); OP.call(b, F_MEMEQ);
    OP.end(b);
    OP.end(b);
  };

  // 1: memEq128(p1=0, p2=1, len=2) -> i32 (called for len > 16; also safe for any len >= 1!)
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
    OP.get(b, 2); OP.eqz(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 0); OP.ld64(b, 0, 0); OP.get(b, 1); OP.ld64(b, 0, 0); OP.xor64(b);
    OP.i32(b, 8); OP.get(b, 2); OP.sub(b); OP.i32(b, 3); OP.shl(b); OP.ext64u(b); OP.shl64(b); OP.eqz64(b);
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

  // 5: writeLine(op=0, ptr=1, len=2) -> void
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
    OP.get(b, 3); OP.i32(b, OFF_BARE); OP.ld32(b, 0, 0); OP.st32(b, 0, 0);
    OP.get(b, 3); OP.i32(b, OFF_BARE); OP.ld8u(b, 4); OP.st8(b, 4);
    OP.get(b, 3); OP.i32(b, 5); OP.add(b); OP.set(b, 3);
    OP.else_(b);
    OP.get(b, 1); OP.get(b, 2); OP.add(b); OP.i32(b, 2); OP.sub(b); OP.ld16u(b); OP.i32(b, 0x6e5c); OP.ne(b);
    OP.if_(b);
    OP.get(b, 3); OP.i32(b, OFF_BARE); OP.ld32(b, 0, 0); OP.st32(b, 0, 0);
    OP.get(b, 3); OP.i32(b, OFF_BARE); OP.ld8u(b, 4); OP.st8(b, 4);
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

  // 7: internATail(off=0, len=1, idxPos=2) -> id (u16 L2-HT + 16b SInfo.tag!)
  // Locals: 3=slot, 4=htPtr, 5=id, 6=p1, 7=offPtr, 8=tagShift, 9=sinfo
  {
    const b = [];
    OP.get(b, 1); OP.i32(b, 65530); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    emitSlotAndTag(b, 0, 1, 3, 8);

    OP.block(b); OP.loop(b);
    OP.i32(b, HT_BASE); OP.get(b, 3); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.tee(b, 4);
    OP.ld16u(b); OP.tee(b, 5);
    OP.eqz(b);
    OP.if_(b);
    OP.i32(b, REG_NEXT_ID); OP.ld32(b); OP.tee(b, 5);
    OP.i32(b, MAX_IDS); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    OP.i32(b, REG_NEXT_ID); OP.get(b, 5); OP.i32(b, 1); OP.add(b); OP.st32(b);
    OP.get(b, 4); OP.get(b, 5); OP.st16(b);
    OP.i32(b, ID_FLAGS); OP.get(b, 5); OP.add(b); OP.i32(b, 0x01); OP.st8(b);
    OP.i32(b, ID_SINFO); OP.get(b, 5); OP.i32(b, 2); OP.shl(b); OP.add(b);
    OP.get(b, 8); OP.get(b, 2); OP.or(b); OP.st32(b);
    OP.get(b, 5); OP.ret(b);
    OP.end(b);

    // 1-load SInfo tag filter: rejects 99.998% of collisions without touching OLD_OFF or IN_BUF!
    OP.i32(b, ID_SINFO); OP.get(b, 5); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.tee(b, 9);
    OP.i32(b, 0xffff0000); OP.and(b); OP.get(b, 8); OP.eq(b);
    OP.if_(b);
    OP.i32(b, OLD_OFF); OP.get(b, 9); OP.i32(b, 0xffff); OP.and(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 7);
    OP.ld32(b, 0); OP.set(b, 6);
    OP.get(b, 7); OP.ld32(b, 4); OP.get(b, 6); OP.sub(b); OP.get(b, 1); OP.eq(b);
    OP.if_(b);
    emitInlineEq(b, 6, 0, 1);
    OP.if_(b);
    OP.i32(b, ID_FLAGS); OP.get(b, 5); OP.add(b); OP.tee(b, 7); OP.ld8u(b); OP.i32(b, 1); OP.eq(b);
    OP.if_(b); OP.get(b, 7); OP.i32(b, 3); OP.st8(b); OP.end(b);
    OP.get(b, 5); OP.ret(b);
    OP.end(b);
    OP.end(b);
    OP.end(b);

    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.i32(b, 0xffff); OP.and(b); OP.set(b, 3);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.i32(b, -1);
    funcs.push(encodeFunc([I32, I32, I32, I32, I32, I32, I32], b));
  }

  // 8: internBMiss(off=0, len=1, idxPos=2) -> id (u16 L2-HT + 16b SInfo.tag!)
  // Locals: 3=slot, 4=htPtr, 5=id, 6=p1/offPtr, 7=flags, 8=pos, 9=tagShift, 10=sinfo
  {
    const b = [];
    OP.get(b, 1); OP.i32(b, 65530); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    emitSlotAndTag(b, 0, 1, 3, 9);

    OP.block(b); OP.loop(b);
    OP.i32(b, HT_BASE); OP.get(b, 3); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.tee(b, 4);
    OP.ld16u(b); OP.tee(b, 5);
    OP.eqz(b);
    OP.if_(b);
    OP.i32(b, REG_NEXT_ID); OP.ld32(b); OP.tee(b, 5);
    OP.i32(b, MAX_IDS); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    OP.i32(b, REG_NEXT_ID); OP.get(b, 5); OP.i32(b, 1); OP.add(b); OP.st32(b);
    OP.get(b, 4); OP.get(b, 5); OP.st16(b);
    OP.i32(b, ID_FLAGS); OP.get(b, 5); OP.add(b); OP.i32(b, 0x10); OP.st8(b);
    OP.i32(b, ID_SINFO); OP.get(b, 5); OP.i32(b, 2); OP.shl(b); OP.add(b);
    OP.get(b, 9); OP.get(b, 2); OP.or(b); OP.st32(b);
    OP.i32(b, ID_POS_B); OP.get(b, 5); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.get(b, 2); OP.st16(b);
    OP.get(b, 5); OP.ret(b);
    OP.end(b);

    OP.i32(b, ID_SINFO); OP.get(b, 5); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.tee(b, 10);
    OP.i32(b, 0xffff0000); OP.and(b); OP.get(b, 9); OP.eq(b);
    OP.if_(b);
    OP.get(b, 10); OP.i32(b, 0xffff); OP.and(b); OP.set(b, 8);
    OP.i32(b, ID_FLAGS); OP.get(b, 5); OP.add(b); OP.ld8u(b); OP.tee(b, 7);
    OP.i32(b, 1); OP.and(b);
    OP.if_(b, I32); OP.i32(b, OLD_OFF);
    OP.else_(b); OP.i32(b, NEW_OFF); OP.end(b);
    OP.get(b, 8); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 6);
    OP.ld32(b, 4); OP.get(b, 6); OP.ld32(b, 0); OP.tee(b, 6); OP.sub(b); OP.get(b, 1); OP.eq(b);
    OP.if_(b);
    emitInlineEq(b, 6, 0, 1);
    OP.if_(b);
    OP.get(b, 7); OP.i32(b, 0x01); OP.eq(b);
    OP.if_(b); OP.i32(b, REG_PRED_A); OP.get(b, 8); OP.i32(b, 1); OP.add(b); OP.st32(b); OP.end(b);
    OP.get(b, 7); OP.i32(b, 0x30); OP.and(b); OP.i32(b, 0x30); OP.ne(b);
    OP.if_(b);
    OP.i32(b, ID_POS_B); OP.get(b, 5); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.get(b, 2); OP.st16(b);
    OP.i32(b, ID_FLAGS); OP.get(b, 5); OP.add(b);
    OP.get(b, 7); OP.get(b, 7); OP.i32(b, 0x10); OP.and(b); OP.i32(b, 1); OP.shl(b); OP.or(b); OP.i32(b, 0x10); OP.or(b);
    OP.st8(b);
    OP.end(b);
    OP.get(b, 5); OP.ret(b);
    OP.end(b);
    OP.end(b);
    OP.end(b);

    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.i32(b, 0xffff); OP.and(b); OP.set(b, 3);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.i32(b, -1);
    funcs.push(encodeFunc([I32, I32, I32, I32, I32, I32, I32, I32], b));
  }

  // 9: emitChange(dels=0, ins=1) -> void (Packed 8-byte CHG_BASE: 4 x u16 [o, p, del, ins])
  {
    const b = [];
    OP.get(b, 0); OP.get(b, 1); OP.or(b); OP.eqz(b);
    OP.if_(b); OP.ret(b); OP.end(b);
    OP.i32(b, REG_CUR_O); OP.ld32(b); OP.set(b, 4);
    OP.i32(b, REG_CUR_P); OP.ld32(b); OP.set(b, 5);
    OP.i32(b, REG_CHG_CNT); OP.ld32(b); OP.tee(b, 2);
    OP.if_(b);
    OP.i32(b, CHG_BASE); OP.get(b, 2); OP.i32(b, 1); OP.sub(b); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 3);
    OP.ld16u(b, 0); OP.get(b, 3); OP.ld16u(b, 4); OP.add(b); OP.get(b, 4); OP.eq(b);
    OP.get(b, 3); OP.ld16u(b, 2); OP.get(b, 3); OP.ld16u(b, 6); OP.add(b); OP.get(b, 5); OP.eq(b);
    OP.and(b);
    OP.if_(b);
    OP.get(b, 3); OP.get(b, 3); OP.ld16u(b, 4); OP.get(b, 0); OP.add(b); OP.st16(b, 4);
    OP.get(b, 3); OP.get(b, 3); OP.ld16u(b, 6); OP.get(b, 1); OP.add(b); OP.st16(b, 6);
    OP.i32(b, REG_CUR_O); OP.get(b, 4); OP.get(b, 0); OP.add(b); OP.st32(b);
    OP.i32(b, REG_CUR_P); OP.get(b, 5); OP.get(b, 1); OP.add(b); OP.st32(b);
    OP.i32(b, REG_TOT_DEL); OP.i32(b, REG_TOT_DEL); OP.ld32(b); OP.get(b, 0); OP.add(b); OP.st32(b);
    OP.i32(b, REG_TOT_INS); OP.i32(b, REG_TOT_INS); OP.ld32(b); OP.get(b, 1); OP.add(b); OP.st32(b);
    OP.ret(b);
    OP.end(b);
    OP.end(b);
    OP.get(b, 2); OP.i32(b, MAX_CHANGES); OP.ge_u(b);
    OP.if_(b); OP.i32(b, REG_ERR); OP.i32(b, 1); OP.st32(b); OP.ret(b); OP.end(b);
    OP.i32(b, CHG_BASE); OP.get(b, 2); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 3);
    OP.get(b, 4); OP.st16(b, 0);
    OP.get(b, 3); OP.get(b, 5); OP.st16(b, 2);
    OP.get(b, 3); OP.get(b, 0); OP.st16(b, 4);
    OP.get(b, 3); OP.get(b, 1); OP.st16(b, 6);
    OP.i32(b, REG_CHG_CNT); OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.st32(b);
    OP.i32(b, REG_CUR_O); OP.get(b, 4); OP.get(b, 0); OP.add(b); OP.st32(b);
    OP.i32(b, REG_CUR_P); OP.get(b, 5); OP.get(b, 1); OP.add(b); OP.st32(b);
    OP.i32(b, REG_TOT_DEL); OP.i32(b, REG_TOT_DEL); OP.ld32(b); OP.get(b, 0); OP.add(b); OP.st32(b);
    OP.i32(b, REG_TOT_INS); OP.i32(b, REG_TOT_INS); OP.ld32(b); OP.get(b, 1); OP.add(b); OP.st32(b);
    funcs.push(encodeFunc([I32, I32, I32, I32], b));
  }

  // 10: myersGap(a0=0, a1=1, b0=2, b1=3) -> i32 (Dead-Peel + LT_U-Myers with SENTINEL=-0x40000000!)
  {
    const b = [];
    OP.get(b, 0); OP.get(b, 1); OP.eq(b);
    OP.if_(b); OP.i32(b, 0); OP.get(b, 3); OP.get(b, 2); OP.sub(b); OP.call(b, F_EMIT); OP.i32(b, REG_ERR); OP.ld32(b); OP.ret(b); OP.end(b);
    OP.get(b, 2); OP.get(b, 3); OP.eq(b);
    OP.if_(b); OP.get(b, 1); OP.get(b, 0); OP.sub(b); OP.i32(b, 0); OP.call(b, F_EMIT); OP.i32(b, REG_ERR); OP.ld32(b); OP.ret(b); OP.end(b);

    // Looped O(1) Dead-Prefix + Common-Prefix stripping
    OP.block(b); OP.loop(b);
    OP.i32(b, 0); OP.set(b, 5);
    OP.block(b); OP.loop(b);
    OP.get(b, 0); OP.get(b, 1); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ID_FLAGS); OP.i32(b, ARR_A); OP.get(b, 0); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.add(b); OP.ld8u(b);
    OP.i32(b, 16); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.set(b, 0);
    OP.get(b, 5); OP.i32(b, 1); OP.add(b); OP.set(b, 5);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 6);
    OP.block(b); OP.loop(b);
    OP.get(b, 2); OP.get(b, 3); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ID_FLAGS); OP.i32(b, ARR_B); OP.get(b, 2); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.add(b); OP.ld8u(b);
    OP.i32(b, 1); OP.and(b); OP.br_if(b, 1);
    OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.set(b, 2);
    OP.get(b, 6); OP.i32(b, 1); OP.add(b); OP.set(b, 6);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 5); OP.get(b, 6); OP.or(b);
    OP.if_(b); OP.get(b, 5); OP.get(b, 6); OP.call(b, F_EMIT); OP.end(b);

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

    OP.get(b, 5); OP.get(b, 6); OP.or(b); OP.get(b, 4); OP.or(b); OP.eqz(b); OP.br_if(b, 1);
    OP.get(b, 0); OP.get(b, 1); OP.ge_u(b);
    OP.get(b, 2); OP.get(b, 3); OP.ge_u(b); OP.or(b); OP.br_if(b, 1);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 7);
    OP.block(b); OP.loop(b);
    OP.get(b, 1); OP.get(b, 0); OP.le_u(b); OP.br_if(b, 1);
    OP.i32(b, ID_FLAGS); OP.i32(b, ARR_A); OP.get(b, 1); OP.i32(b, 1); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.add(b); OP.ld8u(b);
    OP.i32(b, 16); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 1); OP.i32(b, 1); OP.sub(b); OP.set(b, 1);
    OP.get(b, 7); OP.i32(b, 1); OP.add(b); OP.set(b, 7);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 8);
    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.get(b, 2); OP.le_u(b); OP.br_if(b, 1);
    OP.i32(b, ID_FLAGS); OP.i32(b, ARR_B); OP.get(b, 3); OP.i32(b, 1); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.add(b); OP.ld8u(b);
    OP.i32(b, 1); OP.and(b); OP.br_if(b, 1);
    OP.get(b, 3); OP.i32(b, 1); OP.sub(b); OP.set(b, 3);
    OP.get(b, 8); OP.i32(b, 1); OP.add(b); OP.set(b, 8);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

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
    OP.get(b, 29); OP.i32(b, 4); OP.sub(b); OP.i32(b, MYERS_SENTINEL); OP.st32(b, 0);
    OP.get(b, 29); OP.i32(b, MYERS_SENTINEL); OP.st32(b, 4);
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
    OP.i32(b, MYERS_V); OP.get(b, 12); OP.get(b, 13); OP.sub(b); OP.i32(b, 1); OP.sub(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.i32(b, MYERS_SENTINEL); OP.st32(b);
    OP.i32(b, MYERS_V); OP.get(b, 12); OP.get(b, 13); OP.add(b); OP.i32(b, 1); OP.add(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.i32(b, MYERS_SENTINEL); OP.st32(b);

    OP.i32(b, 0); OP.get(b, 13); OP.sub(b); OP.set(b, 14);
    OP.block(b); OP.loop(b);
    OP.get(b, 14); OP.get(b, 13); OP.gt_s(b); OP.br_if(b, 1);

    OP.get(b, 12); OP.get(b, 14); OP.add(b); OP.set(b, 15);
    OP.i32(b, MYERS_V); OP.get(b, 15); OP.i32(b, 1); OP.sub(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 29);
    OP.ld32(b); OP.set(b, 16);
    OP.get(b, 29); OP.i32(b, MYERS_SENTINEL); OP.st32(b);
    OP.i32(b, MYERS_H); OP.get(b, 15); OP.i32(b, 1); OP.sub(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.set(b, 17);
    OP.i32(b, MYERS_V); OP.get(b, 15); OP.i32(b, 1); OP.add(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.set(b, 18);
    OP.i32(b, MYERS_H); OP.get(b, 15); OP.i32(b, 1); OP.add(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.set(b, 19);

    // LT_U-Myers: single unsigned lt_u checks BOTH != SENTINEL AND bounds!
    OP.get(b, 16); OP.i32(b, 1); OP.add(b); OP.tee(b, 20); OP.get(b, 9); OP.lt_u(b);
    OP.eqz(b); OP.if_(b); OP.i32(b, MYERS_SENTINEL); OP.set(b, 20); OP.end(b);

    OP.get(b, 18); OP.get(b, 14); OP.sub(b); OP.get(b, 10); OP.lt_u(b);
    OP.if_(b, I32); OP.get(b, 18);
    OP.else_(b); OP.i32(b, MYERS_SENTINEL); OP.end(b); OP.set(b, 21);

    OP.get(b, 20); OP.i32(b, MYERS_SENTINEL); OP.eq(b);
    OP.get(b, 21); OP.i32(b, MYERS_SENTINEL); OP.eq(b); OP.and(b);
    OP.if_(b);
    OP.i32(b, MYERS_V); OP.get(b, 15); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.i32(b, MYERS_SENTINEL); OP.st32(b);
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

  // 11: scanOldAndInternA(p=0, end=1) -> nextPos (-1 need more, -2 fallback)
  // Adaptive LF (lean 5-op 64B SIMD) vs CRLF (CRLF-immune 64B SIMD) + 128KB u16 L2-HT + 16b SInfo.tag!
  // Locals:
  //   i32: 2=lineIdx, 3=offPtr, 4=arrPtr, 5=lineStart, 6=lineEnd, 7=lineLen, 8=bsPos/tagShift, 9=ch/sinfo,
  //        10=bit, 11=nextId, 12=slot, 13=htPtr, 14=id, 15=p1, 16=offRef, 17=isCRLF, 18=qTmp
  //   i64: 19=mask64
  //   v128: 20=vBS, 21=vQ, 22=vN, 23=vR, 24=vCur, 25=vNxt, 26=vBsEq, 27=vIsN, 28=vStop
  {
    const b = [];
    OP.i32(b, REG_GEN); OP.ld32(b);
    OP.if_(b);
    OP.i32(b, HT_BASE); OP.i32(b, 0); OP.i32(b, 65536 * 2); OP.mfill(b);
    OP.else_(b);
    OP.i32(b, REG_GEN); OP.i32(b, 1); OP.st32(b);
    OP.end(b);
    OP.i32(b, 1); OP.set(b, 11);

    // Peek first escape in first 256 bytes to classify LF vs CRLF in ~50ns!
    OP.i32(b, 0); OP.set(b, 17);
    OP.get(b, 0); OP.set(b, 18);
    OP.get(b, 0); OP.i32(b, 256); OP.add(b); OP.set(b, 6);
    OP.get(b, 1); OP.i32(b, 2); OP.sub(b); OP.tee(b, 7);
    OP.get(b, 6); OP.lt_s(b); OP.if_(b); OP.get(b, 7); OP.set(b, 6); OP.end(b);
    OP.block(b); OP.loop(b);
    OP.get(b, 18); OP.get(b, 6); OP.ge_s(b); OP.br_if(b, 1);
    OP.get(b, 18); OP.ld8u(b); OP.tee(b, 9);
    OP.i32(b, 0x22); OP.eq(b); OP.br_if(b, 1);
    OP.get(b, 9); OP.i32(b, 0x5c); OP.eq(b);
    OP.if_(b);
    OP.get(b, 18); OP.ld8u(b, 1); OP.i32(b, 0x72); OP.eq(b);
    OP.if_(b); OP.i32(b, 1); OP.set(b, 17); OP.end(b);
    OP.br(b, 2);
    OP.end(b);
    OP.get(b, 18); OP.i32(b, 1); OP.add(b); OP.set(b, 18);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.i32(b, REG_IS_CRLF); OP.get(b, 17); OP.st32(b);

    OP.i32(b, 0); OP.set(b, 2);
    OP.i32(b, OLD_OFF); OP.tee(b, 3); OP.get(b, 0); OP.st32(b);
    OP.i32(b, ARR_A); OP.set(b, 4);
    OP.get(b, 0); OP.set(b, 5);
    OP.i32(b, 0x5c); OP.i8x16_splat(b); OP.set(b, 20); // '\\'
    OP.i32(b, 0x22); OP.i8x16_splat(b); OP.set(b, 21); // '"'

    // Inline intern body (expects lineStart=5, lineEnd=6, lineLen=7 already set!):
    const emitInternAInline = () => {
      OP.get(b, 7); OP.i32(b, 65530); OP.ge_u(b);
      OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
      OP.get(b, 3); OP.i32(b, 4); OP.add(b); OP.tee(b, 3); OP.get(b, 6); OP.st32(b);
      emitSlotAndTag(b, 5, 7, 12, 8);
      OP.block(b); OP.loop(b);
      OP.i32(b, HT_BASE); OP.get(b, 12); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.tee(b, 13);
      OP.ld16u(b); OP.tee(b, 14);
      OP.eqz(b);
      OP.if_(b);
      OP.get(b, 11); OP.i32(b, MAX_IDS); OP.ge_u(b);
      OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
      OP.get(b, 11); OP.set(b, 14);
      OP.get(b, 11); OP.i32(b, 1); OP.add(b); OP.set(b, 11);
      OP.get(b, 13); OP.get(b, 14); OP.st16(b);
      OP.i32(b, ID_FLAGS); OP.get(b, 14); OP.add(b); OP.i32(b, 0x01); OP.st8(b);
      OP.i32(b, ID_SINFO); OP.get(b, 14); OP.i32(b, 2); OP.shl(b); OP.add(b);
      OP.get(b, 8); OP.get(b, 2); OP.or(b); OP.st32(b);
      OP.br(b, 2);
      OP.end(b);
      OP.i32(b, ID_SINFO); OP.get(b, 14); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.tee(b, 9);
      OP.i32(b, 0xffff0000); OP.and(b); OP.get(b, 8); OP.eq(b);
      OP.if_(b);
      OP.i32(b, OLD_OFF); OP.get(b, 9); OP.i32(b, 0xffff); OP.and(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 16);
      OP.ld32(b, 4); OP.get(b, 16); OP.ld32(b, 0); OP.tee(b, 15); OP.sub(b); OP.get(b, 7); OP.eq(b);
      OP.if_(b);
      emitInlineEq(b, 15, 5, 7);
      OP.if_(b);
      OP.i32(b, ID_FLAGS); OP.get(b, 14); OP.add(b); OP.tee(b, 16); OP.ld8u(b); OP.i32(b, 1); OP.eq(b);
      OP.if_(b); OP.get(b, 16); OP.i32(b, 3); OP.st8(b); OP.end(b);
      OP.br(b, 4);
      OP.end(b);
      OP.end(b);
      OP.end(b);
      OP.get(b, 12); OP.i32(b, 1); OP.add(b); OP.i32(b, 0xffff); OP.and(b); OP.set(b, 12);
      OP.br(b, 0);
      OP.end(b); OP.end(b);
      OP.get(b, 4); OP.get(b, 14); OP.st16(b);
      OP.get(b, 4); OP.i32(b, 2); OP.add(b); OP.set(b, 4);
      OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.set(b, 2);
      OP.get(b, 6); OP.set(b, 5);
    };

    OP.get(b, 17);
    OP.if_(b);
    // === PATH A: CRLF-IMMUNE 64B SIMD128 ===
    OP.i32(b, 0x6e); OP.i8x16_splat(b); OP.set(b, 22); // 'n'
    OP.i32(b, 0x72); OP.i8x16_splat(b); OP.set(b, 23); // 'r'
    const emitLaneCRLF = (off, first) => {
      OP.get(b, 0); OP.v128_load(b, off); OP.tee(b, 24);
      OP.get(b, 21); OP.i8x16_eq(b);
      OP.get(b, 24); OP.get(b, 20); OP.i8x16_eq(b); OP.tee(b, 26);
      OP.get(b, 0); OP.v128_load(b, off + 1); OP.tee(b, 25);
      OP.get(b, 22); OP.i8x16_eq(b); OP.tee(b, 27);
      OP.get(b, 25); OP.get(b, 23); OP.i8x16_eq(b);
      OP.v128_or(b); OP.v128_andnot(b); OP.v128_or(b);
      if (first) OP.set(b, 28);
      else { OP.get(b, 28); OP.v128_or(b); OP.set(b, 28); }
      OP.get(b, 26); OP.get(b, 27); OP.v128_and(b); OP.i8x16_bitmask(b); OP.ext64u(b);
      if (off === 0) OP.set(b, 19);
      else { OP.i64(b, BigInt(off)); OP.shl64(b); OP.get(b, 19); OP.or64(b); OP.set(b, 19); }
    };
    OP.block(b); OP.loop(b);
    OP.get(b, 0); OP.i32(b, 65); OP.add(b); OP.get(b, 1); OP.gt_u(b); OP.br_if(b, 1);
    emitLaneCRLF(0, true);
    emitLaneCRLF(16, false);
    emitLaneCRLF(32, false);
    emitLaneCRLF(48, false);
    OP.get(b, 28); OP.i8x16_bitmask(b); OP.br_if(b, 1);
    OP.get(b, 19); OP.eqz64(b);
    OP.if_(b); OP.get(b, 0); OP.i32(b, 64); OP.add(b); OP.set(b, 0); OP.br(b, 1); OP.end(b);
    OP.block(b); OP.loop(b);
    OP.get(b, 19); OP.ctz64(b); OP.wrap32(b); OP.set(b, 10);
    OP.get(b, 2); OP.i32(b, MAX_LINES); OP.ge_u(b); OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
    OP.get(b, 0); OP.get(b, 10); OP.add(b); OP.i32(b, 2); OP.add(b); OP.tee(b, 6);
    OP.get(b, 5); OP.sub(b); OP.set(b, 7);
    emitInternAInline();
    OP.get(b, 19); OP.get(b, 19); OP.i64(b, 1n); OP.sub64(b); OP.and64(b); OP.tee(b, 19);
    OP.eqz64(b); OP.eqz(b); OP.br_if(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 0); OP.i32(b, 64); OP.add(b); OP.set(b, 0);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.else_(b);
    // === PATH B: ULTRA-LEAN 5-OP 64B SIMD128 FOR LF TEXTS (75% OF CASES!) ===
    const emitLaneLF = (off) => {
      OP.get(b, 0); OP.v128_load(b, off); OP.tee(b, 24);
      OP.get(b, 21); OP.i8x16_eq(b);
      OP.get(b, 24); OP.get(b, 20); OP.i8x16_eq(b);
      OP.v128_or(b); OP.i8x16_bitmask(b); OP.ext64u(b);
      if (off === 0) OP.set(b, 19);
      else { OP.i64(b, BigInt(off)); OP.shl64(b); OP.get(b, 19); OP.or64(b); OP.set(b, 19); }
    };
    OP.block(b); OP.loop(b);
    OP.get(b, 0); OP.i32(b, 65); OP.add(b); OP.get(b, 1); OP.gt_u(b); OP.br_if(b, 1);
    emitLaneLF(0);
    emitLaneLF(16);
    emitLaneLF(32);
    emitLaneLF(48);
    OP.get(b, 19); OP.eqz64(b);
    OP.if_(b); OP.get(b, 0); OP.i32(b, 64); OP.add(b); OP.set(b, 0); OP.br(b, 1); OP.end(b);
    OP.block(b); OP.loop(b);
    OP.get(b, 19); OP.ctz64(b); OP.wrap32(b); OP.set(b, 10);
    OP.get(b, 0); OP.get(b, 10); OP.add(b); OP.tee(b, 18);
    OP.ld8u(b); OP.i32(b, 0x22); OP.eq(b);
    OP.if_(b); OP.get(b, 18); OP.set(b, 0); OP.br(b, 4); OP.end(b);
    OP.get(b, 18); OP.ld8u(b, 1); OP.tee(b, 9);
    OP.i32(b, 0x6e); OP.eq(b);
    OP.if_(b);
    OP.get(b, 2); OP.i32(b, MAX_LINES); OP.ge_u(b); OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
    OP.get(b, 18); OP.i32(b, 2); OP.add(b); OP.tee(b, 6);
    OP.get(b, 5); OP.sub(b); OP.set(b, 7);
    emitInternAInline();
    OP.else_(b);
    OP.get(b, 9); OP.i32(b, 0x72); OP.ne(b);
    OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
    OP.end(b);
    OP.get(b, 10); OP.i32(b, 63); OP.eq(b);
    OP.if_(b); OP.get(b, 18); OP.i32(b, 2); OP.add(b); OP.set(b, 0); OP.br(b, 3); OP.end(b);
    OP.get(b, 19); OP.get(b, 19); OP.i64(b, 1n); OP.sub64(b); OP.and64(b); OP.tee(b, 19);
    OP.eqz64(b); OP.eqz(b); OP.br_if(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 0); OP.i32(b, 64); OP.add(b); OP.set(b, 0);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.end(b);

    OP.i32(b, REG_NEXT_ID); OP.get(b, 11); OP.st32(b);

    // Scalar tail (final <65B + closing '"')
    OP.block(b); OP.loop(b);
    OP.get(b, 0); OP.get(b, 1); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 0); OP.ld8u(b); OP.tee(b, 9);
    OP.i32(b, 0x22); OP.eq(b);
    OP.if_(b);
    OP.get(b, 0); OP.get(b, 5); OP.gt_u(b);
    OP.if_(b);
    OP.get(b, 2); OP.i32(b, MAX_LINES); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.i32(b, 4); OP.add(b); OP.tee(b, 3); OP.get(b, 0); OP.st32(b);
    OP.get(b, 5); OP.get(b, 0); OP.get(b, 5); OP.sub(b); OP.get(b, 2); OP.call(b, F_INTERN_A_TAIL); OP.tee(b, 14);
    OP.i32(b, 0); OP.lt_s(b); OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
    OP.get(b, 4); OP.get(b, 14); OP.st16(b);
    OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.set(b, 2);
    OP.end(b);
    OP.i32(b, REG_OLD_N); OP.get(b, 2); OP.st32(b);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.ret(b);
    OP.end(b);
    OP.get(b, 9); OP.i32(b, 0x5c); OP.eq(b);
    OP.if_(b);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.get(b, 1); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.ld8u(b); OP.tee(b, 9);
    OP.i32(b, 0x6e); OP.eq(b);
    OP.if_(b);
    OP.get(b, 2); OP.i32(b, MAX_LINES); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
    OP.get(b, 0); OP.i32(b, 2); OP.add(b); OP.tee(b, 6); OP.set(b, 0);
    OP.get(b, 3); OP.i32(b, 4); OP.add(b); OP.tee(b, 3); OP.get(b, 6); OP.st32(b);
    OP.get(b, 5); OP.get(b, 6); OP.get(b, 5); OP.sub(b); OP.get(b, 2); OP.call(b, F_INTERN_A_TAIL); OP.tee(b, 14);
    OP.i32(b, 0); OP.lt_s(b); OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
    OP.get(b, 4); OP.get(b, 14); OP.st16(b);
    OP.get(b, 4); OP.i32(b, 2); OP.add(b); OP.set(b, 4);
    OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.set(b, 2);
    OP.get(b, 6); OP.set(b, 5);
    OP.br(b, 2);
    OP.end(b);
    OP.get(b, 9); OP.i32(b, 0x72); OP.eq(b);
    OP.if_(b); OP.get(b, 0); OP.i32(b, 2); OP.add(b); OP.set(b, 0); OP.br(b, 2); OP.end(b);
    OP.i32(b, -2); OP.ret(b);
    OP.end(b);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.set(b, 0);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.i32(b, -1);
    funcs.push(encodeFunc([
      ...new Array(17).fill(I32),
      I64,
      ...new Array(9).fill(V128),
    ], b));
  }

  // 12: scanNewAndSpanSyncB(p=0, end=1, oldN=2) -> nextPos (-1 need more, -2 fallback)
  // 128B SIMD128 Block-Sync + Bulk mcopy ARR_B + SIMD i32x4 NEW_OFF + Adaptive LF/CRLF Fast Path 2!
  // Locals:
  //   i32: 3=j, 4=predA, 5=aLim, 6=aMaxBytes, 7=bOffPtr, 8=arrBPtr, 9=aOffPtr, 10=aOff/aOffStart,
  //        11=avail/tmp, 12=pB/len, 13=pA/q, 14=id, 15=arrAPtr/addr, 16=flags, 17=cnt/ch, 18=aEndPtr/lineEnd, 19=delta/hasNL, 20=pAEnd, 21=isCRLF
  //   v128: 22=vBS, 23=vQ, 24=vR, 25=vCur, 26=vDelta
  {
    const b = [];
    OP.i32(b, 0); OP.set(b, 3);
    OP.i32(b, 0); OP.set(b, 4);
    OP.i32(b, REG_PRED_A); OP.i32(b, 0); OP.st32(b);
    OP.i32(b, REG_IS_CRLF); OP.ld32(b); OP.set(b, 21);
    OP.i32(b, NEW_OFF); OP.tee(b, 7); OP.get(b, 0); OP.st32(b);
    OP.i32(b, ARR_B); OP.set(b, 8);
    OP.i32(b, 0x5c); OP.i8x16_splat(b); OP.set(b, 22);
    OP.i32(b, 0x22); OP.i8x16_splat(b); OP.set(b, 23);
    OP.i32(b, 0x72); OP.i8x16_splat(b); OP.set(b, 24);

    OP.get(b, 2); OP.set(b, 5);
    OP.get(b, 2);
    OP.if_(b);
    OP.i32(b, OLD_OFF); OP.get(b, 2); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 9);
    OP.ld32(b, 0); OP.tee(b, 6);
    OP.get(b, 9); OP.i32(b, 4); OP.sub(b); OP.ld32(b, 0); OP.sub(b); OP.set(b, 12);
    OP.get(b, 12); OP.i32(b, 2); OP.lt_u(b);
    OP.if_(b); OP.get(b, 2); OP.i32(b, 1); OP.sub(b); OP.set(b, 5);
    OP.else_(b);
    OP.get(b, 6); OP.i32(b, 2); OP.sub(b); OP.ld16u(b); OP.i32(b, 0x6e5c); OP.ne(b);
    OP.if_(b); OP.get(b, 2); OP.i32(b, 1); OP.sub(b); OP.set(b, 5); OP.end(b);
    OP.end(b);
    OP.i32(b, OLD_OFF); OP.get(b, 5); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b, 0); OP.set(b, 6);
    OP.else_(b);
    OP.i32(b, 0); OP.set(b, 6);
    OP.end(b);

    OP.block(b); OP.loop(b);
    OP.get(b, 0); OP.get(b, 1); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);

    OP.get(b, 0); OP.ld8u(b); OP.i32(b, 0x22); OP.eq(b);
    OP.if_(b);
    OP.i32(b, REG_NEW_M); OP.get(b, 3); OP.st32(b);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.ret(b);
    OP.end(b);

    // FAST PATH 1: Single-Pass Fused 64B/16B SIMD128 Block-Sync + f===1 / f<0x13 Skip-Write!
    OP.get(b, 4); OP.get(b, 5); OP.lt_u(b);
    OP.if_(b);
    OP.i32(b, OLD_OFF); OP.get(b, 4); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 9);
    OP.ld32(b, 0); OP.set(b, 10);
    OP.get(b, 6); OP.get(b, 10); OP.sub(b); OP.set(b, 11);
    OP.get(b, 1); OP.get(b, 0); OP.sub(b); OP.tee(b, 12);
    OP.get(b, 11); OP.lt_u(b); OP.if_(b); OP.get(b, 12); OP.set(b, 11); OP.end(b);

    OP.get(b, 11); OP.i32(b, 16); OP.ge_u(b);
    OP.if_(b);
    OP.get(b, 10); OP.v128_load(b); OP.get(b, 0); OP.v128_load(b);
    OP.i8x16_eq(b); OP.i8x16_bitmask(b); OP.i32(b, 0xffff); OP.eq(b);
    OP.if_(b);
    OP.get(b, 0); OP.get(b, 10); OP.sub(b); OP.set(b, 19); // delta = p - aOff
    OP.get(b, 10); OP.get(b, 11); OP.add(b); OP.set(b, 20); // pAEnd
    OP.get(b, 10); OP.i32(b, 16); OP.add(b); OP.set(b, 13); // pA
    OP.get(b, 0); OP.i32(b, 16); OP.add(b); OP.set(b, 12);  // pB
    OP.block(b); OP.loop(b);
    OP.get(b, 13); OP.i32(b, 64); OP.add(b); OP.get(b, 20); OP.gt_u(b); OP.br_if(b, 1);
    OP.get(b, 13); OP.v128_load(b, 0); OP.get(b, 12); OP.v128_load(b, 0); OP.i8x16_eq(b);
    OP.get(b, 13); OP.v128_load(b, 16); OP.get(b, 12); OP.v128_load(b, 16); OP.i8x16_eq(b); OP.v128_and(b);
    OP.get(b, 13); OP.v128_load(b, 32); OP.get(b, 12); OP.v128_load(b, 32); OP.i8x16_eq(b); OP.v128_and(b);
    OP.get(b, 13); OP.v128_load(b, 48); OP.get(b, 12); OP.v128_load(b, 48); OP.i8x16_eq(b); OP.v128_and(b);
    OP.i8x16_bitmask(b); OP.i32(b, 0xffff); OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 13); OP.i32(b, 64); OP.add(b); OP.set(b, 13);
    OP.get(b, 12); OP.i32(b, 64); OP.add(b); OP.set(b, 12);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.block(b); OP.loop(b);
    OP.get(b, 13); OP.i32(b, 16); OP.add(b); OP.get(b, 20); OP.gt_u(b); OP.br_if(b, 1);
    OP.get(b, 13); OP.v128_load(b, 0); OP.get(b, 12); OP.v128_load(b, 0); OP.i8x16_eq(b);
    OP.i8x16_bitmask(b); OP.i32(b, 0xffff); OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 13); OP.i32(b, 16); OP.add(b); OP.set(b, 13);
    OP.get(b, 12); OP.i32(b, 16); OP.add(b); OP.set(b, 12);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    // Single fused commit loop with f===1 fast path & f<0x13 skip-write on repeated lines!
    OP.get(b, 4); OP.i32(b, MAX_LINES); OP.get(b, 3); OP.sub(b); OP.add(b); OP.tee(b, 11);
    OP.get(b, 5); OP.gt_u(b); OP.if_(b); OP.get(b, 5); OP.set(b, 11); OP.end(b);
    OP.i32(b, OLD_OFF); OP.get(b, 11); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.set(b, 10);
    OP.i32(b, ARR_A); OP.get(b, 4); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.set(b, 15);
    OP.get(b, 3); OP.set(b, 17);
    OP.block(b); OP.loop(b);
    OP.get(b, 9); OP.get(b, 10); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 9); OP.ld32(b, 4); OP.tee(b, 18);
    OP.get(b, 13); OP.gt_u(b); OP.br_if(b, 1);
    OP.get(b, 7); OP.i32(b, 4); OP.add(b); OP.tee(b, 7); OP.get(b, 18); OP.get(b, 19); OP.add(b); OP.st32(b);
    OP.get(b, 15); OP.ld16u(b); OP.set(b, 14);
    OP.get(b, 8); OP.get(b, 14); OP.st16(b);
    OP.i32(b, ID_FLAGS); OP.get(b, 14); OP.add(b); OP.tee(b, 11);
    OP.ld8u(b); OP.tee(b, 16);
    OP.i32(b, 0x01); OP.eq(b);
    OP.if_(b);
    OP.i32(b, ID_POS_B); OP.get(b, 14); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.get(b, 3); OP.st16(b);
    OP.get(b, 11); OP.i32(b, 0x11); OP.st8(b);
    OP.else_(b);
    OP.get(b, 16); OP.i32(b, 0x13); OP.lt_u(b);
    OP.if_(b);
    OP.get(b, 11);
    OP.get(b, 16); OP.get(b, 16); OP.i32(b, 0x10); OP.and(b); OP.i32(b, 1); OP.shl(b); OP.or(b); OP.i32(b, 0x10); OP.or(b);
    OP.st8(b);
    OP.end(b);
    OP.end(b);
    OP.get(b, 9); OP.i32(b, 4); OP.add(b); OP.set(b, 9);
    OP.get(b, 15); OP.i32(b, 2); OP.add(b); OP.set(b, 15);
    OP.get(b, 8); OP.i32(b, 2); OP.add(b); OP.set(b, 8);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 3); OP.get(b, 17); OP.ne(b);
    OP.if_(b);
    OP.get(b, 9); OP.i32(b, OLD_OFF); OP.sub(b); OP.i32(b, 2); OP.shr_u(b); OP.set(b, 4);
    OP.get(b, 9); OP.ld32(b, 0); OP.get(b, 19); OP.add(b); OP.set(b, 0);
    OP.br(b, 4);
    OP.end(b);
    OP.end(b);
    OP.end(b);
    OP.end(b);

    // FAST PATH 2: Adaptive Single-Line 16B SIMD scan (lean 5-op on LF, CRLF-immune on CRLF!)
    OP.get(b, 0); OP.set(b, 13);
    OP.i32(b, 0); OP.set(b, 19);
    OP.get(b, 21);
    OP.if_(b);
    OP.block(b); OP.loop(b);
    OP.get(b, 13); OP.i32(b, 17); OP.add(b); OP.get(b, 1); OP.gt_u(b); OP.br_if(b, 1);
    OP.get(b, 13); OP.v128_load(b, 0); OP.tee(b, 25);
    OP.get(b, 23); OP.i8x16_eq(b);
    OP.get(b, 25); OP.get(b, 22); OP.i8x16_eq(b);
    OP.get(b, 13); OP.v128_load(b, 1); OP.get(b, 24); OP.i8x16_eq(b);
    OP.v128_andnot(b); OP.v128_or(b);
    OP.i8x16_bitmask(b); OP.tee(b, 11);
    OP.eqz(b);
    OP.if_(b); OP.get(b, 13); OP.i32(b, 16); OP.add(b); OP.set(b, 13); OP.br(b, 1); OP.end(b);
    OP.get(b, 13); OP.get(b, 11); OP.ctz(b); OP.add(b); OP.set(b, 13);
    OP.br(b, 1);
    OP.end(b); OP.end(b);
    OP.else_(b);
    OP.block(b); OP.loop(b);
    OP.get(b, 13); OP.i32(b, 16); OP.add(b); OP.get(b, 1); OP.gt_u(b); OP.br_if(b, 1);
    OP.get(b, 13); OP.v128_load(b, 0); OP.tee(b, 25);
    OP.get(b, 23); OP.i8x16_eq(b);
    OP.get(b, 25); OP.get(b, 22); OP.i8x16_eq(b);
    OP.v128_or(b);
    OP.i8x16_bitmask(b); OP.tee(b, 11);
    OP.eqz(b);
    OP.if_(b); OP.get(b, 13); OP.i32(b, 16); OP.add(b); OP.set(b, 13); OP.br(b, 1); OP.end(b);
    OP.get(b, 13); OP.get(b, 11); OP.ctz(b); OP.add(b); OP.set(b, 13);
    OP.br(b, 1);
    OP.end(b); OP.end(b);
    OP.end(b);

    OP.block(b); OP.loop(b);
    OP.get(b, 13); OP.get(b, 1); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    OP.get(b, 13); OP.ld8u(b); OP.tee(b, 17);
    OP.i32(b, 0x22); OP.eq(b);
    OP.if_(b); OP.get(b, 13); OP.set(b, 18); OP.i32(b, 0); OP.set(b, 19); OP.br(b, 2); OP.end(b);
    OP.get(b, 17); OP.i32(b, 0x5c); OP.eq(b);
    OP.if_(b);
    OP.get(b, 13); OP.i32(b, 1); OP.add(b); OP.get(b, 1); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    OP.get(b, 13); OP.i32(b, 1); OP.add(b); OP.ld8u(b); OP.tee(b, 17);
    OP.i32(b, 0x6e); OP.eq(b);
    OP.if_(b); OP.get(b, 13); OP.i32(b, 2); OP.add(b); OP.set(b, 18); OP.i32(b, 1); OP.set(b, 19); OP.br(b, 3); OP.end(b);
    OP.get(b, 17); OP.i32(b, 0x72); OP.eq(b);
    OP.if_(b); OP.get(b, 13); OP.i32(b, 2); OP.add(b); OP.set(b, 13); OP.br(b, 2); OP.end(b);
    OP.i32(b, -2); OP.ret(b);
    OP.end(b);
    OP.get(b, 13); OP.i32(b, 1); OP.add(b); OP.set(b, 13);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 3); OP.i32(b, MAX_LINES); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
    OP.get(b, 18); OP.get(b, 0); OP.sub(b); OP.set(b, 12);
    OP.get(b, 7); OP.i32(b, 4); OP.add(b); OP.tee(b, 7); OP.get(b, 18); OP.st32(b);

    // Try matching old[predA] OR old[predA+1] before slow hash lookup!
    OP.i32(b, 0); OP.set(b, 17);
    const emitTryMatchPred = (offset) => {
      OP.get(b, 17); OP.eqz(b);
      OP.get(b, 4); OP.i32(b, offset); OP.add(b); OP.tee(b, 11); OP.get(b, 2); OP.lt_u(b); OP.and(b);
      OP.if_(b);
      OP.i32(b, OLD_OFF); OP.get(b, 11); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 9);
      OP.ld32(b, 0); OP.set(b, 10);
      OP.get(b, 9); OP.ld32(b, 4); OP.get(b, 10); OP.sub(b); OP.get(b, 12); OP.eq(b);
      OP.if_(b);
      emitInlineEq(b, 10, 0, 12);
      OP.if_(b);
      OP.i32(b, ARR_A); OP.get(b, 11); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.set(b, 14);
      OP.get(b, 8); OP.get(b, 14); OP.st16(b);
      OP.i32(b, ID_FLAGS); OP.get(b, 14); OP.add(b); OP.tee(b, 15);
      OP.ld8u(b); OP.tee(b, 16);
      OP.i32(b, 0x30); OP.and(b); OP.i32(b, 0x30); OP.ne(b);
      OP.if_(b);
      OP.i32(b, ID_POS_B); OP.get(b, 14); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.get(b, 3); OP.st16(b);
      OP.get(b, 15);
      OP.get(b, 16); OP.get(b, 16); OP.i32(b, 0x10); OP.and(b); OP.i32(b, 1); OP.shl(b); OP.or(b); OP.i32(b, 0x10); OP.or(b);
      OP.st8(b);
      OP.end(b);
      OP.get(b, 11); OP.i32(b, 1); OP.add(b); OP.set(b, 4);
      OP.i32(b, 1); OP.set(b, 17);
      OP.end(b);
      OP.end(b);
      OP.end(b);
    };
    emitTryMatchPred(0);
    emitTryMatchPred(1);

    OP.get(b, 17); OP.eqz(b);
    OP.if_(b);
    OP.i32(b, REG_PRED_A); OP.get(b, 4); OP.st32(b);
    OP.get(b, 0); OP.get(b, 12); OP.get(b, 3); OP.call(b, F_INTERN_B_MISS); OP.tee(b, 14);
    OP.i32(b, 0); OP.lt_s(b); OP.if_(b); OP.i32(b, -2); OP.ret(b); OP.end(b);
    OP.get(b, 8); OP.get(b, 14); OP.st16(b);
    OP.i32(b, REG_PRED_A); OP.ld32(b); OP.set(b, 4);
    OP.end(b);

    OP.get(b, 8); OP.i32(b, 2); OP.add(b); OP.set(b, 8);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.get(b, 18); OP.set(b, 0);
    OP.get(b, 19); OP.eqz(b);
    OP.if_(b);
    OP.i32(b, REG_NEW_M); OP.get(b, 3); OP.st32(b);
    OP.get(b, 0); OP.i32(b, 1); OP.add(b); OP.ret(b);
    OP.end(b);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.i32(b, -1);
    funcs.push(encodeFunc([...new Array(19).fill(I32), ...new Array(5).fill(V128)], b));
  }

  // 13: runLisKadane(pre=0, endA=1, endB=2) -> numRuns (-1 fallback)
  // Packed UIJ_BASE (u32), LXY_BASE (u32), RUNS_BASE (4xu16=8B), KAD_P_BASE (2xi16=4B), in-place u64 reverse!
  // Locals: i32 3..28 (26 locals), i64 29 (tmp64 for reverse)
  {
    const b = [];
    OP.i32(b, 0); OP.set(b, 4);      // uCnt
    OP.i32(b, 0); OP.set(b, 5);      // lisLen
    OP.i32(b, -1); OP.set(b, 6);     // maxB
    OP.i32(b, -1); OP.set(b, 23);    // lastPos
    OP.i32(b, 0x7fffffff); OP.set(b, 24); // lastB
    OP.i32(b, 0xffff); OP.set(b, 26); // lastTail
    OP.get(b, 0); OP.set(b, 3);       // i
    OP.i32(b, ARR_A); OP.get(b, 0); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.set(b, 25); // arrAPtr
    OP.i32(b, UIJ_BASE); OP.set(b, 27); // uijPtr (sequential!)
    OP.i32(b, PREV_BASE); OP.set(b, 28); // prevPtr (sequential!)

    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.get(b, 1); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 25); OP.ld16u(b); OP.tee(b, 19);
    OP.i32(b, ID_FLAGS); OP.add(b); OP.ld8u(b); OP.i32(b, 0x11); OP.eq(b);
    OP.if_(b);
    OP.i32(b, ID_POS_B); OP.get(b, 19); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.set(b, 20); // posB
    // Single 32-bit write for packed UIJ = (i << 16) | posB!
    OP.get(b, 27); OP.get(b, 3); OP.i32(b, 16); OP.shl(b); OP.get(b, 20); OP.or(b); OP.st32(b);
    OP.get(b, 27); OP.i32(b, 4); OP.add(b); OP.set(b, 27);

    OP.get(b, 20); OP.get(b, 6); OP.gt_s(b);
    OP.if_(b);
    OP.get(b, 5); OP.set(b, 7);
    OP.get(b, 5); OP.i32(b, 1); OP.add(b); OP.set(b, 5);
    OP.get(b, 20); OP.set(b, 6);
    OP.get(b, 28); OP.get(b, 26); OP.st16(b);
    OP.get(b, 4); OP.set(b, 26);
    OP.else_(b);
    OP.get(b, 20); OP.get(b, 24); OP.gt_s(b);
    OP.get(b, 23); OP.i32(b, 1); OP.add(b); OP.tee(b, 7); OP.get(b, 5); OP.lt_u(b); OP.and(b);
    OP.if_(b);
    OP.i32(b, LXY_BASE); OP.get(b, 7); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld16u(b, 0);
    OP.get(b, 20); OP.ge_u(b);
    OP.if_(b);
    OP.get(b, 7); OP.i32(b, 1); OP.add(b); OP.get(b, 5); OP.eq(b);
    OP.if_(b); OP.get(b, 20); OP.set(b, 6); OP.get(b, 4); OP.set(b, 26); OP.end(b);
    OP.else_(b);
    OP.get(b, 5); OP.set(b, 8);
    OP.block(b); OP.loop(b);
    OP.get(b, 7); OP.get(b, 8); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 7); OP.get(b, 8); OP.add(b); OP.i32(b, 1); OP.shr_u(b); OP.set(b, 9);
    OP.i32(b, LXY_BASE); OP.get(b, 9); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld16u(b, 0);
    OP.get(b, 20); OP.lt_u(b);
    OP.if_(b); OP.get(b, 9); OP.i32(b, 1); OP.add(b); OP.set(b, 7);
    OP.else_(b); OP.get(b, 9); OP.set(b, 8); OP.end(b);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 7); OP.i32(b, 1); OP.add(b); OP.get(b, 5); OP.eq(b);
    OP.if_(b); OP.get(b, 20); OP.set(b, 6); OP.get(b, 4); OP.set(b, 26); OP.end(b);
    OP.end(b);
    OP.else_(b);
    OP.i32(b, 0); OP.set(b, 7); OP.get(b, 5); OP.set(b, 8);
    OP.block(b); OP.loop(b);
    OP.get(b, 7); OP.get(b, 8); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 7); OP.get(b, 8); OP.add(b); OP.i32(b, 1); OP.shr_u(b); OP.set(b, 9);
    OP.i32(b, LXY_BASE); OP.get(b, 9); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld16u(b, 0);
    OP.get(b, 20); OP.lt_u(b);
    OP.if_(b); OP.get(b, 9); OP.i32(b, 1); OP.add(b); OP.set(b, 7);
    OP.else_(b); OP.get(b, 9); OP.set(b, 8); OP.end(b);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 7); OP.i32(b, 1); OP.add(b); OP.get(b, 5); OP.eq(b);
    OP.if_(b); OP.get(b, 20); OP.set(b, 6); OP.get(b, 4); OP.set(b, 26); OP.end(b);
    OP.end(b);
    OP.get(b, 28);
    OP.get(b, 7);
    OP.if_(b, I32); OP.i32(b, LXY_BASE); OP.get(b, 7); OP.i32(b, 1); OP.sub(b); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld16u(b, 2);
    OP.else_(b); OP.i32(b, 0xffff); OP.end(b);
    OP.st16(b);
    OP.end(b);

    OP.get(b, 28); OP.i32(b, 2); OP.add(b); OP.set(b, 28);
    OP.get(b, 7); OP.set(b, 23);
    OP.get(b, 20); OP.set(b, 24);
    // Single 32-bit write for packed LXY = (uCnt << 16) | posB!
    OP.i32(b, LXY_BASE); OP.get(b, 7); OP.i32(b, 2); OP.shl(b); OP.add(b);
    OP.get(b, 4); OP.i32(b, 16); OP.shl(b); OP.get(b, 20); OP.or(b); OP.st32(b);
    OP.get(b, 4); OP.i32(b, 1); OP.add(b); OP.set(b, 4);
    OP.end(b);
    OP.get(b, 25); OP.i32(b, 2); OP.add(b); OP.set(b, 25);
    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 5); OP.eqz(b);
    OP.if_(b); OP.i32(b, 0); OP.ret(b); OP.end(b);

    // 2. FUSED Backtrack + Same-Diagonal Identical-Gap Mega-Run Collapse -> writes FORWARDS into RUNS_BASE (8B structs), then u64-reverses!
    OP.get(b, 26); OP.set(b, 10); // curIdx
    OP.i32(b, UIJ_BASE); OP.get(b, 10); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.tee(b, 19);
    OP.i32(b, 16); OP.shr_u(b); OP.tee(b, 11); OP.set(b, 26); // curX = endX
    OP.get(b, 19); OP.i32(b, 0xffff); OP.and(b); OP.tee(b, 12); OP.set(b, 27); // curY = endY
    OP.i32(b, PREV_BASE); OP.get(b, 10); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.set(b, 10);
    OP.i32(b, 1); OP.set(b, 13);   // curLen
    OP.i32(b, 0); OP.set(b, 21);   // runCnt = 0
    OP.i32(b, RUNS_BASE); OP.set(b, 25); // runPtr
    OP.get(b, 5); OP.i32(b, 1); OP.sub(b); OP.set(b, 3);

    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.eqz(b); OP.br_if(b, 1);
    OP.i32(b, UIJ_BASE); OP.get(b, 10); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.ld32(b); OP.tee(b, 19);
    OP.i32(b, 16); OP.shr_u(b); OP.set(b, 15); // px
    OP.get(b, 19); OP.i32(b, 0xffff); OP.and(b); OP.set(b, 16); // py
    OP.i32(b, PREV_BASE); OP.get(b, 10); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.set(b, 10);

    OP.i32(b, 0); OP.set(b, 19);
    OP.get(b, 11); OP.get(b, 15); OP.sub(b); OP.tee(b, 28);
    OP.get(b, 12); OP.get(b, 16); OP.sub(b); OP.eq(b);
    OP.if_(b);
    OP.i32(b, 1); OP.set(b, 19);
    OP.get(b, 28); OP.i32(b, 1); OP.gt_u(b);
    OP.if_(b);
    // Pointer-incremented gap check!
    OP.i32(b, ARR_A); OP.get(b, 15); OP.i32(b, 1); OP.add(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.set(b, 20); // pA
    OP.i32(b, ARR_B); OP.get(b, 16); OP.i32(b, 1); OP.add(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.set(b, 22); // pB
    OP.i32(b, ARR_A); OP.get(b, 11); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.set(b, 23); // pAEnd
    OP.block(b); OP.loop(b);
    OP.get(b, 20); OP.get(b, 23); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 20); OP.ld16u(b); OP.get(b, 22); OP.ld16u(b); OP.ne(b);
    OP.if_(b); OP.i32(b, 0); OP.set(b, 19); OP.br(b, 2); OP.end(b);
    OP.get(b, 20); OP.i32(b, 2); OP.add(b); OP.set(b, 20);
    OP.get(b, 22); OP.i32(b, 2); OP.add(b); OP.set(b, 22);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.end(b);
    OP.end(b);

    OP.get(b, 19);
    OP.if_(b);
    OP.get(b, 15); OP.set(b, 11);
    OP.get(b, 16); OP.set(b, 12);
    OP.get(b, 13); OP.i32(b, 1); OP.add(b); OP.set(b, 13);
    OP.else_(b);
    OP.get(b, 21); OP.i32(b, MAX_RUNS); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    // Write 8-byte run struct [lx, ly, rlen, rspan] in 2 st32s!
    OP.get(b, 25); OP.get(b, 12); OP.i32(b, 16); OP.shl(b); OP.get(b, 11); OP.or(b); OP.st32(b, 0);
    OP.get(b, 25); OP.get(b, 26); OP.get(b, 11); OP.sub(b); OP.i32(b, 1); OP.add(b); OP.i32(b, 16); OP.shl(b); OP.get(b, 13); OP.or(b); OP.st32(b, 4);
    OP.get(b, 25); OP.i32(b, 8); OP.add(b); OP.set(b, 25);
    OP.get(b, 21); OP.i32(b, 1); OP.add(b); OP.set(b, 21);
    OP.get(b, 15); OP.tee(b, 11); OP.set(b, 26);
    OP.get(b, 16); OP.tee(b, 12); OP.set(b, 27);
    OP.i32(b, 1); OP.set(b, 13);
    OP.end(b);
    OP.get(b, 3); OP.i32(b, 1); OP.sub(b); OP.set(b, 3);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    // Emit final run
    OP.get(b, 21); OP.i32(b, MAX_RUNS); OP.ge_u(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    OP.get(b, 25); OP.get(b, 12); OP.i32(b, 16); OP.shl(b); OP.get(b, 11); OP.or(b); OP.st32(b, 0);
    OP.get(b, 25); OP.get(b, 26); OP.get(b, 11); OP.sub(b); OP.i32(b, 1); OP.add(b); OP.i32(b, 16); OP.shl(b); OP.get(b, 13); OP.or(b); OP.st32(b, 4);
    OP.get(b, 21); OP.i32(b, 1); OP.add(b); OP.set(b, 21);

    // Reverse RUNS_BASE[0..numRuns-1] in-place using 64-bit swaps!
    OP.i32(b, RUNS_BASE); OP.set(b, 20); // lo
    // 25 currently points right at the last written run!
    OP.block(b); OP.loop(b);
    OP.get(b, 20); OP.get(b, 25); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 20); OP.ld64(b); OP.set(b, 29);
    OP.get(b, 20); OP.get(b, 25); OP.ld64(b); OP.st64(b);
    OP.get(b, 25); OP.get(b, 29); OP.st64(b);
    OP.get(b, 20); OP.i32(b, 8); OP.add(b); OP.set(b, 20);
    OP.get(b, 25); OP.i32(b, 8); OP.sub(b); OP.set(b, 25);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    // 3. Forward Kadane over R+1 inter-mega-run gaps (packed KAD_P_BASE: 2 x i16, RUNS_BASE: 4 x u16!)
    OP.i32(b, 0); OP.set(b, 6);  // pA
    OP.i32(b, 0); OP.set(b, 7);  // pB
    OP.get(b, 0); OP.set(b, 13); // gA0
    OP.get(b, 0); OP.set(b, 14); // gB0
    OP.i32(b, 0); OP.set(b, 3);  // r
    OP.i32(b, RUNS_BASE); OP.set(b, 25); // runPtr
    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.get(b, 21); OP.gt_u(b); OP.br_if(b, 1);
    OP.get(b, 3); OP.get(b, 21); OP.eq(b);
    OP.if_(b); OP.get(b, 1); OP.set(b, 15); OP.get(b, 2); OP.set(b, 16);
    OP.else_(b);
    OP.get(b, 25); OP.ld16u(b, 0); OP.set(b, 15);
    OP.get(b, 25); OP.ld16u(b, 2); OP.set(b, 16);
    OP.end(b);

    OP.get(b, 13); OP.get(b, 15); OP.eq(b);
    OP.get(b, 14); OP.get(b, 16); OP.eq(b); OP.and(b);
    OP.if_(b);
    OP.i32(b, -1); OP.set(b, 17);
    OP.i32(b, -1); OP.set(b, 18);
    OP.else_(b);
    OP.get(b, 15); OP.get(b, 13); OP.sub(b); OP.set(b, 8);
    OP.get(b, 16); OP.get(b, 14); OP.sub(b); OP.tee(b, 19);
    OP.get(b, 8); OP.lt_u(b); OP.if_(b); OP.get(b, 19); OP.set(b, 8); OP.end(b);
    OP.i32(b, 0); OP.set(b, 20);
    OP.i32(b, 0); OP.set(b, 19);
    OP.get(b, 8);
    OP.if_(b);
    // Pointer-incremented prefix & suffix skip!
    OP.i32(b, ARR_A); OP.get(b, 13); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.set(b, 22);
    OP.i32(b, ARR_B); OP.get(b, 14); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.set(b, 23);
    OP.block(b); OP.loop(b);
    OP.get(b, 20); OP.get(b, 8); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 22); OP.ld16u(b); OP.get(b, 23); OP.ld16u(b); OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 22); OP.i32(b, 2); OP.add(b); OP.set(b, 22);
    OP.get(b, 23); OP.i32(b, 2); OP.add(b); OP.set(b, 23);
    OP.get(b, 20); OP.i32(b, 1); OP.add(b); OP.set(b, 20);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 8); OP.get(b, 20); OP.sub(b); OP.set(b, 8);
    OP.i32(b, ARR_A); OP.get(b, 15); OP.i32(b, 1); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.set(b, 22);
    OP.i32(b, ARR_B); OP.get(b, 16); OP.i32(b, 1); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.set(b, 23);
    OP.block(b); OP.loop(b);
    OP.get(b, 19); OP.get(b, 8); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 22); OP.ld16u(b); OP.get(b, 23); OP.ld16u(b); OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 22); OP.i32(b, 2); OP.sub(b); OP.set(b, 22);
    OP.get(b, 23); OP.i32(b, 2); OP.sub(b); OP.set(b, 23);
    OP.get(b, 19); OP.i32(b, 1); OP.add(b); OP.set(b, 19);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.end(b);

    OP.i32(b, 0); OP.set(b, 17);
    OP.i32(b, ARR_A); OP.get(b, 13); OP.get(b, 20); OP.add(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.set(b, 22);
    OP.i32(b, ARR_A); OP.get(b, 15); OP.get(b, 19); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.set(b, 9);
    OP.block(b); OP.loop(b);
    OP.get(b, 22); OP.get(b, 9); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ID_FLAGS); OP.get(b, 22); OP.ld16u(b); OP.add(b); OP.ld8u(b);
    OP.i32(b, 16); OP.ge_u(b);
    OP.if_(b); OP.get(b, 17); OP.i32(b, 1); OP.add(b); OP.set(b, 17); OP.end(b);
    OP.get(b, 22); OP.i32(b, 2); OP.add(b); OP.set(b, 22);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 18);
    OP.i32(b, ARR_B); OP.get(b, 14); OP.get(b, 20); OP.add(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.set(b, 22);
    OP.i32(b, ARR_B); OP.get(b, 16); OP.get(b, 19); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.set(b, 9);
    OP.block(b); OP.loop(b);
    OP.get(b, 22); OP.get(b, 9); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ID_FLAGS); OP.get(b, 22); OP.ld16u(b); OP.add(b); OP.ld8u(b);
    OP.i32(b, 1); OP.and(b);
    OP.if_(b); OP.get(b, 18); OP.i32(b, 1); OP.add(b); OP.set(b, 18); OP.end(b);
    OP.get(b, 22); OP.i32(b, 2); OP.add(b); OP.set(b, 22);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 17); OP.i32(b, 32760); OP.gt_u(b);
    OP.get(b, 18); OP.i32(b, 32760); OP.gt_u(b); OP.or(b);
    OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    OP.get(b, 17); OP.i32(b, 1); OP.sub(b); OP.set(b, 17);
    OP.get(b, 18); OP.i32(b, 1); OP.sub(b); OP.set(b, 18);
    OP.end(b);

    OP.i32(b, RGAP_BASE); OP.get(b, 3); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 19);
    OP.get(b, 17); OP.st16(b, 0);
    OP.get(b, 19); OP.get(b, 18); OP.st16(b, 2);

    OP.get(b, 3); OP.get(b, 21); OP.lt_u(b);
    OP.if_(b);
    OP.get(b, 6); OP.i32(b, 0); OP.gt_s(b); OP.if_(b, I32); OP.get(b, 6); OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.get(b, 17); OP.add(b); OP.tee(b, 6);
    OP.i32(b, 32760); OP.gt_s(b); OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    OP.get(b, 7); OP.i32(b, 0); OP.gt_s(b); OP.if_(b, I32); OP.get(b, 7); OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.get(b, 18); OP.add(b); OP.tee(b, 7);
    OP.i32(b, 32760); OP.gt_s(b); OP.if_(b); OP.i32(b, -1); OP.ret(b); OP.end(b);
    OP.i32(b, KAD_P_BASE); OP.get(b, 3); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 19);
    OP.get(b, 6); OP.st16(b, 0);
    OP.get(b, 19); OP.get(b, 7); OP.st16(b, 2);

    OP.get(b, 25); OP.ld16u(b, 4); OP.tee(b, 12);
    OP.i32(b, 1); OP.gt_u(b);
    OP.if_(b);
    OP.get(b, 6); OP.i32(b, 0); OP.gt_s(b); OP.if_(b, I32); OP.get(b, 6); OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.get(b, 12); OP.i32(b, 1); OP.sub(b); OP.sub(b); OP.tee(b, 6);
    OP.i32(b, -1); OP.lt_s(b); OP.if_(b); OP.i32(b, -1); OP.set(b, 6); OP.end(b);
    OP.get(b, 7); OP.i32(b, 0); OP.gt_s(b); OP.if_(b, I32); OP.get(b, 7); OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.get(b, 12); OP.i32(b, 1); OP.sub(b); OP.sub(b); OP.tee(b, 7);
    OP.i32(b, -1); OP.lt_s(b); OP.if_(b); OP.i32(b, -1); OP.set(b, 7); OP.end(b);
    OP.end(b);

    OP.get(b, 25); OP.ld16u(b, 6); OP.set(b, 27);
    OP.get(b, 15); OP.get(b, 27); OP.add(b); OP.set(b, 13);
    OP.get(b, 16); OP.get(b, 27); OP.add(b); OP.set(b, 14);
    OP.get(b, 25); OP.i32(b, 8); OP.add(b); OP.set(b, 25);
    OP.end(b);

    OP.get(b, 3); OP.i32(b, 1); OP.add(b); OP.set(b, 3);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    // 4. Backward Kadane + Exact Mega-Run Trim over r = R-1 down to 0
    OP.get(b, 17); OP.set(b, 8);
    OP.get(b, 18); OP.set(b, 9);
    OP.get(b, 21); OP.i32(b, 1); OP.sub(b); OP.set(b, 3);
    OP.i32(b, RUNS_BASE); OP.get(b, 3); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.set(b, 25);
    OP.block(b); OP.loop(b);
    OP.get(b, 3); OP.i32(b, 0); OP.lt_s(b); OP.br_if(b, 1);

    OP.get(b, 25); OP.ld16u(b, 4); OP.set(b, 12); // rlen
    OP.i32(b, KAD_P_BASE); OP.get(b, 3); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 19);
    OP.ld16s(b, 0); OP.set(b, 6);
    OP.get(b, 19); OP.ld16s(b, 2); OP.set(b, 7);

    OP.get(b, 6); OP.i32(b, 0); OP.lt_s(b); OP.if_(b, I32); OP.i32(b, 0); OP.else_(b); OP.get(b, 6); OP.i32(b, 1); OP.add(b); OP.end(b); OP.set(b, 13);
    OP.get(b, 8); OP.i32(b, 0); OP.lt_s(b); OP.if_(b, I32); OP.get(b, 12); OP.i32(b, 1); OP.sub(b); OP.else_(b); OP.get(b, 12); OP.i32(b, 2); OP.sub(b); OP.get(b, 8); OP.sub(b); OP.end(b); OP.set(b, 14);
    OP.get(b, 7); OP.i32(b, 0); OP.lt_s(b); OP.if_(b, I32); OP.i32(b, 0); OP.else_(b); OP.get(b, 7); OP.i32(b, 1); OP.add(b); OP.end(b); OP.set(b, 15);
    OP.get(b, 9); OP.i32(b, 0); OP.lt_s(b); OP.if_(b, I32); OP.get(b, 12); OP.i32(b, 1); OP.sub(b); OP.else_(b); OP.get(b, 12); OP.i32(b, 2); OP.sub(b); OP.get(b, 9); OP.sub(b); OP.end(b); OP.set(b, 16);

    OP.get(b, 12); OP.set(b, 17);
    OP.i32(b, -1); OP.set(b, 18);
    OP.get(b, 13); OP.get(b, 14); OP.le_s(b);
    OP.if_(b); OP.get(b, 13); OP.set(b, 17); OP.get(b, 14); OP.set(b, 18); OP.end(b);
    OP.get(b, 15); OP.get(b, 16); OP.le_s(b);
    OP.if_(b);
    OP.get(b, 15); OP.get(b, 17); OP.lt_s(b); OP.if_(b); OP.get(b, 15); OP.set(b, 17); OP.end(b);
    OP.get(b, 16); OP.get(b, 18); OP.gt_s(b); OP.if_(b); OP.get(b, 16); OP.set(b, 18); OP.end(b);
    OP.end(b);

    OP.get(b, 18); OP.i32(b, 0); OP.lt_s(b);
    OP.if_(b);
    OP.get(b, 25); OP.i32(b, 0); OP.st16(b, 6);
    OP.else_(b);
    OP.get(b, 17); OP.i32(b, 0); OP.gt_s(b);
    OP.get(b, 18); OP.get(b, 12); OP.i32(b, 1); OP.sub(b); OP.lt_s(b); OP.or(b);
    OP.if_(b);
    OP.get(b, 25); OP.ld16u(b, 0); OP.set(b, 26); // lx
    OP.get(b, 25); OP.ld16u(b, 6); OP.set(b, 27); // rspan
    OP.get(b, 17); OP.eqz(b);
    OP.if_(b); OP.i32(b, 0); OP.set(b, 19);
    OP.else_(b);
    OP.i32(b, 0); OP.set(b, 28);
    OP.i32(b, 0); OP.set(b, 20);
    OP.block(b); OP.loop(b);
    OP.i32(b, ID_FLAGS); OP.i32(b, ARR_A); OP.get(b, 26); OP.get(b, 28); OP.add(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.add(b); OP.ld8u(b);
    OP.i32(b, 0x11); OP.eq(b);
    OP.if_(b);
    OP.get(b, 20); OP.get(b, 17); OP.eq(b); OP.br_if(b, 2);
    OP.get(b, 20); OP.i32(b, 1); OP.add(b); OP.set(b, 20);
    OP.end(b);
    OP.get(b, 28); OP.i32(b, 1); OP.add(b); OP.set(b, 28);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 28); OP.set(b, 19);
    OP.end(b);

    OP.get(b, 18); OP.get(b, 12); OP.i32(b, 1); OP.sub(b); OP.eq(b);
    OP.if_(b); OP.get(b, 27); OP.i32(b, 1); OP.sub(b); OP.set(b, 20);
    OP.else_(b);
    OP.get(b, 12); OP.i32(b, 1); OP.sub(b); OP.get(b, 18); OP.sub(b); OP.set(b, 17);
    OP.get(b, 27); OP.i32(b, 1); OP.sub(b); OP.set(b, 28);
    OP.i32(b, 0); OP.set(b, 20);
    OP.block(b); OP.loop(b);
    OP.i32(b, ID_FLAGS); OP.i32(b, ARR_A); OP.get(b, 26); OP.get(b, 28); OP.add(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b); OP.add(b); OP.ld8u(b);
    OP.i32(b, 0x11); OP.eq(b);
    OP.if_(b);
    OP.get(b, 20); OP.get(b, 17); OP.eq(b); OP.br_if(b, 2);
    OP.get(b, 20); OP.i32(b, 1); OP.add(b); OP.set(b, 20);
    OP.end(b);
    OP.get(b, 28); OP.i32(b, 1); OP.sub(b); OP.set(b, 28);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 28); OP.set(b, 20);
    OP.end(b);

    OP.get(b, 25); OP.get(b, 26); OP.get(b, 19); OP.add(b); OP.st16(b, 0);
    OP.get(b, 25); OP.get(b, 25); OP.ld16u(b, 2); OP.get(b, 19); OP.add(b); OP.st16(b, 2);
    OP.get(b, 25); OP.get(b, 20); OP.get(b, 19); OP.sub(b); OP.i32(b, 1); OP.add(b); OP.st16(b, 6);
    OP.end(b);
    OP.end(b);

    OP.get(b, 3); OP.i32(b, 0); OP.gt_s(b);
    OP.if_(b);
    OP.get(b, 12); OP.i32(b, 1); OP.gt_u(b);
    OP.if_(b);
    OP.get(b, 8); OP.i32(b, 0); OP.gt_s(b); OP.if_(b, I32); OP.get(b, 8); OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.get(b, 12); OP.i32(b, 1); OP.sub(b); OP.sub(b); OP.tee(b, 8);
    OP.i32(b, -1); OP.lt_s(b); OP.if_(b); OP.i32(b, -1); OP.set(b, 8); OP.end(b);
    OP.get(b, 9); OP.i32(b, 0); OP.gt_s(b); OP.if_(b, I32); OP.get(b, 9); OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.get(b, 12); OP.i32(b, 1); OP.sub(b); OP.sub(b); OP.tee(b, 9);
    OP.i32(b, -1); OP.lt_s(b); OP.if_(b); OP.i32(b, -1); OP.set(b, 9); OP.end(b);
    OP.end(b);
    OP.i32(b, RGAP_BASE); OP.get(b, 3); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.set(b, 19);
    OP.get(b, 8); OP.i32(b, 0); OP.gt_s(b); OP.if_(b, I32); OP.get(b, 8); OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.get(b, 19); OP.ld16s(b, 0); OP.add(b); OP.set(b, 8);
    OP.get(b, 9); OP.i32(b, 0); OP.gt_s(b); OP.if_(b, I32); OP.get(b, 9); OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.get(b, 19); OP.ld16s(b, 2); OP.add(b); OP.set(b, 9);
    OP.end(b);

    OP.get(b, 25); OP.i32(b, 8); OP.sub(b); OP.set(b, 25);
    OP.get(b, 3); OP.i32(b, 1); OP.sub(b); OP.set(b, 3);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 21);
    funcs.push(encodeFunc([...new Array(26).fill(I32), I64], b));
  }

  // 14: solveGaps(pre=0, endA=1, endB=2, numRuns=3) -> err (reads packed 8B RUNS_BASE!)
  {
    const b = [];
    OP.get(b, 0); OP.set(b, 5);
    OP.get(b, 0); OP.set(b, 6);
    OP.i32(b, 0); OP.set(b, 4);
    OP.i32(b, RUNS_BASE); OP.set(b, 11); // runPtr
    OP.block(b); OP.loop(b);
    OP.get(b, 4); OP.get(b, 3); OP.gt_u(b); OP.br_if(b, 1);
    OP.get(b, 4); OP.get(b, 3); OP.lt_u(b);
    OP.if_(b);
    OP.get(b, 11); OP.ld16u(b, 6); OP.tee(b, 9); // rspan
    OP.eqz(b);
    OP.if_(b);
    OP.get(b, 11); OP.i32(b, 8); OP.add(b); OP.set(b, 11);
    OP.get(b, 4); OP.i32(b, 1); OP.add(b); OP.set(b, 4);
    OP.br(b, 2);
    OP.end(b);
    OP.get(b, 11); OP.ld16u(b, 0); OP.set(b, 7);
    OP.get(b, 11); OP.ld16u(b, 2); OP.set(b, 8);
    OP.else_(b);
    OP.get(b, 1); OP.set(b, 7);
    OP.get(b, 2); OP.set(b, 8);
    OP.end(b);

    OP.i32(b, 0); OP.set(b, 10);
    OP.block(b); OP.loop(b);
    OP.get(b, 5); OP.get(b, 7); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 6); OP.get(b, 8); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ARR_A); OP.get(b, 5); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, ARR_B); OP.get(b, 6); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 5); OP.i32(b, 1); OP.add(b); OP.set(b, 5);
    OP.get(b, 6); OP.i32(b, 1); OP.add(b); OP.set(b, 6);
    OP.get(b, 10); OP.i32(b, 1); OP.add(b); OP.set(b, 10);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 10);
    OP.if_(b);
    OP.i32(b, REG_CUR_O); OP.i32(b, REG_CUR_O); OP.ld32(b); OP.get(b, 10); OP.add(b); OP.st32(b);
    OP.i32(b, REG_CUR_P); OP.i32(b, REG_CUR_P); OP.ld32(b); OP.get(b, 10); OP.add(b); OP.st32(b);
    OP.end(b);

    OP.get(b, 7); OP.get(b, 5); OP.gt_u(b);
    OP.get(b, 8); OP.get(b, 6); OP.gt_u(b); OP.or(b);
    OP.if_(b);
    OP.get(b, 5); OP.get(b, 7); OP.get(b, 6); OP.get(b, 8); OP.call(b, F_MYERS);
    OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.end(b);

    OP.get(b, 4); OP.get(b, 3); OP.lt_u(b);
    OP.if_(b);
    OP.i32(b, REG_CUR_O); OP.i32(b, REG_CUR_O); OP.ld32(b); OP.get(b, 9); OP.add(b); OP.st32(b);
    OP.i32(b, REG_CUR_P); OP.i32(b, REG_CUR_P); OP.ld32(b); OP.get(b, 9); OP.add(b); OP.st32(b);
    OP.get(b, 7); OP.get(b, 9); OP.add(b); OP.set(b, 5);
    OP.get(b, 8); OP.get(b, 9); OP.add(b); OP.set(b, 6);
    OP.get(b, 11); OP.i32(b, 8); OP.add(b); OP.set(b, 11);
    OP.end(b);

    OP.get(b, 4); OP.i32(b, 1); OP.add(b); OP.set(b, 4);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.i32(b, REG_ERR); OP.ld32(b);
    funcs.push(encodeFunc(new Array(8).fill(I32), b));
  }

  // 15: emitRange(opByte=0, offTable=1, startIdx=2, endIdx=3, lastLine=4) -> void
  // Hoisted bare-last-line check OUTSIDE hot loop + <=64B SIMD128 copy!
  {
    const b = [];
    OP.get(b, 2); OP.get(b, 3); OP.ge_u(b);
    OP.if_(b); OP.ret(b); OP.end(b);
    OP.i32(b, REG_OUT_POS); OP.ld32(b); OP.set(b, 5);
    OP.get(b, 1); OP.get(b, 2); OP.i32(b, 2); OP.shl(b); OP.add(b); OP.tee(b, 6);
    OP.ld32(b, 0); OP.set(b, 7);
    OP.i32(b, 0); OP.set(b, 10);

    OP.get(b, 3); OP.get(b, 4); OP.eq(b);
    OP.if_(b);
    OP.i32(b, 1); OP.set(b, 10);
    OP.get(b, 3); OP.i32(b, 1); OP.sub(b); OP.set(b, 3);
    OP.end(b);

    OP.get(b, 2); OP.get(b, 3); OP.lt_u(b);
    OP.if_(b);
    OP.block(b); OP.loop(b);
    OP.get(b, 6); OP.ld32(b, 4); OP.tee(b, 8); OP.get(b, 7); OP.sub(b); OP.set(b, 9);
    OP.get(b, 5); OP.get(b, 9); OP.add(b); OP.i32(b, OUT_BASE + OUT_CAP - 80); OP.gt_u(b);
    OP.if_(b);
    OP.i32(b, REG_OUT_POS); OP.get(b, 5); OP.st32(b);
    OP.get(b, 0); OP.get(b, 7); OP.get(b, 9); OP.call(b, F_WLINE);
    OP.i32(b, REG_OUT_POS); OP.ld32(b); OP.set(b, 5);
    OP.else_(b);
    OP.get(b, 5); OP.get(b, 0); OP.st8(b);
    OP.get(b, 5); OP.i32(b, 1); OP.add(b); OP.set(b, 5);
    // Uncond64 SIMD128 copy: 1 single branch (>64B rare <5%), 0 length-bucket mispredicts!
    OP.get(b, 9); OP.i32(b, 64); OP.le_u(b);
    OP.if_(b);
    OP.get(b, 5); OP.get(b, 7); OP.v128_load(b, 0); OP.v128_store(b, 0);
    OP.get(b, 5); OP.get(b, 7); OP.v128_load(b, 16); OP.v128_store(b, 16);
    OP.get(b, 5); OP.get(b, 7); OP.v128_load(b, 32); OP.v128_store(b, 32);
    OP.get(b, 5); OP.get(b, 7); OP.v128_load(b, 48); OP.v128_store(b, 48);
    OP.else_(b);
    OP.get(b, 5); OP.get(b, 7); OP.get(b, 9); OP.mcopy(b);
    OP.end(b);
    OP.get(b, 5); OP.get(b, 9); OP.add(b); OP.set(b, 5);
    OP.end(b);
    OP.get(b, 2); OP.i32(b, 1); OP.add(b); OP.tee(b, 2); OP.get(b, 3); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 8); OP.set(b, 7);
    OP.get(b, 6); OP.i32(b, 4); OP.add(b); OP.set(b, 6);
    OP.br(b, 0);
    OP.end(b); OP.end(b);
    OP.get(b, 10);
    OP.if_(b);
    OP.get(b, 8); OP.set(b, 7);
    OP.get(b, 6); OP.i32(b, 4); OP.add(b); OP.set(b, 6);
    OP.end(b);
    OP.end(b);

    OP.i32(b, REG_OUT_POS); OP.get(b, 5); OP.st32(b);
    OP.get(b, 10);
    OP.if_(b);
    OP.get(b, 6); OP.ld32(b, 4); OP.get(b, 7); OP.sub(b); OP.set(b, 9);
    OP.get(b, 0); OP.get(b, 7); OP.get(b, 9); OP.call(b, F_WLINE);
    OP.end(b);
    funcs.push(encodeFunc([I32, I32, I32, I32, I32, I32], b));
  }

  // 16: emitPatch(oldN=0, newM=1, isFirst=2) -> void
  {
    const b = [];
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
    OP.i32(b, CHG_BASE); OP.get(b, 7); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.ld16u(b, 0);
    OP.i32(b, CHG_BASE); OP.get(b, 7); OP.i32(b, 1); OP.sub(b); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.ld16u(b, 0); OP.get(b, 17); OP.ld16u(b, 4); OP.add(b); OP.sub(b);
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
    OP.i32(b, CHG_BASE); OP.get(b, 6); OP.i32(b, 1); OP.add(b); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.ld16u(b, 0);
    OP.i32(b, CHG_BASE); OP.get(b, 6); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.ld16u(b, 0); OP.get(b, 17); OP.ld16u(b, 4); OP.add(b); OP.sub(b);
    OP.i32(b, 6); OP.gt_s(b); OP.br_if(b, 1);
    OP.get(b, 6); OP.i32(b, 1); OP.add(b); OP.set(b, 6);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 128); OP.call(b, F_FLUSH_IF);
    OP.i32(b, CHG_BASE); OP.get(b, 5); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.ld16u(b, 0); OP.tee(b, 13);
    OP.i32(b, 3); OP.gt_s(b);
    OP.if_(b, I32); OP.get(b, 13); OP.i32(b, 3); OP.sub(b);
    OP.else_(b); OP.i32(b, 0); OP.end(b);
    OP.set(b, 8);
    OP.get(b, 17); OP.ld16u(b, 2); OP.get(b, 13); OP.get(b, 8); OP.sub(b); OP.sub(b); OP.set(b, 10);

    OP.i32(b, CHG_BASE); OP.get(b, 6); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.tee(b, 17);
    OP.ld16u(b, 0); OP.get(b, 17); OP.ld16u(b, 4); OP.add(b); OP.set(b, 14);
    OP.get(b, 0); OP.get(b, 14); OP.sub(b); OP.tee(b, 15);
    OP.i32(b, 3); OP.gt_s(b); OP.if_(b); OP.i32(b, 3); OP.set(b, 15); OP.end(b);
    OP.get(b, 14); OP.get(b, 15); OP.add(b); OP.set(b, 9);
    OP.get(b, 17); OP.ld16u(b, 2); OP.get(b, 17); OP.ld16u(b, 6); OP.add(b); OP.get(b, 15); OP.add(b); OP.set(b, 11);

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

    OP.get(b, 8); OP.set(b, 12);
    OP.get(b, 5); OP.set(b, 7);
    OP.block(b); OP.loop(b);
    OP.get(b, 7); OP.get(b, 6); OP.gt_u(b); OP.br_if(b, 1);
    OP.i32(b, CHG_BASE); OP.get(b, 7); OP.i32(b, 3); OP.shl(b); OP.add(b); OP.set(b, 17);
    OP.get(b, 17); OP.ld16u(b, 0); OP.set(b, 13);
    OP.get(b, 17); OP.ld16u(b, 2); OP.set(b, 14);
    OP.get(b, 17); OP.ld16u(b, 4); OP.set(b, 15);
    OP.get(b, 17); OP.ld16u(b, 6); OP.set(b, 16);

    OP.i32(b, 0x3d); OP.i32(b, OLD_OFF); OP.get(b, 12); OP.get(b, 13); OP.get(b, 0); OP.call(b, F_EMIT_RANGE);
    OP.i32(b, 0x2d); OP.i32(b, OLD_OFF); OP.get(b, 13); OP.get(b, 13); OP.get(b, 15); OP.add(b); OP.get(b, 0); OP.call(b, F_EMIT_RANGE);
    OP.i32(b, 0x2b); OP.i32(b, NEW_OFF); OP.get(b, 14); OP.get(b, 14); OP.get(b, 16); OP.add(b); OP.get(b, 1); OP.call(b, F_EMIT_RANGE);

    OP.get(b, 13); OP.get(b, 15); OP.add(b); OP.set(b, 12);
    OP.get(b, 7); OP.i32(b, 1); OP.add(b); OP.set(b, 7);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0x3d); OP.i32(b, OLD_OFF); OP.get(b, 12); OP.get(b, 9); OP.get(b, 0); OP.call(b, F_EMIT_RANGE);

    OP.get(b, 6); OP.i32(b, 1); OP.add(b); OP.set(b, 5);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 16); OP.call(b, F_FLUSH_IF);
    OP.i32(b, REG_OUT_POS); OP.ld32(b); OP.tee(b, 17); OP.i32(b, 0x22); OP.st8(b);
    OP.i32(b, REG_OUT_LEN); OP.get(b, 17); OP.i32(b, 1); OP.add(b); OP.i32(b, OUT_BASE); OP.sub(b); OP.st32(b);
    funcs.push(encodeFunc(new Array(15).fill(I32), b));
  }

  // 17: processCase(inPos=0, inEnd=1, isFirst=2) -> i32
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
    OP.get(b, 5); OP.get(b, 6); OP.or(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.get(b, 1); OP.call(b, F_SCAN_INTERN_A); OP.tee(b, 3);
    OP.i32(b, -1); OP.eq(b); OP.if_(b); OP.i32(b, 1); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.i32(b, -2); OP.eq(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.i32(b, 1); OP.set(b, 5); OP.br(b, 1);
    OP.end(b);

    OP.get(b, 14); OP.i32(b, 3); OP.eq(b);
    OP.get(b, 13); OP.ld16u(b); OP.i32(b, 0x656e); OP.eq(b); OP.and(b);
    OP.get(b, 13); OP.ld8u(b, 2); OP.i32(b, 0x77); OP.eq(b); OP.and(b);
    OP.if_(b);
    OP.get(b, 5); OP.eqz(b); OP.get(b, 6); OP.or(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 3); OP.get(b, 1); OP.i32(b, REG_OLD_N); OP.ld32(b); OP.call(b, F_SCAN_INTERN_B); OP.tee(b, 3);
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

    OP.i32(b, 0); OP.set(b, 9);
    OP.block(b); OP.loop(b);
    OP.get(b, 9); OP.get(b, 7); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 9); OP.get(b, 8); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ARR_A); OP.get(b, 9); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, ARR_B); OP.get(b, 9); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 9); OP.i32(b, 1); OP.add(b); OP.set(b, 9);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.i32(b, 0); OP.set(b, 10);
    OP.block(b); OP.loop(b);
    OP.get(b, 10); OP.get(b, 7); OP.get(b, 9); OP.sub(b); OP.ge_u(b); OP.br_if(b, 1);
    OP.get(b, 10); OP.get(b, 8); OP.get(b, 9); OP.sub(b); OP.ge_u(b); OP.br_if(b, 1);
    OP.i32(b, ARR_A); OP.get(b, 7); OP.i32(b, 1); OP.sub(b); OP.get(b, 10); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.i32(b, ARR_B); OP.get(b, 8); OP.i32(b, 1); OP.sub(b); OP.get(b, 10); OP.sub(b); OP.i32(b, 1); OP.shl(b); OP.add(b); OP.ld16u(b);
    OP.ne(b); OP.br_if(b, 1);
    OP.get(b, 10); OP.i32(b, 1); OP.add(b); OP.set(b, 10);
    OP.br(b, 0);
    OP.end(b); OP.end(b);

    OP.get(b, 7); OP.get(b, 10); OP.sub(b); OP.set(b, 11);
    OP.get(b, 8); OP.get(b, 10); OP.sub(b); OP.set(b, 12);

    OP.i32(b, REG_CHG_CNT); OP.i32(b, 0); OP.st32(b);
    OP.i32(b, REG_TOT_DEL); OP.i32(b, 0); OP.st32(b);
    OP.i32(b, REG_TOT_INS); OP.i32(b, 0); OP.st32(b);
    OP.i32(b, REG_CUR_O); OP.get(b, 9); OP.st32(b);
    OP.i32(b, REG_CUR_P); OP.get(b, 9); OP.st32(b);
    OP.i32(b, REG_ERR); OP.i32(b, 0); OP.st32(b);

    OP.get(b, 11); OP.get(b, 9); OP.sub(b); OP.set(b, 15);
    OP.get(b, 12); OP.get(b, 9); OP.sub(b); OP.set(b, 16);
    OP.get(b, 15); OP.get(b, 16); OP.or(b);
    OP.if_(b);
    OP.get(b, 15); OP.eqz(b);
    OP.if_(b); OP.i32(b, 0); OP.get(b, 16); OP.call(b, F_EMIT);
    OP.else_(b);
    OP.get(b, 16); OP.eqz(b);
    OP.if_(b); OP.get(b, 15); OP.i32(b, 0); OP.call(b, F_EMIT);
    OP.else_(b);
    OP.get(b, 9); OP.get(b, 11); OP.get(b, 12); OP.call(b, F_LIS_KADANE); OP.tee(b, 18);
    OP.i32(b, 0); OP.lt_s(b); OP.if_(b); OP.i32(b, 3); OP.ret(b); OP.end(b);
    OP.get(b, 9); OP.get(b, 11); OP.get(b, 12); OP.get(b, 18); OP.call(b, F_SOLVE_GAPS);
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
process.getBuiltinModule('v8').setFlagsFromString('--liftoff-only --no-incremental-marking');
const fs = process.getBuiltinModule('fs');
const IN_BASE = ${IN_BASE}, OUT_BASE = ${OUT_BASE}, INIT_PAGES = ${INIT_PAGES};
const REG_NEXT_IN = ${REG_NEXT_IN >> 2}, REG_OUT_LEN = ${REG_OUT_LEN >> 2};
const WASM = Buffer.from('${b64}', 'base64');

const inPath = (process.env.MAKEFUN_INPUT_DIR || '/input') + '/cases.json';
const outPath = (process.env.MAKEFUN_OUTPUT_DIR || '/output') + '/answers.json';

const mem = new WebAssembly.Memory({ initial: INIT_PAGES });
let u8 = new Uint8Array(mem.buffer);
let i32 = new Int32Array(mem.buffer);
let inCap = ${INIT_IN_CAP};
const inFd = fs.openSync(inPath, 'r');
const outFd = fs.openSync(outPath, 'w');
const flush = (p, l) => { if (l > 0) fs.writeSync(outFd, u8, p, l); };
const proc = new WebAssembly.Instance(new WebAssembly.Module(WASM), { e: { f: flush, m: mem } }).exports.p;

let inPos = IN_BASE, inEnd = IN_BASE, eof = false, isFirst = 1, fb = false;
const n0 = fs.readSync(inFd, u8, IN_BASE, inCap, null);
if (n0 > 0) inEnd = IN_BASE + n0; else eof = true;

for (;;) {
  if (!eof && inPos > IN_BASE && (inEnd - inPos) < 0x270000) {
    const rem = inEnd - inPos;
    if (rem > 0) u8.copyWithin(IN_BASE, inPos, inEnd);
    inPos = IN_BASE;
    inEnd = IN_BASE + rem;
    const got = fs.readSync(inFd, u8, inEnd, inCap - rem, null);
    if (got > 0) inEnd += got; else eof = true;
  }
  const st = proc(inPos, inEnd, isFirst);
  if (st === 0) {
    const ol = i32[REG_OUT_LEN];
    inPos = i32[REG_NEXT_IN];
    isFirst = 0;
    if (inPos < inEnd && u8[inPos] === 0x5d) {
      u8[OUT_BASE + ol] = 0x5d;
      fs.writeSync(outFd, u8, OUT_BASE, ol + 1);
      break;
    }
    if (ol > 0) fs.writeSync(outFd, u8, OUT_BASE, ol);
  } else if (st === 2) {
    if (isFirst) { u8[OUT_BASE] = 0x5b; u8[OUT_BASE + 1] = 0x5d; fs.writeSync(outFd, u8, OUT_BASE, 2); }
    else { u8[OUT_BASE] = 0x5d; fs.writeSync(outFd, u8, OUT_BASE, 1); }
    break;
  } else if (st === 1) {
    if (eof) { fb = true; break; }
    const rem = inEnd - inPos;
    if (rem > 0 && inPos !== IN_BASE) u8.copyWithin(IN_BASE, inPos, inEnd);
    inPos = IN_BASE;
    inEnd = IN_BASE + rem;
    if (rem >= inCap) {
      if (inCap >= 0x1000000) { fb = true; break; }
      mem.grow(16);
      u8 = new Uint8Array(mem.buffer);
      i32 = new Int32Array(mem.buffer);
      inCap += 16 * 65536;
    }
    const got = fs.readSync(inFd, u8, inEnd, inCap - rem, null);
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
console.log('Built v8.0 r.cjs: wasmBytes=' + bytes.length + ', r.cjs bytes=' + runnerSrc.length + ', INIT_PAGES=' + INIT_PAGES + ', INIT_IN_CAP=' + INIT_IN_CAP);
