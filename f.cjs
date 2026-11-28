'use strict';
const fs = process.getBuiltinModule('fs');
const inPath = (process.env.MAKEFUN_INPUT_DIR || '/input') + '/cases.json';
const outPath = (process.env.MAKEFUN_OUTPUT_DIR || '/output') + '/answers.json';
import('./solve.js').then(({ run }) => {
  const cases = JSON.parse(fs.readFileSync(inPath, 'utf8'));
  const ans = new Array(cases.length);
  for (let i = 0; i < cases.length; i++) ans[i] = run(cases[i].input);
  fs.writeFileSync(outPath, JSON.stringify(ans));
});
