import assert from 'node:assert/strict';
import {Features} from '../mobile/features.mjs';
import {Round} from '../mobile/round.mjs';

const f = new Features();
for(let i=0;i<29;i++) assert.equal(f.append([null,null]),null);
const matrix=f.append([null,null]);
assert.equal(matrix.length,30*275);
assert(matrix.every(Number.isFinite));
const round=new Round();
round.prepare(['ready','ready'],0);
round.prepare(['ready','ready'],1);
round.prepare(['ready','ready'],2);
round.prepare(['ready','ready'],3);
round.prepare(['ready','ready'],3.5);
assert.equal(round.phase,'washing');
round.update([0,.2,.8,0,0,0,0],true,.1);
assert.equal(round.times[0],.1);
for(let i=0;i<32;i++) round.update([1,0,0,0,0,0,0],true,.1);
assert(Math.abs(round.times[0]-3.1)<1e-6);
round.update([0,.19,.81,0,0,0,0],true,.1);
assert(Math.abs(round.times[0]-3.1)<1e-6);
const clean=new Round();
clean.phase="washing";
let out;
for(let i=0;i<480;i++) {
  const scores=Array(7).fill(0);
  scores[clean.index+1]=1;
  out=clean.update(scores,true,.1);
}
assert.equal(out.result.success,true);
assert.equal(out.result.total,100);
assert.equal(out.result.germs_done.length,9);
const left=new Round();left.phase='washing';
assert.equal(left.update([1,0,0,0,0,0,0],false,5).result.reason,'left');
const timeout=new Round();timeout.phase='washing';
assert.equal(timeout.update([1,0,0,0,0,0,0],true,120).result.reason,'time');
console.log("PASS: features, preparation, threshold, transition, completion, loss, timeout");

