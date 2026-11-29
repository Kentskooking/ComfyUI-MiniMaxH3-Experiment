import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {test} from "node:test";

const dataUrl = text => `data:text/javascript;base64,${Buffer.from(text).toString('base64')}`;
const stub = 'const app = {registerExtension(){}};';
const controls = (await readFile(new URL('../web/frame_controls.js',import.meta.url),'utf8'))
    .replace('import { app } from "../../scripts/app.js";',stub);
const source = (await readFile(new URL('../web/segment_review.js',import.meta.url),'utf8'))
    .replace('import { app } from "../../scripts/app.js";',stub)
    .replace('import { api } from "../../scripts/api.js";','const api = {};')
    .replace('"./frame_controls.js"',JSON.stringify(dataUrl(controls)));
const {rerollPlan, segmentPlayer} = await import(dataUrl(source));
const settings = {editable_tail:51,editable_head:60,context_a_frames:90,context_b_frames:90};
const segments = [];
for(let i=0;i<4;i++) {
    segments.push({id:`source:${i}`,kind:'source',index:i,start:i*221,end:i*221+124,frames:124});
    if(i<3)segments.push({id:`bridge:${i}`,kind:'bridge',index:i,start:i*221+124,end:(i+1)*221,frames:97});
}
test('source selection automatically repairs its adjacent sides without cascading',()=>{
    assert.deepEqual(rerollPlan(segments,settings,['source:1']),{planned:['source:1'],repairs:{'bridge:0':['b'],'bridge:1':['a']}});
    assert.deepEqual(rerollPlan(segments,settings,['source:3']),{planned:['source:3'],repairs:{'bridge:2':['b']}});
});
test('a bridge reroll repairs only direct neighbors',()=>{
    assert.deepEqual(rerollPlan(segments,settings,['bridge:0']),{planned:['bridge:0'],repairs:{'bridge:1':['a']}});
});
test('locked source edges do not trigger adjacent repairs',()=>{
    assert.deepEqual(rerollPlan(segments,{...settings,editable_tail:0,editable_head:0},['bridge:1']),{planned:['bridge:1'],repairs:{}});
});
test('source 4 and bridge 3 do not propagate repairs beyond bridge 2',()=>{
    assert.deepEqual(rerollPlan(segments,settings,['source:3','bridge:2']),{planned:['source:3','bridge:2'],repairs:{'bridge:1':['b']}});
});

class MediaElement extends EventTarget {
    constructor() {
        super(); this.children=[]; this.paused=true; this.readyState=0; this.currentTime=0;
        this.textContent=''; this.loadCount=0; this.error=null;
    }
    append(...children) { this.children.push(...children); }
    setAttribute(name,value) { this[name]=value; }
    removeAttribute(name) { delete this[name]; }
    play() {
        this.paused=false; this.dispatchEvent(new Event('play'));
        return new Promise((resolve,reject)=>{this.rejectPlay=reject;});
    }
    pause() {
        if (!this.paused) { this.paused=true; this.dispatchEvent(new Event('pause')); }
        this.rejectPlay?.(new DOMException('play canceled','AbortError')); this.rejectPlay=null;
    }
    load() { this.loadCount++; this.pause(); this.error=null; this.readyState=0; }
}

function playerFixture(t) {
    globalThis.document={createElement:()=>new MediaElement()};
    t.after(()=>{delete globalThis.document;});
    const player=segmentPlayer('/saved-video.mp4',{start:442,end:566,context_start:442,context_end:566},24);
    const [bar,reload,message]=player.controls.children;
    const play=bar.children[0];
    player.video.readyState=1;
    player.video.dispatchEvent(new Event('loadedmetadata'));
    return {...player,play,reload,message};
}
const settle=()=>new Promise(resolve=>setImmediate(resolve));

test('pausing a pending play does not display an abort error',async t=>{
    const p=playerFixture(t);
    p.play.dispatchEvent(new Event('click'));
    p.play.dispatchEvent(new Event('click'));
    await settle();
    assert.equal(p.message.textContent,'');
    assert.equal(p.video.paused,true);
    p.video.dispatchEvent(new Event('play'));
    assert.equal(p.play.textContent,'Play');
});
test('aborted media can reload without queuing generation and seeks back to its segment',t=>{
    const p=playerFixture(t);
    p.video.error={code:1};
    p.video.dispatchEvent(new Event('error'));
    assert.match(p.message.textContent,/loading was interrupted/);
    p.reload.dispatchEvent(new Event('click'));
    assert.equal(p.video.loadCount,1);
    assert.equal(p.video.error,null);
    assert.equal(p.play.disabled,true);
    p.video.readyState=1;
    p.video.dispatchEvent(new Event('loadedmetadata'));
    assert.equal(p.video.currentTime,442/24);
    assert.equal(p.play.disabled,false);
    assert.equal(p.message.textContent,'');
});
test('disposing cancels pending play silently',async t=>{
    const p=playerFixture(t);
    p.play.dispatchEvent(new Event('click'));
    p.dispose();
    await settle();
    assert.equal(p.message.textContent,'');
    assert.equal(p.video.src,undefined);
});

test('bridge playback always includes surrounding context',t=>{
    globalThis.document={createElement:()=>new MediaElement()};
    t.after(()=>{delete globalThis.document;});
    const p=segmentPlayer('/video.mp4',{start:124,end:221,context_start:34,context_end:311},24);
    p.video.readyState=1; p.video.dispatchEvent(new Event('loadedmetadata'));
    assert.equal(p.video.currentTime,34/24);
    assert.equal(p.controls.children[0].children[1].max,276);
});
