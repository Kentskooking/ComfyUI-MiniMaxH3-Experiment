import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

globalThis.h3Extensions = [];
const source = (await readFile(new URL("../web/frame_controls.js", import.meta.url), "utf8"))
    .replace('import { app } from "../../scripts/app.js";', 'const app = {registerExtension: e => globalThis.h3Extensions.push(e)};');
const controlsURL = `data:text/javascript;base64,${Buffer.from(source).toString("base64")}`;
const { tailBoundaries, nearest, steppedWidget } = await import(controlsURL);

test("tail arrows visit every boundary in both directions; typed values use nearest", () => {
    const allowed = [0, 4, 5, 9, 13, 17, 21, 22, 26, 30, 34, 38, 39];
    assert.deepEqual(tailBoundaries(39), allowed);
    const node = {pos:[0,0],size:[300,100],setDirtyCanvas(){}};
    const widget = {value:0, callback(){}, onClick(){}, setValue(value){this.value=value;this.callback(value);}};
    steppedWidget(node, widget, value => nearest(value, allowed), (value, direction) => direction > 0
        ? allowed.find(v=>v>value) ?? allowed.at(-1) : allowed.findLast(v=>v<value) ?? 0);
    for (const expected of allowed.slice(1)) {
        widget.onClick({e:{canvasX:290}});
        assert.equal(widget.value, expected);
    }
    for (const expected of allowed.slice(0,-1).reverse()) {
        widget.decrementValue({});
        assert.equal(widget.value, expected);
    }
    for (const [input,expected] of [[1,0],[3,4],[6,5],[7,5],[8,9],[20,21],[999,39]]) {
        widget.setValue(input);
        assert.equal(widget.value, expected);
    }
    assert.equal(tailBoundaries(90).at(-1),90);
    assert.ok(tailBoundaries(90).includes(51));
});

test("motion controls step through signed 17-frame groups", async () => {
    const node = {widgets:[{name:'endpoint_inset_frames',value:0,options:{},onClick(){},
        setValue(value){this.value=value;this.callback(value);}}],setDirtyCanvas(){}};
    function Motion(){}
    await globalThis.h3Extensions[0].beforeRegisterNodeDef(Motion,{name:'H3ExperimentsFLFMotionContinuity'});
    Motion.prototype.onNodeCreated.call(node);
    const widget=node.widgets[0];
    widget.decrementValue({}); assert.equal(widget.value,-17);
    widget.decrementValue({}); assert.equal(widget.value,-34);
    widget.incrementValue({}); assert.equal(widget.value,-17);
    for(const [input,expected] of [[-9,-17],[-8,0],[26,34],[9999,9996],[-9999,-9996]]) {
        widget.setValue(input); assert.equal(widget.value,expected);
    }
});

test("sampler loads old values without shifting the profile or retaining retired inputs", async () => {
    const names = ["cycles", "context_frames", "mask_playback", "save_checkpoints", "checkpoint_prefix",
        "editable_tail_frames", "editable_tail_profile"];
    class Sampler {
        constructor() {
            this.widgets = names.map((name, i) => ({name, value: [2, 39, "loop", true, "default", 0, "flat"][i]}));
            this.inputs = [];
            this.removed = [];
        }
        configure(info) {
            this.inputs = structuredClone(info.inputs ?? []);
            info.widgets_values.forEach((value, index) => this.widgets[index].value = value);
        }
        removeInput(index) { this.removed.push(this.inputs[index].name); this.inputs.splice(index, 1); }
    }
    await globalThis.h3Extensions[0].beforeRegisterNodeDef(Sampler, {name: "H3ExperimentsContinuationSampler"});
    const base = [5, 39, "hold", false, "my_saved_prefix", 22];
    for (const profile of ["flat", "ramp"]) {
        for (const strength of [0, .5, 1]) {
            for (const clock of ["global", "window_local"]) {
                const node = new Sampler();
                const saved = {widgets_values: [...base, strength, profile, clock]};
                const original = structuredClone(saved);
                node.configure(saved);
                assert.deepEqual(node.widgets.map(w => w.value), [...base, profile]);
                assert.deepEqual(saved, original);
                const reloaded = new Sampler();
                reloaded.configure({widgets_values: node.widgets.map(w => w.value)});
                assert.deepEqual(reloaded.widgets, node.widgets);
            }
        }
    }
    for (const values of [[...base, .5], [...base, 1, "ramp"], base.slice(0, 5)]) {
        const node = new Sampler();
        node.configure({widgets_values: values});
        assert.equal(node.widgets[5].value, values[5] ?? 0);
        assert.equal(node.widgets[6].value, values[7] ?? "flat");
    }
    const linked = new Sampler();
    linked.configure({widgets_values: [...base, null, "ramp", null], inputs: [
        {name: "guider", link: 20}, {name: "editable_tail_strength", link: 21},
        {name: "editable_tail_profile", link: 22}, {name: "model_clock", link: 23},
        {name: "cycles", link: 24},
    ]});
    assert.deepEqual(linked.inputs, [{name: "guider", link: 20}, {name: "editable_tail_profile", link: 22}, {name: "cycles", link: 24}]);
    assert.deepEqual(linked.removed, ["model_clock", "editable_tail_strength"]);
    assert.equal(linked.widgets[6].value, "ramp");
});

test("video length fields stay synchronized after edits, arrows, and reload", async () => {
    const source = (await readFile(new URL("../web/video_length.js", import.meta.url), "utf8"))
        .replace('import { app } from "../../scripts/app.js";', 'const app = {registerExtension: e => globalThis.h3Extensions.push(e)};')
        .replace('"./frame_controls.js"', JSON.stringify(controlsURL));
    await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);
    const widget = (name,value,callback=()=>{},options={}) => ({name,value,callback,options,onClick(){},
        setValue(value){this.value=value;this.callback(value);}});
    const node = {widgets:[widget('frames',107)],inputs:[],size:[280,100],setDirtyCanvas(){},
        computeSize(){return this.size},setSize(size){this.size=size},
        addWidget(type,name,value,callback,options){const w=widget(name,value,callback,options);this.widgets.push(w);return w;}};
    function Length(){}
    await globalThis.h3Extensions.find(e=>e.name==='H3Experiments.VideoLength')
        .beforeRegisterNodeDef(Length,{name:'H3ExperimentsVideoLength'});
    Length.prototype.onNodeCreated.call(node);
    const [frames,seconds]=node.widgets;
    for(const [input,expected] of [[5,124],[15,362],[0,5],[12.5,294]]){
        seconds.setValue(input);assert.equal(frames.value,expected);assert.equal(seconds.value,expected/24);
    }
    frames.setValue(300);assert.equal(frames.value,294);assert.equal(seconds.value,12.25);
    frames.incrementValue({});assert.equal(frames.value,311);assert.equal(seconds.value,311/24);
    seconds.decrementValue({});assert.equal(frames.value,294);assert.equal(seconds.value,12.25);
    frames.value=107;seconds.value=0;node.onConfigure();assert.equal(seconds.value,107/24);
    node.inputs=[{name:'frames',link:1}];node.onConnectionsChange();await new Promise(queueMicrotask);
    assert.equal(seconds.disabled,true);
    node.onExecuted({h3_video_length:[124,124/24]});assert.equal(seconds.value,124/24);
});
