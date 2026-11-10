import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

globalThis.h3Extensions = [];
const source = (await readFile(new URL("../web/frame_controls.js", import.meta.url), "utf8"))
    .replace('import { app } from "../../scripts/app.js";', 'const app = {registerExtension: e => globalThis.h3Extensions.push(e)};');
const { tailBoundaries, nearest, steppedWidget } = await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);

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
