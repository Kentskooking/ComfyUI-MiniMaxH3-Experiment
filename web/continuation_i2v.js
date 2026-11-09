import { app } from "../../scripts/app.js";

const nodeName = "H3ExperimentsContinuationI2VSchedule";
const promptName = /^cycles\.prompt_\d+$/;

function rememberPrompts(node) {
    const values = node.properties.h3_cycle_prompts ??= {};
    for (const widget of node.widgets.filter(widget => promptName.test(widget.name))) {
        values[widget.name] = widget.value;
    }
}

function arrangeImages(node) {
    let changed = false;
    for (const header of node.widgets.filter(widget => widget.type === "h3_cycle_header")) {
        for (const [offset, kind] of [[36, "first"], [58, "last"]]) {
            const input = node.inputs.find(slot => slot.name === `cycles.${kind}_frame_${header.cycle}`);
            if (!input) continue;
            const y = header.y + offset;
            if (input.pos?.[0] !== 10 || input.pos?.[1] !== y) {
                input.pos = [10, y];
                changed = true;
            }
            input.label = `${kind === "first" ? "First" : "Last"} frame (${header.cycle === 1 ? "anchor + context" : "visual context"})`;
        }
    }
    return changed;
}

function rebuildSections(node) {
    node.widgets = node.widgets.filter(widget => widget.type !== "h3_cycle_header");
    const values = node.properties.h3_cycle_prompts ??= {};
    const prompts = node.widgets.filter(widget => promptName.test(widget.name));
    for (const prompt of prompts) {
        if (Object.hasOwn(values, prompt.name)) prompt.value = values[prompt.name];
        if (!prompt.h3CycleCallback) {
            const callback = prompt.callback;
            prompt.callback = function (value) {
                node.properties.h3_cycle_prompts[prompt.name] = value;
                return callback?.apply(this, arguments);
            };
            prompt.h3CycleCallback = true;
        }
        const cycle = Number(prompt.name.split("_").pop());
        prompt.computeLayoutSize = () => ({ minHeight: 160, maxHeight: 220 });
        const header = {
            type: "h3_cycle_header", name: `h3_cycle_${cycle}`, cycle,
            serialize: false, options: { serialize: false },
            computeSize: width => [width, 80],
            draw(ctx, _node, width, y) {
                ctx.save();
                ctx.strokeStyle = "#5e777f";
                ctx.beginPath(); ctx.moveTo(12, y + 3); ctx.lineTo(width - 12, y + 3); ctx.stroke();
                ctx.fillStyle = "#d3e7ec";
                ctx.font = "bold 13px sans-serif";
                ctx.fillText(`CYCLE ${cycle}  /  ${cycle === 1 ? "Initial image anchors" : "Optional visual context"}`, 14, y + 21);
                ctx.restore();
            },
        };
        node.widgets.splice(node.widgets.indexOf(prompt), 0, header);
    }
    node.widgets_start_y = 80;
    node.setSize([Math.max(520, node.size[0]), node.computeSize()[1]]);
    node.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "H3Experiments.ContinuationI2V",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== nodeName) return;
        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onCreated?.apply(this, arguments);
            const count = this.widgets.find(widget => widget.name === "cycles");
            const callback = count.callback;
            count.callback = (...args) => {
                const result = callback?.apply(count, args);
                queueMicrotask(() => rebuildSections(this));
                return result;
            };
            rebuildSections(this);
            return result;
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            rememberPrompts(this);
            queueMicrotask(() => rebuildSections(this));
            return result;
        };
        const arrange = nodeType.prototype.arrange;
        nodeType.prototype.arrange = function () {
            arrange.apply(this, arguments);
            // Measure the relocated sockets again so hit targets follow the prompt sections.
            if (arrangeImages(this)) arrange.apply(this, arguments);
        };
    },
});
