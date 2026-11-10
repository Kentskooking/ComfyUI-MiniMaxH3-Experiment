import { app } from "../../scripts/app.js";

const promptName = /^image_count\.prompt_\d+$/;

function rememberPrompts(node) {
    const saved = node.properties.h3_flf_prompts ??= {};
    for (const widget of node.widgets.filter(widget => promptName.test(widget.name))) {
        saved[widget.name] = widget.value;
    }
}

function rebuildSections(node) {
    node.widgets = node.widgets.filter(widget => widget.type !== "h3_flf_header");
    const reanchor = node.widgets.find(widget => widget.name === "image_count.reanchor_junction");
    if (reanchor) {
        if (Object.hasOwn(node.properties, "h3_flf_reanchor_junction")) {
            reanchor.value = node.properties.h3_flf_reanchor_junction;
        } else node.properties.h3_flf_reanchor_junction = reanchor.value;
        if (!reanchor.h3FLFCallback) {
            const callback = reanchor.callback;
            reanchor.callback = function (value) {
                node.properties.h3_flf_reanchor_junction = value;
                return callback?.apply(this, arguments);
            };
            reanchor.h3FLFCallback = true;
        }
    }
    const saved = node.properties.h3_flf_prompts ??= {};
    const count = Number(node.widgets.find(widget => widget.name === "image_count").value);
    for (let index = 1; index <= count; index++) {
        const prompt = node.widgets.find(widget => widget.name === `image_count.prompt_${index}`);
        if (prompt) {
            if (Object.hasOwn(saved, prompt.name)) prompt.value = saved[prompt.name];
            if (!prompt.h3FLFCallback) {
                const callback = prompt.callback;
                prompt.callback = function (value) {
                    node.properties.h3_flf_prompts[prompt.name] = value;
                    return callback?.apply(this, arguments);
                };
                prompt.h3FLFCallback = true;
            }
            prompt.computeLayoutSize = () => ({ minHeight: 140, maxHeight: 200 });
        }
        const header = {
            type: "h3_flf_header", name: `h3_flf_image_${index}`, index,
            serialize: false, options: { serialize: false },
            computeSize: width => [width, 55],
            draw(ctx, _node, width, y) {
                ctx.save();
                ctx.strokeStyle = "#5e777f";
                ctx.beginPath(); ctx.moveTo(12, y + 3); ctx.lineTo(width - 12, y + 3); ctx.stroke();
                ctx.fillStyle = "#d3e7ec";
                ctx.font = "bold 13px sans-serif";
                ctx.fillText(index < count ? `IMAGE ${index}  /  Motion to image ${index + 1}` : `IMAGE ${index}  /  Final endpoint`, 14, y + 21);
                ctx.restore();
            },
        };
        const following = prompt ?? node.widgets.find(widget => widget.name === "image_count.reanchor_junction");
        node.widgets.splice(following ? node.widgets.indexOf(following) : node.widgets.length, 0, header);
    }
    node.widgets_start_y = 80;
    node.setSize([Math.max(520, node.size[0]), node.computeSize()[1]]);
    node.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "H3Experiments.FLFChain",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "H3ExperimentsFLFContinuationSchedule") return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            const count = this.widgets.find(widget => widget.name === "image_count");
            const callback = count.callback;
            count.callback = (...args) => {
                rememberPrompts(this);
                const reanchor = this.properties.h3_flf_reanchor_junction;
                const result = callback?.apply(count, args);
                queueMicrotask(() => {
                    this.properties.h3_flf_reanchor_junction = reanchor;
                    rebuildSections(this);
                });
                return result;
            };
            rebuildSections(this);
            return result;
        };
        const configure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = configure?.apply(this, arguments);
            rememberPrompts(this);
            const reanchor = this.widgets.find(widget => widget.name === "image_count.reanchor_junction");
            if (reanchor) this.properties.h3_flf_reanchor_junction = reanchor.value;
            queueMicrotask(() => rebuildSections(this));
            return result;
        };
        const arrange = nodeType.prototype.arrange;
        nodeType.prototype.arrange = function () {
            arrange.apply(this, arguments);
            let changed = false;
            for (const header of this.widgets.filter(widget => widget.type === "h3_flf_header")) {
                const input = this.inputs.find(slot => slot.name === `image_count.images.image_${header.index}`);
                if (!input) continue;
                const y = header.y + 38;
                if (input.pos?.[0] !== 10 || input.pos?.[1] !== y) {
                    input.pos = [10, y];
                    changed = true;
                }
                input.label = `Image ${header.index}`;
            }
            if (changed) arrange.apply(this, arguments);
        };
    },
});
