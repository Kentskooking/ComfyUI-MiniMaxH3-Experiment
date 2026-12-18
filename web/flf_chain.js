import { app } from "../../scripts/app.js";

const promptName = /^(image_count\.prompt_\d+|loop_prompt)$/;
const lengthName = /^image_count\.length_\d+$/;

function widgetNames(count) {
    return ["width", "height", "length", "image_count",
        ...Array.from({ length: count - 1 }, (_, i) => `image_count.prompt_${i + 1}`),
        "image_count.reanchor_junction",
        ...Array.from({ length: count - 1 }, (_, i) => `image_count.length_${i + 1}`),
        "shared_prompt", "shared_prompt_text", "loop_all", "loop_prompt",
        "shared_audio_prompt", "trigger_word"];
}

function rememberPrompts(node) {
    const saved = node.properties.h3_flf_prompts ??= {};
    for (const widget of node.widgets.filter(widget => promptName.test(widget.name) || lengthName.test(widget.name))) {
        saved[widget.name] = widget.value;
    }
}

function rebuildSections(node) {
    node.widgets = node.widgets.filter(widget => widget.type !== "h3_flf_header");
    const shared = node.widgets.find(widget => widget.name === "shared_prompt");
    const sharedText = node.widgets.find(widget => widget.name === "shared_prompt_text");
    const triggerWord = node.widgets.find(widget => widget.name === "trigger_word");
    const sharedAudio = node.widgets.find(widget => widget.name === "shared_audio_prompt");
    const loop = node.widgets.find(widget => widget.name === "loop_all");
    const useLoop = loop?.value === true;
    const useShared = shared?.value === true;
    if (sharedText) {
        sharedText.hidden = !useShared;
        sharedText.computeLayoutSize = () => ({ minHeight: 140, maxHeight: 200 });
    }
    if (triggerWord) {
        triggerWord.hidden = false;
    }
    if (sharedAudio) {
        sharedAudio.hidden = false;
        sharedAudio.computeLayoutSize = () => ({ minHeight: 72, maxHeight: 110 });
    }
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
    const controls = [reanchor, shared, loop, triggerWord, sharedText, sharedAudio].filter(Boolean);
    const prompts = node.widgets.filter(widget => promptName.test(widget.name));
    const lengths = node.widgets.filter(widget => lengthName.test(widget.name));
    node.widgets = node.widgets.filter(widget => !controls.includes(widget) && !prompts.includes(widget) && !lengths.includes(widget));
    node.widgets.push(...controls);
    for (let index = 1; index <= count; index++) {
        const prompt = prompts.find(widget => widget.name === (index === count ? "loop_prompt" : `image_count.prompt_${index}`));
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
            if (!prompt.h3FLFSerialize) {
                prompt.serializeValue = () => {
                    const slot = node.inputs?.find(input => input.name === prompt.name);
                    return slot?.link != null ? "" : prompt.value;
                };
                prompt.h3FLFSerialize = true;
            }
            prompt.hidden = useShared || (index === count && !useLoop);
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
                ctx.fillText(index < count || useLoop ? `IMAGE ${index}  /  ${useShared ? "Shared motion to" : "Motion to"} image ${index < count ? index + 1 : 1}` : `IMAGE ${index}  /  Final endpoint`, 14, y + 21);
                ctx.restore();
            },
        };
        node.widgets.push(header);
        if (prompt) node.widgets.push(prompt);
        const length = index < count ? lengths.find(widget => widget.name === `image_count.length_${index}`) : null;
        if (length) {
            if (Object.hasOwn(saved, length.name)) length.value = saved[length.name];
            if (!length.h3FLFCallback) {
                const callback = length.callback;
                length.callback = function (value) {
                    node.properties.h3_flf_prompts[length.name] = value;
                    return callback?.apply(this, arguments);
                };
                length.h3FLFCallback = true;
            }
            if (!length.h3FLFSerialize) {
                length.serializeValue = () => {
                    const slot = node.inputs?.find(input => input.name === length.name);
                    return slot?.link != null ? 0 : length.value;
                };
                length.h3FLFSerialize = true;
            }
            node.widgets.push(length);
        }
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
                const reanchor = this.properties.h3_flf_reanchor_junction;
                const result = callback?.apply(count, args);
                queueMicrotask(() => {
                    this.properties.h3_flf_reanchor_junction = reanchor;
                    rebuildSections(this);
                });
                return result;
            };
            for (const control of this.widgets.filter(widget => ["shared_prompt", "loop_all"].includes(widget.name))) {
                const callback = control.callback;
                control.callback = (...args) => {
                    rememberPrompts(this);
                    const result = callback?.apply(control, args);
                    rebuildSections(this);
                    return result;
                };
            }
            rebuildSections(this);
            return result;
        };
        const restore = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info) {
            // DynamicCombo restores positional values in schema order, not visual order.
            const count = Number(this.widgets.find(widget => widget.name === "image_count").value);
            const names = widgetNames(count);
            const legacy = names.length - (count - 1);
            if (Array.isArray(info.widgets_values) && (info.widgets_values.length === legacy || info.widgets_values.length === legacy - 1)) {
                // Older workflows have no per-transition length slots: insert the 0 defaults after reanchor_junction.
                const values = [...info.widgets_values];
                values.splice(count + 4, 0, ...Array(Math.max(0, count - 1)).fill(0));
                info = {...info, widgets_values: values};
            }
            this.widgets = names.map(name => this.widgets.find(widget => widget.name === name)).filter(Boolean);
            return restore.call(this, info);
        };
        const serialize = nodeType.prototype.onSerialize;
        nodeType.prototype.onSerialize = function (info) {
            serialize?.apply(this, arguments);
            const count = Number(this.widgets.find(widget => widget.name === "image_count").value);
            info.widgets_values = widgetNames(count).map(name => this.widgets.find(widget => widget.name === name)?.value);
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
