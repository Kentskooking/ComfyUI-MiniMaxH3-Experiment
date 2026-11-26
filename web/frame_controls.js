import { app } from "../../scripts/app.js";

export function tailBoundaries(context) {
    const values = [0];
    const spans = [4, 1, 4, 4, 4];
    for (let i = 0; values.at(-1) < context; i++) {
        values.push(Math.min(context, values.at(-1) + spans[i % 5]));
    }
    return values;
}

export function nearest(value, values) {
    return values.reduce((best, candidate) =>
        Math.abs(candidate - value) < Math.abs(best - value) ? candidate : best);
}

export function steppedWidget(node, widget, snap, adjacent, changed = () => {}) {
    const callback = widget.callback;
    widget.callback = function (value, ...args) {
        callback?.call(this, value, ...args);
        this.value = snap(value);
        changed(this.value);
        node.setDirtyCanvas(true, true);
    };
    widget.incrementValue = function (options) { this.setValue(adjacent(this.value, 1), options); };
    widget.decrementValue = function (options) { this.setValue(adjacent(this.value, -1), options); };
    const click = widget.onClick;
    widget.onClick = function (options) {
        const x = options.e.canvasX - node.pos[0];
        const direction = x < 40 ? -1 : x > (this.width || node.size[0]) - 40 ? 1 : 0;
        if (direction) this.setValue(adjacent(this.value, direction), options);
        else click.call(this, options);
    };
}

app.registerExtension({
    name: "H3Experiments.FrameControls",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!["H3ExperimentsContinuationSampler", "H3ExperimentsFLFMotionContinuity"].includes(nodeData.name)) return;
        if (nodeData.name === "H3ExperimentsContinuationSampler") {
            const configure = nodeType.prototype.configure;
            nodeType.prototype.configure = function (info) {
                const values = info.widgets_values;
                // Old order ended with tail frames, strength, profile, model clock.
                const retiredInput = info.inputs?.some(input => ["editable_tail_strength", "model_clock"].includes(input.name));
                if (Array.isArray(values) && (values.length > 7 || typeof values[6] === "number" || (values.length === 7 && retiredInput))) {
                    info = {...info, widgets_values: [...values.slice(0, 6), values[7] ?? "flat"]};
                }
                const result = configure.call(this, info);
                for (let index = (this.inputs?.length ?? 0) - 1; index >= 0; index--) {
                    if (["editable_tail_strength", "model_clock"].includes(this.inputs[index].name)) this.removeInput(index);
                }
                return result;
            };
        }
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            if (nodeData.name === "H3ExperimentsFLFMotionContinuity") {
                const widget = this.widgets.find(w => w.name === "endpoint_inset_frames");
                const snap = value => Math.max(-9996, Math.min(9996, Math.sign(value) * Math.floor(Math.abs(value) / 17 + .5) * 17)) || 0;
                widget.options.step = 170;
                widget.options.step2 = 17;
                steppedWidget(this, widget, snap, (value, direction) => snap(
                    (direction > 0 ? Math.floor(value / 17) + 1 : Math.ceil(value / 17) - 1) * 17));
            } else {
                const widget = this.widgets.find(w => w.name === "editable_tail_frames");
                const context = this.widgets.find(w => w.name === "context_frames");
                const values = () => tailBoundaries(this.inputs?.some(i => i.name === "context_frames" && i.link != null)
                    ? 9999 : 39 + Math.max(0, Math.floor((context.value - 39) / 51)) * 51);
                steppedWidget(this, widget, value => nearest(value, values()), (value, direction) => {
                    const allowed = values();
                    return direction > 0 ? allowed.find(v => v > value) ?? allowed.at(-1)
                        : allowed.findLast(v => v < value) ?? 0;
                });
                const contextChanged = context.callback;
                context.callback = function (...args) {
                    const result = contextChanged?.apply(this, args);
                    if (widget.value > values().at(-1)) widget.value = values().at(-1);
                    return result;
                };
            }
            return result;
        };
    },
});
