import { app } from "../../scripts/app.js";
import { steppedWidget } from "./frame_controls.js";

export const snapFrames = value => Math.min(2147483644, 5 + 17 * Math.max(0, Math.floor((value - 5) / 17 + .5)));

app.registerExtension({
    name: "H3Experiments.VideoLength",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "H3ExperimentsVideoLength") return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            const frames = this.widgets.find(w => w.name === "frames");
            const seconds = this.addWidget("number", "seconds", frames.value / 24, () => {}, {
                min: 5 / 24, max: 2147483644 / 24, step: 170 / 24, step2: 17 / 24,
                precision: 6, serialize: false,
            });
            seconds.tooltip = "Duration at 24 fps. Enter seconds to select the nearest valid H3 frame count. Arrows move one 17-frame group.";
            const adjacent = (value, direction) => snapFrames(value + direction * 17);
            steppedWidget(this, frames, snapFrames, adjacent, value => { seconds.value = value / 24; });
            steppedWidget(this, seconds, value => snapFrames(value * 24) / 24,
                (value, direction) => adjacent(value * 24, direction) / 24, value => {
                    const previous = frames.value;
                    frames.value = snapFrames(value * 24);
                    this.onWidgetChanged?.(frames.name, frames.value, previous, frames);
                });
            const sync = () => {
                const connected = this.inputs?.some(input => input.name === "frames" && input.link != null);
                seconds.disabled = connected;
                seconds.options.read_only = connected;
                seconds.value = snapFrames(frames.value) / 24;
                this.setDirtyCanvas(true, true);
            };
            const configure = this.onConfigure;
            this.onConfigure = function () {
                const result = configure?.apply(this, arguments);
                frames.value = snapFrames(frames.value);
                sync();
                return result;
            };
            const connections = this.onConnectionsChange;
            this.onConnectionsChange = function () {
                const result = connections?.apply(this, arguments);
                queueMicrotask(sync);
                return result;
            };
            const executed = this.onExecuted;
            this.onExecuted = function (message) {
                const result = executed?.apply(this, arguments);
                if (message.h3_video_length) {
                    [frames.value, seconds.value] = message.h3_video_length;
                    this.setDirtyCanvas(true, true);
                }
                return result;
            };
            this.setSize([Math.max(280, this.size[0]), this.computeSize()[1]]);
            sync();
            return result;
        };
    },
});
