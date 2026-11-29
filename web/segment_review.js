import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { nearest, tailBoundaries, headBoundaries } from "./frame_controls.js";

export function rerollPlan(segments, settings, selected) {
    const byId = new Map(segments.map(s => [s.id, s]));
    const writes = new Map(), reads = new Map();
    for (const s of segments) {
        if (s.kind === "source") { writes.set(s.id, [s.start, s.end]); continue; }
        const a = byId.get(`source:${s.index}`), b = byId.get(`source:${s.index + 1}`);
        const ac = nearest(settings.context_a_frames, [39, 90].filter(v => v <= a.end));
        const bc = nearest(settings.context_b_frames, [0, 39, 90].filter(v => v <= b.frames));
        const bw = bc || nearest(settings.editable_head > 39 ? 90 : 39, [39, 90].filter(v => v <= b.frames));
        const tail = nearest(settings.editable_tail, tailBoundaries(ac));
        const head = nearest(settings.editable_head, headBoundaries(bw));
        writes.set(s.id, [s.start - tail, s.end + head]);
        const prior = {...settings, ...s.settings};
        const readA = nearest(prior.context_a_frames, [39, 90].filter(v => v <= a.end));
        const readB = nearest(prior.context_b_frames, [0, 39, 90].filter(v => v <= b.frames));
        reads.set(s.id, {a: [s.start - readA, s.start], b: [s.end, s.end + Math.max(1, readB)]});
    }
    const repairs = {};
    for (const [id, sides] of reads) {
        if (selected.includes(id)) continue;
        const affected = Object.entries(sides).filter(([, range]) => selected.some(key => {
            const write = writes.get(key);
            return range[0] < write[1] && write[0] < range[1];
        })).map(([side]) => side);
        if (affected.length) repairs[id] = affected;
    }
    return {planned: [...selected], repairs};
}

export function downstreamNodes(node) {
    const result = [], pending = [node], seen = new Set([node.id]);
    while (pending.length) {
        for (const output of pending.shift().outputs || []) {
            for (const id of output.links || []) {
                const link = node.graph?.links[id];
                const target = link && node.graph.getNodeById(link.target_id);
                if (!target || seen.has(target.id)) continue;
                seen.add(target.id); result.push(target); pending.push(target);
            }
        }
    }
    return result;
}

function element(tag, text, className) {
    const result = document.createElement(tag);
    if (tag === "button") result.type = "button";
    if (text) result.textContent = text;
    if (className) result.className = className;
    return result;
}

function styles() {
    if (document.getElementById("h3-segment-review-style")) return;
    const style = element("style");
    style.id = "h3-segment-review-style";
    style.textContent = `
      .h3-review { color:#ddd;background:#202126;padding:12px;box-sizing:border-box;overflow:auto;font:13px system-ui; }
      .h3-review-toolbar { display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:10px; }
      .h3-review button { color:#eee;background:#39414d;border:1px solid #626c7a;border-radius:5px;padding:7px 11px;cursor:pointer; }
      .h3-review button:disabled { opacity:.45;cursor:default; }
      .h3-review button.primary { background:#285c53;border-color:#458f80; }
      .h3-review-status { white-space:pre-wrap;line-height:1.45;margin:10px 0; }
      .h3-review-grid { display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px; }
      .h3-review-card { background:#2a2d34;border:1px solid #444b58;border-radius:7px;padding:9px;min-width:0; }
      .h3-review-card.selected { border-color:#64c1ab;box-shadow:inset 0 0 0 1px #64c1ab; }
      .h3-review-card video { display:block;width:100%;aspect-ratio:1;object-fit:contain;background:#101114;border-radius:4px; }
      .h3-review-player { display:flex;gap:7px;align-items:center;margin:7px 0; }
      .h3-review-player input { min-width:30px;flex:1; }
      .h3-review-seed { font-size:11px;color:#b6bfce;overflow-wrap:anywhere;margin:7px 0; }
      .h3-review label { cursor:pointer;display:inline-flex;gap:6px;align-items:center; }
      .h3-review-card h4 { margin:0 0 7px;font-size:14px; }
      .h3-review-warning { color:#f1c270; }
    `;
    document.head.appendChild(style);
}

export function segmentPlayer(url, segment, fps) {
    const video = element("video");
    video.preload = "metadata";
    video.muted = true;
    video.playsInline = true;
    video.src = url;
    const controls = element("div", null, "h3-review-player");
    const play = element("button", "Play");
    const seek = element("input");
    seek.type = "range"; seek.min = 0; seek.step = 1; seek.value = 0;
    const time = element("span");
    controls.append(play, seek, time);
    const panel = element("div");
    const reload = element("button", "Reload preview");
    const errorMessage = element("div", null, "h3-review-warning");
    errorMessage.setAttribute("role", "status");
    panel.append(controls, reload, errorMessage);
    const first = segment.context_start ?? segment.start, last = segment.context_end ?? segment.end;
    let frameCallback, playRequest = 0, starting = false, disposed = false;
    const pause = () => { playRequest++; starting = false; video.pause(); play.textContent = "Play"; };
    const reloadPreview = () => {
        pause(); errorMessage.textContent = ""; play.disabled = true;
        video.load();
    };
    reload.addEventListener("click", reloadPreview);
    const update = () => {
        const frame = Math.max(0, Math.min(last - first, Math.round(video.currentTime * fps) - first));
        seek.value = frame;
        time.textContent = `${(frame / fps).toFixed(1)} / ${((last - first) / fps).toFixed(1)}s`;
        if (video.currentTime >= (last - .5) / fps) {
            pause(); video.currentTime = (last - 1) / fps;
        }
    };
    const tick = () => {
        update();
        if (!video.paused) frameCallback = video.requestVideoFrameCallback(tick);
    };
    seek.max = last - first - 1;
    time.textContent = `0.0 / ${((last - first) / fps).toFixed(1)}s`;
    play.disabled = true;
    video.addEventListener("loadedmetadata", () => {
        if (disposed) return;
        video.currentTime = first / fps; play.disabled = false;
    });
    video.addEventListener("error", () => {
        if (disposed) return;
        pause(); play.disabled = false;
        errorMessage.textContent = video.error?.code === 1
            ? "Preview loading was interrupted. Reload preview to try again."
            : "Preview could not load. Reload preview to try again.";
    });
    video.addEventListener("timeupdate", update);
    video.addEventListener("play", () => {
        play.textContent = video.paused ? "Play" : "Pause";
        if (!video.paused && video.requestVideoFrameCallback) frameCallback = video.requestVideoFrameCallback(tick);
    });
    video.addEventListener("pause", () => {
        play.textContent = video.paused ? "Play" : "Pause";
        if (video.paused && frameCallback) video.cancelVideoFrameCallback(frameCallback);
    });
    play.addEventListener("click", () => {
        if (video.error) { reloadPreview(); return; }
        if (!video.paused || starting) pause();
        else {
            if (video.currentTime < first / fps || video.currentTime >= (last - 1) / fps) video.currentTime = first / fps;
            const request = ++playRequest;
            starting = true; errorMessage.textContent = "";
            video.play().catch(error => {
                if (disposed || request !== playRequest) return;
                errorMessage.textContent = error.name === "AbortError"
                    ? "Preview playback was interrupted. Press Play or Reload preview."
                    : "Preview could not play. Reload preview to try again.";
            }).finally(() => { if (request === playRequest) starting = false; });
        }
    });
    seek.addEventListener("input", () => { video.currentTime = (first + Number(seek.value)) / fps; });
    const dispose = () => { disposed = true; pause(); video.removeAttribute("src"); video.load(); };
    return {video, controls: panel, dispose};
}

app.registerExtension({
    name: "H3Experiments.SegmentReview",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (["VHS_VideoCombine", "SaveVideo", "H3ExperimentsSaveBridgeClip"].includes(nodeData.name)) {
            const executed = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (message) {
                executed?.apply(this, arguments);
                const media = (message.gifs || message.images)?.[0];
                if (!media?.filename) return;
                this.h3ReviewMedia = {filename: media.filename, subfolder: media.subfolder || "", type: media.type};
                for (const node of this.graph?._nodes || []) {
                    if (node.type === "H3ExperimentsSegmentReview" && downstreamNodes(node).includes(this)) {
                        node.updateReviewMedia?.(this.h3ReviewMedia);
                    }
                }
            };
            return;
        }
        if (nodeData.name !== "H3ExperimentsSegmentReview") return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            styles();
            const node = this;
            const request = node.widgets.find(w => w.name === "request_json");
            request.hidden = true;
            request.computeSize = () => [0, -4];
            request.computeLayoutSize = () => ({minHeight: 0, maxHeight: 0});
            const root = element("div", null, "h3-review");
            const toolbar = element("div", null, "h3-review-toolbar");
            const reroll = element("button", "Reroll selected", "primary");
            toolbar.append(reroll);
            const status = element("div", "Run the connected sampler to review its segments.", "h3-review-status");
            const plan = element("div", null, "h3-review-status");
            const grid = element("div", null, "h3-review-grid");
            root.append(toolbar, status, plan, grid);
            const widget = node.addDOMWidget("segment_gallery", "h3_segment_gallery", root, {serialize: false});
            widget.computeSize = width => [width, 950];
            let data = null, media = null, busy = false;
            const selected = new Set(), players = [];
            const update = () => {
                reroll.disabled = busy || !data || !selected.size;
                for (const checkbox of grid.querySelectorAll('input[type="checkbox"]')) checkbox.disabled = busy;
                if (!data || !selected.size) { plan.textContent = ""; return; }
                const result = rerollPlan(data.segments, data.settings, [...selected]);
                const label = id => data.segments.find(s => s.id === id).label;
                plan.textContent = `Will reroll: ${result.planned.map(label).join(", ")}.`;
                const repairs = Object.entries(result.repairs).map(([id, sides]) => `${label(id)} (${sides.map(s => s === "a" ? "start" : "end").join("/")})`);
                if (repairs.length) plan.textContent += ` Automatic repairs: ${repairs.join(", ")}.`;
            };
            const prepareRequest = () => {
                request.value = JSON.stringify({session: data.session, id: crypto.randomUUID(), selected: [...selected]});
            };
            const showQueued = () => {
                busy = true; update();
                status.textContent = "Queued. Selected segments and affected bridge sides will update.";
            };
            let preparedFromRun = false;
            const beforeQueued = request.beforeQueued, afterQueued = request.afterQueued;
            request.beforeQueued = function () {
                beforeQueued?.apply(this, arguments);
                preparedFromRun = !busy && !!data && selected.size > 0;
                if (preparedFromRun) prepareRequest();
            };
            request.afterQueued = function () {
                afterQueued?.apply(this, arguments);
                if (preparedFromRun) { preparedFromRun = false; showQueued(); }
            };
            reroll.addEventListener("click", async () => {
                if (busy || !data || !selected.size) return;
                if (app.processingQueue) { status.textContent = "ComfyUI is submitting another job. Try again once it is queued."; return; }
                const previous = request.value;
                prepareRequest(); showQueued();
                let accepted = false;
                const queued = () => { accepted = true; };
                api.addEventListener("promptQueued", queued);
                try {
                    await app.queuePrompt(0, 1);
                    if (!accepted) throw new Error("ComfyUI could not queue this workflow. Check its validation message.");
                } catch (error) {
                    request.value = previous; busy = false; status.textContent = error.message; update();
                } finally { api.removeEventListener("promptQueued", queued); }
            });
            const render = () => {
                players.splice(0).forEach(player => player.dispose());
                grid.replaceChildren();
                if (!data || !media) return;
                const url = api.apiURL(`/view?${new URLSearchParams(media)}`);
                for (const s of data.segments) {
                    const card = element("div", null, "h3-review-card");
                    card.appendChild(element("h4", `${s.label} · ${s.frames} frames`));
                    const player = segmentPlayer(url, s, data.fps); players.push(player);
                    card.append(player.video, player.controls);
                    const label = element("label"), checkbox = element("input"); checkbox.type = "checkbox";
                    checkbox.setAttribute("aria-label", `Reroll ${s.label}`);
                    checkbox.checked = selected.has(s.id);
                    card.classList.toggle("selected", checkbox.checked);
                    label.append(checkbox, document.createTextNode(`Reroll ${s.label}`));
                    checkbox.addEventListener("change", () => {
                        if (checkbox.checked) selected.add(s.id); else selected.delete(s.id);
                        card.classList.toggle("selected", checkbox.checked); update();
                    });
                    const repair = s.repair_sides?.length ? ` (${s.repair_sides.map(s => s === "a" ? "start" : "end").join("/")} repair)` : "";
                    card.append(label, element("div", `Seed: ${s.seed ?? "not recorded"}${repair}`, "h3-review-seed"));
                    grid.appendChild(card);
                }
                update(); node.setDirtyCanvas(true, true);
            };
            node.updateReviewMedia = next => {
                if (!data) return;
                if (JSON.stringify(media) === JSON.stringify(next)) return;
                media = next; status.textContent = data.report;
                render();
            };
            const executed = node.onExecuted;
            node.onExecuted = function (message) {
                executed?.apply(this, arguments);
                if (!message.h3_segment_review) return;
                const next = message.h3_segment_review[0];
                if (data && JSON.stringify(data) === JSON.stringify(next)) { busy = false; update(); return; }
                const wasQueued = busy;
                data = next; busy = false; selected.clear(); media = null;
                status.textContent = `${data.report} Waiting for the downstream video preview.`;
                render();
                if (!wasQueued) {
                    const output = downstreamNodes(node).find(n => n.h3ReviewMedia);
                    if (output) node.updateReviewMedia(output.h3ReviewMedia);
                }
            };
            const failed = event => {
                if (!busy && (!data || media)) return;
                busy = false;
                status.textContent = event.detail?.exception_message || "Execution stopped. The previous completed result is still loaded.";
                update();
            };
            api.addEventListener("execution_error", failed);
            api.addEventListener("execution_interrupted", failed);
            const removed = node.onRemoved;
            node.onRemoved = function () {
                players.forEach(player => player.dispose());
                api.removeEventListener("execution_error", failed);
                api.removeEventListener("execution_interrupted", failed);
                return removed?.apply(this, arguments);
            };
            update(); node.setSize([1150, Math.max(1050, node.computeSize()[1])]);
            return result;
        };
    },
});
