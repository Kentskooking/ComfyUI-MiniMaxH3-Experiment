import { app } from "../../scripts/app.js";
import { steppedWidget } from "./frame_controls.js";

const FLF_SCHEDULE = "H3ExperimentsFLFContinuationSchedule";
const VIDEO_FLOW_SCHEDULE = "H3ExperimentsVideoFlowSchedule";
const GEMINI_BATCH_TYPES = new Set(["H3ExperimentsGeminiFLFBatch", "H3ExperimentsGeminiFLFBatchAPI"]);
const EXCLUDED_MEDIA_TYPES = new Set([FLF_SCHEDULE, VIDEO_FLOW_SCHEDULE, ...GEMINI_BATCH_TYPES, "PreviewImage", "SaveImage"]);
const PREFERRED_LOADER_TYPES = new Set(["LoadImage", "LoadImageMask", "VHS_LoadVideo", "VHS_LoadVideoPath", "LoadVideo"]);
const isVideoFlowNode = node => (
    node?.h3VideoFlow === true
    || node?.comfyClass === VIDEO_FLOW_SCHEDULE
    || node?.constructor?.comfyClass === VIDEO_FLOW_SCHEDULE
    || node?.type === VIDEO_FLOW_SCHEDULE
);
const isScheduleNode = node => {
    const type = node?.comfyClass || node?.constructor?.comfyClass || node?.type;
    return type === FLF_SCHEDULE || type === VIDEO_FLOW_SCHEDULE;
};
const promptName = /^(image_count\.prompt_\d+|loop_prompt|extend_prompt|extend_opening_prompt)$/;
const imageInputPattern = /^image_count\.images\.image_(\d+)$/;
const audioInputPattern = /^image_count\.audio_(\d+)$/;

function findInputSlot(node, name) {
    if (!node?.inputs) return -1;
    return typeof node.findInputSlot === "function"
        ? node.findInputSlot(name)
        : node.inputs.findIndex(slot => slot.name === name);
}

function inputLink(node, name) {
    if (!node?.graph) return null;
    const slot = findInputSlot(node, name);
    return slot < 0 ? null : node.getInputLink?.(slot) ?? null;
}

function connectInput(from, outputSlot, to, name) {
    const slot = findInputSlot(to, name);
    if (slot < 0) return false;
    const existing = to.getInputLink?.(slot);
    if (existing?.origin_id === from.id && existing.origin_slot === outputSlot) return false;
    from.connect(outputSlot, to, slot);
    return true;
}

function findOutputSlotOfType(node, type) {
    return (node?.outputs ?? []).findIndex(out => out?.type === type);
}

function parseIndexedTitle(title, videoFlow = false) {
    if (typeof title !== "string") return null;
    const trimmed = title.trim();
    if (!trimmed) return null;
    const prefix = videoFlow ? "(?:clip|video|image)" : "image";
    if (new RegExp(`^${prefix}\\s*\\d+\\s+to\\s+\\d+\\b`, "i").test(trimmed)) return null;
    const match = trimmed.match(new RegExp(`^${prefix}(?:\\s*#|\\s*[_-]+\\s*|\\s*)0*(\\d+)(?!\\d)(?:$|\\s*[:\\-–—(|/]|\\s+)`, "i"));
    if (!match) return null;
    const index = Number(match[1]);
    return Number.isInteger(index) && index >= 1 ? index : null;
}

function linkedBatchNodes(schedule) {
    if (!schedule?.graph || !isScheduleNode(schedule)) return [];
    const results = [];
    const seen = new Set();
    const add = node => {
        if (!node || seen.has(node)) return;
        const type = node.comfyClass || node.type;
        if (!GEMINI_BATCH_TYPES.has(type)) return;
        seen.add(node);
        results.push(node);
    };
    const promptLink = inputLink(schedule, "image_count.prompt_1");
    if (promptLink) add(schedule.graph.getNodeById?.(promptLink.origin_id));
    const nodes = schedule.graph._nodes ?? schedule.graph.nodes ?? [];
    for (const node of nodes) {
        if (node?.properties?.h3_flf_sync && String(node.properties.h3_flf_schedule_id) === String(schedule.id)) {
            add(node);
        }
    }
    return results;
}

export function rememberMediaLinks(node) {
    if (!node?.graph || !node.inputs) return;
    node.properties ??= {};
    const imageSaved = node.properties.h3_flf_image_links ??= {};
    const audioSaved = isVideoFlowNode(node) ? (node.properties.h3_flf_audio_links ??= {}) : null;
    for (let slotIndex = 0; slotIndex < node.inputs.length; slotIndex++) {
        const input = node.inputs[slotIndex];
        if (!input?.name) continue;
        const imageMatch = imageInputPattern.exec(input.name);
        const audioMatch = !imageMatch && audioSaved ? audioInputPattern.exec(input.name) : null;
        if (!imageMatch && !audioMatch) continue;
        const link = node.getInputLink?.(slotIndex);
        if (!link) continue;
        const upstream = node.graph.getNodeById?.(link.origin_id);
        if (!upstream) continue;
        const entry = {
            nodeId: upstream.id,
            slot: link.origin_slot,
            type: upstream.comfyClass || upstream.type || null,
            title: upstream.title ?? null,
        };
        if (imageMatch) imageSaved[imageMatch[1]] = entry;
        else audioSaved[audioMatch[1]] = entry;
    }
}

function resolveSavedSource(graph, saved, expectedType, targetIndex, videoFlow, usedKeys, targetNode) {
    if (!saved || saved.nodeId == null) return null;
    const upstream = graph.getNodeById?.(saved.nodeId);
    if (!upstream || upstream === targetNode) return null;
    const nodeType = upstream.comfyClass || upstream.type || null;
    if (EXCLUDED_MEDIA_TYPES.has(nodeType)) return null;
    if (saved.type && nodeType && saved.type !== nodeType) return null;
    const slot = Number(saved.slot);
    if (!Number.isInteger(slot) || slot < 0 || upstream.outputs?.[slot]?.type !== expectedType) return null;
    if (upstream.title !== saved.title) {
        const currentIndex = parseIndexedTitle(upstream.title, videoFlow);
        if (currentIndex !== null && currentIndex !== targetIndex) return null;
    }
    if (usedKeys.has(`${upstream.id}:${slot}`)) return null;
    return { node: upstream, slot };
}

function findTitledImageSource(graph, targetIndex, videoFlow, usedNodeIds, targetNode) {
    const nodes = graph._nodes ?? graph.nodes ?? [];
    const candidates = [];
    for (const candidate of nodes) {
        if (!candidate || candidate === targetNode) continue;
        const nodeType = candidate.comfyClass || candidate.type || "";
        if (EXCLUDED_MEDIA_TYPES.has(nodeType)) continue;
        if (usedNodeIds.has(String(candidate.id))) continue;
        if (parseIndexedTitle(candidate.title, videoFlow) !== targetIndex) continue;
        const slot = findOutputSlotOfType(candidate, "IMAGE");
        if (slot < 0) continue;
        candidates.push({
            node: candidate,
            slot,
            inactive: candidate.mode === 2 || candidate.mode === 4 ? 1 : 0,
            nonLoader: PREFERRED_LOADER_TYPES.has(nodeType) ? 0 : 1,
            id: Number(candidate.id) || 0,
        });
    }
    if (!candidates.length) return null;
    candidates.sort((a, b) => a.inactive - b.inactive || a.nonLoader - b.nonLoader || a.id - b.id);
    return { node: candidates[0].node, slot: candidates[0].slot };
}

export function autoConnectMedia(node, { videoFlow = isVideoFlowNode(node), fallbackNodes = [] } = {}) {
    if (!node?.graph || !node.inputs || app.configuringGraph || node.h3Configuring) return false;
    const count = Number(node.widgets?.find(widget => widget.name === "image_count")?.value ?? 0);
    if (!Number.isInteger(count) || count < 2) return false;
    rememberMediaLinks(node);
    const fallbacks = [];
    const seenFallbacks = new Set([node]);
    for (const fb of [...fallbackNodes, ...(isScheduleNode(node) ? linkedBatchNodes(node) : [])]) {
        if (!fb || seenFallbacks.has(fb)) continue;
        seenFallbacks.add(fb);
        rememberMediaLinks(fb);
        fallbacks.push(fb);
    }

    const usedImageKeys = new Set();
    const usedImageNodeIds = new Set();
    for (let i = 1; i <= count; i++) {
        const link = inputLink(node, `image_count.images.image_${i}`);
        if (link) {
            usedImageKeys.add(`${link.origin_id}:${link.origin_slot}`);
            usedImageNodeIds.add(String(link.origin_id));
        }
    }

    let changed = false;
    const savedImages = node.properties?.h3_flf_image_links ?? {};
    for (let i = 1; i <= count; i++) {
        const slotName = `image_count.images.image_${i}`;
        if (findInputSlot(node, slotName) < 0 || inputLink(node, slotName)) continue;
        let match = resolveSavedSource(node.graph, savedImages[String(i)], "IMAGE", i, videoFlow, usedImageKeys, node);
        if (!match) {
            for (const fb of fallbacks) {
                const fbLink = inputLink(fb, slotName);
                if (fbLink) {
                    const upstream = node.graph.getNodeById?.(fbLink.origin_id);
                    const nodeType = upstream?.comfyClass || upstream?.type || "";
                    if (
                        upstream && upstream !== node
                        && !EXCLUDED_MEDIA_TYPES.has(nodeType)
                        && upstream.outputs?.[fbLink.origin_slot]?.type === "IMAGE"
                        && !usedImageKeys.has(`${upstream.id}:${fbLink.origin_slot}`)
                    ) {
                        match = { node: upstream, slot: fbLink.origin_slot };
                        break;
                    }
                }
                match = resolveSavedSource(
                    node.graph,
                    fb.properties?.h3_flf_image_links?.[String(i)],
                    "IMAGE",
                    i,
                    videoFlow,
                    usedImageKeys,
                    node,
                );
                if (match) break;
            }
        }
        if (!match) {
            match = findTitledImageSource(node.graph, i, videoFlow, usedImageNodeIds, node);
        }
        if (match && connectInput(match.node, match.slot, node, slotName)) {
            usedImageKeys.add(`${match.node.id}:${match.slot}`);
            usedImageNodeIds.add(String(match.node.id));
            changed = true;
        }
    }

    if (videoFlow) {
        const usedAudioKeys = new Set();
        for (let i = 1; i <= count; i++) {
            const link = inputLink(node, `image_count.audio_${i}`);
            if (link) usedAudioKeys.add(`${link.origin_id}:${link.origin_slot}`);
        }
        const savedAudio = node.properties?.h3_flf_audio_links ?? {};
        for (let i = 1; i <= count; i++) {
            const slotName = `image_count.audio_${i}`;
            if (findInputSlot(node, slotName) < 0 || inputLink(node, slotName)) continue;
            const match = resolveSavedSource(node.graph, savedAudio[String(i)], "AUDIO", i, true, usedAudioKeys, node);
            if (match && connectInput(match.node, match.slot, node, slotName)) {
                usedAudioKeys.add(`${match.node.id}:${match.slot}`);
                changed = true;
            }
        }
    }

    if (changed) {
        rememberMediaLinks(node);
        node.setDirtyCanvas?.(true, true);
    }
    return changed;
}

export function syncMediaOnCountChange(node, options = {}) {
    const countWidget = node?.widgets?.find(widget => widget.name === "image_count");
    if (!countWidget) return false;
    const count = Number(countWidget.value);
    if (!Number.isFinite(count)) return false;
    if (app.configuringGraph || node.h3Configuring) {
        node.h3LastImageCount = count;
        return false;
    }
    if (node.h3LastImageCount === count) return false;
    node.h3LastImageCount = count;
    return autoConnectMedia(node, options);
}

function snapLength(value, fallback = 56, allowZero = false, minGrid = allowZero ? 22 : 5) {
    const n = Number(value);
    const base = Number.isFinite(n) ? n : fallback;
    if (allowZero && base <= 0) return 0;
    return Math.min(3592, Math.max(minGrid, 5 + 17 * Math.max(0, Math.floor((base - 5) / 17 + 0.5))));
}

function stepLength(current, dir, allowZero = false, minGrid = allowZero ? 22 : 5) {
    const cur = snapLength(current, allowZero ? 107 : 56, allowZero, minGrid);
    if (allowZero) {
        if (dir > 0) return cur <= 0 ? 22 : snapLength(cur + 17, 22, true, 22);
        if (dir < 0) return cur <= 22 ? 0 : snapLength(cur - 17, 22, true, 22);
    }
    return snapLength(cur + dir * 17, Math.max(minGrid, 56), false, minGrid);
}

function widgetNames(count, videoFlow = false) {
    const names = ["width", "height", "length", "image_count",
        ...Array.from({ length: count - 1 }, (_, i) => `image_count.prompt_${i + 1}`),
        "image_count.reanchor_junction", "shared_prompt", "shared_prompt_text", "loop_all", "loop_prompt",
        "shared_audio_prompt", "trigger_word", "custom_lengths", "custom_lengths_json"];
    if (videoFlow) names.push("missing_audio", "extend_final_clip", "extend_prompt", "extend_opening_clip", "extend_opening_prompt");
    return names;
}

function rememberPrompts(node) {
    const saved = node.properties.h3_flf_prompts ??= {};
    for (const widget of node.widgets.filter(widget => promptName.test(widget.name))) {
        saved[widget.name] = widget.value;
    }
}

function hydrateLengths(node) {
    const raw = node.widgets.find(widget => widget.name === "custom_lengths_json")?.value;
    if (!raw || typeof raw !== "string" || !raw.trim()) return;
    const videoFlow = isVideoFlowNode(node);
    try {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            const saved = node.properties.h3_flf_lengths ??= {};
            for (const [key, value] of Object.entries(parsed)) {
                const isExtendKey = key === "extend" || key === "extend_open";
                const allowZero = videoFlow && !isExtendKey;
                const minGrid = videoFlow ? 22 : 5;
                saved[key] = snapLength(value, 56, allowZero, minGrid);
            }
        }
    } catch {
        // Ignore malformed legacy string; rebuildSections will rewrite valid JSON.
    }
}

function syncCustomLengthsJson(node) {
    const jsonWidget = node.widgets.find(widget => widget.name === "custom_lengths_json");
    if (!jsonWidget) return;
    const videoFlow = isVideoFlowNode(node);
    const count = Number(node.widgets.find(widget => widget.name === "image_count")?.value ?? 2);
    const useLoop = node.widgets.find(widget => widget.name === "loop_all")?.value === true;
    const useExtendOpen = videoFlow && node.widgets.find(widget => widget.name === "extend_opening_clip")?.value === true;
    const useExtend = videoFlow && node.widgets.find(widget => widget.name === "extend_final_clip")?.value === true;
    const rawDefault = node.widgets.find(widget => widget.name === "length")?.value ?? 56;
    const defaultLen = snapLength(rawDefault, 56, videoFlow);
    const extendDefault = defaultLen > 0 ? defaultLen : 107;
    const saved = node.properties.h3_flf_lengths ??= {};
    const payload = {};
    if (useExtendOpen) {
        payload.extend_open = Object.hasOwn(saved, "extend_open")
            ? snapLength(saved.extend_open, extendDefault, false, 22)
            : extendDefault;
    }
    for (let index = 1; index < count; index++) {
        const key = String(index);
        payload[key] = Object.hasOwn(saved, key) ? snapLength(saved[key], defaultLen, videoFlow) : defaultLen;
    }
    if (useExtend) {
        payload.extend = Object.hasOwn(saved, "extend")
            ? snapLength(saved.extend, extendDefault, false, 22)
            : extendDefault;
    }
    if (useLoop) {
        payload.loop = Object.hasOwn(saved, "loop") ? snapLength(saved.loop, defaultLen, videoFlow) : defaultLen;
    }
    jsonWidget.value = JSON.stringify(payload);
}

function getTransitionLengthWidget(node, key, label, initialValue, allowZero = false, minGrid = allowZero ? 22 : 5) {
    const cache = node.h3FLFLengthWidgets ??= {};
    let lengthWidget = cache[key];
    if (!lengthWidget) {
        const name = `h3_flf_length_${key}`;
        const options = { min: allowZero ? 0 : minGrid, max: 3592, step: 170, step2: 17, precision: 0, serialize: false };
        if (typeof node.addWidget === "function") {
            lengthWidget = node.addWidget("number", name, initialValue, () => {}, options);
            const idx = node.widgets.indexOf(lengthWidget);
            if (idx >= 0) node.widgets.splice(idx, 1);
        } else {
            lengthWidget = {
                type: "number", name, label, value: initialValue, options,
                callback() {},
                setValue(next) {
                    this.value = next;
                    this.callback?.(next);
                },
                onClick() {},
            };
        }
        lengthWidget.h3AllowZero = allowZero;
        lengthWidget.h3MinGrid = minGrid;
        steppedWidget(
            node,
            lengthWidget,
            value => snapLength(value, 56, lengthWidget.h3AllowZero, lengthWidget.h3MinGrid),
            (value, direction) => stepLength(value, direction, lengthWidget.h3AllowZero, lengthWidget.h3MinGrid),
            snapped => {
                (node.properties.h3_flf_lengths ??= {})[key] = snapped;
                syncCustomLengthsJson(node);
            },
        );
        lengthWidget.serialize = false;
        lengthWidget.h3FLFLengthWidget = true;
        cache[key] = lengthWidget;
    }
    lengthWidget.h3AllowZero = allowZero;
    lengthWidget.h3MinGrid = minGrid;
    lengthWidget.options ??= {};
    lengthWidget.options.min = allowZero ? 0 : minGrid;
    lengthWidget.options.max = 3592;
    lengthWidget.options.step = 170;
    lengthWidget.options.step2 = 17;
    lengthWidget.label = label;
    lengthWidget.value = initialValue;
    lengthWidget.hidden = false;
    return lengthWidget;
}

function rebuildSections(node) {
    node.widgets = node.widgets.filter(widget => widget.type !== "h3_flf_header" && !widget.h3FLFLengthWidget);
    const globalLength = node.widgets.find(widget => widget.name === "length");
    const shared = node.widgets.find(widget => widget.name === "shared_prompt");
    const sharedText = node.widgets.find(widget => widget.name === "shared_prompt_text");
    const triggerWord = node.widgets.find(widget => widget.name === "trigger_word");
    const sharedAudio = node.widgets.find(widget => widget.name === "shared_audio_prompt");
    const loop = node.widgets.find(widget => widget.name === "loop_all");
    const customLengths = node.widgets.find(widget => widget.name === "custom_lengths");
    const customLengthsJson = node.widgets.find(widget => widget.name === "custom_lengths_json");
    const missingAudio = node.widgets.find(widget => widget.name === "missing_audio");
    const extendOpen = node.widgets.find(widget => widget.name === "extend_opening_clip");
    const extendFinal = node.widgets.find(widget => widget.name === "extend_final_clip");
    const videoFlow = isVideoFlowNode(node);
    const useLoop = loop?.value === true;
    const useExtendOpen = videoFlow && extendOpen?.value === true;
    const useExtend = videoFlow && extendFinal?.value === true;
    const useShared = shared?.value === true;
    const useCustomLengths = customLengths?.value === true;
    if (globalLength) {
        globalLength.hidden = useCustomLengths;
    }
    if (customLengthsJson) {
        customLengthsJson.hidden = true;
    }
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
    const savedLengths = node.properties.h3_flf_lengths ??= {};
    const defaultLen = snapLength(globalLength?.value ?? 56, 56, videoFlow);
    const extendDefaultLen = defaultLen > 0 ? defaultLen : 107;
    const count = Number(node.widgets.find(widget => widget.name === "image_count").value);
    const controls = [reanchor, shared, loop, customLengths, customLengthsJson, missingAudio, extendOpen, extendFinal, triggerWord, sharedText, sharedAudio].filter(Boolean);
    const prompts = node.widgets.filter(widget => promptName.test(widget.name));
    const setupPromptWidget = (prompt, hidden) => {
        if (!prompt) return;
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
        prompt.hidden = hidden;
        prompt.computeLayoutSize = () => ({ minHeight: 140, maxHeight: 200 });
    };
    const extendOpenPrompt = prompts.find(widget => widget.name === "extend_opening_prompt");
    const extendPrompt = prompts.find(widget => widget.name === "extend_prompt");
    node.widgets = node.widgets.filter(widget => !controls.includes(widget) && !prompts.includes(widget));
    node.widgets.push(...controls);
    if (videoFlow) {
        if (extendOpenPrompt) setupPromptWidget(extendOpenPrompt, useShared || !useExtendOpen);
        if (useExtendOpen) {
            node.widgets.push({
                type: "h3_flf_header", name: "h3_flf_extend_open", index: 0,
                serialize: false, options: { serialize: false },
                computeSize: width => [width, 30],
                draw(ctx, _node, width, y) {
                    ctx.save();
                    ctx.strokeStyle = "#5e777f";
                    ctx.beginPath(); ctx.moveTo(12, y + 3); ctx.lineTo(width - 12, y + 3); ctx.stroke();
                    ctx.fillStyle = "#d3e7ec";
                    ctx.font = "bold 13px sans-serif";
                    ctx.fillText(
                        `OPENING  /  ${useShared ? "Shared extend before clip 1" : "Extend before clip 1"}`,
                        14,
                        y + 21,
                    );
                    ctx.restore();
                },
            });
            if (useCustomLengths) {
                const val = Object.hasOwn(savedLengths, "extend_open")
                    ? snapLength(savedLengths.extend_open, extendDefaultLen, false, 22)
                    : extendDefaultLen;
                node.widgets.push(getTransitionLengthWidget(node, "extend_open", "Extend opening length", val, false, 22));
            }
        }
        if (extendOpenPrompt) node.widgets.push(extendOpenPrompt);
    }
    for (let index = 1; index <= count; index++) {
        const prompt = prompts.find(widget => widget.name === (index === count ? "loop_prompt" : `image_count.prompt_${index}`));
        setupPromptWidget(prompt, useShared || (index === count && !useLoop));
        if (index === count && extendPrompt) {
            setupPromptWidget(extendPrompt, useShared || !useExtend);
        }
        const header = {
            type: "h3_flf_header", name: `h3_flf_image_${index}`, index,
            serialize: false, options: { serialize: false },
            computeSize: width => [width, videoFlow ? 76 : 55],
            draw(ctx, _node, width, y) {
                ctx.save();
                ctx.strokeStyle = "#5e777f";
                ctx.beginPath(); ctx.moveTo(12, y + 3); ctx.lineTo(width - 12, y + 3); ctx.stroke();
                ctx.fillStyle = "#d3e7ec";
                ctx.font = "bold 13px sans-serif";
                const next = index < count ? index + 1 : 1;
                let heading;
                if (videoFlow) {
                    if (index < count) {
                        heading = `CLIP ${index}  /  ${useShared ? "Shared bridge to" : "Bridge to"} clip ${next}`;
                    } else if (useExtend) {
                        heading = `CLIP ${index}  /  ${useShared ? "Shared extend" : "Extend final clip"}`;
                    } else if (useLoop) {
                        heading = `CLIP ${index}  /  ${useShared ? "Shared bridge to" : "Bridge to"} clip 1`;
                    } else {
                        heading = `CLIP ${index}  /  Final clip`;
                    }
                } else {
                    heading = index < count || useLoop
                        ? `IMAGE ${index}  /  ${useShared ? "Shared motion to" : "Motion to"} image ${next}`
                        : `IMAGE ${index}  /  Final endpoint`;
                }
                ctx.fillText(heading, 14, y + 21);
                ctx.restore();
            },
        };
        node.widgets.push(header);
        if (index === count && videoFlow) {
            if (useCustomLengths && useExtend) {
                const val = Object.hasOwn(savedLengths, "extend")
                    ? snapLength(savedLengths.extend, extendDefaultLen, false, 22)
                    : extendDefaultLen;
                node.widgets.push(getTransitionLengthWidget(node, "extend", "Extend final length", val, false, 22));
            }
            if (extendPrompt) node.widgets.push(extendPrompt);
            if (useCustomLengths && useLoop) {
                const val = Object.hasOwn(savedLengths, "loop") ? snapLength(savedLengths.loop, defaultLen, true) : defaultLen;
                node.widgets.push(getTransitionLengthWidget(node, "loop", `Loop length (${count} → 1)`, val, true));
            }
            if (prompt) node.widgets.push(prompt);
        } else {
            if (useCustomLengths && (index < count || useLoop)) {
                const key = index === count ? "loop" : String(index);
                const val = Object.hasOwn(savedLengths, key) ? snapLength(savedLengths[key], defaultLen, videoFlow) : defaultLen;
                const label = index === count ? `Loop length (${count} → 1)` : `Length (${index} → ${index + 1})`;
                node.widgets.push(getTransitionLengthWidget(node, key, label, val, videoFlow));
            }
            if (prompt) node.widgets.push(prompt);
        }
    }
    if (useCustomLengths) syncCustomLengthsJson(node);
    node.widgets_start_y = videoFlow ? 100 : 80;
    node.setSize([Math.max(520, node.size[0]), node.computeSize()[1]]);
    node.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "H3Experiments.FLFChain",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (![FLF_SCHEDULE, VIDEO_FLOW_SCHEDULE].includes(nodeData.name)) return;
        const videoFlow = nodeData.name === VIDEO_FLOW_SCHEDULE;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            this.h3VideoFlow = videoFlow;
            const result = created?.apply(this, arguments);
            const count = this.widgets.find(widget => widget.name === "image_count");
            this.h3LastImageCount = Number(count.value);
            const callback = count.callback;
            count.callback = (...args) => {
                const reanchor = this.properties.h3_flf_reanchor_junction;
                const prevCount = this.h3LastImageCount;
                const wasConfiguring = Boolean(app.configuringGraph || this.h3Configuring);
                const result = callback?.apply(count, args);
                syncMediaOnCountChange(this, { videoFlow });
                queueMicrotask(() => {
                    this.properties.h3_flf_reanchor_junction = reanchor;
                    const nextCount = Number(count.value);
                    if (!wasConfiguring && (prevCount !== nextCount || this.h3LastImageCount !== nextCount)) {
                        this.h3LastImageCount = nextCount;
                        autoConnectMedia(this, { videoFlow });
                    }
                    rebuildSections(this);
                });
                return result;
            };
            for (const control of this.widgets.filter(widget => ["shared_prompt", "loop_all", "custom_lengths", "extend_opening_clip", "extend_final_clip"].includes(widget.name))) {
                const callback = control.callback;
                control.callback = (...args) => {
                    rememberPrompts(this);
                    const result = callback?.apply(control, args);
                    if (videoFlow && !this.h3MutatingToggle) {
                        this.h3MutatingToggle = true;
                        try {
                            if ((control.name === "extend_opening_clip" || control.name === "extend_final_clip") && control.value === true) {
                                const loopWidget = this.widgets.find(w => w.name === "loop_all");
                                if (loopWidget?.value === true) {
                                    loopWidget.value = false;
                                    loopWidget.callback?.(false);
                                }
                            } else if (control.name === "loop_all" && control.value === true) {
                                for (const name of ["extend_opening_clip", "extend_final_clip"]) {
                                    const extendWidget = this.widgets.find(w => w.name === name);
                                    if (extendWidget?.value === true) {
                                        extendWidget.value = false;
                                    }
                                }
                            }
                        } finally {
                            this.h3MutatingToggle = false;
                        }
                    }
                    rebuildSections(this);
                    return result;
                };
            }
            const globalLength = this.widgets.find(widget => widget.name === "length");
            if (globalLength && !globalLength.h3LengthStepped) {
                globalLength.options ??= {};
                globalLength.options.min = videoFlow ? 0 : 5;
                globalLength.options.max = 3592;
                globalLength.options.step = 170;
                globalLength.options.step2 = 17;
                steppedWidget(
                    this,
                    globalLength,
                    value => snapLength(value, 107, videoFlow),
                    (value, direction) => stepLength(value, direction, videoFlow),
                );
                globalLength.h3LengthStepped = true;
            }
            rebuildSections(this);
            return result;
        };
        const restore = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info) {
            this.h3VideoFlow = videoFlow;
            this.h3Configuring = true;
            try {
                // DynamicCombo restores positional values in schema order, not visual order.
                const names = widgetNames(Number(this.widgets.find(widget => widget.name === "image_count").value), videoFlow);
                this.widgets = names.map(name => this.widgets.find(widget => widget.name === name)).filter(Boolean);
                return restore.call(this, info);
            } finally {
                this.h3Configuring = false;
            }
        };
        const serialize = nodeType.prototype.onSerialize;
        nodeType.prototype.onSerialize = function (info) {
            serialize?.apply(this, arguments);
            if (this.widgets.find(widget => widget.name === "custom_lengths")?.value === true) {
                syncCustomLengthsJson(this);
            }
            const count = Number(this.widgets.find(widget => widget.name === "image_count").value);
            info.widgets_values = widgetNames(count, videoFlow)
                .map(name => this.widgets.find(widget => widget.name === name))
                .filter(Boolean)
                .map(widget => widget.value);
        };
        const configure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            this.h3VideoFlow = videoFlow;
            const result = configure?.apply(this, arguments);
            const globalLength = this.widgets.find(widget => widget.name === "length");
            if (globalLength && Number.isFinite(Number(globalLength.value))) {
                globalLength.value = snapLength(globalLength.value, 107, videoFlow);
            }
            const countWidget = this.widgets.find(widget => widget.name === "image_count");
            if (countWidget) this.h3LastImageCount = Number(countWidget.value);
            rememberPrompts(this);
            hydrateLengths(this);
            const reanchor = this.widgets.find(widget => widget.name === "image_count.reanchor_junction");
            if (reanchor) this.properties.h3_flf_reanchor_junction = reanchor.value;
            queueMicrotask(() => {
                if (countWidget) this.h3LastImageCount = Number(countWidget.value);
                rememberMediaLinks(this);
                rebuildSections(this);
            });
            return result;
        };
        const afterConfigured = nodeType.prototype.onAfterGraphConfigured;
        nodeType.prototype.onAfterGraphConfigured = function () {
            const result = afterConfigured?.apply(this, arguments);
            const countWidget = this.widgets?.find(widget => widget.name === "image_count");
            if (countWidget) this.h3LastImageCount = Number(countWidget.value);
            rememberMediaLinks(this);
            return result;
        };
        const connections = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function (side, _slot, connected) {
            const result = connections?.apply(this, arguments);
            if (side === 1 && connected) rememberMediaLinks(this);
            return result;
        };
        const arrange = nodeType.prototype.arrange;
        nodeType.prototype.arrange = function () {
            arrange.apply(this, arguments);
            let changed = false;
            for (const header of this.widgets.filter(widget => widget.type === "h3_flf_header")) {
                if (!header.index) continue;
                const input = this.inputs.find(slot => slot.name === `image_count.images.image_${header.index}`);
                if (input) {
                    const y = header.y + 38;
                    if (input.pos?.[0] !== 10 || input.pos?.[1] !== y) {
                        input.pos = [10, y];
                        changed = true;
                    }
                    input.label = videoFlow ? `Clip ${header.index} (video / image)` : `Image ${header.index}`;
                }
                if (videoFlow) {
                    const audioInput = this.inputs.find(slot => slot.name === `image_count.audio_${header.index}`);
                    if (audioInput) {
                        const ay = header.y + 58;
                        if (audioInput.pos?.[0] !== 10 || audioInput.pos?.[1] !== ay) {
                            audioInput.pos = [10, ay];
                            changed = true;
                        }
                        audioInput.label = `Audio ${header.index} (optional)`;
                    }
                }
            }
            if (changed) arrange.apply(this, arguments);
        };
    },
});
