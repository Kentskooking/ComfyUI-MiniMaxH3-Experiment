import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const SETTING_ID = "H3Experiments.AutoRewindDraftSeedOnHires";
const PASS1_SAMPLERS = new Set([
    "H3ExperimentsFlowContinuationSampler",
    "H3ExperimentsVideoFlowSampler",
]);
const HIRES_NODES = new Set([
    "H3ExperimentsFlowContinuationHiresPass",
    "H3ExperimentsVideoFlowHiresPass",
]);
const GEMINI_BATCH_NODES = new Set([
    "H3ExperimentsGeminiFLFBatch",
    "H3ExperimentsGeminiFLFBatchAPI",
]);
const DYNAMIC_CONTROLS = new Set(["randomize", "increment", "decrement"]);
const MAX_PENDING_JOBS = 25;

const isInactive = node => node?.mode === 2 || node?.mode === 4;
const nodeClass = node => node?.comfyClass || node?.type || "";
const graphNodes = graph => graph?._nodes ?? graph?.nodes ?? [];
const isSubgraphNode = node => (
    typeof node?.isSubgraphNode === "function" ? node.isSubgraphNode() : Boolean(node?.subgraph)
);
const findWidget = (node, name) => node?.widgets?.find(w => w.name === name) ?? null;
const execIdOf = chain => chain.map(c => c.node.id).join(":");
const isChainActive = chain => Boolean(chain?.length) && chain.every(c => !isInactive(c.node));

function isEnabled() {
    const val = app.ui?.settings?.getSettingValue?.(SETTING_ID);
    return val === undefined ? true : Boolean(val);
}

function isBeforeControlMode() {
    return app.ui?.settings?.getSettingValue?.("Comfy.WidgetControlMode") === "before";
}

function linkOrigin(val) {
    return Array.isArray(val) && val.length >= 2 && (typeof val[0] === "string" || typeof val[0] === "number")
        ? String(val[0])
        : null;
}

function findUpstreamNodes(prompt, startIds, targetClasses, maxDepth = 40) {
    const found = [];
    const seen = new Set();
    const queue = [];
    for (const id of startIds) {
        if (id != null) queue.push([String(id), 0]);
    }
    while (queue.length) {
        const [id, depth] = queue.shift();
        if (seen.has(id) || depth > maxDepth) continue;
        seen.add(id);
        const entry = prompt[id];
        if (!entry) continue;
        if (targetClasses.has(entry.class_type)) found.push(id);
        const inputs = entry.inputs || {};
        for (const val of Object.values(inputs)) {
            const src = linkOrigin(val);
            if (src && !seen.has(src)) queue.push([src, depth + 1]);
        }
    }
    return found;
}

function resolvePromptSeed(prompt, startId, candidateKeys, kind) {
    let curId = startId;
    let keys = candidateKeys;
    const seen = new Set();
    for (let depth = 0; depth < 10 && curId && !seen.has(curId); depth++) {
        seen.add(curId);
        const inputs = prompt[curId]?.inputs;
        if (!inputs) return null;
        let nextId = null;
        for (const key of keys) {
            const val = inputs[key];
            if (typeof val === "number" && Number.isFinite(val)) {
                return { execId: curId, widgetName: key, value: val, kind };
            }
            const src = linkOrigin(val);
            if (src) {
                nextId = src;
                break;
            }
        }
        if (!nextId) return null;
        curId = nextId;
        keys = ["value", "noise_seed", "seed"];
    }
    return null;
}

function promptStateReachesSampler(prompt, startId, samplerId) {
    const seen = new Set();
    const queue = [startId];
    while (queue.length) {
        const id = queue.shift();
        if (!id || seen.has(id)) continue;
        if (id === samplerId) return true;
        seen.add(id);
        const entry = prompt[id];
        if (!entry) continue;
        if (entry.class_type === "ComfySwitchNode") {
            for (const key of ["on_false", "on_true"]) {
                const src = linkOrigin(entry.inputs?.[key]);
                if (src) queue.push(src);
            }
        } else if (entry.class_type === "Reroute") {
            for (const val of Object.values(entry.inputs || {})) {
                const src = linkOrigin(val);
                if (src) queue.push(src);
            }
        }
    }
    return false;
}

export function extractDraftSpecs(prompt) {
    if (!prompt || typeof prompt !== "object") return [];
    const specs = [];
    for (const [samplerId, entry] of Object.entries(prompt)) {
        if (!PASS1_SAMPLERS.has(entry?.class_type)) continue;
        const inputs = entry.inputs || {};
        const splitVal = inputs.capture_split_step;
        if (typeof splitVal === "number" && splitVal <= 0) continue;
        const splitSrc = linkOrigin(splitVal);
        if (
            splitSrc
            && prompt[splitSrc]?.class_type === "PrimitiveInt"
            && typeof prompt[splitSrc].inputs?.value === "number"
            && prompt[splitSrc].inputs.value <= 0
        ) {
            continue;
        }

        const seeds = [];
        const noiseSeed = resolvePromptSeed(prompt, linkOrigin(inputs.noise), ["noise_seed", "seed"], "noise");
        if (noiseSeed) seeds.push(noiseSeed);

        const condStarts = [linkOrigin(inputs.guider), linkOrigin(inputs.conditioning)].filter(Boolean);
        for (const gemId of findUpstreamNodes(prompt, condStarts, GEMINI_BATCH_NODES)) {
            const gemSeed = resolvePromptSeed(prompt, gemId, ["seed"], "gemini");
            if (gemSeed) seeds.push(gemSeed);
        }

        if (!seeds.length) continue;

        const hiresIds = [];
        for (const [otherId, other] of Object.entries(prompt)) {
            if (!HIRES_NODES.has(other?.class_type)) continue;
            const stateSrc = linkOrigin(other.inputs?.continuation_state);
            if (stateSrc && promptStateReachesSampler(prompt, stateSrc, samplerId)) {
                hiresIds.push(otherId);
            }
        }
        specs.push({ samplerId, seeds, hiresIds });
    }
    return specs;
}

function getLink(graph, linkId) {
    if (linkId == null || !graph?.links) return null;
    if (typeof graph.getLink === "function") return graph.getLink(linkId);
    if (graph.links instanceof Map) return graph.links.get(linkId) ?? null;
    return graph.links[linkId] ?? null;
}

function chainForNode(rootGraph, targetNode, prefix = []) {
    if (!rootGraph || !targetNode) return null;
    for (const node of graphNodes(rootGraph)) {
        const next = [...prefix, { graph: rootGraph, node }];
        if (node === targetNode) return next;
        if (isSubgraphNode(node) && node.subgraph) {
            const found = chainForNode(node.subgraph, targetNode, next);
            if (found) return found;
        }
    }
    return null;
}

function collectHiresEntries(rootGraph, node, out = []) {
    if (!rootGraph || !node) return out;
    const baseChain = chainForNode(rootGraph, node);
    if (!baseChain) return out;
    const walk = (curNode, chain) => {
        if (HIRES_NODES.has(nodeClass(curNode))) {
            out.push({ execId: execIdOf(chain), node: curNode, chain });
        }
        if (isSubgraphNode(curNode) && curNode.subgraph) {
            for (const child of graphNodes(curNode.subgraph)) {
                walk(child, [...chain, { graph: curNode.subgraph, node: child }]);
            }
        }
    };
    walk(node, baseChain);
    return out;
}

function resolveExecChain(rootGraph, execId) {
    const parts = String(execId).split(":");
    const chain = [];
    let graph = rootGraph;
    for (let i = 0; i < parts.length; i++) {
        if (!graph) return null;
        const raw = parts[i];
        const node = graph.getNodeById?.(Number(raw)) ?? graph.getNodeById?.(raw) ?? null;
        if (!node) return null;
        chain.push({ graph, node });
        if (i < parts.length - 1) {
            graph = isSubgraphNode(node) ? node.subgraph : null;
        }
    }
    return chain;
}

function subgraphInputSlotIndex(subgraph, link) {
    const inputNode = subgraph?.inputNode;
    if (!inputNode || link.origin_id !== inputNode.id) return -1;
    return typeof link.origin_slot === "number" ? link.origin_slot : -1;
}

function findPromotedHostWidget(parentNode, subInputSlot) {
    if (!parentNode || !subInputSlot) return null;
    const parentSlot = parentNode.inputs?.find(s => s.name === subInputSlot.name)
        ?? parentNode.inputs?.[subInputSlot.index];
    if (!parentSlot) return null;
    if (parentSlot.link != null) return { parentSlot, hostWidget: null };
    const hostWidget = (typeof parentNode.getWidgetFromSlot === "function"
        ? parentNode.getWidgetFromSlot(parentSlot)
        : null)
        ?? findWidget(parentNode, parentSlot.name);
    return { parentSlot, hostWidget };
}

function resolveLiveSeedTarget(rootGraph, execId, widgetName) {
    const chain = resolveExecChain(rootGraph, execId);
    if (!chain?.length) return null;

    const leaf = chain[chain.length - 1].node;
    const leafWidget = findWidget(leaf, widgetName);
    const controlWidget = leafWidget?.linkedWidgets?.find(w => w.name === "control_after_generate")
        ?? findWidget(leaf, "control_after_generate");

    let curWidget = leafWidget;
    let curNode = leaf;
    let curInputName = widgetName;

    for (let i = chain.length - 1; i >= 1; i--) {
        const { graph: subGraph, node } = chain[i];
        const parentNode = chain[i - 1].node;
        const slot = node.inputs?.find(s => s.name === curInputName);
        if (!slot || slot.link == null) break;
        const link = getLink(subGraph, slot.link);
        if (!link) break;
        const originSlotIdx = subgraphInputSlotIndex(subGraph, link);
        if (originSlotIdx < 0) break;
        const subInputs = subGraph.inputNode?.slots ?? subGraph.inputs ?? [];
        const subInputSlot = subInputs[originSlotIdx];
        if (!subInputSlot) break;
        const promoted = findPromotedHostWidget(parentNode, { ...subInputSlot, index: originSlotIdx });
        if (!promoted) break;
        if (promoted.hostWidget) {
            curWidget = promoted.hostWidget;
            curNode = parentNode;
            curInputName = promoted.parentSlot.name;
            break;
        }
        curNode = parentNode;
        curInputName = promoted.parentSlot.name;
    }

    if (!curWidget) return null;
    return { widget: curWidget, node: curNode, controlWidget };
}

function traceUpstreamNode(rootGraph, execId, inputName, targetClasses, maxSteps = 40) {
    const startChain = resolveExecChain(rootGraph, execId);
    if (!startChain?.length) return null;
    const seen = new Set();
    const queue = [{ chain: startChain, inputName }];

    const enqueuePassthrough = (nextChain, node) => {
        const cls = nodeClass(node);
        if (cls === "Reroute" && node.inputs?.[0]) {
            queue.push({ chain: nextChain, inputName: node.inputs[0].name });
        } else if (cls === "ComfySwitchNode") {
            queue.push({ chain: nextChain, inputName: "on_true" });
            queue.push({ chain: nextChain, inputName: "on_false" });
        }
    };

    for (let steps = 0; steps < maxSteps && queue.length; steps++) {
        const { chain, inputName: curInput } = queue.shift();
        const visitKey = `${execIdOf(chain)}#${curInput}`;
        if (seen.has(visitKey)) continue;
        seen.add(visitKey);

        const { graph, node } = chain[chain.length - 1];
        const slot = node.inputs?.find(s => s.name === curInput);
        if (!slot || slot.link == null) continue;
        const link = getLink(graph, slot.link);
        if (!link) continue;

        if (chain.length > 1 && graph.inputNode && link.origin_id === graph.inputNode.id) {
            const subInputs = graph.inputNode.slots ?? graph.inputs ?? [];
            const subSlot = subInputs[link.origin_slot];
            if (subSlot) {
                queue.push({ chain: chain.slice(0, -1), inputName: subSlot.name });
            }
            continue;
        }

        const originNode = graph.getNodeById?.(link.origin_id);
        if (!originNode) continue;
        const originChain = [...chain.slice(0, -1), { graph, node: originNode }];

        if (targetClasses.has(nodeClass(originNode))) {
            return { execId: execIdOf(originChain), node: originNode, chain: originChain };
        }

        if (isSubgraphNode(originNode) && originNode.subgraph) {
            const sub = originNode.subgraph;
            const outSlots = sub.outputNode?.slots ?? sub.outputs ?? [];
            const outSlot = outSlots[link.origin_slot];
            const innerLinkId = outSlot?.link ?? outSlot?.linkIds?.[0];
            const innerLink = getLink(sub, innerLinkId);
            const innerOrigin = innerLink && sub.getNodeById?.(innerLink.origin_id);
            if (!innerOrigin) continue;
            const innerChain = [...originChain, { graph: sub, node: innerOrigin }];
            if (targetClasses.has(nodeClass(innerOrigin))) {
                return { execId: execIdOf(innerChain), node: innerOrigin, chain: innerChain };
            }
            enqueuePassthrough(innerChain, innerOrigin);
            continue;
        }

        enqueuePassthrough(originChain, originNode);
    }
    return null;
}

function findHiresBehindSwitch(rootGraph, startNode) {
    const startChain = chainForNode(rootGraph, startNode);
    if (!startChain?.length) return [];

    const found = new Map();
    const seen = new Set();
    const queue = [{ chain: startChain, outputSlot: 0 }];

    const inspectSwitch = switchChain => {
        const hit = traceUpstreamNode(rootGraph, execIdOf(switchChain), "on_true", HIRES_NODES, 25);
        if (hit && !found.has(hit.execId)) found.set(hit.execId, hit);
    };

    while (queue.length) {
        const { chain, outputSlot } = queue.shift();
        const { graph, node } = chain[chain.length - 1];
        const key = `${execIdOf(chain)}:${outputSlot}`;
        if (seen.has(key)) continue;
        seen.add(key);

        const out = node.outputs?.[outputSlot];
        for (const linkId of out?.links ?? []) {
            const link = getLink(graph, linkId);
            if (!link) continue;
            const target = graph.getNodeById?.(link.target_id);
            if (!target) continue;
            const targetSlot = target.inputs?.[link.target_slot];
            const targetChain = [...chain.slice(0, -1), { graph, node: target }];
            const cls = nodeClass(target);

            if (cls === "ComfySwitchNode" && targetSlot?.name === "switch") {
                inspectSwitch(targetChain);
                continue;
            }
            if (cls === "PrimitiveBoolean" || cls === "Reroute") {
                queue.push({ chain: targetChain, outputSlot: 0 });
                continue;
            }
            if (isSubgraphNode(target) && target.subgraph && targetSlot) {
                const sub = target.subgraph;
                const subIn = (sub.inputNode?.slots ?? sub.inputs ?? []).find(s => s.name === targetSlot.name);
                for (const innerLinkId of subIn?.linkIds ?? []) {
                    const innerLink = getLink(sub, innerLinkId);
                    if (!innerLink) continue;
                    const innerTarget = sub.getNodeById?.(innerLink.target_id);
                    if (!innerTarget) continue;
                    const innerChain = [...targetChain, { graph: sub, node: innerTarget }];
                    const innerSlot = innerTarget.inputs?.[innerLink.target_slot];
                    const innerCls = nodeClass(innerTarget);
                    if (innerCls === "ComfySwitchNode" && innerSlot?.name === "switch") {
                        inspectSwitch(innerChain);
                    } else if (innerCls === "PrimitiveBoolean" || innerCls === "Reroute") {
                        queue.push({ chain: innerChain, outputSlot: 0 });
                    }
                }
            }
        }
    }
    return [...found.values()];
}

function watchMode(node, onChange) {
    if (!node || node.__h3HiresModeWatched) return;
    let proto = node;
    let desc;
    while (proto && !(desc = Object.getOwnPropertyDescriptor(proto, "mode"))) {
        proto = Object.getPrototypeOf(proto);
    }
    if (desc && !desc.configurable) return;
    let fallback = node.mode ?? 0;
    const get = desc?.get ? function () { return desc.get.call(this); } : () => fallback;
    const set = desc?.set ? function (value) { desc.set.call(this, value); } : value => { fallback = value; };
    Object.defineProperty(node, "mode", {
        configurable: true,
        enumerable: desc?.enumerable ?? true,
        get,
        set(value) {
            const prev = get.call(this);
            set.call(this, value);
            if (prev !== value) onChange(this, value, prev);
        },
    });
    node.__h3HiresModeWatched = true;
}

function notifyRewind(affectedSeeds) {
    const anyChanged = affectedSeeds.some(s => s.changedValue);
    const verb = anyChanged ? "Rewound to" : "Holding";
    const summary = affectedSeeds
        .map(s => (s.kind === "gemini" ? `Gemini=${s.value}` : `Pass 1=${s.value}`))
        .join(", ");
    const detail = `${verb} last draft seed (${summary}) for 0s Pass 1 cache reuse.`;
    console.info(`[H3 Hires Seed Rewind] ${detail}`);
    app.extensionManager?.toast?.add?.({
        severity: "info",
        summary: "H3 2K Hires",
        detail,
        life: 4000,
    });
}

const pendingJobs = new Map();
const lastDraftBySampler = new Map();
const heldBeforeControls = [];
let activePromptId = null;

function holdBeforeControl(controlWidget, prevMode) {
    if (!controlWidget || heldBeforeControls.some(h => h.controlWidget === controlWidget)) {
        return false;
    }
    heldBeforeControls.push({ controlWidget, prevMode });
    controlWidget.value = "fixed";
    return true;
}

function restoreHeldControls() {
    while (heldBeforeControls.length) {
        const { controlWidget, prevMode } = heldBeforeControls.pop();
        if (controlWidget && controlWidget.value === "fixed") {
            controlWidget.value = prevMode;
            controlWidget.callback?.(prevMode);
        }
    }
}

function finalizeJob(promptId) {
    const job = promptId ? pendingJobs.get(promptId) : null;
    if (!job || job.finalized) return;
    job.finalized = true;

    for (const spec of job.samplers) {
        if (!job.executed.has(spec.samplerId)) continue;
        const ranHires = spec.hiresIds.some(id => job.executed.has(id));
        if (ranHires) {
            lastDraftBySampler.delete(spec.samplerId);
        } else {
            lastDraftBySampler.set(spec.samplerId, {
                samplerId: spec.samplerId,
                seeds: spec.seeds,
                promptId,
            });
        }
    }
}

function rewindForHiresEntries(entries) {
    if (!isEnabled() || app.configuringGraph || !lastDraftBySampler.size) return;
    const rootGraph = app.rootGraph ?? app.graph;
    if (!rootGraph) return;

    const affected = [];
    const seenSamplers = new Set();
    for (const entry of entries) {
        const chain = entry?.chain ?? resolveExecChain(rootGraph, entry?.execId);
        if (!isChainActive(chain)) continue;
        const samplerHit = traceUpstreamNode(rootGraph, entry.execId, "continuation_state", PASS1_SAMPLERS);
        const samplerId = samplerHit?.execId;
        if (!samplerId || seenSamplers.has(samplerId)) continue;
        seenSamplers.add(samplerId);

        const draft = lastDraftBySampler.get(samplerId);
        if (!draft) continue;

        const beforeMode = isBeforeControlMode();
        for (const seedInfo of draft.seeds) {
            const target = resolveLiveSeedTarget(rootGraph, seedInfo.execId, seedInfo.widgetName);
            if (!target) continue;
            const ctrlMode = target.controlWidget?.value;
            if (!DYNAMIC_CONTROLS.has(ctrlMode)) continue;

            const changedValue = Number(target.widget.value) !== Number(seedInfo.value);
            if (changedValue) {
                target.widget.value = seedInfo.value;
                target.widget.callback?.(seedInfo.value);
                target.node.setDirtyCanvas?.(true, true);
            }
            const held = beforeMode && target.controlWidget
                ? holdBeforeControl(target.controlWidget, ctrlMode)
                : false;
            if (changedValue || held) {
                affected.push({ ...seedInfo, changedValue, held });
            }
        }
    }
    if (affected.length) {
        app.canvas?.setDirty?.(true, true);
        notifyRewind(affected);
    }
}

function attachWatchers(node, { syncBool = false } = {}) {
    if (!node) return;
    if (HIRES_NODES.has(nodeClass(node)) || isSubgraphNode(node)) {
        watchMode(node, (targetNode, nextMode, prevMode) => {
            if (app.configuringGraph) return;
            const root = app.rootGraph ?? app.graph;
            const entries = collectHiresEntries(root, targetNode);
            if (!entries.length) return;
            if (isInactive({ mode: prevMode }) && nextMode === 0) {
                queueMicrotask(() => rewindForHiresEntries(collectHiresEntries(app.rootGraph ?? app.graph, targetNode)));
            } else if (!isInactive({ mode: prevMode }) && isInactive({ mode: nextMode })) {
                restoreHeldControls();
            }
        });
    }
    if (isSubgraphNode(node) && node.subgraph) {
        for (const child of graphNodes(node.subgraph)) {
            attachWatchers(child, { syncBool });
        }
    }
    if (nodeClass(node) === "PrimitiveBoolean") {
        const valWidget = findWidget(node, "value");
        if (valWidget) {
            if (!valWidget.__h3HiresBoolWatched) {
                valWidget.__h3HiresLastBool = Boolean(valWidget.value);
                const origCb = valWidget.callback;
                valWidget.callback = function (value) {
                    const res = origCb?.apply(this, arguments);
                    const prevVal = Boolean(valWidget.__h3HiresLastBool);
                    const nextVal = Boolean(value);
                    valWidget.__h3HiresLastBool = nextVal;
                    if (app.configuringGraph) return res;
                    const root = app.rootGraph ?? app.graph;
                    if (!prevVal && nextVal && isEnabled() && lastDraftBySampler.size) {
                        queueMicrotask(() => {
                            const hits = findHiresBehindSwitch(root, node);
                            if (hits.length) rewindForHiresEntries(hits);
                        });
                    } else if (prevVal && !nextVal && heldBeforeControls.length) {
                        if (findHiresBehindSwitch(root, node).length) {
                            restoreHeldControls();
                        }
                    }
                    return res;
                };
                valWidget.__h3HiresBoolWatched = true;
            } else if (syncBool) {
                valWidget.__h3HiresLastBool = Boolean(valWidget.value);
            }
        }
    }
}

function scanGraph(graph) {
    for (const node of graphNodes(graph)) {
        attachWatchers(node, { syncBool: true });
    }
}

app.registerExtension({
    name: "H3Experiments.HiresSeedRewind",
    settings: [
        {
            id: SETTING_ID,
            name: "Auto-rewind Pass 1 draft seed when enabling 2K Hires",
            category: ["MiniMax H3 Experiments", "2K Hires", "Seed Rewind"],
            tooltip: "One-shot rewind of the Pass 1 draft seed (and any randomized upstream Gemini batch seed) when unbypassing a 2K Hires pass or enabling the 2K upscale switch after a Pass-1-only draft. Never permanently switches randomize to fixed, so batch-queuing multiple upscale jobs still rolls fresh seeds.",
            type: "boolean",
            defaultValue: true,
        },
    ],
    setup() {
        const origQueuePrompt = api.queuePrompt;
        if (typeof origQueuePrompt === "function" && !origQueuePrompt.__h3HiresRewindWrapped) {
            const wrapped = async function (number, data, ...rest) {
                // In "before" control mode, restore randomize immediately after this prompt was built
                // so jobs 2..N of a multi-item batch still roll fresh seeds.
                restoreHeldControls();
                const specs = extractDraftSpecs(data?.output);
                const res = await origQueuePrompt.call(this, number, data, ...rest);
                if (res?.prompt_id && specs.length) {
                    pendingJobs.set(res.prompt_id, {
                        samplers: specs,
                        executed: new Set(),
                        finalized: false,
                    });
                    while (pendingJobs.size > MAX_PENDING_JOBS) {
                        const oldest = pendingJobs.keys().next().value;
                        pendingJobs.delete(oldest);
                    }
                }
                return res;
            };
            wrapped.__h3HiresRewindWrapped = true;
            api.queuePrompt = wrapped;
        }

        api.addEventListener("execution_start", ({ detail }) => {
            activePromptId = detail?.prompt_id ?? null;
        });
        api.addEventListener("executing", ({ detail }) => {
            const job = activePromptId ? pendingJobs.get(activePromptId) : null;
            if (!job) return;
            if (detail == null) {
                finalizeJob(activePromptId);
                return;
            }
            job.executed.add(String(detail));
        });
        api.addEventListener("execution_cached", ({ detail }) => {
            const pid = detail?.prompt_id ?? activePromptId;
            const job = pid ? pendingJobs.get(pid) : null;
            if (!job) return;
            for (const id of detail?.nodes ?? []) job.executed.add(String(id));
        });
        api.addEventListener("executed", ({ detail }) => {
            const pid = detail?.prompt_id ?? activePromptId;
            const job = pid ? pendingJobs.get(pid) : null;
            if (!job) return;
            if (detail?.node != null) job.executed.add(String(detail.node));
            if (detail?.display_node != null) job.executed.add(String(detail.display_node));
        });
        api.addEventListener("progress_state", ({ detail }) => {
            const pid = detail?.prompt_id ?? activePromptId;
            const job = pid ? pendingJobs.get(pid) : null;
            if (!job || !detail?.nodes) return;
            for (const [id, info] of Object.entries(detail.nodes)) {
                if (info?.state === "running" || info?.state === "finished") {
                    job.executed.add(String(id));
                }
            }
        });
        api.addEventListener("execution_success", ({ detail }) => {
            finalizeJob(detail?.prompt_id ?? activePromptId);
        });
        const discardJob = ({ detail }) => {
            const pid = detail?.prompt_id ?? activePromptId;
            if (pid) pendingJobs.delete(pid);
        };
        api.addEventListener("execution_error", discardJob);
        api.addEventListener("execution_interrupted", discardJob);
    },
    beforeConfigureGraph() {
        lastDraftBySampler.clear();
        pendingJobs.clear();
        restoreHeldControls();
        activePromptId = null;
    },
    afterConfigureGraph() {
        scanGraph(app.rootGraph ?? app.graph);
    },
    nodeCreated(node) {
        attachWatchers(node);
    },
});
