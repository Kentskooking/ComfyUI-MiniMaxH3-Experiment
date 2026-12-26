import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

let extension;
const listeners = new Map();
const settings = new Map();
const toasts = [];
let queuedPrompts = [];
let nextPromptId = 1;

const app = {
    graph: null,
    rootGraph: null,
    configuringGraph: false,
    canvas: { dirtyCalls: 0, setDirty() { this.dirtyCalls++; } },
    ui: {
        settings: {
            getSettingValue: id => settings.get(id),
        },
    },
    extensionManager: {
        toast: {
            add: msg => toasts.push(msg),
        },
    },
    registerExtension: ext => { extension = ext; },
};

const api = {
    addEventListener(event, fn) {
        if (!listeners.has(event)) listeners.set(event, []);
        listeners.get(event).push(fn);
    },
    async queuePrompt(number, data) {
        const prompt_id = `p-${nextPromptId++}`;
        queuedPrompts.push({ number, prompt_id, output: structuredClone(data?.output ?? {}) });
        return { prompt_id };
    },
};

function emit(event, detail) {
    for (const fn of listeners.get(event) ?? []) {
        fn({ detail });
    }
}

globalThis.h3RewindTestApp = app;
globalThis.h3RewindTestApi = api;

const source = (await readFile(new URL("../web/hires_seed_rewind.js", import.meta.url), "utf8"))
    .replace('import { app } from "../../scripts/app.js";', "const app = globalThis.h3RewindTestApp;")
    .replace('import { api } from "../../scripts/api.js";', "const api = globalThis.h3RewindTestApi;");
const mod = await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);
extension.setup();

const flush = () => new Promise(resolve => queueMicrotask(resolve));

function makeWidget(name, value, extra = {}) {
    return {
        name,
        value,
        callback() {},
        ...extra,
    };
}

class MockGraph {
    constructor({ isSubgraph = false } = {}) {
        this._nodes = [];
        this.links = new Map();
        this.nextLinkId = 1;
        if (isSubgraph) {
            this.inputs = [];
            this.outputs = [];
            this.inputNode = { id: -10, slots: this.inputs };
            this.outputNode = { id: -20, slots: this.outputs };
        }
    }
    add(node) {
        node.graph = this;
        this._nodes.push(node);
        return node;
    }
    getNodeById(id) {
        return this._nodes.find(n => n.id === id) ?? null;
    }
    getLink(id) {
        return this.links.get(id) ?? null;
    }
    addSubInput(name, type = "*") {
        const slot = { name, type, linkIds: [] };
        this.inputs.push(slot);
        return this.inputs.length - 1;
    }
    addSubOutput(name, type = "*") {
        const slot = { name, type, linkIds: [] };
        this.outputs.push(slot);
        return this.outputs.length - 1;
    }
    connectFromSubInput(subInIdx, target, targetSlotName) {
        const targetSlotIdx = target.inputs.findIndex(s => s.name === targetSlotName);
        assert.ok(targetSlotIdx >= 0, `missing input ${targetSlotName}`);
        const id = this.nextLinkId++;
        const link = { id, origin_id: -10, origin_slot: subInIdx, target_id: target.id, target_slot: targetSlotIdx };
        this.links.set(id, link);
        this.inputs[subInIdx].linkIds.push(id);
        target.inputs[targetSlotIdx].link = id;
        return link;
    }
    connectToSubOutput(origin, originSlotIdx, subOutIdx) {
        const id = this.nextLinkId++;
        const link = { id, origin_id: origin.id, origin_slot: originSlotIdx, target_id: -20, target_slot: subOutIdx };
        this.links.set(id, link);
        this.outputs[subOutIdx].linkIds.push(id);
        origin.outputs[originSlotIdx].links.push(id);
        return link;
    }
}

class MockNode {
    constructor(id, type, { subgraph = null } = {}) {
        this.id = id;
        this.type = type;
        this.comfyClass = type;
        this.graph = null;
        this.inputs = [];
        this.outputs = [];
        this.widgets = [];
        this.subgraph = subgraph;
        this._mode = 0;
        this._slotWidgets = new Map();
        this.dirtyCount = 0;
    }
    get mode() { return this._mode; }
    set mode(v) { this._mode = v; }
    isSubgraphNode() { return Boolean(this.subgraph); }
    addInput(name, type = "*") {
        const slot = { name, type, link: null };
        this.inputs.push(slot);
        return slot;
    }
    addOutput(name, type = "*") {
        const slot = { name, type, links: [] };
        this.outputs.push(slot);
        return slot;
    }
    promoteWidget(slotName, widget) {
        const slot = this.inputs.find(s => s.name === slotName);
        assert.ok(slot, `missing slot ${slotName}`);
        this.widgets.push(widget);
        this._slotWidgets.set(slot, widget);
        return widget;
    }
    getWidgetFromSlot(slot) {
        return this._slotWidgets.get(slot) ?? null;
    }
    connect(outSlotIdx, target, targetSlotName) {
        const targetSlotIdx = target.inputs.findIndex(s => s.name === targetSlotName);
        assert.ok(targetSlotIdx >= 0, `missing input ${targetSlotName} on ${target.id}`);
        const id = this.graph.nextLinkId++;
        const link = { id, origin_id: this.id, origin_slot: outSlotIdx, target_id: target.id, target_slot: targetSlotIdx };
        this.graph.links.set(id, link);
        this.outputs[outSlotIdx].links.push(id);
        target.inputs[targetSlotIdx].link = id;
        return link;
    }
    setDirtyCanvas() { this.dirtyCount++; }
}

function resetHarness({ controlMode = "after", enabled = true } = {}) {
    settings.clear();
    settings.set("H3Experiments.AutoRewindDraftSeedOnHires", enabled);
    settings.set("Comfy.WidgetControlMode", controlMode);
    toasts.length = 0;
    queuedPrompts = [];
    extension.beforeConfigureGraph();
}

function buildSubgraphBypassTopology({ geminiControl = "fixed", pass1Seed = 1111, geminiSeed = 7777 } = {}) {
    const root = new MockGraph();

    // Inner subgraph 343: RandomNoise(15) -> FlowContinuationSampler(217)
    const sub343 = new MockGraph({ isSubgraph: true });
    const seedInIdx = sub343.addSubInput("noise_seed", "INT");
    const condInIdx = sub343.addSubInput("conditioning", "CONDITIONING");
    const stateOutIdx = sub343.addSubOutput("pass1_state", "H3_CONTINUATION_STATE");

    const noise15 = sub343.add(new MockNode(15, "RandomNoise"));
    noise15.addInput("noise_seed", "INT");
    noise15.addOutput("NOISE", "NOISE");
    const innerCtrl = makeWidget("control_after_generate", "randomize");
    const innerSeed = makeWidget("noise_seed", pass1Seed, { linkedWidgets: [innerCtrl] });
    noise15.widgets.push(innerSeed, innerCtrl);
    sub343.connectFromSubInput(seedInIdx, noise15, "noise_seed");

    const guider220 = sub343.add(new MockNode(220, "BasicGuider"));
    guider220.addInput("conditioning", "CONDITIONING");
    guider220.addOutput("GUIDER", "GUIDER");
    sub343.connectFromSubInput(condInIdx, guider220, "conditioning");

    const sampler217 = sub343.add(new MockNode(217, "H3ExperimentsFlowContinuationSampler"));
    sampler217.addInput("noise", "NOISE");
    sampler217.addInput("guider", "GUIDER");
    sampler217.addOutput("full_sequence", "LATENT");
    sampler217.addOutput("continuation_state", "H3_CONTINUATION_STATE");
    noise15.connect(0, sampler217, "noise");
    guider220.connect(0, sampler217, "guider");
    sub343.connectToSubOutput(sampler217, 1, stateOutIdx);

    // Outer node 343 with promoted host widget for noise_seed
    const node343 = root.add(new MockNode(343, "sg-pass1", { subgraph: sub343 }));
    node343.addInput("noise_seed", "INT");
    node343.addInput("conditioning", "CONDITIONING");
    node343.addOutput("pass1_state", "H3_CONTINUATION_STATE");
    const promotedSeed = node343.promoteWidget("noise_seed", makeWidget("noise_seed", pass1Seed, {
        callback(v) { innerSeed.value = v; },
    }));

    // Upstream Gemini 567 -> Schedule 233 -> 343
    const gemini567 = root.add(new MockNode(567, "H3ExperimentsGeminiFLFBatchAPI"));
    gemini567.addOutput("prompt_1", "STRING");
    const gemCtrl = makeWidget("control_after_generate", geminiControl);
    const gemSeed = makeWidget("seed", geminiSeed, { linkedWidgets: [gemCtrl] });
    gemini567.widgets.push(gemSeed, gemCtrl);

    const sched233 = root.add(new MockNode(233, "H3ExperimentsFLFContinuationSchedule"));
    sched233.addInput("image_count.prompt_1", "STRING");
    sched233.addOutput("conditioning", "CONDITIONING");
    gemini567.connect(0, sched233, "image_count.prompt_1");
    sched233.connect(0, node343, "conditioning");

    // Bypassed Hires subgraph 500 containing HiresPass 561
    const sub500 = new MockGraph({ isSubgraph: true });
    const hStateInIdx = sub500.addSubInput("pass1_state", "H3_CONTINUATION_STATE");
    const hires561 = sub500.add(new MockNode(561, "H3ExperimentsFlowContinuationHiresPass"));
    hires561.addInput("continuation_state", "H3_CONTINUATION_STATE");
    hires561.addOutput("latent", "LATENT");
    sub500.connectFromSubInput(hStateInIdx, hires561, "continuation_state");

    const node500 = root.add(new MockNode(500, "sg-hires", { subgraph: sub500 }));
    node500.addInput("pass1_state", "H3_CONTINUATION_STATE");
    node500.mode = 4; // Bypassed for draft
    node343.connect(0, node500, "pass1_state");

    app.graph = root;
    app.rootGraph = root;
    extension.afterConfigureGraph();

    let nextRoll = 90000;
    const rollIfDynamic = (widget, ctrl) => {
        if (ctrl.value === "randomize") {
            widget.value = ++nextRoll;
            widget.callback?.(widget.value);
        }
    };

    const buildPrompt = () => {
        const output = {
            "567": { class_type: "H3ExperimentsGeminiFLFBatchAPI", inputs: { seed: gemSeed.value } },
            "233": { class_type: "H3ExperimentsFLFContinuationSchedule", inputs: { "image_count.prompt_1": ["567", 0] } },
            "343:15": { class_type: "RandomNoise", inputs: { noise_seed: promotedSeed.value } },
            "343:220": { class_type: "BasicGuider", inputs: { conditioning: ["233", 0] } },
            "343:373": { class_type: "ComfySwitchNode", inputs: { switch: false, on_false: 5, on_true: 11 } },
            "343:217": {
                class_type: "H3ExperimentsFlowContinuationSampler",
                inputs: {
                    noise: ["343:15", 0],
                    guider: ["343:220", 0],
                    capture_split_step: ["343:373", 0],
                },
            },
        };
        if (node500.mode === 0 && hires561.mode === 0) {
            output["500:561"] = {
                class_type: "H3ExperimentsFlowContinuationHiresPass",
                inputs: { continuation_state: ["343:217", 1] },
            };
        }
        return output;
    };

    // Mirrors ComfyUI app.queuePrompt per-batch-item order:
    // beforeQueued -> graphToPrompt -> api.queuePrompt -> afterQueued
    const queueBatch = async (batchCount = 1, { executeEach = false } = {}) => {
        const beforeMode = settings.get("Comfy.WidgetControlMode") === "before";
        const results = [];
        for (let i = 0; i < batchCount; i++) {
            if (beforeMode) {
                rollIfDynamic(promotedSeed, innerCtrl);
                rollIfDynamic(gemSeed, gemCtrl);
            }
            const output = buildPrompt();
            const res = await api.queuePrompt(0, { output });
            if (!beforeMode) {
                rollIfDynamic(promotedSeed, innerCtrl);
                rollIfDynamic(gemSeed, gemCtrl);
            }
            results.push({ prompt_id: res.prompt_id, output });
            if (executeEach) {
                emit("execution_start", { prompt_id: res.prompt_id });
                emit("executing", "343:217");
                if (output["500:561"]) emit("executing", "500:561");
                emit("executing", null);
                emit("execution_success", { prompt_id: res.prompt_id });
            }
        }
        return results;
    };

    return {
        root, node343, node500, hires561, noise15, promotedSeed, innerSeed, innerCtrl,
        gemini567, gemSeed, gemCtrl, queueBatch,
    };
}

test("unbypassing Hires subgraph rewinds promoted Pass 1 seed (after mode) while keeping randomize", async () => {
    resetHarness({ controlMode: "after" });
    const f = buildSubgraphBypassTopology({ geminiControl: "fixed", pass1Seed: 12345, geminiSeed: 7777 });

    // Run Pass 1 draft (500 bypassed); afterQueued rolls Pass 1 to 90001
    await f.queueBatch(1, { executeEach: true });
    assert.equal(f.promotedSeed.value, 90001);
    assert.equal(f.innerCtrl.value, "randomize");

    // Unbypass 500 -> one-shot rewind to 12345, Gemini untouched (fixed)
    f.node500.mode = 0;
    await flush();
    assert.equal(f.promotedSeed.value, 12345);
    assert.equal(f.innerSeed.value, 12345);
    assert.equal(f.innerCtrl.value, "randomize");
    assert.equal(f.gemSeed.value, 7777);
    assert.equal(toasts.length, 1);
    assert.match(toasts[0].detail, /Rewound to last draft seed \(Pass 1=12345\)/);
});

test("rewinds randomized upstream Gemini seed alongside Pass 1", async () => {
    resetHarness({ controlMode: "after" });
    const f = buildSubgraphBypassTopology({ geminiControl: "randomize", pass1Seed: 2222, geminiSeed: 8888 });

    await f.queueBatch(1, { executeEach: true });
    assert.notEqual(f.promotedSeed.value, 2222);
    assert.notEqual(f.gemSeed.value, 8888);

    f.node500.mode = 0;
    await flush();
    assert.equal(f.promotedSeed.value, 2222);
    assert.equal(f.gemSeed.value, 8888);
    assert.equal(f.innerCtrl.value, "randomize");
    assert.equal(f.gemCtrl.value, "randomize");
    assert.match(toasts[0].detail, /Pass 1=2222, Gemini=8888/);
});

test("batch queue x10 after unbypass uses draft seed on job 1 and rolls fresh seeds on jobs 2..10 (after mode)", async () => {
    resetHarness({ controlMode: "after" });
    const f = buildSubgraphBypassTopology({ pass1Seed: 5555 });

    await f.queueBatch(1, { executeEach: true });
    f.node500.mode = 0;
    await flush();
    assert.equal(f.promotedSeed.value, 5555);

    const jobs = await f.queueBatch(10);
    const seeds = jobs.map(j => j.output["343:15"].inputs.noise_seed);
    assert.equal(seeds[0], 5555);
    assert.equal(new Set(seeds).size, 10, "all 10 queued jobs must have unique seeds (job 1 = draft, jobs 2..10 fresh)");
});

test("batch queue x10 with Hires already unbypassed never rewinds and rolls 10 unique seeds", async () => {
    resetHarness({ controlMode: "after" });
    const f = buildSubgraphBypassTopology({ pass1Seed: 4444 });
    f.node500.mode = 0;
    await flush();

    // Run 1 full Pass1+Pass2 job first
    await f.queueBatch(1, { executeEach: true });
    const jobs = await f.queueBatch(10);
    const seeds = jobs.map(j => j.output["343:15"].inputs.noise_seed);
    assert.equal(new Set(seeds).size, 10);
    assert.equal(toasts.length, 0);
});

test("before control mode holds draft seed for job 1, restores randomize before job 2..10, and restores on re-bypass", async () => {
    resetHarness({ controlMode: "before" });
    const f = buildSubgraphBypassTopology({ pass1Seed: 3333 });

    // Draft run rolls seed to 90001 in beforeQueued and keeps displaying 90001
    const [draftJob] = await f.queueBatch(1, { executeEach: true });
    const draftSeed = draftJob.output["343:15"].inputs.noise_seed;
    assert.equal(f.promotedSeed.value, draftSeed);
    assert.equal(f.innerCtrl.value, "randomize");

    // Unbypass -> holds control_after_generate = fixed temporarily
    f.node500.mode = 0;
    await flush();
    assert.equal(f.innerCtrl.value, "fixed");
    assert.equal(toasts.length, 1);
    assert.match(toasts[0].detail, /Holding last draft seed/);

    // Change mind & re-bypass WITHOUT clicking Run -> immediately restores randomize!
    f.node500.mode = 4;
    await flush();
    assert.equal(f.innerCtrl.value, "randomize");

    // Unbypass again and queue batch x5 -> Job 1 uses draftSeed, Jobs 2..5 roll fresh seeds!
    f.node500.mode = 0;
    await flush();
    assert.equal(f.innerCtrl.value, "fixed");

    const jobs = await f.queueBatch(5);
    const seeds = jobs.map(j => j.output["343:15"].inputs.noise_seed);
    assert.equal(seeds[0], draftSeed);
    assert.equal(new Set(seeds).size, 5);
    assert.equal(f.innerCtrl.value, "randomize");
});

test("HiresSwitch lazy boolean topology ignores pending progress_state and rewinds on false->true", async () => {
    resetHarness({ controlMode: "after" });
    const root = new MockGraph();

    const sub343 = new MockGraph({ isSubgraph: true });
    const seedInIdx = sub343.addSubInput("noise_seed", "INT");
    const enInIdx = sub343.addSubInput("enable_2k_upscale", "BOOLEAN");
    const hiresLatInIdx = sub343.addSubInput("hires_latent", "LATENT");
    const stateOutIdx = sub343.addSubOutput("pass1_state", "H3_CONTINUATION_STATE");

    const noise15 = sub343.add(new MockNode(15, "RandomNoise"));
    noise15.addInput("noise_seed", "INT");
    noise15.addOutput("NOISE", "NOISE");
    const ctrl15 = makeWidget("control_after_generate", "randomize");
    const seed15 = makeWidget("noise_seed", 6060, { linkedWidgets: [ctrl15] });
    noise15.widgets.push(seed15, ctrl15);
    sub343.connectFromSubInput(seedInIdx, noise15, "noise_seed");

    const sampler217 = sub343.add(new MockNode(217, "H3ExperimentsFlowContinuationSampler"));
    sampler217.addInput("noise", "NOISE");
    sampler217.addOutput("full_sequence", "LATENT");
    sampler217.addOutput("continuation_state", "H3_CONTINUATION_STATE");
    noise15.connect(0, sampler217, "noise");
    sub343.connectToSubOutput(sampler217, 1, stateOutIdx);

    const bool525 = sub343.add(new MockNode(525, "PrimitiveBoolean"));
    bool525.addInput("value", "BOOLEAN");
    bool525.addOutput("BOOLEAN", "BOOLEAN");
    bool525.widgets.push(makeWidget("value", false));
    sub343.connectFromSubInput(enInIdx, bool525, "value");

    const sw523 = sub343.add(new MockNode(523, "ComfySwitchNode"));
    sw523.addInput("switch", "BOOLEAN");
    sw523.addInput("on_false", "LATENT");
    sw523.addInput("on_true", "LATENT");
    bool525.connect(0, sw523, "switch");
    sampler217.connect(0, sw523, "on_false");
    sub343.connectFromSubInput(hiresLatInIdx, sw523, "on_true");

    // Note intentionally different slot ordering on outer 343 vs sub343 (matches real HiresSwitch.json)
    const node343 = root.add(new MockNode(343, "sg-343", { subgraph: sub343 }));
    node343.addInput("noise_seed", "INT");
    node343.addInput("enable_2k_upscale", "BOOLEAN");
    node343.addInput("hires_latent", "LATENT");
    node343.addOutput("pass1_state", "H3_CONTINUATION_STATE");
    const promotedSeed = node343.promoteWidget("noise_seed", makeWidget("noise_seed", 6060, {
        callback(v) { seed15.value = v; },
    }));

    const bool501 = root.add(new MockNode(501, "PrimitiveBoolean"));
    bool501.addOutput("BOOLEAN", "BOOLEAN");
    const toggle501 = makeWidget("value", false);
    bool501.widgets.push(toggle501);
    bool501.connect(0, node343, "enable_2k_upscale");

    const hires512 = root.add(new MockNode(512, "H3ExperimentsFlowContinuationHiresPass"));
    hires512.addInput("continuation_state", "H3_CONTINUATION_STATE");
    hires512.addOutput("latent", "LATENT");
    node343.connect(0, hires512, "continuation_state");
    hires512.connect(0, node343, "hires_latent");

    app.graph = root;
    app.rootGraph = root;
    // Simulate nodeCreated firing before configure loads value, then afterConfigureGraph syncing it
    extension.nodeCreated(bool501);
    toggle501.value = false;
    extension.afterConfigureGraph();

    // Queue Pass-1-only draft (512 is in prompt, lazy-skipped by switch, appears only as "pending" in progress_state!)
    const prompt = {
        "343:15": { class_type: "RandomNoise", inputs: { noise_seed: 6060 } },
        "343:217": { class_type: "H3ExperimentsFlowContinuationSampler", inputs: { noise: ["343:15", 0], capture_split_step: 5 } },
        "512": { class_type: "H3ExperimentsFlowContinuationHiresPass", inputs: { continuation_state: ["343:217", 1] } },
    };
    const { prompt_id } = await api.queuePrompt(0, { output: prompt });
    promotedSeed.value = 99999; // afterQueued rolled next seed
    emit("execution_start", { prompt_id });
    emit("progress_state", {
        prompt_id,
        nodes: {
            "343:217": { state: "finished" },
            "512": { state: "pending" },
        },
    });
    emit("executing", null);
    emit("execution_success", { prompt_id });

    // Flip ENABLE 2K UPSCALE false -> true
    toggle501.value = true;
    toggle501.callback(true);
    await flush();

    assert.equal(promotedSeed.value, 6060, "512 pending state must NOT suppress rewind");
    assert.equal(seed15.value, 6060);
    assert.equal(toasts.length, 1);
});

test("ancestor-inactive check prevents premature rewind when outer subgraph is still bypassed", async () => {
    resetHarness({ controlMode: "after" });
    const f = buildSubgraphBypassTopology({ pass1Seed: 7070 });
    f.hires561.mode = 4; // Both outer 500 AND inner 561 bypassed

    await f.queueBatch(1, { executeEach: true });
    const rolledSeed = f.promotedSeed.value;

    // Unbypassing inner 561 while outer 500 is still bypassed must NOT rewind
    f.hires561.mode = 0;
    await flush();
    assert.equal(f.promotedSeed.value, rolledSeed);
    assert.equal(toasts.length, 0);

    // Now unbypassing outer 500 activates full chain [500, 561] -> rewinds!
    f.node500.mode = 0;
    await flush();
    assert.equal(f.promotedSeed.value, 7070);
    assert.equal(toasts.length, 1);
});

test("external PrimitiveInt seed node wired into subgraph input rewinds cleanly", async () => {
    resetHarness({ controlMode: "after" });
    const f = buildSubgraphBypassTopology({ pass1Seed: 31415 });

    // Wire external PrimitiveInt(900) into node343.noise_seed
    const extSeed = f.root.add(new MockNode(900, "PrimitiveInt"));
    extSeed.addOutput("INT", "INT");
    const extCtrl = makeWidget("control_after_generate", "randomize");
    const extVal = makeWidget("value", 31415, { linkedWidgets: [extCtrl] });
    extSeed.widgets.push(extVal, extCtrl);
    extSeed.connect(0, f.node343, "noise_seed");

    const prompt = {
        "900": { class_type: "PrimitiveInt", inputs: { value: 31415 } },
        "343:15": { class_type: "RandomNoise", inputs: { noise_seed: ["900", 0] } },
        "343:217": { class_type: "H3ExperimentsFlowContinuationSampler", inputs: { noise: ["343:15", 0], capture_split_step: 5 } },
    };
    const { prompt_id } = await api.queuePrompt(0, { output: prompt });
    extVal.value = 88888;
    emit("execution_start", { prompt_id });
    emit("executing", "343:217");
    emit("executing", null);

    f.node500.mode = 0;
    await flush();
    assert.equal(extVal.value, 31415);
    assert.equal(extCtrl.value, "randomize");
});

test("disabled setting, interrupted Pass 1, and capture_split_step=0 are safe no-ops", async () => {
    // 1. capture_split_step = 0 excluded by extractDraftSpecs
    assert.deepEqual(mod.extractDraftSpecs({
        "1": { class_type: "RandomNoise", inputs: { noise_seed: 10 } },
        "2": { class_type: "H3ExperimentsVideoFlowSampler", inputs: { noise: ["1", 0], capture_split_step: 0 } },
    }), []);

    // 2. VideoFlowSampler with capture_split_step > 0 included
    const vfSpecs = mod.extractDraftSpecs({
        "1": { class_type: "RandomNoise", inputs: { noise_seed: 42 } },
        "2": { class_type: "H3ExperimentsVideoFlowSampler", inputs: { noise: ["1", 0], capture_split_step: 5 } },
        "3": { class_type: "H3ExperimentsVideoFlowHiresPass", inputs: { continuation_state: ["2", 1] } },
    });
    assert.equal(vfSpecs.length, 1);
    assert.deepEqual(vfSpecs[0].hiresIds, ["3"]);

    // 3. Interrupted Pass 1 does not record a draft
    resetHarness({ controlMode: "after" });
    const f = buildSubgraphBypassTopology({ pass1Seed: 1010 });
    const [job] = await f.queueBatch(1);
    const rolled = f.promotedSeed.value;
    emit("execution_start", { prompt_id: job.prompt_id });
    emit("executing", "343:217");
    emit("execution_interrupted", { prompt_id: job.prompt_id });
    emit("executing", null);
    f.node500.mode = 0;
    await flush();
    assert.equal(f.promotedSeed.value, rolled);
    assert.equal(toasts.length, 0);

    // 4. Setting disabled prevents rewind
    resetHarness({ controlMode: "after", enabled: false });
    const f2 = buildSubgraphBypassTopology({ pass1Seed: 2020 });
    await f2.queueBatch(1, { executeEach: true });
    const rolled2 = f2.promotedSeed.value;
    f2.node500.mode = 0;
    await flush();
    assert.equal(f2.promotedSeed.value, rolled2);
    assert.equal(toasts.length, 0);
});
