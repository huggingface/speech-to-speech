import assert from "node:assert/strict";
import test, { afterEach } from "node:test";
import { AUDIO_WORKLET_VERSION, S2sRealtimeClient } from "../s2s-realtime-client.js";

// Each case can inject a browser or SDK object while keeping other cases independent.
const globals = [
  "location", "Audio", "window", "requestAnimationFrame", "document", "AudioWorkletNode", "OpenAIAgentsRealtime", "fetch",
];
const originals = new Map(globals.map((key) => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
afterEach(() => {
  for (const [key, descriptor] of originals) {
    if (descriptor) Object.defineProperty(globalThis, key, descriptor);
    else delete globalThis[key];
  }
});

for (const transport of ["websocket", "webrtc"]) {
  test(`${transport} opens the stock SDK transport and sends the startup greeting`, async () => {
    globalThis.location = { href: "https://demo.test/" };
    globalThis.Audio = class {};
    const timeline = [];
    const track = { set enabled(value) { timeline.push(`mic:${value}`); } };
    class Transport {
      on() {}
      sendEvent(event) { timeline.push(event); }
    }
    class WebSocketTransport extends Transport {}
    class WebRtcTransport extends Transport {}
    class RealtimeSession {
      constructor(agent, options) { this.agent = agent; this.options = options; }
      on() {}
      async connect({ url }) { this.url = url; timeline.push("connect"); }
      sendMessage(message) { timeline.push(`greeting:${message}`); }
      mute(muted) { track.enabled = !muted; }
    }
    globalThis.OpenAIAgentsRealtime = {
      OpenAIRealtimeWebSocket: WebSocketTransport,
      OpenAIRealtimeWebRTC: WebRtcTransport,
      RealtimeAgent: class { constructor(options) { Object.assign(this, options); } },
      RealtimeSession,
    };
    const client = new S2sRealtimeClient({
      transport, voice: "coral", instructions: "Be concise.", startupGreeting: "Say hello.",
      directUrl: "ws://example.test/v1/realtime", callsUrl: "api/calls",
      micStream: { getAudioTracks: () => [track] },
    });
    client._loadLanguageCapabilities = async () => { client._autoLanguageSupported = true; };
    client._setupAudio = async () => {};
    client._attachRtcOutput = () => {};
    await client.connect();
    const session = client._session;
    const audio = session.options.config.audio;
    assert.equal(audio.input.format.rate, 24000);
    assert.equal(audio.output.format.rate, 24000);
    assert.equal(Object.hasOwn(audio.output, "voice"), false);
    assert.equal(session.agent.voice, "coral");
    const languageUpdate = { type: "session.update", session: { type: "realtime", audio: { input: { transcription: { language: "auto" } } } } };
    if (transport === "webrtc") {
      assert.ok(session.options.transport instanceof WebRtcTransport);
      assert.equal(session.url, "https://demo.test/api/calls");
      assert.deepEqual(timeline, ["mic:false", "connect", languageUpdate, "greeting:Say hello.", "mic:true"]);
    } else {
      assert.ok(session.options.transport instanceof WebSocketTransport);
      assert.equal(session.url, "ws://example.test/v1/realtime");
      assert.deepEqual(timeline, ["connect", languageUpdate, "greeting:Say hello."]);
    }
  });
}

test("websocket audio setup requires the versioned 24khz worklet", async (t) => {
  globalThis.window = globalThis;
  globalThis.requestAnimationFrame = () => 1;
  globalThis.document = { documentElement: { style: { setProperty() {}, removeProperty() {} } } };

  async function setupAudio(captureConfig) {
    const modules = [];
    const nodes = [];
    const analyser = () => ({
      fftSize: 0,
      smoothingTimeConstant: 0,
      frequencyBinCount: 128,
      connect() {},
      getByteFrequencyData() {},
    });
    const context = {
      state: "running",
      destination: {},
      audioWorklet: { async addModule(url) { modules.push(url); } },
      createMediaStreamSource() { return { connect() {} }; },
      createAnalyser: analyser,
      createGain() { return { connect() {} }; },
    };
    globalThis.AudioWorkletNode = class AudioWorkletNode {
      constructor(_context, name, options) {
        this.name = name;
        this.options = options;
        this.messages = [];
        this.port = {
          onmessage: null,
          postMessage: (message) => {
            this.messages.push(message);
            if (name === "mic-capture" && message?.kind === "probe" && captureConfig !== undefined) {
              this.port.onmessage?.({ data: captureConfig });
            }
          },
        };
        nodes.push(this);
      }
      connect() {}
    };

    const client = new S2sRealtimeClient({
      transport: "websocket",
      directUrl: "ws://unused",
      audioContext: context,
      micStream: {},
    });
    await client._setupAudio();
    return { modules, nodes };
  }

  const good = await setupAudio({
    kind: "capture-config",
    inputRate: 48000,
    outputRate: 24000,
    version: AUDIO_WORKLET_VERSION,
  });
  const workletUrls = good.modules.map((url) => new URL(url));
  assert.deepEqual(workletUrls.map((url) => url.pathname.split("/").at(-1)), ["mic-capture.js", "audio-playback.js"]);
  assert.ok(workletUrls.every((url) => url.searchParams.get("v") === AUDIO_WORKLET_VERSION));
  assert.equal(good.nodes.find((node) => node.name === "mic-capture").options.processorOptions.targetRate, 24000);
  await assert.rejects(setupAudio({ kind: "capture-config", inputRate: 48000, outputRate: 16000, version: "stale-16k" }), /sample-rate mismatch/);
  t.mock.method(window, "setTimeout", (callback) => { queueMicrotask(callback); return 1; });
  await assert.rejects(setupAudio(undefined), /did not report/);
});

test("adapter delegates tools to realtime session", async () => {
  class RealtimeAgent { constructor(options) { Object.assign(this, options); } }
  globalThis.OpenAIAgentsRealtime = {
    RealtimeAgent,
    tool: (options) => options,
  };
  const calls = [];
  const images = [];
  const client = new S2sRealtimeClient({
    transport: "websocket",
    directUrl: "ws://unused",
    voice: "coral",
    instructions: "Be concise.",
    tools: [{
      type: "function",
      name: "lookup",
      description: "Look up a value.",
      parameters: { type: "object", properties: { query: { type: "string" } } },
    }],
    async executeTool(call) {
      calls.push(call);
      return { output: "found", image: "data:image/jpeg;base64,AA==" };
    },
  });
  client._session = { addImage(image, options) { images.push([image, options]); } };
  const agent = client._buildAgent();
  const output = await agent.tools[0].execute(
    { query: "sdk" },
    undefined,
    { toolCall: { callId: "call_1" } },
  );
  assert.equal(output, "found");
  assert.deepEqual(calls, [{ name: "lookup", arguments: '{"query":"sdk"}', callId: "call_1" }]);
  assert.equal(images.length, 1);
  assert.equal(images[0][1].triggerResponse, false);
});

test("queue errors preserve auth and limit details", async () => {
  const client = new S2sRealtimeClient({
    transport: "websocket",
    sessionUrl: "api/session",
    voice: "coral",
    instructions: "Be concise.",
  });
  client._queueSleep = async () => {};

  for (const [status, body, expected] of [
    [402, { tier: "free" }, { code: "limit", tier: "free" }],
    [401, { loginUrl: "/login" }, { code: "login-required", loginUrl: "/login" }],
  ]) {
    globalThis.fetch = async () => ({ status, async json() { return body; } });
    await assert.rejects(client._pollQueue({ queueId: "q1", position: 1, pollIntervalS: 1 }), expected);
  }
});

test("websocket client classifies session 401 as login required", async () => {
  globalThis.fetch = async () => ({
    status: 401,
    ok: false,
    async json() {
      return { reason: "token_invalid", loginUrl: "/oauth/huggingface/login" };
    },
  });
  const client = new S2sRealtimeClient({
    transport: "websocket",
    voice: "Aiden",
    instructions: "Be helpful.",
    sessionUrl: "api/session",
  });
  await assert.rejects(client._postSession(), { code: "login-required", loginUrl: "/oauth/huggingface/login" });
});

test("login required state wins over inflight account refresh", async () => {
  const elements = new Map();
  function element() {
    return {
      hidden: false,
      innerHTML: "",
      textContent: "",
      href: "",
      open: false,
      addEventListener() {},
      contains() { return false; },
      setAttribute() {},
      showModal() { this.open = true; },
      close() { this.open = false; },
    };
  }
  globalThis.document = {
    querySelector(selector) {
      if (!elements.has(selector)) elements.set(selector, element());
      return elements.get(selector);
    },
    addEventListener() {},
    getElementById(id) { return this.querySelector(`#${id}`); },
  };

  let resolveFetch;
  globalThis.fetch = () => new Promise((resolve) => { resolveFetch = resolve; });

  const { Account } = await import("../ui/account.js");
  const account = new Account();
  const refresh = account.refresh();
  account.showLoginRequired("/oauth/huggingface/login");
  resolveFetch({
    ok: true,
    async json() {
      return {
        enabled: true,
        auth: true,
        loggedIn: true,
        username: "alice",
        tier: "free",
        loginUrl: "/oauth/huggingface/login",
      };
    },
  });
  await refresh;

  assert.equal(account.tier, "anon");
  const root = elements.get("#account");
  assert.ok(root.innerHTML.includes("signin-pill"), `stale account refresh won: ${root.innerHTML}`);
});
