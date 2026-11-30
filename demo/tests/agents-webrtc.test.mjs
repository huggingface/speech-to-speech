import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import test from "node:test";

import { chromium } from "@playwright/test";

import { SDK_CONFIG, startTestServer } from "./helpers.mjs";

test("RealtimeSession covers the core GA flow over the stock WebRTC transport", async (t) => {
  const server = await startTestServer();
  t.after(() => server.close());
  const browser = await chromium.launch({
    headless: true,
    args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--autoplay-policy=no-user-gesture-required"],
  });
  t.after(() => browser.close());
  const context = await browser.newContext({ permissions: ["microphone"] });
  const page = await context.newPage();
  await page.route("**/test/agents-session.mjs", (route) =>
    route.fulfill({ path: fileURLToPath(new URL("./agents-session.mjs", import.meta.url)), contentType: "text/javascript" }),
  );
  await page.goto(`${server.http}/test/sdk-page`);

  const result = await page.evaluate(async ({ http, config }) => {
    const { exerciseVoiceTurns, makeSession } = await import("/test/agents-session.mjs");
    const { OpenAIRealtimeWebRTC } = window.OpenAIAgentsRealtime;
    const mic = await navigator.mediaDevices.getUserMedia({ audio: true });
    const audioElement = new Audio();
    audioElement.autoplay = true;
    const transport = new OpenAIRealtimeWebRTC({
      mediaStream: mic,
      audioElement,
      useInsecureApiKey: true,
    });
    const fixture = makeSession(window.OpenAIAgentsRealtime, transport, config);
    const { session, events: rawEvents, errors, queries } = fixture;
    const waitFor = async (predicate, timeout = 15_000) => {
      const deadline = Date.now() + timeout;
      while (Date.now() < deadline) {
        const value = await predicate();
        if (value) return value;
        await new Promise((resolve) => setTimeout(resolve, 25));
      }
      throw new Error(`condition timed out; recent events=${JSON.stringify(rawEvents.slice(-8))}`);
    };
    const post = async (path) => {
      const response = await fetch(`${http}${path}`, { method: "POST" });
      if (!response.ok) throw new Error(`${path}: ${response.status} ${await response.text()}`);
    };
    const state = async () => (await fetch(`${http}/test/state`)).json();
    const receiver = () => transport.connectionState.peerConnection
      ?.getReceivers().find((item) => item.track?.kind === "audio");
    const assistantAudioEnergy = async () => {
      const current = receiver();
      if (!current?.track) return 0;
      const reports = await transport.connectionState.peerConnection.getStats(current.track);
      const inbound = [...reports.values()].find((report) => report.type === "inbound-rtp");
      return inbound?.totalAudioEnergy || 0;
    };
    try {
      await session.connect({ apiKey: "test-key", url: `${http}/v1/realtime/calls` });
      await waitFor(() => rawEvents.some((event) => event.type === "session.updated"));
      transport.sendEvent({ type: "session.update", session: { type: "realtime", reasoning: { effort: "high" } } });
      await waitFor(() => rawEvents.some((event) => event.type === "session.updated" && event.session?.reasoning?.effort === "high"));
      await post("/test/reasoning");
      const reasoning = await waitFor(() => rawEvents.find((event) => event.type === "speech_to_speech.reasoning.delta"));
      await waitFor(() => rawEvents.some((event) => event.type === "response.done" && event.response?.id === reasoning.response_id));
      const configured = await state();
      await waitFor(async () => (await state()).inputChunks > 0);
      await waitFor(() => receiver()?.track?.readyState === "live" && audioElement.srcObject);
      await exerciseVoiceTurns(fixture, { waitFor, post, playbackPosition: assistantAudioEnergy });
      await post("/test/tool");
      await waitFor(() => queries.length === 1);
      const toolState = await waitFor(async () => {
        const current = await state();
        return current.toolOutputs.includes("result:sdk") && current.responseRequests > 0 ? current : false;
      });
      return { configured, errors, queries, toolOutputs: toolState.toolOutputs, reasoningText: reasoning.delta };
    } finally {
      session.close();
      mic.getTracks().forEach((track) => track.stop());
    }
  }, { http: server.http, config: { ...SDK_CONFIG, providerData: { extensions: ["speech_to_speech.reasoning.delta"] } } });

  assert.equal(result.configured.instructions, "Keep replies concise.");
  assert.equal(result.configured.voice, "coral");
  assert.equal(result.configured.turnDetection, "server_vad");
  assert.equal(result.configured.inputRate, 24_000);
  assert.equal(result.configured.outputRate, 24_000);
  assert.deepEqual(result.configured.tools, ["lookup"]);
  assert.deepEqual(result.queries, ["sdk"]);
  assert.deepEqual(result.toolOutputs, ["result:sdk"]);
  assert.deepEqual(result.errors, []);
  assert.equal(result.reasoningText, "Compare the choices first.");
});
