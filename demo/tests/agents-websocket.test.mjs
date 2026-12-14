import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";
import test from "node:test";

import { chromium } from "@playwright/test";
import * as sdk from "@openai/agents/realtime";
import { exerciseVoiceTurns, makeSession } from "./agents-session.mjs";

import { post, SDK_CONFIG, startTestServer, state, waitFor } from "./helpers.mjs";

test("browser RealtimeSession negotiates the stock WebSocket subprotocol", async (t) => {
  const server = await startTestServer();
  t.after(() => server.close());
  const browser = await chromium.launch({ headless: true });
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.goto(`${server.http}/test/sdk-page`);

  const result = await page.evaluate(async ({ config, ws, http }) => {
    const { OpenAIRealtimeWebSocket, RealtimeAgent, RealtimeSession } = window.OpenAIAgentsRealtime;
    const rawEvents = [];
    const errors = [];
    const transport = new OpenAIRealtimeWebSocket({ useInsecureApiKey: true });
    const session = new RealtimeSession(
      new RealtimeAgent({ name: "browser-websocket-test", instructions: "Be concise." }),
      { transport, model: "s2s-local", config: { ...config, providerData: { extensions: ["speech_to_speech.reasoning.delta"] } }, tracingDisabled: true },
    );
    transport.on("*", (event) => rawEvents.push(event));
    session.on("error", (event) => errors.push(String(event?.error?.message || event?.error || event)));
    const waitForEvent = async (eventType) => {
      const deadline = Date.now() + 10_000;
      while (Date.now() < deadline) {
        if (rawEvents.some((event) => event.type === eventType)) return;
        await new Promise((resolve) => setTimeout(resolve, 25));
      }
      throw new Error(`Timed out waiting for ${eventType}; events=${JSON.stringify(rawEvents)}`);
    };
    try {
      await session.connect({ apiKey: "test-key", url: ws });
      await waitForEvent("session.updated");
      transport.sendEvent({ type: "session.update", session: { type: "realtime", reasoning: { effort: "high" } } });
      const deadline = Date.now() + 10_000;
      while (!rawEvents.some((event) => event.type === "session.updated" && event.session?.reasoning?.effort === "high")) {
        if (Date.now() > deadline) throw new Error("Server did not echo reasoning effort");
        await new Promise((resolve) => setTimeout(resolve, 25));
      }
      await fetch(`${http}/test/reasoning`, { method: "POST" });
      await waitForEvent("speech_to_speech.reasoning.delta");
      await waitForEvent("response.done");
      return {
        errors,
        protocol: transport.connectionState.websocket?.protocol,
        reasoning: rawEvents.find((event) => event.type === "session.updated" && event.session?.reasoning?.effort === "high").session.reasoning,
        reasoningText: rawEvents.find((event) => event.type === "speech_to_speech.reasoning.delta").delta,
      };
    } finally {
      session.close();
    }
  }, { config: SDK_CONFIG, ws: server.ws, http: server.http });

  assert.equal(result.protocol, "realtime");
  assert.deepEqual(result.errors, []);
  assert.deepEqual(result.reasoning, { effort: "high" });
  assert.equal(result.reasoningText, "Compare the choices first.");
});

test("RealtimeSession covers the core GA flow over the stock WebSocket transport", async (t) => {
  const server = await startTestServer();
  t.after(() => server.close());

  const transport = new sdk.OpenAIRealtimeWebSocket({ useInsecureApiKey: true });
  const fixture = makeSession(sdk, transport, SDK_CONFIG);
  const { session, events: rawEvents, errors, queries } = fixture;
  const audio = [];
  session.on("audio", (event) => audio.push(event));

  await session.connect({ apiKey: "test-key", url: server.ws });
  t.after(() => session.close());
  await waitFor(() => rawEvents.some((event) => event.type === "session.updated"));

  const configured = await state(server.http);
  assert.equal(configured.instructions, "Keep replies concise.");
  assert.equal(configured.voice, "coral");
  assert.equal(configured.turnDetection, "server_vad");
  assert.equal(configured.inputRate, 24_000);
  assert.equal(configured.outputRate, 24_000);
  assert.deepEqual(configured.tools, ["lookup"]);

  session.sendAudio(new ArrayBuffer(4_096));
  await waitFor(async () => (await state(server.http)).inputChunks > 0);

  await exerciseVoiceTurns(fixture, {
    waitFor, post: (path) => post(server.http, path), playbackPosition: () => audio.length,
  });
  assert.ok(rawEvents.some((event) => event.type === "response.output_audio.delta"));
  assert.deepEqual(errors, []);
  const transcribed = await waitFor(() => rawEvents.find(
    (event) => event.type === "conversation.item.input_audio_transcription.completed",
  ));
  // The SDK refreshes each transcribed user item with conversation.item.retrieve.
  const retrieved = await waitFor(() => rawEvents.find(
    (event) => event.type === "conversation.item.retrieved" && event.item?.id === transcribed.item_id,
  ));
  assert.deepEqual(
    retrieved.item.content.map((part) => [part.type, part.transcript]),
    [["input_audio", transcribed.transcript]],
  );
  await waitFor(() => session.history.some(
    (item) => item.itemId === transcribed.item_id && item.content?.[0]?.transcript === transcribed.transcript,
  ));
  const firstDone = await waitFor(() => rawEvents.find(
    (event) => event.type === "response.done" && event.response?.status === "completed",
  ));
  // Retrieving a finished audio reply must keep it an audio entry in history.
  const reply = firstDone.response.output.find((item) => item.type === "message");
  transport.sendEvent({ type: "conversation.item.retrieve", item_id: reply.id });
  const retrievedReply = await waitFor(() => rawEvents.find(
    (event) => event.type === "conversation.item.retrieved" && event.item?.id === reply.id,
  ));
  assert.deepEqual(retrievedReply.item.content.map((part) => part.type), ["output_audio"]);
  const replyHistory = await waitFor(() => session.history.find(
    (item) => item.itemId === reply.id && item.content?.[0]?.type === "output_audio",
  ));
  assert.ok(replyHistory.content[0].transcript);

  await post(server.http, "/test/tool");
  await waitFor(
    () => queries.length === 1,
    { timeout: 10_000, interval: 25 },
  ).catch(async (error) => {
    const current = await state(server.http);
    const eventTypes = rawEvents.slice(-20).map((event) => event.type);
    throw new Error(`${error.message}; events=${JSON.stringify(eventTypes)}; state=${JSON.stringify(current)}; errors=${JSON.stringify(errors)}`);
  });
  await waitFor(async () => {
    const current = await state(server.http);
    return current.responseRequests > 0 && current.inResponse;
  });
  await post(server.http, "/test/finish-response");
  const toolState = await waitFor(async () => {
    const current = await state(server.http);
    return current.toolOutputs.length === 1 ? current : false;
  }).catch(async (error) => {
    const current = await state(server.http);
    const serverErrors = rawEvents.filter((event) => event.type === "error");
    throw new Error(`${error.message}; state=${JSON.stringify(current)}; errors=${JSON.stringify(serverErrors)}`);
  });
  assert.deepEqual(queries, ["sdk"]);
  assert.deepEqual(toolState.toolOutputs, ["result:sdk"]);
});

test("RealtimeSession carries a reply on after a false interruption", async (t) => {
  const server = await startTestServer();
  t.after(() => server.close());

  const transport = new sdk.OpenAIRealtimeWebSocket({ useInsecureApiKey: true });
  const { session, events: rawEvents, errors } = makeSession(sdk, transport, SDK_CONFIG);
  const audio = [];
  session.on("audio", (event) => audio.push(event));

  await session.connect({ apiKey: "test-key", url: server.ws });
  t.after(() => session.close());
  await waitFor(() => rawEvents.some((event) => event.type === "session.updated"));

  // Recovery is opt-in per session, as an extension of turn_detection.
  const updatesBefore = rawEvents.filter((event) => event.type === "session.updated").length;
  transport.sendEvent({
    type: "session.update",
    session: {
      type: "realtime",
      audio: {
        input: { turn_detection: { type: "server_vad", interrupt_response: true, min_interruption_words: 2 } },
      },
    },
  });
  await waitFor(() => rawEvents.filter((event) => event.type === "session.updated").length > updatesBefore);

  // Five seconds of reply, so nearly all of it is still unplayed when the noise starts.
  await post(server.http, "/test/start-audio?seconds=5");
  await waitFor(() => audio.length > 0);
  const firstResponse = rawEvents.find((event) => event.type === "response.created").response.id;
  await post(server.http, "/test/noise-start");
  await waitFor(() => rawEvents.some(
    (event) => event.type === "response.done" && event.response?.status === "cancelled",
  ));

  await post(server.http, "/test/noise-end");
  const transcribed = await waitFor(() => rawEvents.find(
    (event) => event.type === "conversation.item.input_audio_transcription.completed",
  ));
  assert.equal(transcribed.transcript, "Oh.");
  // The SDK refreshes the dismissed turn's item like any other transcribed user item.
  const retrieved = await waitFor(() => rawEvents.find(
    (event) => event.type === "conversation.item.retrieved" && event.item?.id === transcribed.item_id,
  ));
  assert.deepEqual(
    retrieved.item.content.map((part) => [part.type, part.transcript]),
    [["input_audio", "Oh."]],
  );
  await waitFor(() => session.history.some(
    (item) => item.itemId === transcribed.item_id && item.content?.[0]?.transcript === "Oh.",
  ));

  // The reply carries on as a new response, and the noise is not answered.
  const resumed = await waitFor(() => rawEvents.find(
    (event) => event.type === "response.created" && event.response.id !== firstResponse,
  ));
  await waitFor(() => rawEvents.some(
    (event) => event.type === "response.output_audio.delta" && event.response_id === resumed.response.id,
  ));
  await post(server.http, "/test/finish-response");
  await waitFor(() => rawEvents.some(
    (event) => event.type === "response.done"
      && event.response.id === resumed.response.id
      && event.response.status === "completed",
  ));
  assert.equal((await state(server.http)).responseRequests, 0);
  assert.deepEqual(errors, []);
  assert.deepEqual(rawEvents.filter((event) => event.type === "error"), []);
});

test("audio asset version propagates to the worklets", async (t) => {
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  const index = new URL("../index.html", import.meta.url);
  const scripts = await page.evaluate((html) => {
    const doc = new DOMParser().parseFromString(html, "text/html");
    return Array.from(doc.querySelectorAll('script[type="module"][src]'), (script) => script.getAttribute("src"));
  }, fs.readFileSync(index, "utf8"));
  const mains = scripts.map((src) => new URL(src, index)).filter((url) => url.pathname.endsWith("/main.js"));
  assert.equal(mains.length, 1);
  const [mainUrl] = mains;
  const main = new vm.SourceTextModule(fs.readFileSync(mainUrl, "utf8"));
  const clients = main.dependencySpecifiers.map((s) => new URL(s, mainUrl)).filter((url) => url.pathname.endsWith("/s2s-realtime-client.js"));
  assert.equal(clients.length, 1);
  const { AUDIO_WORKLET_VERSION } = await import(clients[0].href);
  assert.ok(AUDIO_WORKLET_VERSION);
  assert.equal(mainUrl.searchParams.get("v"), AUDIO_WORKLET_VERSION);
  assert.equal(clients[0].searchParams.get("v"), AUDIO_WORKLET_VERSION);
});
