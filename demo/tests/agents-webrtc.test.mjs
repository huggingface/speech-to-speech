import assert from "node:assert/strict";
import test from "node:test";

import { chromium } from "@playwright/test";

import { startTestServer } from "./helpers.mjs";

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
  await page.goto(`${server.http}/test/sdk-page`);

  const result = await page.evaluate(async ({ http }) => {
    const { OpenAIRealtimeWebRTC, RealtimeAgent, RealtimeSession, tool } = window.OpenAIAgentsRealtime;
    const rawEvents = [];
    const errors = [];
    let toolExecutions = 0;
    const lookup = tool({
      name: "lookup",
      description: "Look up a value for the compatibility test.",
      parameters: {
        type: "object",
        properties: { query: { type: "string" } },
        required: ["query"],
        additionalProperties: false,
      },
      strict: false,
      execute: async ({ query }) => {
        toolExecutions += 1;
        return `result:${query}`;
      },
    });
    const mic = await navigator.mediaDevices.getUserMedia({ audio: true });
    const audioElement = new Audio();
    audioElement.autoplay = true;
    const transport = new OpenAIRealtimeWebRTC({
      mediaStream: mic,
      audioElement,
      useInsecureApiKey: true,
    });
    const session = new RealtimeSession(
      new RealtimeAgent({
        name: "compatibility-test",
        instructions: "Keep replies concise.",
        voice: "coral",
        tools: [lookup],
      }),
      {
        transport,
        model: "s2s-local",
        config: {
          providerData: { extensions: ["speech_to_speech.reasoning.delta"] },
          outputModalities: ["audio"],
          audio: {
            input: {
              format: { type: "audio/pcm", rate: 24000 },
              transcription: { model: "whisper-1" },
              turnDetection: { type: "server_vad", interruptResponse: true },
              noiseReduction: null,
            },
            output: { format: { type: "audio/pcm", rate: 24000 }, voice: "coral", speed: 1 },
          },
        },
        tracingDisabled: true,
      },
    );
    transport.on("*", (event) => rawEvents.push(event));
    session.on("error", (event) => errors.push(String(event?.error?.message || event?.error || event)));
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
      const energyBeforeVoice = await assistantAudioEnergy();

      await post("/test/voice");
      await waitFor(() => rawEvents.some((event) => event.type === "conversation.item.input_audio_transcription.completed"));
      await waitFor(() => rawEvents.some((event) => event.type === "response.output_audio_transcript.done"));
      await waitFor(() => rawEvents.some((event) => event.type === "response.done" && event.response?.status === "completed"));
      await waitFor(async () => (await assistantAudioEnergy()) > energyBeforeVoice);

      const completedBeforeInterrupt = rawEvents.filter((event) => event.type === "response.done").length;
      const energyBeforeInterrupt = await assistantAudioEnergy();
      await post("/test/start-audio");
      await waitFor(() => rawEvents.filter((event) => event.type === "response.created").length > completedBeforeInterrupt);
      await waitFor(async () => (await assistantAudioEnergy()) > energyBeforeInterrupt);
      session.interrupt();
      await waitFor(() => rawEvents.filter((event) => event.type === "response.done")
        .slice(completedBeforeInterrupt).some(
        (event) => event.type === "response.done" && event.response?.status === "cancelled",
      ));
      await post("/test/settle-audio");
      await new Promise((resolve) => setTimeout(resolve, 100));

      const doneBeforeBargeIn = rawEvents.filter((event) => event.type === "response.done").length;
      const speechStartsBeforeBargeIn = rawEvents.filter(
        (event) => event.type === "input_audio_buffer.speech_started",
      ).length;
      const energyBeforeBargeIn = await assistantAudioEnergy();
      await post("/test/start-audio");
      await waitFor(async () => (await assistantAudioEnergy()) > energyBeforeBargeIn);
      await post("/test/barge-in");
      await waitFor(() => rawEvents.filter(
        (event) => event.type === "input_audio_buffer.speech_started",
      ).length > speechStartsBeforeBargeIn);
      await waitFor(() => rawEvents.filter((event) => event.type === "response.done")
        .slice(doneBeforeBargeIn).some(
          (event) => event.response?.status === "cancelled"
            && event.response?.status_details?.reason === "turn_detected",
        ));
      await post("/test/settle-audio");

      await new Promise((resolve) => setTimeout(resolve, 100));
      await post("/test/tool");
      await waitFor(() => toolExecutions === 1);
      const toolState = await waitFor(async () => {
        const current = await state();
        return current.toolOutputs.includes("result:sdk") && current.responseRequests > 0 ? current : false;
      });
      return { configured, errors, toolOutputs: toolState.toolOutputs, reasoningText: reasoning.delta };
    } finally {
      session.close();
      mic.getTracks().forEach((track) => track.stop());
    }
  }, { http: server.http });

  assert.equal(result.configured.instructions, "Keep replies concise.");
  assert.equal(result.configured.voice, "coral");
  assert.equal(result.configured.turnDetection, "server_vad");
  assert.equal(result.configured.inputRate, 24_000);
  assert.equal(result.configured.outputRate, 24_000);
  assert.deepEqual(result.configured.tools, ["lookup"]);
  assert.deepEqual(result.toolOutputs, ["result:sdk"]);
  assert.deepEqual(result.errors, []);
  assert.equal(result.reasoningText, "Compare the choices first.");
});

test("RealtimeSession carries a reply on after a false interruption over WebRTC", async (t) => {
  const server = await startTestServer();
  t.after(() => server.close());
  const browser = await chromium.launch({
    headless: true,
    args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--autoplay-policy=no-user-gesture-required"],
  });
  t.after(() => browser.close());
  const context = await browser.newContext({ permissions: ["microphone"] });
  const page = await context.newPage();
  await page.goto(`${server.http}/test/sdk-page`);

  const result = await page.evaluate(async ({ http }) => {
    const { OpenAIRealtimeWebRTC, RealtimeAgent, RealtimeSession } = window.OpenAIAgentsRealtime;
    const rawEvents = [];
    const errors = [];
    const mic = await navigator.mediaDevices.getUserMedia({ audio: true });
    const audioElement = new Audio();
    audioElement.autoplay = true;
    const transport = new OpenAIRealtimeWebRTC({ mediaStream: mic, audioElement, useInsecureApiKey: true });
    const session = new RealtimeSession(
      new RealtimeAgent({ name: "false-interruption-test", instructions: "Keep replies concise." }),
      {
        transport,
        model: "s2s-local",
        config: {
          outputModalities: ["audio"],
          audio: {
            input: {
              format: { type: "audio/pcm", rate: 24000 },
              transcription: { model: "whisper-1" },
              turnDetection: { type: "server_vad", interruptResponse: true },
              noiseReduction: null,
            },
            output: { format: { type: "audio/pcm", rate: 24000 }, voice: "coral", speed: 1 },
          },
        },
        tracingDisabled: true,
      },
    );
    transport.on("*", (event) => rawEvents.push(event));
    session.on("error", (event) => errors.push(String(event?.error?.message || event?.error || event)));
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
      await waitFor(() => receiver()?.track?.readyState === "live" && audioElement.srcObject);

      // Five seconds of reply, so most of it is still unplayed when the noise starts.
      const energyBeforeReply = await assistantAudioEnergy();
      await post("/test/start-audio?seconds=5");
      const first = await waitFor(() => rawEvents.find((event) => event.type === "response.created"));
      await waitFor(async () => (await assistantAudioEnergy()) > energyBeforeReply);
      await post("/test/noise-start");
      await waitFor(() => rawEvents.some(
        (event) => event.type === "response.done" && event.response?.status === "cancelled",
      ));
      // Playback stops: let the browser's jitter buffer drain before measuring.
      await new Promise((resolve) => setTimeout(resolve, 500));
      const energyWhileSilent = await assistantAudioEnergy();

      await post("/test/noise-end");
      const transcribed = await waitFor(() => rawEvents.find(
        (event) => event.type === "conversation.item.input_audio_transcription.completed",
      ));
      // The SDK refreshes the dismissed turn's item like any other transcribed user item.
      const retrieved = await waitFor(() => rawEvents.find(
        (event) => event.type === "conversation.item.retrieved" && event.item?.id === transcribed.item_id,
      ));
      const resumed = await waitFor(() => rawEvents.find(
        (event) => event.type === "response.created" && event.response.id !== first.response.id,
      ));
      // The rest of the reply is heard again on the media track: over a second of it here.
      await waitFor(async () => (await assistantAudioEnergy()) > energyWhileSilent + 0.05);
      await post("/test/finish-response");
      await waitFor(() => rawEvents.some(
        (event) => event.type === "response.done"
          && event.response.id === resumed.response.id
          && event.response.status === "completed",
      ));
      return {
        errors,
        serverErrors: rawEvents.filter((event) => event.type === "error"),
        transcript: transcribed.transcript,
        retrieved: retrieved.item.content.map((part) => [part.type, part.transcript]),
        responseRequests: (await (await fetch(`${http}/test/state`)).json()).responseRequests,
      };
    } finally {
      session.close();
      mic.getTracks().forEach((track) => track.stop());
    }
  }, { http: server.http });

  assert.equal(result.transcript, "Oh.");
  assert.deepEqual(result.retrieved, [["input_audio", "Oh."]]);
  // The noise is not answered.
  assert.equal(result.responseRequests, 0);
  assert.deepEqual(result.errors, []);
  assert.deepEqual(result.serverErrors, []);
});
