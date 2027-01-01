import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";
import test from "node:test";
import { ChatView } from "../ui/chat.js";
import { S2sRealtimeClient } from "../s2s-realtime-client.js";
import { SentAudioRecorder } from "../ws/user-audio-recorder.js";

test("sent audio recorder uses backend vad boundaries", async () => {
  const recorder = new SentAudioRecorder({
    sampleRate: 24000,
    preRollMs: 1000,
    maxBufferMs: 10000,
  });

  // 300 ms of recognizable PCM, delivered in the same 40 ms frames as the demo.
  const samples = new Int16Array(7200);
  for (let i = 0; i < samples.length; i++) samples[i] = i - 3600;
  for (let offset = 0; offset < samples.length; offset += 960) {
    recorder.append(samples.slice(offset, Math.min(offset + 960, samples.length)).buffer);
  }

  recorder.speechStarted({ itemId: "item_1", audioStartMs: 50 });
  const recording = recorder.speechStopped({ itemId: "item_1", audioEndMs: 250 });
  assert.ok(recording, "expected a recording");
  if (Math.abs(recording.durationMs - 200) > 0.001) {
    throw new Error(`unexpected duration: ${recording.durationMs}`);
  }
  if (recording.truncated) throw new Error("recording should include its full onset");

  const wav = new DataView(await recording.audio.arrayBuffer());
  const ascii = (offset, length) =>
    String.fromCharCode(...new Uint8Array(wav.buffer, offset, length));
  assert.equal(ascii(0, 4), "RIFF");
  assert.equal(ascii(8, 4), "WAVE");
  assert.equal(wav.getUint32(24, true), 24000);
  assert.equal(wav.getUint32(40, true), 9600);
  // 50 ms * 24 samples/ms = sample 1200.
  assert.equal(wav.getInt16(44, true), samples[1200]);
});

test("late VAD boundaries never replay audio sent after the utterance", async () => {
  const recorder = new SentAudioRecorder({ preRollMs: 80 });
  // Three 40 ms frames. Only the last two are still available when VAD catches up.
  for (const value of [100, 200, 300]) {
    recorder.append(new Int16Array(960).fill(value).buffer);
  }

  for (const audioEndMs of [20, 40]) {
    recorder.speechStarted({ itemId: "expired", audioStartMs: 0 });
    assert.equal(recorder.speechStopped({ itemId: "expired", audioEndMs }), null);
  }

  recorder.speechStarted({ itemId: "partial", audioStartMs: 20 });
  const recording = recorder.speechStopped({ itemId: "partial", audioEndMs: 80 });
  assert.ok(recording);
  assert.equal(recording.truncated, true);
  assert.equal(recording.durationMs, 40);
  const wav = new DataView(await recording.audio.arrayBuffer());
  assert.equal(wav.getInt16(44, true), 200);
});

test("reopened item replaces recording with accumulated audio", async () => {
  const recorder = new SentAudioRecorder({ sampleRate: 24000 });
  const frame = (value, samples) => new Int16Array(samples).fill(value).buffer;

  recorder.append(frame(100, 2400));
  recorder.speechStarted({ itemId: "item_same", audioStartMs: 0 });
  const first = recorder.speechStopped({ itemId: "item_same", audioEndMs: 100 });
  recorder.append(frame(200, 2400));
  recorder.speechStarted({ itemId: "item_same", audioStartMs: 100 });
  const reopened = recorder.speechStopped({ itemId: "item_same", audioEndMs: 200 });

  assert.equal(first.durationMs, 100);
  assert.equal(reopened.durationMs, 200);
  const wav = new DataView(await reopened.audio.arrayBuffer());
  assert.equal(wav.getInt16(44, true), 100);
  assert.equal(wav.getInt16(44 + 2400 * 2, true), 200);
});

test("websocket client emits audio only user turn", () => {
  const client = new S2sRealtimeClient({
    transport: "websocket",
    voice: "Aiden",
    instructions: "Be helpful.",
    directUrl: "ws://unused",
  });
  client._session = { sendAudio() {} };
  client._status = "connected";

  let recording = null;
  let playbackClears = 0;
  const turnEvents = [];
  client._playbackNode = { port: { postMessage(message) {
    if (message?.kind === "clear") playbackClears += 1;
  } } };
  client.addEventListener("user-audio", (event) => { recording = event.detail; });
  client.addEventListener("user-turn-started", (event) => {
    turnEvents.push(["started", event.detail.itemId]);
  });
  client.addEventListener("user-turn-stopped", (event) => {
    turnEvents.push(["stopped", event.detail.itemId]);
  });
  const frame = new Int16Array(960);
  frame.fill(123);
  for (let i = 0; i < 5; i++) client._onMicChunk(frame.buffer);
  client._onTransportEvent({
    type: "input_audio_buffer.speech_started",
    item_id: "item_audio_only",
    audio_start_ms: 40,
  });
  // The SDK emits audio_interrupted after dispatching the raw speech event.
  client._interruptPlayback();
  for (let i = 0; i < 3; i++) client._onMicChunk(frame.buffer);
  client._onTransportEvent({
    type: "input_audio_buffer.speech_stopped",
    item_id: "item_audio_only",
    audio_end_ms: 280,
  });

  assert.ok(recording, "user-audio event was not emitted");
  assert.equal(recording.itemId, "item_audio_only");
  assert.equal(playbackClears, 1);
  if (Math.abs(recording.durationMs - 240) > 0.001) {
    throw new Error(`unexpected emitted duration: ${recording.durationMs}`);
  }
  assert.equal(recording.audio.type, "audio/wav");
  const expectedTurns = [
    ["started", "item_audio_only"],
    ["stopped", "item_audio_only"],
  ];
  assert.deepEqual(turnEvents, expectedTurns);
});

test("voice bubble reaper reschedules shortened deadline", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"] });
  const bubble = {};
  const view = Object.create(ChatView.prototype);
  view._bubbleExpiry = new WeakMap();
  view._reaperHandle = 0;
  view._bubbleStack = {
    querySelector() { return bubble; },
  };
  let reapCount = 0;
  view._reapBubbles = () => {
    view._reaperHandle = 0;
    reapCount += 1;
  };

  // Reproduce the listening -> sending transition: the second, shorter deadline
  // must replace the already scheduled long fail-safe.
  view._bumpDismiss(bubble, 1000);
  t.mock.timers.tick(10);
  view._bumpDismiss(bubble, 40);
  t.mock.timers.tick(100);

  assert.equal(reapCount, 1);
});

test("assistant activity dismisses pending voice bubble", () => {
  const view = Object.create(ChatView.prototype);
  const bubble = {
    isConnected: true,
    classList: {
      contains(name) { return name === "voice"; },
    },
  };
  view._activeUserBubble = bubble;
  view._activeUserItemId = "item_voice";
  view._assistantDismissedUserItemId = "";
  view._bubbleExpiry = new WeakMap();
  view._reaperHandle = 0;
  view._bubbleStack = {
    querySelector() { return null; },
  };
  let dismissed = null;
  view._dismissBubble = (element) => { dismissed = element; };

  view.onAssistantActivity();
  assert.equal(dismissed, bubble);
  assert.equal(view._activeUserBubble, null);
  assert.equal(view._assistantDismissedUserItemId, "item_voice");
  view._scheduleBubbleReaper = () => {};
  let spawned = 0;
  view._spawnVoiceBubble = () => {
    spawned += 1;
    return bubble;
  };

  // RTC audio can become audible before the ordered data channel delivers the
  // speech_stopped event. The late stop must not recreate the dismissed bubble.

  view.onUserTurnStopped({ itemId: "item_voice" });

  assert.equal(spawned, 0);
  assert.equal(view._activeUserBubble, null);

  // A speculative continuation reusing an incomplete item clears the tombstone.
  view.onUserTurnStarted({ itemId: "item_voice" });
  assert.equal(spawned, 1);
  assert.equal(view._activeUserBubble, bubble);
});

test("mic capture reports and resamples to 24khz without changing pitch", () => {
  const messages = [];
  const processors = {};
  class AudioWorkletProcessor {
    constructor() {
      this.port = {
        onmessage: null,
        postMessage(message) { messages.push(message); },
      };
    }
  }
  const source = fs.readFileSync(new URL("../worklets/mic-capture.js", import.meta.url), "utf8");
  vm.runInNewContext(source, {
    AudioWorkletProcessor,
    sampleRate: 48000,
    registerProcessor(name, constructor) { processors[name] = constructor; },
  });

  const CaptureProcessor = processors["mic-capture"];
  assert.ok(CaptureProcessor, "mic-capture processor was not registered");
  const processor = new CaptureProcessor({
    processorOptions: {
      chunkMs: 40,
      targetRate: 24000,
      version: "audio-24k-v2",
    },
  });
  processor.port.onmessage({ data: { kind: "probe" } });

  const config = messages.find((message) => message?.kind === "capture-config");
  assert.ok(config, "capture worklet did not report its configuration");
  assert.equal(config.inputRate, 48000);
  assert.equal(config.outputRate, 24000);
  assert.equal(config.version, "audio-24k-v2");

  const input = new Float32Array(1920);
  for (let i = 0; i < input.length; i++) {
    input[i] = 0.5 * Math.sin(2 * Math.PI * 1000 * i / 48000);
  }
  processor.process([[input]]);

  const pcmBuffer = messages.find((message) => message?.byteLength === 1920);
  assert.ok(pcmBuffer, "expected one 40 ms PCM16 chunk at 24 kHz");
  const pcm = new Int16Array(pcmBuffer);
  let zeroCrossings = 0;
  for (let i = 1; i < pcm.length; i++) {
    if ((pcm[i - 1] < 0 && pcm[i] >= 0) || (pcm[i - 1] >= 0 && pcm[i] < 0)) {
      zeroCrossings += 1;
    }
  }
  if (zeroCrossings < 78 || zeroCrossings > 82) {
    throw new Error(`resampling changed the 1 kHz tone pitch: ${zeroCrossings} crossings`);
  }
});
