(() => {
  "use strict";

  const TARGET_SAMPLE_RATE = 24000;
  const MIC_BUFFER_SIZE = 4096;

  // DOM references
  const wsUrlInput = document.getElementById("wsUrl");
  const statusBadge = document.getElementById("statusBadge");
  const statusText = document.getElementById("statusText");
  const connectBtn = document.getElementById("connectBtn");
  const disconnectBtn = document.getElementById("disconnectBtn");
  const startMicBtn = document.getElementById("startMicBtn");
  const stopMicBtn = document.getElementById("stopMicBtn");
  const turnDetectionMode = document.getElementById("turnDetectionMode");
  const eagernessSelect = document.getElementById("eagerness");
  const sessionUpdateBtn = document.getElementById("sessionUpdateBtn");
  const micStatus = document.getElementById("micStatus");
  const userTranscriptEl = document.getElementById("userTranscript");
  const assistantResponseEl = document.getElementById("assistantResponse");
  const clearTranscriptBtn = document.getElementById("clearTranscriptBtn");
  const clearAssistantBtn = document.getElementById("clearAssistantBtn");
  const eventLogEl = document.getElementById("eventLog");
  const eventCountEl = document.getElementById("eventCount");
  const compactAudioLogEl = document.getElementById("compactAudioLog");
  const clearLogBtn = document.getElementById("clearLogBtn");

  // Client state
  let ws = null;
  let connectionState = "disconnected";
  let eventCount = 0;

  // Mic state
  let micStream = null;
  let micAudioCtx = null;
  let micSourceNode = null;
  let micProcessorNode = null;
  let micZeroGainNode = null;
  let micActive = false;

  // Playback state
  let playbackCtx = null;
  let nextPlaybackTime = 0;
  const activeSources = new Set();

  // Streaming assistant text state
  let currentAssistantEl = null;
  let currentAssistantBodyEl = null;
  let currentAssistantText = "";

  // Live user transcript elements keyed by item_id
  const pendingUserTranscripts = new Map();

  function setStatus(state, label) {
    connectionState = state;
    statusBadge.className = `badge badge-${state}`;
    statusText.textContent = label || state;

    const connected = state === "connected";
    const connecting = state === "connecting";

    connectBtn.disabled = connected || connecting;
    disconnectBtn.disabled = !connected && !connecting;
    startMicBtn.disabled = !connected || micActive;
    stopMicBtn.disabled = !micActive;
    sessionUpdateBtn.disabled = !connected;
    wsUrlInput.disabled = connected || connecting;
  }

  function updateMicUi(active) {
    micActive = active;
    micStatus.textContent = active ? "Mic: streaming 24kHz PCM16" : "Mic: off";
    micStatus.classList.toggle("active", active);
    startMicBtn.disabled = connectionState !== "connected" || active;
    stopMicBtn.disabled = !active;
  }

  function updateEagernessState() {
    eagernessSelect.disabled = turnDetectionMode.value !== "semantic_vad";
  }

  function timestamp() {
    const now = new Date();
    return now.toISOString().split("T")[1].replace("Z", "");
  }

  function sanitizeForLog(event) {
    if (!compactAudioLogEl.checked || !event || typeof event !== "object") {
      return event;
    }
    const type = event.type || "";
    const clone = { ...event };
    if (
      type === "input_audio_buffer.append" &&
      typeof clone.audio === "string"
    ) {
      clone.audio = `<base64 pcm16: ${clone.audio.length} chars>`;
    } else if (
      (type === "response.output_audio.delta" ||
        type === "response.audio.delta") &&
      typeof clone.delta === "string"
    ) {
      clone.delta = `<base64 pcm16: ${clone.delta.length} chars>`;
    } else if (
      (type === "response.output_audio.delta" ||
        type === "response.audio.delta") &&
      typeof clone.audio === "string"
    ) {
      clone.audio = `<base64 pcm16: ${clone.audio.length} chars>`;
    }
    return clone;
  }

  function logEvent(direction, type, payload) {
    eventCount += 1;
    eventCountEl.textContent = `${eventCount} event${eventCount === 1 ? "" : "s"}`;

    const entry = document.createElement("div");
    entry.className = `log-entry ${direction}`;

    const meta = document.createElement("div");
    meta.className = "log-meta";

    const tag = document.createElement("span");
    tag.className = "log-tag";
    tag.textContent =
      direction === "in"
        ? "RECV"
        : direction === "out"
          ? "SEND"
          : direction === "err"
            ? "ERROR"
            : "INFO";

    const time = document.createElement("span");
    time.textContent = timestamp();

    const typeEl = document.createElement("span");
    typeEl.className = "log-type";
    typeEl.textContent = type;

    meta.append(tag, time, typeEl);
    entry.appendChild(meta);

    if (payload !== undefined) {
      const pre = document.createElement("pre");
      pre.className = "log-body";
      if (typeof payload === "string") {
        pre.textContent = payload;
      } else {
        try {
          pre.textContent = JSON.stringify(sanitizeForLog(payload), null, 2);
        } catch {
          pre.textContent = String(payload);
        }
      }
      entry.appendChild(pre);
    }

    eventLogEl.appendChild(entry);
    // Keep DOM bounded during long voice sessions
    while (eventLogEl.childElementCount > 400) {
      eventLogEl.removeChild(eventLogEl.firstChild);
    }
    eventLogEl.scrollTop = eventLogEl.scrollHeight;
  }

  function removePlaceholder(container) {
    const placeholder = container.querySelector(".placeholder");
    if (placeholder) {
      placeholder.remove();
    }
  }

  function appendUserTranscriptDelta(itemId, delta) {
    if (!delta) return;
    const key = itemId || "__default__";
    removePlaceholder(userTranscriptEl);

    let entry = pendingUserTranscripts.get(key);
    if (!entry) {
      const p = document.createElement("div");
      p.className = "utterance user";
      const meta = document.createElement("span");
      meta.className = "utterance-meta";
      meta.textContent = `${timestamp()} · speaking`;
      const body = document.createElement("span");
      p.append(meta, body);
      userTranscriptEl.appendChild(p);
      entry = { el: p, meta, body, text: "" };
      pendingUserTranscripts.set(key, entry);
    }
    entry.text += delta;
    entry.body.textContent = entry.text;
    userTranscriptEl.scrollTop = userTranscriptEl.scrollHeight;
  }

  function appendUserTranscript(text, itemId) {
    const clean = (text || "").trim();
    const key = itemId || "__default__";
    const entry = pendingUserTranscripts.get(key);
    if (entry) {
      pendingUserTranscripts.delete(key);
      if (!clean) {
        entry.el.remove();
        return;
      }
      entry.meta.textContent = timestamp();
      entry.body.textContent = clean;
      userTranscriptEl.scrollTop = userTranscriptEl.scrollHeight;
      return;
    }
    if (!clean) return;
    removePlaceholder(userTranscriptEl);

    const p = document.createElement("div");
    p.className = "utterance user";
    const meta = document.createElement("span");
    meta.className = "utterance-meta";
    meta.textContent = timestamp();
    const body = document.createElement("span");
    body.textContent = clean;
    p.append(meta, body);

    userTranscriptEl.appendChild(p);
    userTranscriptEl.scrollTop = userTranscriptEl.scrollHeight;
  }

  function ensureAssistantTurn() {
    if (currentAssistantEl) return;
    removePlaceholder(assistantResponseEl);

    currentAssistantText = "";
    currentAssistantEl = document.createElement("div");
    currentAssistantEl.className = "utterance assistant";

    const meta = document.createElement("span");
    meta.className = "utterance-meta";
    meta.textContent = `${timestamp()} · streaming`;

    currentAssistantBodyEl = document.createElement("span");
    currentAssistantEl.append(meta, currentAssistantBodyEl);
    assistantResponseEl.appendChild(currentAssistantEl);
  }

  function appendAssistantDelta(delta) {
    if (!delta) return;
    ensureAssistantTurn();
    currentAssistantText += delta;
    currentAssistantBodyEl.textContent = currentAssistantText;
    assistantResponseEl.scrollTop = assistantResponseEl.scrollHeight;
  }

  function finishAssistantTurn(statusLabel) {
    if (!currentAssistantEl) return;
    const meta = currentAssistantEl.querySelector(".utterance-meta");
    if (meta) {
      meta.textContent = `${timestamp()} · ${statusLabel}`;
    }
    if (statusLabel === "interrupted") {
      currentAssistantEl.classList.add("interrupted");
    }
    currentAssistantEl = null;
    currentAssistantBodyEl = null;
    currentAssistantText = "";
  }

  // Audio helpers: PCM16 <-> Float32 & Base64
  function downsampleTo24k(input, inputSampleRate) {
    if (inputSampleRate === TARGET_SAMPLE_RATE) {
      return input;
    }
    const ratio = inputSampleRate / TARGET_SAMPLE_RATE;
    const outputLength = Math.max(1, Math.round(input.length / ratio));
    const output = new Float32Array(outputLength);
    for (let i = 0; i < outputLength; i += 1) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = input[idx] || 0;
      const s1 = input[Math.min(idx + 1, input.length - 1)] || s0;
      output[i] = s0 + (s1 - s0) * frac;
    }
    return output;
  }

  function float32ToPcm16Base64(float32Samples) {
    const buffer = new ArrayBuffer(float32Samples.length * 2);
    const view = new DataView(buffer);
    for (let i = 0; i < float32Samples.length; i += 1) {
      const sample = Math.max(-1, Math.min(1, float32Samples[i]));
      view.setInt16(i * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
    }
    const bytes = new Uint8Array(buffer);
    let binary = "";
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
    }
    return btoa(binary);
  }

  function base64Pcm16ToFloat32(base64) {
    const binary = atob(base64);
    const byteLength = binary.length;
    const bytes = new Uint8Array(byteLength);
    for (let i = 0; i < byteLength; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    const view = new DataView(bytes.buffer);
    const sampleCount = Math.floor(byteLength / 2);
    const float32 = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i += 1) {
      float32[i] = view.getInt16(i * 2, true) / 32768.0;
    }
    return float32;
  }

  // Web Audio playback queue
  function ensurePlaybackContext() {
    if (!playbackCtx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      playbackCtx = new AudioCtx({ sampleRate: TARGET_SAMPLE_RATE });
    }
    if (playbackCtx.state === "suspended") {
      playbackCtx.resume().catch((err) => {
        logEvent("err", "playback.resume_failed", err.message || String(err));
      });
    }
    return playbackCtx;
  }

  function enqueuePlayback(base64Audio) {
    if (!base64Audio) return;
    try {
      const ctx = ensurePlaybackContext();
      const samples = base64Pcm16ToFloat32(base64Audio);
      if (samples.length === 0) return;

      const audioBuffer = ctx.createBuffer(1, samples.length, TARGET_SAMPLE_RATE);
      audioBuffer.copyToChannel(samples, 0);

      const source = ctx.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(ctx.destination);

      const now = ctx.currentTime;
      if (nextPlaybackTime < now + 0.01) {
        nextPlaybackTime = now + 0.02;
      }
      source.start(nextPlaybackTime);
      nextPlaybackTime += audioBuffer.duration;

      activeSources.add(source);
      source.onended = () => {
        activeSources.delete(source);
      };
    } catch (err) {
      logEvent("err", "playback.decode_error", err.message || String(err));
    }
  }

  function clearPlayback(reason) {
    const count = activeSources.size;
    for (const source of activeSources) {
      try {
        source.stop();
        source.disconnect();
      } catch {
        // Ignore already-stopped source errors
      }
    }
    activeSources.clear();
    nextPlaybackTime = 0;
    if (count > 0 && reason) {
      logEvent("sys", "playback.cleared", { reason, stoppedSources: count });
    }
  }

  // Microphone capture
  async function startMic() {
    if (micActive) return;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      logEvent("err", "mic.not_connected", "Connect to the WebSocket before starting the mic.");
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      logEvent(
        "err",
        "mic.unsupported",
        "navigator.mediaDevices.getUserMedia is unavailable in this browser context (HTTPS or localhost required).",
      );
      return;
    }

    ensurePlaybackContext();

    try {
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch (err) {
      logEvent("err", "mic.permission_error", {
        name: err.name || "Error",
        message: err.message || String(err),
      });
      return;
    }

    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      micAudioCtx = new AudioCtx();
      await micAudioCtx.resume();

      micSourceNode = micAudioCtx.createMediaStreamSource(micStream);
      micProcessorNode = micAudioCtx.createScriptProcessor(MIC_BUFFER_SIZE, 1, 1);
      // Route through a muted gain node so ScriptProcessor fires without echoing mic audio
      micZeroGainNode = micAudioCtx.createGain();
      micZeroGainNode.gain.value = 0;

      micProcessorNode.onaudioprocess = (audioEvent) => {
        if (!micActive || !ws || ws.readyState !== WebSocket.OPEN) return;
        const inputData = audioEvent.inputBuffer.getChannelData(0);
        const downsampled = downsampleTo24k(inputData, micAudioCtx.sampleRate);
        const base64Audio = float32ToPcm16Base64(downsampled);
        const payload = {
          type: "input_audio_buffer.append",
          audio: base64Audio,
        };
        try {
          ws.send(JSON.stringify(payload));
        } catch (err) {
          logEvent("err", "ws.send_failed", err.message || String(err));
        }
      };

      micSourceNode.connect(micProcessorNode);
      micProcessorNode.connect(micZeroGainNode);
      micZeroGainNode.connect(micAudioCtx.destination);

      updateMicUi(true);
      logEvent("sys", "mic.started", {
        inputSampleRate: micAudioCtx.sampleRate,
        outputSampleRate: TARGET_SAMPLE_RATE,
        encoding: "pcm16_base64",
      });
    } catch (err) {
      stopMic();
      logEvent("err", "mic.init_error", {
        name: err.name || "Error",
        message: err.message || String(err),
      });
    }
  }

  function stopMic(quiet) {
    const wasActive = micActive || micStream || micAudioCtx;
    micActive = false;

    if (micProcessorNode) {
      micProcessorNode.onaudioprocess = null;
      try {
        micProcessorNode.disconnect();
      } catch {
        // Ignore
      }
      micProcessorNode = null;
    }
    if (micSourceNode) {
      try {
        micSourceNode.disconnect();
      } catch {
        // Ignore
      }
      micSourceNode = null;
    }
    if (micZeroGainNode) {
      try {
        micZeroGainNode.disconnect();
      } catch {
        // Ignore
      }
      micZeroGainNode = null;
    }
    if (micStream) {
      for (const track of micStream.getTracks()) {
        track.stop();
      }
      micStream = null;
    }
    if (micAudioCtx) {
      micAudioCtx.close().catch(() => {});
      micAudioCtx = null;
    }

    updateMicUi(false);
    if (wasActive && !quiet) {
      logEvent("sys", "mic.stopped");
    }
  }

  // Incoming Realtime event handling (GA + beta event names)
  function handleServerEvent(event) {
    const type = event && event.type ? event.type : "unknown";

    if (type === "error") {
      logEvent("err", type, event);
      return;
    }

    logEvent("in", type, event);

    switch (type) {
      case "session.created":
      case "session.updated":
        break;

      case "input_audio_buffer.speech_started":
        clearPlayback(type);
        finishAssistantTurn("interrupted");
        break;

      case "response.cancelled":
      case "response.canceled":
      case "audio_interrupted":
        clearPlayback(type);
        finishAssistantTurn("interrupted");
        break;

      case "conversation.item.input_audio_transcription.delta":
        appendUserTranscriptDelta(event.item_id, event.delta);
        break;

      case "conversation.item.input_audio_transcription.completed":
        appendUserTranscript(event.transcript, event.item_id);
        break;

      case "response.output_audio.delta":
      case "response.audio.delta":
        enqueuePlayback(event.delta || event.audio);
        break;

      case "response.output_audio_transcript.delta":
      case "response.audio_transcript.delta":
      case "response.output_text.delta":
      case "response.text.delta":
        appendAssistantDelta(event.delta || "");
        break;

      case "response.done": {
        const status =
          event.response && typeof event.response.status === "string"
            ? event.response.status
            : "done";
        finishAssistantTurn(status === "cancelled" ? "interrupted" : status);
        break;
      }

      default:
        break;
    }
  }

  // WebSocket lifecycle
  function sendEvent(payload) {
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      logEvent("err", "ws.not_open", "Cannot send event while WebSocket is not connected.");
      return false;
    }
    try {
      ws.send(JSON.stringify(payload));
      logEvent("out", payload.type || "client.event", payload);
      return true;
    } catch (err) {
      logEvent("err", "ws.send_failed", err.message || String(err));
      return false;
    }
  }

  function sendSessionUpdate() {
    const mode = turnDetectionMode.value;
    let turnDetection = null;
    if (mode === "semantic_vad") {
      turnDetection = {
        type: "semantic_vad",
        eagerness: eagernessSelect.value,
      };
    } else if (mode === "server_vad") {
      turnDetection = {
        type: "server_vad",
      };
    }
    sendEvent({
      type: "session.update",
      session: {
        type: "realtime",
        audio: {
          input: {
            format: { type: "audio/pcm", rate: TARGET_SAMPLE_RATE },
            turn_detection: turnDetection,
          },
          output: {
            format: { type: "audio/pcm", rate: TARGET_SAMPLE_RATE },
          },
        },
      },
    });
  }

  function connect() {
    const url = wsUrlInput.value.trim();
    if (!url) {
      logEvent("err", "ws.invalid_url", "Enter a valid ws:// or wss:// WebSocket URL.");
      return;
    }

    if (ws) {
      disconnect(true);
    }

    ensurePlaybackContext();
    setStatus("connecting", "Connecting…");
    logEvent("sys", "ws.connecting", { url });

    let socket;
    try {
      socket = new WebSocket(url);
    } catch (err) {
      setStatus("error", "Error");
      logEvent("err", "ws.construct_error", err.message || String(err));
      return;
    }

    ws = socket;

    socket.onopen = () => {
      if (ws !== socket) return;
      setStatus("connected", "Connected");
      logEvent("sys", "ws.connected", { url });
      // Declare 24 kHz PCM16 for both input and output (server defaults to 16 kHz when omitted).
      sendEvent({
        type: "session.update",
        session: {
          type: "realtime",
          audio: {
            input: {
              format: { type: "audio/pcm", rate: TARGET_SAMPLE_RATE },
            },
            output: {
              format: { type: "audio/pcm", rate: TARGET_SAMPLE_RATE },
            },
          },
        },
      });
    };

    socket.onmessage = (msgEvent) => {
      if (ws !== socket) return;
      try {
        const parsed = JSON.parse(msgEvent.data);
        handleServerEvent(parsed);
      } catch (err) {
        logEvent("err", "ws.parse_error", {
          error: err.message || String(err),
          raw: typeof msgEvent.data === "string" ? msgEvent.data.slice(0, 300) : "<binary>",
        });
      }
    };

    socket.onerror = () => {
      if (ws !== socket) return;
      setStatus("error", "Error");
      logEvent("err", "ws.error", "WebSocket encountered a connection or transport error.");
    };

    socket.onclose = (closeEvent) => {
      if (ws !== socket) return;
      ws = null;
      stopMic(true);
      clearPlayback("ws.closed");
      finishAssistantTurn("disconnected");
      setStatus("disconnected", "Disconnected");
      logEvent("sys", "ws.closed", {
        code: closeEvent.code,
        reason: closeEvent.reason || "(none)",
        wasClean: closeEvent.wasClean,
      });
    };
  }

  function disconnect(quiet) {
    stopMic(true);
    clearPlayback("disconnect");
    finishAssistantTurn("disconnected");

    const socket = ws;
    ws = null;
    if (socket) {
      socket.onopen = null;
      socket.onmessage = null;
      socket.onerror = null;
      socket.onclose = null;
      try {
        socket.close(1000, "Client disconnect");
      } catch {
        // Ignore close errors
      }
    }
    setStatus("disconnected", "Disconnected");
    if (!quiet) {
      logEvent("sys", "ws.disconnected_by_user");
    }
  }

  // Event listeners
  connectBtn.addEventListener("click", connect);
  disconnectBtn.addEventListener("click", () => disconnect(false));
  startMicBtn.addEventListener("click", startMic);
  stopMicBtn.addEventListener("click", () => stopMic(false));
  sessionUpdateBtn.addEventListener("click", sendSessionUpdate);
  turnDetectionMode.addEventListener("change", updateEagernessState);

  clearTranscriptBtn.addEventListener("click", () => {
    pendingUserTranscripts.clear();
    userTranscriptEl.innerHTML = '<p class="placeholder">Waiting for speech transcription…</p>';
  });

  clearAssistantBtn.addEventListener("click", () => {
    currentAssistantEl = null;
    currentAssistantBodyEl = null;
    currentAssistantText = "";
    assistantResponseEl.innerHTML = '<p class="placeholder">Waiting for assistant response…</p>';
  });

  clearLogBtn.addEventListener("click", () => {
    eventLogEl.innerHTML = "";
    eventCount = 0;
    eventCountEl.textContent = "0 events";
  });

  window.addEventListener("beforeunload", () => {
    disconnect(true);
  });

  updateEagernessState();
  setStatus("disconnected", "Disconnected");
})();
