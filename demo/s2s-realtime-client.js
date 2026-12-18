// @ts-check
/**
 * Demo adapter around the official OpenAI Agents SDK RealtimeSession.
 *
 * Protocol handling uses the SDK transports, with WebSocket interruption
 * accounting delegated to the browser renderer. Demo concerns include the HF queue grant,
 * browser audio graphs, user-audio replay, visualization, and UI events.
 *
 * @typedef {"websocket" | "webrtc"} TransportKind
 * @typedef {Object} NoiseGate
 * @property {boolean} enabled
 * @property {number} thresholdDb
 * @typedef {Object} ToolDef
 * @property {"function"} type
 * @property {string} name
 * @property {string} description
 * @property {object} parameters
 * @typedef {Object} SessionInfo
 * @property {string} sessionId
 * @property {string} connectUrl
 * @property {string} websocketUrl
 * @property {string} sessionToken
 * @property {number} pendingTimeoutS
 * @property {string} [tier]
 * @property {boolean} [limited]
 * @property {number} [heartbeatSec]
 * @property {number} [remainingSec]
 * @typedef {Object} ClientOptions
 * @property {TransportKind} transport
 * @property {string} [sessionUrl]
 * @property {string} [loadBalancerUrl]
 * @property {string} [directUrl]
 * @property {string} [capabilitiesUrl] Backend realtime URL for language discovery.
 * @property {string} [callsUrl]
 * @property {RTCIceServer[]} [iceServers]
 * @property {string} voice
 * @property {string} [language] ISO language code, or "auto".
 * @property {string} instructions
 * @property {string | null} [reasoningEffort] Null keeps the server's startup default.
 * @property {string} [startupGreeting]
 * @property {MediaStream} [micStream]
 * @property {() => Promise<MediaStream>} [acquireMic]
 * @property {AudioContext} [audioContext]
 * @property {ToolDef[]} [tools]
 * @property {NoiseGate} [noiseGate]
 * @property {string} [audioOutputId]
 * @property {number} [playbackBufferMs] WebSocket startup reserve; applies on the next connection.
 * @property {boolean} [localVad] Locally duck playback on speech candidates (default true).
 * @property {(call: {name: string, arguments: string, callId: string}) => Promise<{output: string, image?: string}>} [executeTool]
 */

import { readTurnLatency } from "./turn-latency.js";
import { extractResponseTranscript, trimTrailingSlash } from "./ws/codec.js";
import { OrbVisualiser, VIS_FFT_SIZE } from "./ws/orb-visualizer.js";
import { SentAudioRecorder } from "./ws/user-audio-recorder.js";
import { LocalVad } from "./ws/local-vad.js";
import { normalizeReasoningEffort } from "./ui/reasoning.js";

export const AUDIO_SAMPLE_RATE = 24_000;
export const AUDIO_WORKLET_VERSION = "language-fallback-20261208";
export const DEFAULT_PLAYBACK_BUFFER_MS = 0;
const MIC_CHUNK_MS = 40;
// Retrieves the client sends to learn what an interrupted reply left in history.
const HEARD_TEXT_EVENT_PREFIX = "heard_text_";
const ASSISTANT_ITEM_HISTORY = 64;
const ASSISTANT_REPLIES_CHECKED = 2;
const CAPTURE_CONFIG_TIMEOUT_MS = 2_000;
const SPEAKING_OPEN_DB = -50;
const SPEAKING_HANG_MS = 250;
/** @type {Record<string, string>} */
const LANGUAGE_NAMES = {
  zh: "Chinese", en: "English", ja: "Japanese", ko: "Korean", de: "German",
  fr: "French", ru: "Russian", pt: "Portuguese", es: "Spanish", it: "Italian",
};

/** @param {unknown} value */
export function normalizePlaybackBufferMs(value) {
  const ms = typeof value === "string" && value.trim() !== "" ? Number(value) : value;
  return typeof ms === "number" && Number.isFinite(ms) && ms >= 0
    ? ms : DEFAULT_PLAYBACK_BUFFER_MS;
}

/** @param {string} name @param {URL} base */
export function versionedAudioWorkletUrl(name, base) {
  const url = new URL(name, base);
  url.searchParams.set("v", AUDIO_WORKLET_VERSION);
  return url.href;
}

/** @param {string} message @param {string} code @param {object} [extra] */
function codedError(message, code, extra) {
  const error = /** @type {Error & {code?: string}} */ (new Error(message));
  error.code = code;
  if (extra) Object.assign(error, extra);
  return error;
}

/** Turn browser WebSocket events and SDK error envelopes into useful errors.
 *  @param {unknown} value @returns {Error} */
function connectionError(value) {
  if (value instanceof Error) return value;
  const nested = /** @type {any} */ (value)?.error;
  if (nested instanceof Error) return nested;
  if (typeof nested?.message === "string" && nested.message) return new Error(nested.message);
  if (typeof /** @type {any} */ (value)?.message === "string" && /** @type {any} */ (value).message) {
    return new Error(/** @type {any} */ (value).message);
  }
  if (typeof Event !== "undefined" && value instanceof Event) {
    return new Error("Realtime WebSocket handshake failed");
  }
  const text = String(value);
  return new Error(text === "[object Object]" ? "Realtime connection failed" : text);
}

function sdk() {
  const value = globalThis.OpenAIAgentsRealtime;
  if (!value) throw new Error("OpenAI Agents SDK bundle is not loaded");
  return value;
}

export class S2sRealtimeClient extends EventTarget {
  /** @param {ClientOptions} options */
  constructor(options) {
    super();
    this.options = options;
    this._tools = options.tools ?? [];
    /** @type {({code: string}[] | null | undefined)[]} */
    this._selectableLanguages = [];
    /** @type {string | null} */
    this._reportedLanguage = null;
    this._sttDetectsLanguage = false;
    this._directUrl = options.directUrl ?? "";
    this._sessionUrl = options.sessionUrl
      ? options.sessionUrl
      : options.loadBalancerUrl
        ? `${trimTrailingSlash(options.loadBalancerUrl)}/session`
        : "";
    this._acquireMic = options.acquireMic ?? null;
    this._noiseGate = options.noiseGate ?? { enabled: false, thresholdDb: -45 };
    this._status = "idle";
    this._closed = false;
    this._closing = false;
    this._muted = false;
    this._session = null;
    this._transport = null;
    this._agent = null;
    this._queueId = "";
    this._queueWake = null;
    this._queueTimer = 0;
    this._joinResolve = null;
    this._joinReject = null;
    this._joinTimer = 0;
    this._ctx = null;
    this._micSrc = null;
    this._captureNode = null;
    this._playbackNode = null;
    this._outputGain = null;
    this._localVad = null;
    this._localSpeech = false;
    this._playbackThreshold = Math.ceil(AUDIO_SAMPLE_RATE * normalizePlaybackBufferMs(options.playbackBufferMs) / 1000);
    this._resetPlaybackBuffer();
    this._playbackItems = new Map();
    this._playbackInterruptions = new Map();
    this._playbackClearId = 0;
    this._micAnalyser = null;
    this._outAnalyser = null;
    this._remoteSrc = null;
    this._audioElement = null;
    this._visualiser = null;
    this._levelTimer = 0;
    this._levelBuf = new Uint8Array(VIS_FFT_SIZE);
    this._lastAudibleAt = 0;
    this._aiSpeaking = false;
    this._activeResponseId = "";
    this._responseRequested = false;
    this._audibleResponses = new Set();
    this._asstTranscriptByResp = new Map();
    this._asstFullByResp = new Map();
    // Assistant transcript items, kept after their response ends so an
    // interrupted reply can be shown as the text the server kept.
    /** @type {Map<string, { responseId: string, text: string }>} */
    this._asstItems = new Map();
    // Input transcription deltas are append-only and may overlap across turns.
    // Keep each unresolved prefix until its authoritative completion arrives.
    this._userTranscriptByItem = new Map();
    this._userSnapshotByItem = new Map();
    this._currentUserItemId = "";
    this._userAudioRecorder = new SentAudioRecorder({ sampleRate: AUDIO_SAMPLE_RATE });
    this._debug = (() => {
      try { return localStorage.getItem("s2s.debug") === "1"; } catch { return false; }
    })();
  }

  get status() { return this._status; }

  /** @param {string} status */
  _setStatus(status) {
    if (this._status === status) return;
    this._status = status;
    if (status === "error") this._setLocalSpeech(false);
    this.dispatchEvent(new CustomEvent("status", { detail: { status } }));
  }

  async connect() {
    if (this._session) throw new Error("Already connected");
    let url;
    if (this.options.transport === "websocket") {
      if (this._directUrl) {
        url = this._directUrl;
        this._setStatus("connecting");
      } else {
        if (!this._sessionUrl) throw new Error("No session endpoint or direct URL configured");
        this._setStatus("creating-session");
        const { grant, waited } = await this._createSessionOrQueue();
        if (this._closed) throw codedError("connect aborted", "aborted");
        if (waited) await this._awaitJoin(grant);
        if (this._closed) throw codedError("connect aborted", "aborted");
        this.dispatchEvent(new CustomEvent("session", { detail: { info: grant } }));
        url = grant.connectUrl;
        this._setStatus("connecting");
      }
    } else {
      url = new URL(this.options.callsUrl || "api/calls", globalThis.location?.href).href;
      this._setStatus("connecting");
    }

    if (!this.options.micStream && this._acquireMic) {
      this.options.micStream = await this._acquireMic();
    }
    if (this._closed) throw codedError("connect aborted", "aborted");
    if (!this.options.micStream?.getAudioTracks()[0]) throw new Error("No microphone track available");

    await this._loadLanguageCapabilities(url);
    if (this._closed) throw codedError("connect aborted", "aborted");
    await this._setupAudio();
    const { OpenAIRealtimeWebRTC, OpenAIRealtimeWebSocket, RealtimeSession } = sdk();
    if (this.options.transport === "websocket") {
      // The SDK clock starts at receipt and forgets the item on audio.done.
      // Our browser queue owns the actual playout position instead.
      this._transport = new class extends OpenAIRealtimeWebSocket {
        interrupt(cancelOngoingResponse = true) {
          if (cancelOngoingResponse) this._cancelResponse();
          this.emit("audio_interrupted");
        }
      }({
        useInsecureApiKey: true,
        // The stock browser transport advertises OpenAI's WebSocket
        // subprotocols. The HF realtime endpoint accepts the same GA events but
        // does not negotiate a Sec-WebSocket-Protocol response, which browsers
        // reject. Use the SDK's supported socket factory hook to open the same
        // connection without an OpenAI-specific subprotocol (the signed session
        // token is already carried by the connect URL).
        createWebSocket: async ({ url: socketUrl }) => new globalThis.WebSocket(socketUrl),
      });
    } else {
      // Keep startup noise from racing the initial config and greeting. The
      // prior demo client held this same gate until its data channel was ready.
      this.options.micStream.getAudioTracks()[0].enabled = false;
      this._audioElement = new Audio();
      this._audioElement.autoplay = true;
      this._transport = new OpenAIRealtimeWebRTC({
        mediaStream: this.options.micStream,
        audioElement: this._audioElement,
        useInsecureApiKey: true,
        changePeerConnection: (pc) => {
          if (this.options.iceServers?.length) {
            pc.setConfiguration({ ...pc.getConfiguration(), iceServers: this.options.iceServers });
          }
          return pc;
        },
      });
    }

    this._agent = this._buildAgent();
    this._session = new RealtimeSession(this._agent, {
      transport: this._transport,
      model: "s2s-local",
      config: this._sessionConfig(),
      tracingDisabled: true,
    });
    this._transport.on("*", (event) => this._onTransportEvent(event));
    this._transport.on("connection_change", (state) => {
      if (state === "disconnected" && !this._closing && this._status !== "error") {
        this._setStatus("error");
        if (this.options.transport === "websocket") this._clearPlayback();
        this.dispatchEvent(new CustomEvent("error", {
          detail: { error: new Error("Realtime transport disconnected") },
        }));
      }
    });
    this._session.on("audio", (event) => this._onAudio(event));
    this._session.on("audio_interrupted", () => {
      if (this.options.transport === "websocket") this._interruptPlayback();
      else this._clearPlayback();
    });

    const initialEffort = this.options.reasoningEffort;
    try {
      await this._session.connect({ apiKey: "s2s-local", url });
    } catch (error) {
      throw connectionError(error);
    }
    if (this.options.reasoningEffort !== initialEffort) this.setReasoningEffort(this.options.reasoningEffort);
    // Send the hint before the first mic frames, even if discovery could
    // not confirm it for the SDK's initial config.
    this._sendLanguageUpdate(this.options.language || "auto");
    if (this.options.transport === "webrtc") this._attachRtcOutput();
    const greeting = this.options.startupGreeting?.trim();
    if (greeting) {
      this._responseRequested = true;
      this._session.sendMessage(greeting);
    }
    this.setMuted(this._muted);
    this._setStatus("connected");
    // Model loading never delays connecting, greeting, or microphone streaming.
    if (this.options.localVad !== false && this._ctx) {
      this._localVad = new LocalVad({
        audioContext: this._ctx,
        stream: this.options.micStream,
        isEnabled: () => !this._closed && !this._muted && this._status !== "error",
        onChange: (active) => this._setLocalSpeech(active),
      });
      void this._localVad.start();
    }
  }

  async _loadLanguageCapabilities(connectUrl) {
    this._autoLanguageSupported = false;
    this._sttDetectsLanguage = false;
    this._selectableLanguages = [];
    try {
      const url = new URL(this.options.capabilitiesUrl || connectUrl, globalThis.location?.href);
      url.protocol = url.protocol === "wss:" ? "https:" : url.protocol === "ws:" ? "http:" : url.protocol;
      url.pathname = url.pathname.replace(/\/v1\/realtime(?:\/calls)?\/?$/, "/v1/realtime/capabilities");
      // A same-origin WebRTC proxy cannot provide the backend capability URL.
      if (!url.pathname.endsWith("/v1/realtime/capabilities")) return;
      const response = await fetch(url, { signal: AbortSignal.timeout(2000) });
      if (!response.ok) return;
      const data = await response.json();
      if (!Array.isArray(data.pipelines) || data.pipelines.length === 0) return;
      this._autoLanguageSupported = data.pipelines.every(pipeline => pipeline.conversation?.session_auto_supported === true);
      this._selectableLanguages = data.pipelines.map(pipeline => pipeline.conversation?.selectable_languages);
      // Accepting "auto" only resets a session to the backend's default. Whether the STT
      // model then detects the language is a separate, declared capability.
      this._sttDetectsLanguage = data.pipelines.every(pipeline => pipeline.stt?.supports_auto === true);
    } catch {
      // Older servers or cross-origin deployments may lack readable capabilities.
    } finally {
      this.dispatchEvent(new CustomEvent("language-capabilities", {
        detail: { autoSupported: this._autoLanguageSupported },
      }));
    }
  }

  _languageHint(language, allowUnknown = false) {
    const auto = this._autoLanguageSupported ? "auto" : undefined;
    if (language === "auto") return auto;
    // The server can route the connection to any pipeline in the pool.
    const pipelines = this._selectableLanguages;
    const known = pipelines.length > 0 && pipelines.every(Array.isArray);
    const accepts = pipelines.map(languages => Array.isArray(languages)
      && languages.some(choice => choice?.code === language));
    // A separate hint can fail harmlessly, so skip it only when every pipeline rejects it.
    if (allowUnknown) return known && !accepts.some(Boolean) ? auto : language;
    if (known && accepts.every(Boolean)) return language;
    if (pipelines.some((languages, index) => Array.isArray(languages) && !accepts[index])) return auto;
  }

  _languageConfig(language) {
    const hint = this._languageHint(language);
    return hint ? { language: hint } : {};
  }

  _sessionConfig() {
    return {
      outputModalities: ["audio"],
      providerData: {
        extensions: ["speech_to_speech.input_audio_transcription.snapshot", "speech_to_speech.reasoning.delta"],
        ...(normalizeReasoningEffort(this.options.reasoningEffort) === null ? {} : {
          reasoning: { effort: this.options.reasoningEffort },
        }),
      },
      audio: {
        input: {
          format: { type: "audio/pcm", rate: AUDIO_SAMPLE_RATE },
          transcription: {
            model: "whisper-1",
            ...this._languageConfig(this.options.language || "auto"),
          },
          turnDetection: { type: "server_vad", interruptResponse: true },
          noiseReduction: null,
        },
        output: {
          format: { type: "audio/pcm", rate: AUDIO_SAMPLE_RATE },
          speed: 1,
        },
      },
    };
  }

  _buildAgent() {
    const { RealtimeAgent, tool } = sdk();
    const tools = this._tools.map((definition) => tool({
      name: definition.name,
      description: definition.description,
      parameters: definition.parameters,
      strict: false,
      execute: async (args, _context, details) => {
        const callId = details?.toolCall?.callId || "";
        const argumentsJson = JSON.stringify(args ?? {});
        if (!this.options.executeTool) throw new Error(`No executor for ${definition.name}`);
        const result = await this.options.executeTool({
          name: definition.name,
          arguments: argumentsJson,
          callId,
        });
        if (result.image) this._session?.addImage(result.image, { triggerResponse: false });
        return result.output;
      },
    }));
    return new RealtimeAgent({
      name: "speech-to-speech-demo",
      instructions: this.options.language && LANGUAGE_NAMES[this.options.language]
        ? `${this.options.instructions}\nRespond in ${LANGUAGE_NAMES[this.options.language]}.`
        : this.options.instructions,
      voice: this.options.voice,
      tools,
    });
  }

  async _setupAudio() {
    const ctx = this.options.audioContext ?? new AudioContext({ latencyHint: "interactive" });
    this._ctx = ctx;
    this._outputGain = ctx.createGain();
    this._outputGain.connect(ctx.destination);
    if (ctx.state === "suspended") await ctx.resume().catch(() => {});
    const micSrc = ctx.createMediaStreamSource(this.options.micStream);
    this._micSrc = micSrc;
    const micAnalyser = ctx.createAnalyser();
    micAnalyser.fftSize = VIS_FFT_SIZE;
    micAnalyser.smoothingTimeConstant = 0;
    micSrc.connect(micAnalyser);
    this._micAnalyser = micAnalyser;

    if (this.options.transport === "websocket") {
      const base = new URL("./worklets/", import.meta.url);
      await ctx.audioWorklet.addModule(versionedAudioWorkletUrl("mic-capture.js", base));
      await ctx.audioWorklet.addModule(versionedAudioWorkletUrl("audio-playback.js", base));
      const capture = new AudioWorkletNode(ctx, "mic-capture", {
        numberOfInputs: 1,
        numberOfOutputs: 0,
        processorOptions: {
          chunkMs: MIC_CHUNK_MS,
          targetRate: AUDIO_SAMPLE_RATE,
          version: AUDIO_WORKLET_VERSION,
        },
      });
      const captureConfigured = new Promise((resolve, reject) => {
        const timeout = window.setTimeout(() => {
          reject(new Error(
            "The microphone audio processor did not report its sample rate. "
            + "Close every tab for this demo, reopen it, and try again.",
          ));
        }, CAPTURE_CONFIG_TIMEOUT_MS);
        capture.port.onmessage = (event) => {
          if (event.data instanceof ArrayBuffer) {
            this._onMicChunk(event.data);
          } else if (event.data?.kind === "level") {
            this.dispatchEvent(new CustomEvent("input-level", { detail: { rms: event.data.rms } }));
          } else if (event.data?.kind === "capture-config") {
            window.clearTimeout(timeout);
            const inputRate = Number(event.data.inputRate);
            const outputRate = Number(event.data.outputRate);
            const version = String(event.data.version || "unknown");
            console.info(
              `[audio] capture worklet ${version}: ${inputRate} Hz -> ${outputRate} Hz`,
            );
            if (outputRate !== AUDIO_SAMPLE_RATE || version !== AUDIO_WORKLET_VERSION) {
              reject(new Error(
                `Microphone sample-rate mismatch: processor ${version} outputs ${outputRate} Hz; `
                + `the client expects ${AUDIO_SAMPLE_RATE} Hz.`,
              ));
              return;
            }
            resolve(undefined);
          }
        };
      });
      capture.port.postMessage({ kind: "probe" });
      capture.port.postMessage({ kind: "gate", ...this._noiseGate });
      micSrc.connect(capture);
      this._captureNode = capture;
      await captureConfigured;

      const playback = new AudioWorkletNode(ctx, "audio-playback", {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [1],
      });
      playback.port.onmessage = (event) => this._onPlaybackMessage(event.data);
      playback.port.postMessage({ kind: "config", inputRate: AUDIO_SAMPLE_RATE });
      const output = ctx.createAnalyser();
      output.fftSize = VIS_FFT_SIZE;
      output.smoothingTimeConstant = 0.3;
      playback.connect(output);
      output.connect(this._outputGain);
      this._playbackNode = playback;
      this._outAnalyser = output;
      this._visualiser = new OrbVisualiser(micAnalyser, output, () => this._aiSpeaking);
      this._visualiser.start();
    }
    await this.setAudioOutputDevice(this.options.audioOutputId || "");
  }

  _attachRtcOutput() {
    if (this._remoteSrc) return;
    const stream = this._audioElement?.srcObject;
    if (!(stream instanceof MediaStream) || !this._ctx || !this._micAnalyser) {
      this._audioElement?.addEventListener("loadedmetadata", () => this._attachRtcOutput(), { once: true });
      return;
    }
    this._audioElement.muted = true;
    const source = this._ctx.createMediaStreamSource(stream);
    const output = this._ctx.createAnalyser();
    output.fftSize = VIS_FFT_SIZE;
    output.smoothingTimeConstant = 0.3;
    source.connect(output);
    output.connect(this._outputGain);
    this._remoteSrc = source;
    this._outAnalyser = output;
    this._visualiser = new OrbVisualiser(this._micAnalyser, output, () => this._aiSpeaking);
    this._visualiser.start();
    this._levelTimer = window.setInterval(() => this._pollRtcLevels(), 50);
  }

  _pollRtcLevels() {
    const input = this._rms(this._micAnalyser);
    this.dispatchEvent(new CustomEvent("input-level", { detail: { rms: input } }));
    const output = this._rms(this._outAnalyser);
    const now = performance.now();
    if (output > Math.pow(10, SPEAKING_OPEN_DB / 20)) {
      this._lastAudibleAt = now;
      if (this._activeResponseId) this._audibleResponses.add(this._activeResponseId);
      this._aiSpeaking = true;
      this._markAudible();
    } else if (this._aiSpeaking && now - this._lastAudibleAt > SPEAKING_HANG_MS) {
      this._aiSpeaking = false;
    }
  }

  /** @param {AnalyserNode | null} analyser */
  _rms(analyser) {
    if (!analyser) return 0;
    analyser.getByteTimeDomainData(this._levelBuf);
    let sum = 0;
    for (const value of this._levelBuf) {
      const sample = (value - 128) / 128;
      sum += sample * sample;
    }
    return Math.sqrt(sum / this._levelBuf.length);
  }

  /** @param {{data: ArrayBuffer, responseId?: string}} event */
  _onAudio(event) {
    if (this.options.transport !== "websocket" || !this._playbackNode || this._closed || this._status === "error") return;
    // The SDK emits response.created before audio. Only that response may
    // enqueue samples; interruption/completion revoke this permission.
    if (!this._playbackResponseId || event.responseId !== this._playbackResponseId || !event.data.byteLength) return;
    const view = new DataView(event.data);
    const samples = new Float32Array(event.data.byteLength / 2);
    for (let i = 0; i < samples.length; i += 1) {
      const sample = view.getInt16(i * 2, true);
      samples[i] = sample < 0 ? sample / 0x8000 : sample / 0x7fff;
    }
    const key = this._playbackAudioKey;
    const item = this._playbackItems.get(key);
    if (item) item.samples += samples.length;
    this._enqueuePlayback(samples, key);
  }

  /** @param {Float32Array} samples @param {string} key */
  _enqueuePlayback(samples, key) {
    this._pendingPlayback.push({ samples, key });
    this._pendingPlaybackSamples += samples.length;
    if (this._playbackStarted || this._pendingPlaybackSamples >= this._playbackThreshold) this._releasePlayback();
  }

  _releasePlayback() {
    if (!this._pendingPlayback.length) return;
    for (const { samples, key } of this._pendingPlayback) {
      this._playbackNode.port.postMessage({ kind: "audio", samples, key }, [samples.buffer]);
    }
    this._pendingPlayback = [];
    this._pendingPlaybackSamples = 0;
    this._playbackStarted = true;
    this._audibleResponses.add(this._playbackResponseId);
    this._aiSpeaking = true;
    this._markAudible();
  }

  /** Reset only the startup gate, leaving already released audio to drain.
   * @param {string} [responseId] */
  _resetPlaybackBuffer(responseId = "") {
    this._playbackResponseId = responseId;
    this._playbackAudioKey = "";
    /** @type {{samples: Float32Array, key: string}[]} */
    this._pendingPlayback = [];
    this._pendingPlaybackSamples = 0;
    this._playbackStarted = false;
  }

  /** @param {string} responseId @param {string} status */
  _finishPlayback(responseId, status) {
    if (!responseId || responseId !== this._playbackResponseId) return;
    if (status === "completed" || status === "incomplete") {
      this._releasePlayback();
    }
    // A terminal status discards only this response's startup reserve.
    // Released audio may share the worklet queue with an earlier response;
    // only an actual interruption should clear that queue and truncate items.
    this._resetPlaybackBuffer();
  }

  _interruptPlayback() {
    if (this.options.transport !== "websocket") return;
    const clearId = ++this._playbackClearId;
    this._playbackInterruptions.set(clearId, this._playbackItems);
    this._playbackItems = new Map();
    this._resetPlaybackBuffer();
    // The acknowledgement includes samples rendered while the main thread
    // was busy, and captures the position exactly when the queue is cleared.
    this._playbackNode?.port.postMessage({ kind: "clear", clearId });
    this._aiSpeaking = false;
  }

  _onPlaybackMessage(message) {
    if (message?.kind !== "cleared") return;
    const items = this._playbackInterruptions.get(message.clearId);
    this._playbackInterruptions.delete(message.clearId);
    if (!items || this._closed || this._status === "error") return;
    const played = new Map(message.played);
    for (const [key, item] of items) {
      const samples = Math.min(item.samples, played.get(key) ?? 0);
      if (samples >= item.samples) continue;
      this._transport?.sendEvent({
        type: "conversation.item.truncate",
        item_id: item.itemId,
        content_index: item.contentIndex,
        audio_end_ms: Math.max(0, Math.floor(samples / AUDIO_SAMPLE_RATE * 1000)),
      });
      this._requestHeardText(item.itemId);
    }
  }

  /** Ask the server for an assistant item; its answer carries the heard text.
   * @param {string} itemId */
  _requestHeardText(itemId) {
    if (!itemId) return;
    this._transport?.sendEvent({
      type: "conversation.item.retrieve",
      event_id: `${HEARD_TEXT_EVENT_PREFIX}${itemId}`,
      item_id: itemId,
    });
  }

  /** WebRTC playback is cut by the server, which never says which items it
   * cut, so check the items of the last two replies after each barge-in: a
   * reply spoken before a tool call can still be playing during its follow-up. */
  _requestLatestHeardText() {
    const items = [...this._asstItems];
    const responses = [...new Set(items.map(([, item]) => item.responseId))].slice(-ASSISTANT_REPLIES_CHECKED);
    for (const [itemId, item] of items) {
      if (responses.includes(item.responseId)) this._requestHeardText(itemId);
    }
  }

  /** @param {unknown} itemId @param {string} responseId @param {string} [text] */
  _rememberAssistantItem(itemId, responseId, text) {
    if (typeof itemId !== "string" || !itemId) return;
    const item = this._asstItems.get(itemId);
    if (item) {
      if (text !== undefined) item.text = text;
      return;
    }
    this._asstItems.set(itemId, { responseId, text: text ?? "" });
    while (this._asstItems.size > ASSISTANT_ITEM_HISTORY) {
      this._asstItems.delete(this._asstItems.keys().next().value);
    }
  }

  /** Report a reply as the text the server kept for one of its items.
   * @param {string} itemId @param {string} text */
  _onHeardText(itemId, text) {
    const item = this._asstItems.get(itemId);
    if (!item || item.text.split(/\s+/).join(" ") === text.split(/\s+/).join(" ")) return;
    item.text = text;
    const reply = [...this._asstItems.values()]
      .filter((entry) => entry.responseId === item.responseId && entry.text)
      .map((entry) => entry.text)
      .join(" ");
    this.dispatchEvent(new CustomEvent("assistant-heard", { detail: { responseId: item.responseId, text: reply } }));
  }

  _clearPlayback() {
    this._playbackInterruptions.clear();
    this._playbackItems.clear();
    this._resetPlaybackBuffer();
    this._playbackNode?.port.postMessage({ kind: "clear" });
    this._aiSpeaking = false;
  }

  /** @param {ArrayBuffer} buffer */
  _onMicChunk(buffer) {
    if (!this._session || this._muted || this._status === "connecting") return;
    this._session.sendAudio(buffer);
    this._userAudioRecorder.append(buffer);
  }

  /** @param {any} event */
  _onTransportEvent(event) {
    if (this.options.transport === "websocket" && (this._closed || this._status === "error")) return;
    const type = event?.type;
    if (typeof type !== "string") return;
    if (this._debug) console.debug(`[${this.options.transport}]`, event);
    switch (type) {
      case "speech_to_speech.reasoning.delta":
        if (typeof event.response_id === "string" && typeof event.delta === "string"
            && (event.kind === "reasoning" || event.kind === "summary")) {
          this.dispatchEvent(new CustomEvent("reasoning-text", { detail: {
            responseId: event.response_id, delta: event.delta, kind: event.kind,
          } }));
        }
        break;
      case "session.updated": {
        this.dispatchEvent(new CustomEvent("reasoning-updated", { detail: { reasoning: event.session?.reasoning } }));
        // The server may have replaced a language its STT model does not cover with "auto".
        const effective = event.session?.audio?.input?.transcription?.language;
        if (typeof effective === "string") this._reportLanguage(this.options.language || "auto", effective);
        break;
      }
      case "speech_to_speech.output_audio.visemes": {
        this.dispatchEvent(new CustomEvent("visemes", { detail: event }));
        break;
      }
      case "response.output_audio.delta": {
        if (this.options.transport !== "websocket" || event.response_id !== this._playbackResponseId) break;
        const key = JSON.stringify([event.item_id, event.content_index]);
        this._playbackAudioKey = key;
        if (!this._playbackItems.has(key)) {
          this._playbackItems.set(key, {
            itemId: event.item_id, contentIndex: event.content_index, samples: 0,
          });
        }
        break;
      }
      case "input_audio_buffer.speech_started": {
        // WebSocket calls interrupt() after dispatching this raw event.
        if (this.options.transport !== "websocket") {
          this._clearPlayback();
          this._requestLatestHeardText();
        }
        const itemId = typeof event.item_id === "string" ? event.item_id : "";
        this._currentUserItemId = itemId;
        if (this.options.transport === "websocket") {
          this._userAudioRecorder.speechStarted({
            itemId,
            audioStartMs: Number(event.audio_start_ms),
          });
        }
        this.dispatchEvent(new CustomEvent("user-turn-started", { detail: { itemId } }));
        this._setStatus("user-speaking");
        break;
      }
      case "input_audio_buffer.speech_stopped": {
        const itemId = typeof event.item_id === "string" ? event.item_id : "";
        if (this.options.transport === "websocket") {
          const recording = this._userAudioRecorder.speechStopped({
            itemId,
            audioEndMs: Number(event.audio_end_ms),
          });
          if (recording) this.dispatchEvent(new CustomEvent("user-audio", { detail: recording }));
        }
        this.dispatchEvent(new CustomEvent("user-turn-stopped", { detail: { itemId } }));
        if (this._status === "user-speaking") this._setStatus("processing");
        break;
      }
      case "response.created":
        this._responseRequested = false;
        this._activeResponseId = event.response?.id ?? "";
        if (this.options.transport === "websocket") this._resetPlaybackBuffer(this._activeResponseId);
        if (this._status === "connected" || this._status === "user-speaking") this._setStatus("processing");
        break;
      case "response.content_part.added":
        if (event.part?.type === "audio" || event.part?.type === "output_audio") this._markAudible();
        break;
      case "speech_to_speech.input_audio_transcription.snapshot": {
        const transcript = typeof event.transcript === "string" ? event.transcript : "";
        if (transcript) {
          const itemId = typeof event.item_id === "string" ? event.item_id : "";
          this._userSnapshotByItem.set(itemId, transcript);
          this.dispatchEvent(new CustomEvent("transcript", { detail: {
            role: "user", text: transcript, partial: true, itemId,
          } }));
        }
        break;
      }
      case "conversation.item.input_audio_transcription.delta": {
        const delta = typeof event.delta === "string" ? event.delta : "";
        if (delta) {
          const itemId = typeof event.item_id === "string" ? event.item_id : "";
          const text = (this._userTranscriptByItem.get(itemId) || "") + delta;
          this._userTranscriptByItem.set(itemId, text);
          const snapshot = this._userSnapshotByItem.get(itemId);
          const displayText = snapshot || text;
          this.dispatchEvent(new CustomEvent("transcript", { detail: {
            role: "user", text: displayText, partial: true, itemId,
          } }));
        }
        break;
      }
      case "conversation.item.input_audio_transcription.completed": {
        const text = typeof event.transcript === "string" ? event.transcript : "";
        const itemId = typeof event.item_id === "string" ? event.item_id : "";
        const hadPartial = Boolean(
          this._userTranscriptByItem.get(itemId) || this._userSnapshotByItem.get(itemId)
        );
        this._userTranscriptByItem.delete(itemId);
        this._userSnapshotByItem.delete(itemId);
        const isCurrentUserItem = this._currentUserItemId
          ? Boolean(itemId) && itemId === this._currentUserItemId
          : true;
        if (text || hadPartial) this.dispatchEvent(new CustomEvent("transcript", { detail: {
          role: "user", text, partial: false, itemId,
        } }));
        if (
          !text
          && isCurrentUserItem
          && this._status === "processing"
          && !this._activeResponseId
          && !this._responseRequested
        ) {
          this._setStatus("connected");
        }
        if (itemId && itemId === this._currentUserItemId) this._currentUserItemId = "";
        break;
      }
      case "conversation.item.input_audio_transcription.failed": {
        const itemId = typeof event.item_id === "string" ? event.item_id : "";
        const isCurrentUserItem = this._currentUserItemId
          ? Boolean(itemId) && itemId === this._currentUserItemId
          : true;
        this._userTranscriptByItem.delete(itemId);
        this._userSnapshotByItem.delete(itemId);
        if (itemId && itemId === this._currentUserItemId) this._currentUserItemId = "";
        if (
          isCurrentUserItem
          && this._status === "processing"
          && !this._activeResponseId
          && !this._responseRequested
        ) {
          this._setStatus("connected");
        }
        const message = event.error?.message ?? "Input audio transcription failed";
        this.dispatchEvent(new CustomEvent("server-error", { detail: { error: new Error(message) } }));
        break;
      }
      case "response.audio_transcript.delta":
      case "response.output_audio_transcript.delta": {
        const responseId = typeof event.response_id === "string" ? event.response_id : "";
        const delta = typeof event.delta === "string" ? event.delta : "";
        this._rememberAssistantItem(event.item_id, responseId);
        if (delta) {
          this._asstTranscriptByResp.set(responseId, (this._asstTranscriptByResp.get(responseId) || "") + delta);
          this.dispatchEvent(new CustomEvent("transcript", { detail: {
            role: "assistant", text: this._asstDisplay(responseId), partial: true, responseId,
          } }));
        }
        break;
      }
      case "response.audio_transcript.done":
      case "response.output_audio_transcript.done": {
        const responseId = typeof event.response_id === "string" ? event.response_id : "";
        const segment = event.transcript || this._asstTranscriptByResp.get(responseId) || "";
        this._asstTranscriptByResp.delete(responseId);
        this._rememberAssistantItem(event.item_id, responseId, segment);
        if (segment) {
          const previous = this._asstFullByResp.get(responseId) || "";
          this._asstFullByResp.set(responseId, previous ? `${previous} ${segment}` : segment);
          this.dispatchEvent(new CustomEvent("transcript", { detail: {
            role: "assistant", text: this._asstFullByResp.get(responseId), partial: false, responseId,
          } }));
        }
        break;
      }
      case "response.done": {
        const responseId = event.response?.id ?? "";
        if (this.options.transport === "websocket") {
          this._finishPlayback(responseId, event.response?.status ?? "completed");
        }
        this._responseRequested = false;
        this._activeResponseId = "";
        this._aiSpeaking = false;
        if (this._status === "ai-speaking" || this._status === "processing") this._setStatus("connected");
        const transcript = extractResponseTranscript(event.response) || this._asstDisplay(responseId) || "";
        this.dispatchEvent(new CustomEvent("response-finished", { detail: {
          responseId,
          status: event.response?.status ?? "completed",
          audible: this._audibleResponses.has(responseId),
          latency: readTurnLatency(event.response),
          transcript,
        } }));
        this._audibleResponses.delete(responseId);
        this._asstTranscriptByResp.delete(responseId);
        this._asstFullByResp.delete(responseId);
        break;
      }
      case "conversation.item.retrieved": {
        const item = event.item;
        // Only a cut item carries heard text. A reply still generating, or one
        // that played to the end, keeps the transcript already shown.
        if (item?.role !== "assistant" || typeof item.id !== "string" || item.status !== "incomplete") break;
        const text = (item.content ?? [])
          .map((part) => (part?.transcript ?? part?.text ?? "").trim())
          .filter(Boolean)
          .join(" ");
        this._onHeardText(item.id, text);
        break;
      }
      case "error": {
        const eventId = typeof event.error?.event_id === "string" ? event.error.event_id : "";
        if (event.error?.type === "conversation_item_not_found" && eventId.startsWith(HEARD_TEXT_EVENT_PREFIX)) {
          // The interrupted reply was removed from history: none of it was heard.
          this._onHeardText(eventId.slice(HEARD_TEXT_EVENT_PREFIX.length), "");
          break;
        }
        const message = event.error?.message ?? "Server error";
        this.dispatchEvent(new CustomEvent("server-error", { detail: { error: new Error(message) } }));
        break;
      }
    }
  }

  /** @param {string} responseId */
  _asstDisplay(responseId) {
    const full = this._asstFullByResp.get(responseId) || "";
    const partial = this._asstTranscriptByResp.get(responseId) || "";
    return full && partial ? `${full} ${partial}` : full || partial;
  }

  _markAudible() {
    if (this._status === "closed" || this._status === "error") return;
    this._setStatus("ai-speaking");
  }

  /** @param {string | null | undefined} effort */
  setReasoningEffort(effort) {
    this.options.reasoningEffort = normalizeReasoningEffort(effort);
    if (!this._session) return;
    const reasoning = this.options.reasoningEffort === null ? null : { effort: this.options.reasoningEffort };
    // updateAgent resends options.config: keep it in sync so changing voice or
    // tools cannot restore the reasoning effort from the start of the call.
    this._session.options.config.providerData = {
      ...this._session.options.config.providerData, reasoning,
    };
    if (this._transport?.status === "connected") {
      this._transport.sendEvent({ type: "session.update", session: { type: "realtime", reasoning } });
    }
  }

  /**
   * Tell the page which language is in effect, once per change. `fallback` is true when a
   * selected language runs as "auto", whether this client or the server chose that.
   * `detection` is true only when every pipeline's STT declares that it detects the language.
   * @param {string} requested
   * @param {string} effective
   */
  _reportLanguage(requested, effective) {
    const key = `${requested}>${effective}`;
    if (key === this._reportedLanguage) return;
    this._reportedLanguage = key;
    this.dispatchEvent(new CustomEvent("language-effective", {
      detail: {
        requested,
        effective,
        fallback: requested !== "auto" && effective === "auto",
        detection: this._sttDetectsLanguage,
      },
    }));
  }

  /** @param {string} language */
  _sendLanguageUpdate(language) {
    const hint = this._languageHint(language, true);
    if (!hint) return;
    this._reportLanguage(language, hint);
    // An unverified hint can fail without rejecting the audio or agent config.
    this._transport?.sendEvent({
      type: "session.update",
      session: {
        type: "realtime",
        audio: { input: { transcription: { language: hint } } },
      },
    });
  }

  /** @param {{voice?: string, language?: string, instructions?: string}} patch */
  updateSession(patch) {
    if (this._session && patch.language === "auto" && !this._autoLanguageSupported
        && this.options.language !== "auto") {
      throw new Error("This backend cannot restore Auto during a conversation. Start a new session using backend defaults.");
    }
    if (patch.voice) this.options.voice = patch.voice;
    if (patch.instructions) this.options.instructions = patch.instructions;
    if (patch.language !== undefined) this.options.language = patch.language;
    if (!this._session) return;
    // Agent and tool updates rebuild the SDK payload from options.config.
    // Keep that config current so later updates cannot restore the initial language.
    const config = this._session.options.config;
    delete config.audio.input.transcription.language;
    Object.assign(config.audio.input.transcription, this._languageConfig(this.options.language || "auto"));
    this._agent = this._buildAgent();
    void this._session.updateAgent(this._agent).then(() => {
      // The SDK may send its cached session config while updating the agent.
      // Apply the language last so a live change cannot be overwritten.
      if (patch.language !== undefined && this.options.language === patch.language) {
        this._sendLanguageUpdate(patch.language);
      }
    });
  }

  /** @param {ToolDef[]} tools */
  setTools(tools) {
    this._tools = tools;
    if (!this._session) return;
    this._agent = this._buildAgent();
    const clearTools = tools.length === 0;
    void this._session.updateAgent(this._agent).then(() => {
      // @openai/agents (0.21.0 included) omits the `tools` field when its list is empty.
      // Send the explicit GA clear through the stock transport hook so the
      // server does not retain tools from its deep-merged session config.
      if (clearTools && this._tools.length === 0) {
        this._transport?.sendEvent({
          type: "session.update",
          session: { type: "realtime", tools: [], tool_choice: "none" },
        });
      }
    });
  }

  /** @param {{image?: string}} [options] */
  requestResponse(options = {}) {
    if (options.image) this._session?.addImage(options.image, { triggerResponse: false });
    this._responseRequested = true;
    this._transport?.requestResponse();
  }

  /** @param {boolean} muted */
  setMuted(muted) {
    this._muted = muted;
    if (muted) {
      this._localVad?.candidate.reset();
      this._setLocalSpeech(false);
    }
    if (this.options.transport === "webrtc") this._session?.mute(muted);
  }

  /** A reversible local reaction; server confirmation owns queue clearing.
   * @param {boolean} active */
  _setLocalSpeech(active) {
    this._localSpeech = active && !this._muted && !this._closed && this._status !== "error";
    if (!this._outputGain || !this._ctx) return;
    const now = this._ctx.currentTime;
    this._outputGain.gain.cancelScheduledValues(now);
    this._outputGain.gain.setTargetAtTime(this._localSpeech ? 0.25 : 1, now, 0.005);
  }

  /** @param {NoiseGate} gate */
  setNoiseGate(gate) {
    this._noiseGate = gate;
    this._captureNode?.port.postMessage({ kind: "gate", ...gate });
  }

  /** @param {string} [deviceId] */
  async setAudioOutputDevice(deviceId = "") {
    if (!this._ctx || typeof /** @type {any} */ (this._ctx).setSinkId !== "function") return false;
    try {
      await /** @type {any} */ (this._ctx).setSinkId(deviceId || "");
      return true;
    } catch (error) {
      console.warn("[audio] setSinkId failed:", error);
      return false;
    }
  }

  async _createSessionOrQueue() {
    const first = await this._postSession();
    if (first.state !== "queued") return { grant: first.grant, waited: false };
    this._setStatus("queued");
    return { grant: await this._pollQueue(first), waited: true };
  }

  /** @param {SessionInfo} grant */
  _awaitJoin(grant) {
    const windowSeconds = Math.max(3, (grant.pendingTimeoutS || 60) - 3);
    this._setStatus("your-turn");
    this.dispatchEvent(new CustomEvent("ready-to-join", {
      detail: { info: grant, expiresSec: windowSeconds },
    }));
    return new Promise((resolve, reject) => {
      this._joinResolve = resolve;
      this._joinReject = reject;
      this._joinTimer = setTimeout(() => {
        this._joinResolve = null;
        this._joinReject = null;
        reject(codedError("Your spot expired", "join-expired"));
      }, windowSeconds * 1000);
    });
  }

  join() {
    if (this._joinTimer) clearTimeout(this._joinTimer);
    this._joinTimer = 0;
    void this.options.audioContext?.resume().catch(() => {});
    const resolve = this._joinResolve;
    this._joinResolve = null;
    this._joinReject = null;
    resolve?.();
  }

  async _postSession() {
    const response = await fetch(this._sessionUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    if (response.status === 402) {
      const body = await response.json().catch(() => ({}));
      throw codedError("Daily conversation limit reached", "limit", { tier: body?.tier });
    }
    if (response.status === 401) {
      const body = await response.json().catch(() => ({}));
      throw codedError("Sign in again to continue", "login-required", { loginUrl: body?.loginUrl });
    }
    if (response.status === 503) {
      const body = await response.json().catch(() => ({}));
      if (body?.state === "at_capacity") throw codedError("The queue is full — try again shortly.", "queue-full");
    }
    if (!response.ok) throw new Error(`/session failed (${response.status}): ${await response.text()}`);
    const json = await response.json();
    if (json.state === "queued") return {
      state: "queued", queueId: json.queue_id, position: json.position, pollIntervalS: json.poll_interval_s,
    };
    return { state: "granted", grant: this._parseGrant(json) };
  }

  /** @param {{queueId: string, position: number, pollIntervalS: number}} ticket */
  async _pollQueue(ticket) {
    const interval = Math.max(1, ticket.pollIntervalS || 2) * 1000;
    this._queueId = ticket.queueId;
    this._emitQueue(ticket.position);
    while (true) {
      await this._queueSleep(interval);
      if (this._closed) throw codedError("queue wait aborted", "aborted");
      let response;
      try {
        response = await fetch(`api/queue/${encodeURIComponent(this._queueId)}`);
      } catch { continue; }
      if (response.status === 402) {
        const body = await response.json().catch(() => ({}));
        throw codedError("Daily conversation limit reached", "limit", { tier: body?.tier });
      }
      if (response.status === 401) {
        const body = await response.json().catch(() => ({}));
        throw codedError("Sign in again to continue", "login-required", { loginUrl: body?.loginUrl });
      }
      if (response.status === 404) throw codedError("Queue timed out", "queue-expired");
      if (!response.ok) continue;
      const json = await response.json().catch(() => null);
      if (!json) continue;
      if (json.state === "queued") {
        this._emitQueue(json.position);
        continue;
      }
      this._queueId = "";
      return this._parseGrant(json);
    }
  }

  /** @param {number} position */
  _emitQueue(position) {
    this.dispatchEvent(new CustomEvent("queue", { detail: { position, queueId: this._queueId } }));
  }

  /** @param {number} ms */
  _queueSleep(ms) {
    return new Promise((resolve) => {
      this._queueWake = resolve;
      this._queueTimer = setTimeout(() => {
        this._queueWake = null;
        resolve();
      }, ms);
    });
  }

  /** @param {any} json @returns {SessionInfo} */
  _parseGrant(json) {
    return {
      sessionId: json.session_id,
      connectUrl: json.connect_url,
      websocketUrl: json.websocket_url,
      sessionToken: json.session_token,
      pendingTimeoutS: json.pending_timeout_s,
      tier: json.tier,
      limited: json.limited,
      heartbeatSec: json.heartbeatSec,
      remainingSec: json.remainingSec,
    };
  }

  async close() {
    this._closed = true;
    this._closing = true;
    await this._localVad?.close();
    this._localVad = null;
    if (this.options.transport === "websocket") this._clearPlayback();
    this._userAudioRecorder.reset();
    this._userTranscriptByItem.clear();
    this._userSnapshotByItem.clear();
    this._currentUserItemId = "";
    if (this._queueWake) {
      clearTimeout(this._queueTimer);
      this._queueWake();
      this._queueWake = null;
    }
    if (this._joinTimer) clearTimeout(this._joinTimer);
    this._joinTimer = 0;
    if (this._joinReject) this._joinReject(codedError("join aborted", "aborted"));
    this._joinResolve = null;
    this._joinReject = null;
    if (this._levelTimer) clearInterval(this._levelTimer);
    this._levelTimer = 0;
    this._visualiser?.stop();
    this._visualiser = null;
    this._session?.close();
    this._session = null;
    this._transport = null;
    for (const node of [this._captureNode, this._playbackNode, this._micSrc, this._micAnalyser, this._remoteSrc, this._outAnalyser, this._outputGain]) {
      try { node?.disconnect(); } catch { /* ignored */ }
    }
    try { await this._ctx?.close(); } catch { /* ignored */ }
    this._ctx = null;
    this._setStatus("closed");
  }
}
