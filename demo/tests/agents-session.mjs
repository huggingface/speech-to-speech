// Runs in Node with the SDK package and in Chromium with the shipped SDK bundle.
export function makeSession(sdk, transport, config) {
  const events = [];
  const errors = [];
  const queries = [];
  const lookup = sdk.tool({
    name: "lookup",
    description: "Look up a value for the compatibility test.",
    parameters: {
      type: "object", properties: { query: { type: "string" } },
      required: ["query"], additionalProperties: false,
    },
    strict: false,
    execute: async ({ query }) => {
      queries.push(query);
      return `result:${query}`;
    },
  });
  const agent = new sdk.RealtimeAgent({
    name: "compatibility-test", instructions: "Keep replies concise.", voice: "coral", tools: [lookup],
  });
  const session = new sdk.RealtimeSession(agent, { transport, config, model: "s2s-local", tracingDisabled: true });
  transport.on("*", (event) => events.push(event));
  session.on("error", (event) => errors.push(String(event?.error?.message || event?.error || event)));
  return { session, events, errors, queries };
}

export async function exerciseVoiceTurns({ session, events }, { waitFor, post, playbackPosition }) {
  const seen = (type) => events.filter((event) => event.type === type);
  const waitForAudio = async (path) => {
    const before = await playbackPosition();
    await post(path);
    await waitFor(async () => (await playbackPosition()) > before);
  };

  await waitForAudio("/test/voice");
  await waitFor(() => seen("conversation.item.input_audio_transcription.completed").length);
  await waitFor(() => seen("response.output_audio_transcript.done").length);
  await waitFor(() => seen("response.done").some((e) => e.response.status === "completed"));

  for (const interruption of ["client", "barge-in"]) {
    const completed = seen("response.done").length;
    await waitForAudio("/test/start-audio");
    await waitFor(() => seen("response.created").length > completed);
    if (interruption === "client") {
      session.interrupt();
    } else {
      const starts = seen("input_audio_buffer.speech_started").length;
      await post("/test/barge-in");
      await waitFor(() => seen("input_audio_buffer.speech_started").length > starts);
    }
    await waitFor(() => seen("response.done").slice(completed).some(({ response }) =>
      response.status === "cancelled" && (interruption === "client" || response.status_details?.reason === "turn_detected"),
    ));
    await post("/test/settle-audio");
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
}
