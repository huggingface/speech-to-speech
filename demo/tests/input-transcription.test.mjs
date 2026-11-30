import assert from "node:assert/strict";
import test from "node:test";
import { S2sRealtimeClient } from "../s2s-realtime-client.js";

function fixture() {
  const client = new S2sRealtimeClient({ transport: "websocket", directUrl: "ws://unused" });
  const transcripts = [];
  const statuses = [];
  client.addEventListener("transcript", (event) => transcripts.push(event.detail));
  client.addEventListener("status", (event) => statuses.push(event.detail.status));
  const send = (type, item_id, fields) => client._onTransportEvent({ type, item_id, ...fields });
  return {
    client, transcripts, statuses,
    start: (id) => send("input_audio_buffer.speech_started", id),
    stop: (id) => send("input_audio_buffer.speech_stopped", id),
    delta: (id, delta) => send("conversation.item.input_audio_transcription.delta", id, { delta }),
    final: (id, transcript) => send("conversation.item.input_audio_transcription.completed", id, { transcript }),
    snapshot: (id, transcript) => send("speech_to_speech.input_audio_transcription.snapshot", id, { transcript }),
  };
}

const user = (itemId, text, partial = true) => ({ role: "user", text, partial, itemId });

test("completed and overlapping items keep independent transcripts", () => {
  const f = fixture();
  f.start("a");
  f.delta("a", "hel");
  f.delta("b", "wor");
  f.delta("a", "lo");
  f.final("a", "hello");
  f.delta("b", "ld");
  f.start("c");
  f.delta("c", "new");
  assert.deepEqual(f.transcripts, [
    user("a", "hel"), user("b", "wor"), user("a", "hello"), user("a", "hello", false),
    user("b", "world"), user("c", "new"),
  ]);
  assert.equal(f.client._userTranscriptByItem.has("a"), false);
  assert.equal(f.client._userTranscriptByItem.get("b"), "world");
});

test("direct audio allocates no transcript, and pending transcripts persist until their final", () => {
  const f = fixture();
  for (let i = 0; i < 130; i++) f.start(String(i));
  assert.equal(f.client._userTranscriptByItem.size, 0);
  for (let i = 0; i < 130; i++) f.delta(String(i), String(i));
  assert.equal(f.client._userTranscriptByItem.size, 130);
  f.delta("0", " more");
  assert.equal(f.client._userTranscriptByItem.get("0"), "0 more");
  f.final("0", "");
  assert.deepEqual(f.transcripts.slice(-2), [user("0", "0 more"), user("0", "", false)]);
  assert.equal(f.client._userTranscriptByItem.has("0"), false);
  assert.equal(f.client._userTranscriptByItem.size, 129);
});

test("only the current empty final restores listening", () => {
  const f = fixture();
  f.client._status = "connected";
  for (const id of ["old", "current"]) {
    f.start(id);
    f.stop(id);
  }
  f.final("old", "");
  assert.equal(f.client.status, "processing");
  f.final("current", "");
  assert.deepEqual(f.statuses, ["user-speaking", "processing", "user-speaking", "processing", "connected"]);
  assert.deepEqual(f.transcripts, []);
});

for (const itemId of [undefined, "empty"]) {
  test(`empty final (item ${itemId}) preserves active and requested responses`, () => {
    const f = fixture();
    f.client._status = "processing";
    f.client._activeResponseId = "response";
    f.final(itemId, "");
    assert.equal(f.client.status, "processing");
    f.client._activeResponseId = "";
    f.client._responseRequested = true;
    f.final(itemId, "");
    assert.equal(f.client.status, "processing");
    f.client._responseRequested = false;
    f.final(itemId, "");
    assert.equal(f.client.status, "connected");
  });
}

test("snapshot display wins over deltas and is pruned by item on completion", () => {
  const f = fixture();
  f.start("a");
  f.snapshot("a", "hello brave");
  assert.equal(f.client._userSnapshotByItem.get("a"), "hello brave");
  f.delta("a", "hello");
  assert.equal(f.client._userTranscriptByItem.get("a"), "hello");
  f.snapshot("a", "hello brave new");
  f.snapshot("b", "other");
  f.final("a", "hello brave new world");
  assert.deepEqual(f.transcripts, [
    user("a", "hello brave"), user("a", "hello brave"), user("a", "hello brave new"),
    user("b", "other"), user("a", "hello brave new world", false),
  ]);
  assert.equal(f.client._userTranscriptByItem.has("a"), false);
  assert.equal(f.client._userSnapshotByItem.has("a"), false);
  assert.equal(f.client._userSnapshotByItem.get("b"), "other");
});

for (const failed of ["current", "old"]) {
  test(`transcription failure for the ${failed} item releases only its state`, () => {
    const f = fixture();
    f.delta("current", "current partial");
    f.delta("old", "old partial");
    f.client._currentUserItemId = "current";
    f.client._status = "processing";
    const errors = [];
    f.client.addEventListener("server-error", (event) => errors.push(event.detail.error.message));
    f.client._onTransportEvent({
      type: "conversation.item.input_audio_transcription.failed", item_id: failed,
      content_index: 0, error: { message: "transcription timed out" },
    });
    assert.deepEqual(errors, ["transcription timed out"]);
    assert.equal(f.client._userTranscriptByItem.has(failed), false);
    if (failed === "current") {
      assert.deepEqual(f.statuses, ["connected"]);
      assert.equal(f.client.status, "connected");
      assert.equal(f.client._currentUserItemId, "");
    } else {
      assert.deepEqual(f.statuses, []);
      assert.equal(f.client.status, "processing");
      assert.equal(f.client._currentUserItemId, "current");
      assert.equal(f.client._userTranscriptByItem.get("current"), "current partial");
    }
  });
}
