# Speech-to-Speech Ecosystem Recovery Playbook

## Goal

Restore the existing public Realtime API and browser test flow after this disposable host is replaced or restarted. Start from the preserved project and configuration. Reuse valid files already present; install, download, or compile something only when an inventory and validation show it is missing or unusable.

This playbook covers the server and test page. A human must do the final microphone, speaker, and barge-in check in a local browser.

## Deploying the captured baseline to a new remote host

Use this section for a clean replacement host. The maintained code remote is
`https://github.com/rajivmehtaflex/speech-to-speech-fork.git`; the source
upstream is `https://github.com/huggingface/speech-to-speech.git`. Keep the
fork as `origin` and the source repository as `upstream`. At the time this
section was updated, the fork's `main` and upstream `main` both pointed at the
captured base commit, so the fork did not yet include the local Realtime work.
Once the reviewed local baseline is pushed to the fork's
`realtime-voice-baseline` branch, new hosts should clone that branch directly;
the archive-overlay sequence below is the one-time fallback until that branch
is available and a backup path afterward.

The saved local baseline is at
`/workspace/speak-server/releases/speech-to-speech-stable-baseline-2027-01-01/`
on the source workspace volume. Treat this as a source-side path, not a path on
the new host. Until the local code changes are committed to the fork,
transfer these three baseline files to the new host using a secure
file-transfer method:

- `MANIFEST.md`
- `speech-to-speech.git.bundle`
- `speech-to-speech-workspace.tar.gz`

This updated playbook is outside the immutable baseline archive. If the coding
agent on the new host also needs the latest recovery instructions, transfer
`docs/speech-to-speech-ecosystem-recovery-playbook.md` separately.

From a shell that can read the current volume and reach the new host over SSH,
transfer them with:

```bash
BASE=/workspace/speak-server/releases/speech-to-speech-stable-baseline-2027-01-01
ssh USER@NEW_HOST 'mkdir -p ~/speech-restore/docs'
scp "$BASE/MANIFEST.md" \
    "$BASE/speech-to-speech.git.bundle" \
    "$BASE/speech-to-speech-workspace.tar.gz" \
    USER@NEW_HOST:~/speech-restore/
scp /workspace/speak-server/docs/speech-to-speech-ecosystem-recovery-playbook.md \
    USER@NEW_HOST:~/speech-restore/docs/
```

Replace `USER@NEW_HOST` with the destination. If the current volume is not
reachable from that shell, transfer the same three files through another
secure channel.

The bundle preserves committed Git history at base commit
`b36689b4ca0001ddd77228e2247d77a47800eed3`. The archive is the complete
captured working tree, including the existing modified and untracked code,
cached model/native files, tests, browser app, and four workspace-root
playbooks. Its model/native binaries are backup copies only; do not commit them
to the fork. The archive does not contain `.git`, virtual environments, caches,
the OpenRouter key, or Cloudflare tunnel credentials. This archive is a full
working-tree snapshot, not a `git apply` patch.

### 1. Verify the transferred baseline

Compare both archive checksums with `MANIFEST.md`, then verify the bundle:

```bash
cd "$HOME/speech-restore"
sha256sum speech-to-speech.git.bundle speech-to-speech-workspace.tar.gz
git bundle verify speech-to-speech.git.bundle
```

### 2. Restore the checkout and working tree

When available, the simplest deployment is to clone the custom baseline branch:

```bash
git clone --branch realtime-voice-baseline \
    https://github.com/rajivmehtaflex/speech-to-speech-fork.git speech-to-speech
git -C speech-to-speech remote add upstream https://github.com/huggingface/speech-to-speech.git
```

Until that branch is available, start from the fork's captured base commit and
overlay the saved source snapshot as shown below. The reproducible local
fallback is to clone the bundle:

```bash
git clone speech-to-speech.git.bundle speech-to-speech
```

For the intended GitHub flow, clone the maintained fork and pin it to the
captured base commit before overlaying the archive. Do not use a floating latest
`main`, because it may have drifted from this baseline:

```bash
git clone https://github.com/rajivmehtaflex/speech-to-speech-fork.git speech-to-speech
git -C speech-to-speech checkout --detach b36689b4ca0001ddd77228e2247d77a47800eed3
git -C speech-to-speech remote add upstream https://github.com/huggingface/speech-to-speech.git
```

Then extract the archive beside the checkout and overlay its repository tree,
leaving `.git` from the clone intact. Copy its four Markdown playbooks to the
restore workspace root:

```bash
mkdir snapshot
tar -xzf speech-to-speech-workspace.tar.gz -C snapshot
rsync -a --exclude='.git/' --exclude='assets/models/' --exclude='assets/lib/' \
    snapshot/speech-to-speech/ speech-to-speech/
cp snapshot/*.md .
git -C speech-to-speech status --short
```

Use a new, empty restore directory. Never overlay this snapshot onto a working
checkout whose changes have not been backed up and reviewed. Keep the archive
and bundle together; the bundle alone omits the working-tree changes. The
overlay intentionally skips model files and native libraries; provision those
from their upstream sources using the next section.

### 3. Restore machine-specific prerequisites and configuration

From the restored repository root, check Python 3.11 or newer and `uv` 0.13.4
or newer. The snapshot contains `uv.lock`, so recreate the environment with:

```bash
cd speech-to-speech
uv sync --frozen
```

Model weights and compiled native libraries are not part of the fork. On a new
host, obtain the required weights from their source repositories and build
machine-specific native libraries as described below. Keep these runtime files
out of Git even if the existing configuration uses local paths under
`assets/models/` and `assets/lib/`.

Provision `OPENROUTER_API_KEY` into the service environment using the new
host's protected secret mechanism. Do not copy it from chat, put it in the
repository, or print it. Exclude `OPENAI_API_KEY`; it is not required here.
Restore the existing Cloudflare tunnel YAML and credentials separately from
secure storage, or reauthorize the existing named tunnels. They are not in the
baseline archive; do not create unrelated tunnels or hostnames as a substitute.

After these steps, continue with the service startup and verification sections
below. This preserves the captured code state while applying the same recovery
checks to the new host.

### Model weights and native libraries: keep them out of the fork

The fork is for source code, tests, configuration templates, and documentation.
Do not commit model weights or compiled `.so`/`.dylib` files. Download required
weights directly from their documented upstream source on the new host, then
place them in local runtime directories. For compatibility with the current
configuration and tests, ignored files may live under `assets/models/` and
`assets/lib/`; they remain on the machine but are not tracked by Git. If the
operator stores them elsewhere, use a deployment-only YAML config with absolute
paths. Keep `assets/licenses/` notices and a runtime artifact manifest with
source, pinned revision, SHA-256, license, and destination path.

| Runtime artifact | Source to use | Restore rule |
| Hush ONNX bundle and extracted submodels | [weya-ai/hush](https://huggingface.co/weya-ai/hush) | Download the documented ONNX bundle; extract the encoder and decoder files into the configured Hush directory. |
| Smart Turn v3.2 CPU ONNX | [pipecat-ai/smart-turn-v3](https://huggingface.co/pipecat-ai/smart-turn-v3) | Pin the v3.2 CPU artifact and place it at the configured model path. |
| TinyASR language pack and its Silero VAD data | [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) | Download the language pack selected by the config and the VAD file required by TinyASR; record the exact revision and file hashes. |
| TinyASR native library and header | [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) | Check out a pinned source commit and build the shared library for the target OS/architecture. Do not copy a binary from another host. |
| Hush native helper library | The pinned source/build instructions for the Hush integration | If its exact source revision is not recorded in the artifact manifest, identify and verify it before building. Build for the target host; do not copy a platform-specific binary into the fork. |
| WeSpeaker ResNet34-LM ONNX | [Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) | Optional only. The current production config sets `speaker_model_path: null`, so skip this download unless the speaker gate is deliberately enabled. |

The captured workspace archive contains cached copies of some of these files
for recovery history. A fresh fork-based deployment should source the required
artifacts from the upstream repositories above rather than treating those
archive copies as Git-managed assets. Before startup, compare the resolved
runtime paths with the checked-out configuration and the files in the runtime
asset directories.

## Maintaining the fork and importing upstream updates

The maintained repository is the user's fork at
`https://github.com/rajivmehtaflex/speech-to-speech-fork.git`. Configure it as
`origin` and Hugging Face's repository as `upstream`. A new host should use the
reviewed custom baseline branch once it exists; do not assume `main` already
contains the local Realtime implementation.

Upstream changes are imported deliberately, not automatically. On an update
task, first preserve the working tree and confirm the current branch and
commit. Then fetch both remotes, inspect upstream changes, and integrate only
the selected upstream commits into a separate update branch based on the
maintained baseline. Resolve conflicts, review the resulting diff, run the
project's relevant tests and deployment checks, then push the reviewed branch
to the user's fork. Do not push to the Hugging Face upstream. Do not overwrite
or force-push the stable baseline branch. Merge an update into the maintained
baseline only after its checks pass and the owner approves that integration.

Example read-only setup and update inspection:

```bash
git remote -v
git remote get-url origin
git remote get-url upstream
git fetch origin --prune
git fetch upstream --prune
git log --oneline --left-right origin/realtime-voice-baseline...upstream/main
```

If `realtime-voice-baseline` has not yet been published, stop before commands
that refer to it and use the saved bundle plus workspace archive procedure
above. Do not create a branch from upstream `main` and call it the restored
custom baseline without first applying and reviewing the saved local work.

## Service map

```text
Browser
  |-- HTTPS: test-flow.junctionai.online
  |      Cloudflare Tunnel test-flow -> 127.0.0.1:8766 (FastAPI static test app)
  |
  `-- WSS: speak.junctionai.online/v1/realtime
         Cloudflare Tunnel speak -> 127.0.0.1:8765 (speech-to-speech server)
                 |-- OpenRouter LLM: openai/gpt-4.1-mini
                 |-- OpenRouter TTS: hexgrad/kokoro-82m
                 `-- local speech/model assets from the existing checkout
```

## Known existing components

Treat this as the last recorded inventory, not proof that a replacement host has the same files. Recheck paths and health before changing anything.

| Component | Recorded location or setting | Recovery rule |
|---|---|---|
| Existing source checkout | `speech-to-speech/` | On the current host, preserve all tracked and untracked changes; do not reset or clean it. On a clean host, prefer the fork's `realtime-voice-baseline` branch; use the captured archive only as the one-time import/fallback procedure above. |
| Realtime config | `speech-to-speech/example_configs/prod_filtered_realtime.yaml` | Reuse after checking paths and bind address. It binds to `127.0.0.1:8765`. |
| Hush model bundle | `assets/models/hush/advanced_dfnet16k_model_best_onnx.tar.gz` | Download from `weya-ai/hush` into the ignored runtime model directory; do not commit weights. |
| Smart Turn | `assets/models/smart-turn-v3.2-cpu.onnx` | Download the pinned v3.2 CPU file from `pipecat-ai/smart-turn-v3`; do not commit weights. |
| WeSpeaker | `assets/models/wespeaker/wespeaker_resnet34_lm.onnx` | Optional; current production config sets `speaker_model_path: null`, so do not download unless that gate is enabled. |
| TinyASR data and library | `assets/models/tinyasr/en-ru-uk.tzf`, `assets/models/tinyasr/silero_vad.onnx`, `assets/lib/libtinyasr.so`, `assets/lib/tinyasr.h` | Download the pack/VAD data from the documented TinyASR model source; build the shared library and obtain its header from a pinned `dkaraush/tinyasr` source checkout. Keep binaries out of Git. |
| Browser test | `speech-to-speech/test-flow/` | Reuse the FastAPI app and static browser client. It listens on `127.0.0.1:8766`. |
| Cloudflare client and configs | `cloudflared`; `$HOME/.cloudflared/config.yml` and `$HOME/.cloudflared/test-flow.yml` | Restore securely. Expected routes are `speak.junctionai.online` to port 8765 and `test-flow.junctionai.online` to port 8766. Confirm with the actual configs before starting. |
| Cloudflare credentials | `$HOME/.cloudflared/` credential JSON and account certificate as required by the installed tunnel setup | Restore from a secure backup or reauthorize the tunnel if unavailable. Never commit, paste, or print credentials. |
| Provider secret | `OPENROUTER_API_KEY` | Supply only to the server process from the operator's secret store or protected environment file. Never place it in the browser, repository, logs, or this playbook. |

The last recorded verification reached `session.created` over WSS, passed the four existing turn-detection protocol cases, and served the test page and health route with HTTP 200. Repeat checks after recovery; do not infer current status from this record.

## Recovery procedure

### 1. Preserve and inspect before touching the host

1. Identify the repository and its actual checkout root. Read local `AGENTS.md` and project instructions.
2. Record `git status --short`, current branch/commit, and the list of untracked files. Preserve the working tree as-is; do not reset, clean, stash, or overwrite existing edits.
3. Check whether the server, browser app, and tunnels are already running and whether ports 8765 and 8766 already have listeners. If healthy, verify them before starting duplicates.
4. Inventory the files in the table above. Check sizes, readability, expected paths, and compatibility with the current project config. Make a checksum manifest for model/native artifacts when preparing a durable backup.
5. Before a replacement or destructive host change, back up the whole checkout including untracked files and model assets, plus the Cloudflare configs and credentials using secure storage. A Git bundle alone does not include untracked files or model assets.

### 2. Restore prerequisites only where absent

1. Restore the preserved checkout and assets from backup. Do not download the project again if the usable checkout is already present.
2. Check the project-required Python version and whether `uv` is installed. Install only missing prerequisites. The captured archive includes `uv.lock`; from the project root, use `uv sync --frozen` when the environment needs recreation.
3. Validate existing model files and native libraries before considering downloads or builds. Download/build only the individual missing or invalid dependency, following the project documentation and license. Install Rust only if the TinyASR native library must be rebuilt and the project requires Rust for that build.
4. Check for `cloudflared`. Install it only if absent. Restore the existing tunnel YAML and credentials securely; if credentials are unavailable, stop and have the tunnel owner reauthorize/restore them rather than creating an unrelated tunnel or hostname.

### 3. Restore configuration and secrets

1. Recheck `example_configs/prod_filtered_realtime.yaml` for model paths, port, and provider settings. The recorded provider routes are `openai/gpt-4.1-mini` and `hexgrad/kokoro-82m`, both configured to read `OPENROUTER_API_KEY`.
2. Arrange for the operator to inject `OPENROUTER_API_KEY` into the server process from a protected source. Do not echo it, inspect it in command output, or save it in the repo. If it is unavailable, stop before provider-backed startup checks and hand off for the operator to set it.
3. Do not use or copy `OPENAI_API_KEY`. It is not required for this deployment. Keep any existing unrelated shell configuration untouched.
4. The currently selected temporary test mode is unauthenticated. Unless the owner changes that decision, leave the server's optional `REALTIME_API_KEY` unset and do not add an auth proxy. Both public hostnames are therefore reachable without application authentication; use only for the intended test window and stop the services afterward.
5. Keep Pi Roam plugin credentials separate from server settings. The plugin-side `OPENAI_REALTIME_PROXY_TOKEN` / `OPENAI_REALTIME_URL` described in prior discussion are not the server's OpenRouter key and are not interchangeable with the server's optional `REALTIME_API_KEY`. Do not create or configure them as part of this recovery unless plugin integration is separately requested.

### 4. Start and verify the Realtime origin

From the existing project root, start the configured server under the service account. Load the protected OpenRouter environment without printing it, and explicitly exclude any OpenAI key from this process:

```bash
unset OPENAI_API_KEY
uv run speech-to-speech serve -f example_configs/prod_filtered_realtime.yaml --name prod
```

The environment injection must be done by the operator's secret mechanism before this command. Do not put a literal secret in shell history or this playbook.

Verify locally before opening the tunnel:

- Confirm the process is listening only on `127.0.0.1:8765` as configured.
- Request `/v1/pool` and `/v1/realtime/capabilities` on the local origin and require HTTP 200.
- Review startup output for successful local model initialization and OpenRouter provider checks. Never print environment values. If a check fails, stop here and resolve the specific missing artifact/config/secret before proceeding.
- Run `uv run pytest -q tests/test_realtime_multiturn_audio_reliability.py tests/test_transcription_notifier.py tests/test_turn_detection.py` from the repository root.

### 5. Start and verify the `speak` tunnel

Only after the local origin checks pass, start the existing tunnel using its restored config:

```bash
cloudflared --config "$HOME/.cloudflared/config.yml" tunnel run speak
```

Confirm the tunnel registers and the config maps `speak.junctionai.online` to the local Realtime port. Then verify:

- `https://speak.junctionai.online/v1/pool` returns HTTP 200.
- `https://speak.junctionai.online/v1/realtime/capabilities` returns HTTP 200.
- `wss://speak.junctionai.online/v1/realtime` upgrades and emits `session.created`.
- Run the existing protocol check from the checkout; confirm server VAD, semantic low, semantic high, and manual/null turn detection. First locate the existing check and follow its documented command instead of creating a competing probe.
- Run `uv run python test-flow/probe_realtime_public.py` from the repository root. It sends five known-fixture turns to the public Realtime endpoint and therefore makes provider-backed requests.

If Cloudflare reports tunnel error 1033 or an origin failure, check the tunnel process, credentials, hostname mapping, and local listener. That is a reachability failure, not an authentication result.

### 6. Start and verify the browser test app and tunnel

Check `test-flow/app.py` and its existing dependencies, then start the app from the project root:

```bash
uv run uvicorn app:app --app-dir test-flow --host 127.0.0.1 --port 8766
```

Verify the local root and `/health` before starting its tunnel. Then start the existing route:

```bash
cloudflared --config "$HOME/.cloudflared/test-flow.yml" tunnel run test-flow
```

Confirm the config maps `test-flow.junctionai.online` to `http://127.0.0.1:8766`, then require HTTP 200 from `https://test-flow.junctionai.online/` and `/health`.

### 7. Human browser/device handoff

Once the two public services pass their headless checks, tell the owner that it is their turn to open `https://test-flow.junctionai.online/`. They should grant microphone permission and verify connect/session events, microphone input, transcript, generated reply audio, playback, barge-in/interruption, disconnect, and reconnect. Record their result. A remote server agent cannot verify the owner's physical microphone and speaker path. The captured baseline does not contain the original client WAV that caused intermittent blank turns, so this test cannot by itself close that specific reproduction gap.

### 8. Make the recovered setup survive restart

After recovery checks pass, run the three long-lived processes (Realtime server, test-flow app, and each required Cloudflare tunnel) under the host's approved process supervisor. Configure restart-on-failure and startup ordering so each tunnel starts only after its local service. Bind origins to loopback, restrict secret/config permissions, and ensure logs do not contain credentials. Verify supervisor status and repeat public health/WSS checks after a controlled restart.

Do not add a new service manager, persistent unit, or deployment mechanism until inspecting what the host already uses. Preserve existing deployment conventions.

## Completion checklist

- [ ] Checkout, uncommitted work, test-flow files, model assets, licenses, configs, and Cloudflare credentials are preserved/restored.
- [ ] Existing artifacts were validated; no unnecessary model or repository downloads occurred.
- [ ] Realtime starts on `127.0.0.1:8765`, initializes local components, and passes OpenRouter checks without using `OPENAI_API_KEY`.
- [ ] The public REST routes return 200; public WSS reaches `session.created`.
- [ ] Existing turn-detection protocol checks pass for all four modes.
- [ ] Browser test app and public page health route return 200.
- [ ] Owner completes the real microphone, speaker, transcript, playback, and barge-in check.
- [ ] Services are supervised across restart; no secrets are committed, logged, or put in browser code.
- [ ] Public unauthenticated test services are stopped when the test window ends, unless the owner explicitly keeps them running.
