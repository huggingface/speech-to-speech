# Local stable baseline

Captured: 2027-01-01 UTC

## Identity

- Repository: `speech-to-speech`
- Branch at capture: `main`
- Base commit: `b36689b4` (`Merge pull request #1013 from voropaevv/fix/silero-without-torchscript`)
- Nearest existing package tag: `v1.1.0`
- Package version in project metadata: `1.1.0`
- Working tree at capture: dirty; the snapshot intentionally includes the
  existing modified and untracked voice-agent work.

This is a **local stable baseline snapshot**, not a new upstream or PyPI
release. It does not bump the package version, create a release tag, push to a
remote, or claim that the remaining client-side reproduction gap is closed.

## Captured contents

The companion archive contains the complete repository working tree (including
the modified and untracked files, `test-flow/`, and `assets/models/`), plus the
four Markdown plans/playbooks at the workspace root listed in
[the record index](README.md). The Git
bundle preserves the repository's committed history and refs. Together, the
bundle and archive preserve the starting Git history and the exact working-tree
snapshot.

Credentials are not part of the snapshot. No `.env`, `.envrc`, PEM, or key file
was found in the repository scan before capture. Environment-only provider and
proxy secrets must be supplied separately when restoring the service.

## Restore outline

1. Verify the Git bundle with `git bundle verify speech-to-speech.git.bundle`.
2. Clone the bundle into a fresh directory, for example:

   ```bash
   git clone speech-to-speech.git.bundle restored/speech-to-speech
   ```

3. Extract `speech-to-speech-workspace.tar.gz` into a temporary workspace. It
   contains `speech-to-speech/` and the four root-level plan documents.
4. Overlay the archived repository tree onto the clone, preserving the clone's
   `.git` directory. Keep the four plan documents beside the repository.
5. Recreate the runtime environment using the archived project configuration,
   then provide deployment secrets from the operator's secret store. Do not
   copy secrets from shell history or chat logs.
6. Follow the ecosystem recovery playbook, then run the documented local and
   public checks. The user's physical microphone, speaker, and barge-in checks
   remain necessary for device acceptance.

The companion `MANIFEST.md` records artifact paths, sizes, checksums, and the
capture commit. Keep the bundle and archive together.
