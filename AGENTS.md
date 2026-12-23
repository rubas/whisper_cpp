# whisper_cpp

The README describes the library, its backends, and the CPU baseline. The Hex package ships precompiled NIFs, so most
users never build Rust.

## Checks

- `ci.yml` runs `task check` on pushes to `main` and on pull requests. A push to a branch without a pull request runs
  nothing. `ci.yml` and `integration.yml` set `WHISPER_CPP_BUILD=1`, so they test the NIF of the code under test.
- `task test:integration` runs real inference. `integration.yml` runs it weekly and on manual dispatch, never on a pull
  request. Run it locally when you change the NIF boundary.
- `release.yml` builds six NIFs (target and variant). One backend takes minutes to build from source, so leave the
  matrix to CI.

## Rules

- Audio decoding stays out of the library. `transcribe/3` takes only `{:pcm_f32, binary}`; a file path or a bare binary
  returns `:invalid_request`. Callers decode first and share one decoded buffer across a pipeline.
- No silent fallback. An unknown option, a device the NIF does not have, and an audio shape the library rejects all
  return an error, never a default.
- Errors cross the NIF boundary as `{:error, %{type, message, details}}`. `errors.rs` sets the type, and
  `WhisperCpp.Error` maps it to a reason atom. An unknown type becomes `:native_error`, so a new type needs both sides.
- Credo enables `Readability.Specs`, so a public function without a `@spec` fails. `Readability.ModuleDoc` is off, but
  every public module still gets a `@moduledoc`; no check catches a missing one.
- We maintain our own `whisper-rs` and `whisper-rs-sys` on the `vendor/whisper-rs-0.16.0-patched` branch of this repo,
  and a `[patch.crates-io]` pin brings them in. Upstream has no commit since 2026-03, so wait for nothing there.
- That branch also holds the sources of whisper.cpp in `sys/whisper.cpp`, with one commit per fix of ours on top of the
  release. The commit says when to drop the fix. For a new whisper.cpp, replace the tree with the files of its tag in one
  commit, and cherry-pick the fixes that the tag lacks. Then build `whisper-rs-sys`, copy its generated `bindings.rs` to
  `sys/src/`, and move the pin.
- `WHISPER_CPP_FEATURES` picks the cargo feature, and `WHISPER_CPP_BUILD=1` forces a source build. A change to either,
  or to `WHISPER_CPP_VARIANT`, recompiles the NIF wrapper. The `build:*` tasks set them only for their own run, so a
  later `task test` uses the precompiled NIF again. Test a backend with the same variables, for example
  `WHISPER_CPP_BUILD=1 WHISPER_CPP_FEATURES=cuda task test:integration`.

## Pitfalls

- `release.yml` builds with `GGML_NATIVE=OFF` and the `GGML_CPU_ARM_ARCH` of the matrix. Without them ggml builds for
  the runner CPU, and the NIF can die with SIGILL on an older CPU. The release job fails when `CMakeCache.txt` does not
  have `GGML_NATIVE:BOOL=OFF`. The setup action sets `GGML_NATIVE=OFF` too, because `ci.yml` and `integration.yml`
  restore a cached build on runners with other CPUs. Local source builds keep the native tuning.
- `release.yml` reads `nif_versions:` from `lib/whisper_cpp/native.ex` with `sed`. If you reformat that line, the
  release job fails.
- A new precompiled variant needs an entry in the `@variants` map of `native.ex` and in the `release.yml` build
  matrix. Without the `native.ex` entry, the compile fails because the variant is not published for the target.
  Without the matrix entry, the install fails on the download because no tarball exists.
- The ROCm build needs gfx1200 and gfx1201 in the `GPU_TARGETS` list in `release.yml`. Without them the NIF loads and
  reports the GPU, then dies on the first kernel launch. The release job checks the size of the `.hip_fatbin` section
  to catch this before it publishes.

## Release

1. Bump `@version` in `mix.exs`, add the `CHANGELOG.md` entry, and push to `main`.
2. On each push to `main`, `release.yml` releases when no tag exists for the `mix.exs` version. It builds a tarball per
   target and variant, creates the tag, and uploads the tarballs and `SHA256SUMS`. A build fails when its NIF needs a
   symbol that no library defines, because the BEAM could not load it. If a run stops before it creates the tag, the
   next push retries the release.
3. After the tag exists, a manual dispatch builds the tag's commit. It fails when the tag is missing or its `mix.exs`
   version differs, and it uploads only the assets the release does not have yet. It never replaces a published
   tarball, because a new tarball breaks the checksum file in the Hex package.
4. Regenerate `checksum-Elixir.WhisperCpp.Native.exs` from the published assets with `task checksum:download`, and
   open a PR with it. This keeps the checksum of each tag reproducible from the repo. The task builds the NIF from
   source first, because `mix rustler_precompiled.download` reads the version and the targets from the metadata of the
   last compile. The task keeps that metadata in `_build`, where a compile in another checkout cannot change it. It
   fails when an asset is missing.
5. Merge the checksum PR. A push to `main` that changes the checksum file, for a version that has its tag, starts the
   `Publish to Hex` job of `release.yml`. It publishes the sources of the tag, which the NIFs were built from, with the
   checksum file of the merge. It compares the file with the release's `SHA256SUMS`, stops when they differ, loads the
   precompiled NIF of its runner, and runs `mix hex.publish --yes` in the GitHub environment `hex`, which only `main`
   can use. The job keeps no Hex key: the package has a workload identity on hex.pm for `rubas/whisper_cpp`, workflow
   `release.yml`, environment `hex`, and Hex trades the job's OIDC token for a short token that can only publish
   `whisper_cpp`.
6. The package has staged publishing on. The job ends with `Package staged for approval at <url>`, and an owner
   approves the release on hex.pm with their 2FA within 7 days. The job fails when the log says `Publishing failed` or
   `Publishing docs failed`, because `mix hex.publish` exits 0 when only the docs upload fails.
7. When the job fails for a cause outside the repo, such as hex.pm or the workload identity, fix it and re-run the job.
   It publishes the same tag. A cause in the tag needs a new patch version. A re-run keeps the workflow file of its run,
   so after a fix of the job itself, release a new patch version, or a package owner runs `mix hex.publish` from the
   tag with the checksum file of the merge.

A change that merges between the version bump and the checksum PR ships only with the next version. Hex versions are
immutable, so change the checksum file only in the checksum PR of a release.
