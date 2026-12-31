defmodule WhisperCpp.IntegrationTest do
  @moduledoc """
  End-to-end transcription test. Downloads `ggml-tiny.en.bin` and the
  multilingual `ggml-tiny.bin` (~75 MB each) on first run and caches them
  under `test/fixtures/`; the audio fixture ships pre-converted under
  `test/support/jfk.f32le.16k.pcm` so no ffmpeg is required.

  Tagged `:integration` so it is excluded from `mix test` by default.
  Run with `mix test --include integration`.
  """

  use ExUnit.Case, async: false

  alias WhisperCpp.Test.Fixtures

  @moduletag :integration
  @moduletag timeout: :timer.minutes(5)

  setup_all do
    {:ok, model_path: Fixtures.ensure_model!(), pcm: Fixtures.pcm!()}
  end

  test "available_devices lists cpu unless the build is coreml" do
    assert {:ok, %{backends: backends}} = WhisperCpp.available_devices()
    assert :cpu in backends or backends == [:coreml]
  end

  test "transcribes JFK with the tiny.en model", %{model_path: model, pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(model, device: :auto)

    {:ok, %WhisperCpp.Transcription{text: text, segments: segs}} =
      WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm}, language: "en", n_threads: 4)

    assert text =~ "country"
    assert text =~ "ask"
    refute segs == []
    [first | _] = segs
    assert first.start >= 0.0
    assert first.end > first.start
  end

  test "transcribe_slice shifts timestamps to absolute seconds", %{model_path: model, pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(model)

    {:ok, %WhisperCpp.Transcription{segments: segs}} =
      WhisperCpp.transcribe_slice(model_ref, pcm, {2.0, 6.0},
        language: "en",
        n_threads: 4
      )

    refute segs == []
    [first | _] = segs
    assert first.start >= 2.0
  end

  test "offset and duration window the timeline without VAD", %{model_path: model, pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(model)

    assert {:ok, %WhisperCpp.Transcription{segments: [first | _] = segs}} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm},
               language: "en",
               n_threads: 4,
               offset_ms: 2_000,
               duration_ms: 6_000
             )

    assert first.start >= 2.0
    assert List.last(segs).end <= 8.5
  end

  test "offset_ms detects the language on the window, not on the start of the buffer", %{pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(Fixtures.ensure_multilingual_model!())

    # 30 s of white noise before the English speech. tiny detects "nn" on
    # this noise, and "en" on silence, so silence would not show a
    # detection on the start of the buffer.
    :rand.seed(:exsss, {1, 2, 3})
    noise = for _ <- 1..(16_000 * 30), into: <<>>, do: <<(:rand.uniform() - 0.5) * 0.2::little-float-32>>
    buf = noise <> pcm
    buf_s = byte_size(buf) / 4 / 16_000

    assert {:ok, %WhisperCpp.Transcription{language: "en", text: text} = windowed} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, buf}, offset_ms: 30_000, n_threads: 4)

    assert {:ok, %WhisperCpp.Transcription{language: "en", text: ^text}} =
             WhisperCpp.transcribe_slice(model_ref, buf, {30.0, buf_s}, n_threads: 4)

    assert hd(windowed.segments).start >= 30.0
  end

  test "word_timestamps attaches per-word timings", %{model_path: model, pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(model)

    {:ok, %WhisperCpp.Transcription{segments: segs}} =
      WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm},
        language: "en",
        word_timestamps: true,
        n_threads: 4
      )

    [first | _] = segs
    assert is_list(first.words)
    assert Enum.all?(first.words, &match?(%WhisperCpp.Word{}, &1))
  end

  test "word timestamps follow the audio after a pause", %{model_path: model, pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(model)

    words = fn audio ->
      opts = [language: "en", word_timestamps: true, n_threads: 4]
      {:ok, %{segments: segs}} = WhisperCpp.transcribe(model_ref, {:pcm_f32, audio}, opts)
      Enum.flat_map(segs, & &1.words)
    end

    [first | _] = words.(pcm)

    # The clip lasts 11 s, so it starts at 30 s and at 19 s.
    for {lead, seconds} <- [{silence(30), 30}, {pcm <> silence(8), 19}] do
      again = (lead <> pcm) |> words.() |> Enum.reverse() |> Enum.find(&(&1.text == first.text))
      assert_in_delta again.start, seconds + first.start, 0.1
    end
  end

  test "no_speech_prob tells silence from speech with a language and a prompt", %{pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(Fixtures.ensure_multilingual_model!())

    for opts <- [[], [language: "en"], [language: "en", initial_prompt: "Berlin, London."]] do
      {:ok, %{segments: [silent | _]}} =
        WhisperCpp.transcribe(model_ref, {:pcm_f32, silence(5)}, [n_threads: 4] ++ opts)

      {:ok, %{segments: [spoken | _]}} =
        WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm}, [n_threads: 4] ++ opts)

      assert silent.no_speech_prob > spoken.no_speech_prob + 0.1
    end
  end

  @tag :tmp_dir
  test "a model whose weights do not fit in memory fails the load", %{model_path: model, tmp_dir: tmp_dir} do
    # An encoder width of 2^21 needs 400 TB, more than an address space
    # holds. A GPU without room for a real model fails the same way.
    <<head::binary-size(12), _n_audio_state::little-32, rest::binary>> = File.read!(model)
    path = Path.join(tmp_dir, "huge.bin")
    File.write!(path, [head, <<2 ** 21::little-32>>, rest])

    assert {:error, %WhisperCpp.Error{reason: :load_error}} = WhisperCpp.load_model(path)
  end

  @tag :tmp_dir
  test "a truncated model file fails the load", %{model_path: model, pcm: pcm, tmp_dir: tmp_dir} do
    # Without its last 1000 bytes, a file still has the header of each
    # tensor. The first tensor of tiny.en starts at byte 586_235.
    for size <- [File.stat!(model).size - 1000, 586_235] do
      assert {:error, %WhisperCpp.Error{reason: :load_error}} =
               model |> truncated_copy!(size, tmp_dir) |> WhisperCpp.load_model()
    end

    {:ok, model_ref} = WhisperCpp.load_model(model)
    vad = Fixtures.ensure_vad_model!()
    vad = truncated_copy!(vad, File.stat!(vad).size - 1000, tmp_dir)

    assert {:error, %WhisperCpp.Error{reason: :load_error}} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm}, vad_model_path: vad)
  end

  @tag :tmp_dir
  test "a model whose mel filters do not fit its encoder fails the load", %{model_path: model, tmp_dir: tmp_dir} do
    # The file starts with 12 numbers of 4 bytes, and the size of the mel
    # filters follows. tiny.en has 80 rows with 201 numbers of 4 bytes.
    row = 201 * 4

    <<head::binary-size(48), 80::little-32, 201::little-32, filters::binary-size(^row * 80), rest::binary>> =
      File.read!(model)

    for {rows, columns} <- [{81, 201}, {79, 201}, {80, 202}] do
      size = rows * columns * 4
      filters = binary_part(filters <> filters, 0, size)
      path = Path.join(tmp_dir, "mel.bin")
      File.write!(path, [head, <<rows::little-32, columns::little-32>>, filters, rest])

      assert {:error, %WhisperCpp.Error{reason: :load_error}} = WhisperCpp.load_model(path)
    end
  end

  test "a prompt with a long word returns a transcription", %{model_path: model, pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(model)

    # Chinese and Japanese have no spaces, so a whole prompt is one word.
    for prompt <- [String.duplicate("a", 100_000), String.duplicate("会议记录，", 200)] do
      assert {:ok, %WhisperCpp.Transcription{}} =
               WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm}, language: "en", initial_prompt: prompt, n_threads: 4)
    end
  end

  test "progress_pid receives whisper_progress messages", %{model_path: model, pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(model)
    parent = self()

    task =
      Task.async(fn ->
        WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm},
          language: "en",
          n_threads: 4,
          progress_pid: parent
        )
      end)

    Task.await(task, :timer.minutes(2))

    received = collect_progress([])
    refute received == []
    assert Enum.all?(received, &(&1 in 0..100))
    # consecutive duplicates are coalesced at the source
    assert received == Enum.dedup(received)
  end

  test "a pre-armed abort_handle returns an empty transcription", %{model_path: model, pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(model)
    handle = WhisperCpp.AbortHandle.new()
    WhisperCpp.AbortHandle.abort(handle)

    assert {:ok, %WhisperCpp.Transcription{text: "", segments: []}} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm},
               language: "en",
               n_threads: 4,
               abort_handle: handle
             )
  end

  test "an abort_handle raised during inference cancels it through the abort callback",
       %{model_path: model, pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(model)
    handle = WhisperCpp.AbortHandle.new()

    # whisper.cpp reports progress 0 before the first encoder pass and
    # polls the abort callback during and after it. Raising the flag on
    # that message needs no sleep. A missing or inert abort callback
    # (the whisper-rs 0.16.0 trampoline type confusion) returns the full
    # transcription instead.
    aborter =
      spawn_link(fn ->
        receive do
          {:whisper_progress, _} -> WhisperCpp.AbortHandle.abort(handle)
        end
      end)

    assert {:ok, %WhisperCpp.Transcription{text: "", segments: []}} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm},
               language: "en",
               n_threads: 4,
               abort_handle: handle,
               progress_pid: aborter
             )

    assert WhisperCpp.AbortHandle.aborted?(handle)
  end

  test "the inference stops when the caller is killed", %{model_path: model, pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(model)
    audio = {:pcm_f32, :binary.copy(pcm, 10)}
    opts = [language: "en", n_threads: 4]
    parent = self()

    caller = spawn(fn -> WhisperCpp.transcribe(model_ref, audio, [progress_pid: parent] ++ opts) end)
    assert_receive {:whisper_progress, 0}, :timer.minutes(1)
    Process.exit(caller, :kill)

    # The same work again, started later: by the time it is done, an
    # inference that ran on has reported 100.
    assert {:ok, %WhisperCpp.Transcription{}} = WhisperCpp.transcribe(model_ref, audio, opts)
    refute_received {:whisper_progress, 100}
  end

  if match?({:unix, :linux}, :os.type()) do
    @tag :tmp_dir
    test "a failed load frees the model", %{model_path: model, tmp_dir: tmp_dir} do
      path = truncated_copy!(model, File.stat!(model).size - 1000, tmp_dir)
      {:error, _} = WhisperCpp.load_model(path)
      baseline = rss_mb()

      for _ <- 1..5, do: {:error, _} = WhisperCpp.load_model(path)

      growth = rss_mb() - baseline
      assert growth < 100, "5 failed loads of a 75 MB model kept #{growth} MB"
    end

    test "progress sender threads exit after each call", %{model_path: model, pcm: pcm} do
      {:ok, model_ref} = WhisperCpp.load_model(model)
      parent = self()

      transcribe = fn ->
        {:ok, _} =
          WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm},
            language: "en",
            n_threads: 4,
            progress_pid: parent
          )
      end

      # Warm-up so lazily started BEAM/ggml thread pools do not count
      # against the baseline.
      transcribe.()
      Process.sleep(200)
      baseline = os_thread_count()

      for _ <- 1..5, do: transcribe.()
      Process.sleep(200)

      growth = os_thread_count() - baseline
      assert growth < 5, "leaked #{growth} OS threads across 5 progress_pid transcriptions"

      collect_progress([])
    end
  end

  test "language is validated against whisper.cpp's table", %{model_path: model, pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(model)

    # BCP 47 tags and unknown codes are rejected instead of silently
    # corrupting the decoder prompt.
    assert {:error, %WhisperCpp.Error{reason: :invalid_request} = error} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm}, language: "de-CH")

    assert error.message =~ "unknown language"

    # Embedded NUL bytes stay on the :invalid_request path; unchecked
    # they panic inside whisper-rs's CString conversion (:nif_panic).
    assert {:error, %WhisperCpp.Error{reason: :invalid_request}} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm}, language: "en" <> <<0>>)

    assert {:error, %WhisperCpp.Error{reason: :invalid_request}} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm},
               language: "en",
               initial_prompt: "context" <> <<0>>
             )

    # tiny.en is English-only: other languages are rejected, not ignored.
    assert {:error, %WhisperCpp.Error{reason: :invalid_request} = error} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm}, language: "de")

    assert error.message =~ "English-only"

    # nil and "auto" resolve to "en" on English-only models.
    assert {:ok, %WhisperCpp.Transcription{language: "en", segments: [_ | _]}} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm}, n_threads: 4)

    assert {:ok, %WhisperCpp.Transcription{language: "en"}} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm}, language: "auto", n_threads: 4)

    # A full language name reports its ISO code, also on a result with no
    # decoded segment (here: aborted before the first segment).
    handle = WhisperCpp.AbortHandle.new()
    WhisperCpp.AbortHandle.abort(handle)

    assert {:ok, %WhisperCpp.Transcription{language: "en", segments: []}} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm},
               language: "english",
               n_threads: 4,
               abort_handle: handle
             )
  end

  describe "built-in VAD" do
    setup do
      {:ok, vad_path: Fixtures.ensure_vad_model!()}
    end

    test "gates transcription on detected speech", %{model_path: model, pcm: pcm, vad_path: vad} do
      {:ok, model_ref} = WhisperCpp.load_model(model)

      assert {:ok, %WhisperCpp.Transcription{text: text, segments: [_ | _]}} =
               WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm},
                 language: "en",
                 n_threads: 4,
                 vad_model_path: vad
               )

      assert text =~ "country"
    end

    test "pure silence returns an empty transcription", %{model_path: model, vad_path: vad} do
      {:ok, model_ref} = WhisperCpp.load_model(model)
      silence = <<0::size(48_000 * 4)-unit(8)>>

      assert {:ok, %WhisperCpp.Transcription{text: "", segments: []}} =
               WhisperCpp.transcribe(model_ref, {:pcm_f32, silence},
                 language: "en",
                 n_threads: 4,
                 vad_model_path: vad,
                 vad_threshold: 0.9
               )
    end

    test "word timestamps stay within segment bounds", %{model_path: model, pcm: pcm, vad_path: vad} do
      {:ok, model_ref} = WhisperCpp.load_model(model)

      assert {:ok, %WhisperCpp.Transcription{segments: [_ | _] = segs}} =
               WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm},
                 language: "en",
                 n_threads: 4,
                 vad_model_path: vad,
                 word_timestamps: true
               )

      for seg <- segs, words = seg.words || [], word <- words do
        assert word.start >= seg.start - 0.2
        assert word.end <= seg.end + 0.2
      end
    end

    test "transcribe_slice keeps absolute timestamps", %{model_path: model, pcm: pcm, vad_path: vad} do
      {:ok, model_ref} = WhisperCpp.load_model(model)

      assert {:ok, %WhisperCpp.Transcription{segments: [first | _]}} =
               WhisperCpp.transcribe_slice(model_ref, pcm, {2.0, 8.0},
                 language: "en",
                 n_threads: 4,
                 vad_model_path: vad
               )

      assert first.start >= 2.0
      assert first.end <= 8.5
    end

    test "tuning options reach the detector", %{model_path: model, pcm: pcm, vad_path: vad} do
      {:ok, model_ref} = WhisperCpp.load_model(model)

      assert {:ok, %WhisperCpp.Transcription{segments: [_ | _], text: text}} =
               WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm},
                 language: "en",
                 n_threads: 4,
                 vad_model_path: vad,
                 vad_threshold: 0.3,
                 vad_min_speech_ms: 100,
                 vad_min_silence_ms: 50,
                 vad_speech_pad_ms: 60
               )

      assert text =~ "country"
    end

    test "offset and duration window the original timeline", %{
      model_path: model,
      pcm: pcm,
      vad_path: vad
    } do
      {:ok, model_ref} = WhisperCpp.load_model(model)

      # The JFK clip is ~11 s. Windowing to 2..8 s must yield absolute
      # timestamps inside that window even though VAD compresses the
      # audio whisper actually sees.
      assert {:ok, %WhisperCpp.Transcription{segments: [first | _] = segs}} =
               WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm},
                 language: "en",
                 n_threads: 4,
                 vad_model_path: vad,
                 offset_ms: 2_000,
                 duration_ms: 6_000
               )

      assert first.start >= 2.0
      assert List.last(segs).end <= 8.5
    end

    test "multi-span audio is stitched and remapped to the original timeline", %{
      model_path: model,
      pcm: pcm,
      vad_path: vad
    } do
      {:ok, model_ref} = WhisperCpp.load_model(model)

      # Two speech spans separated by 2 s of silence: VAD must produce
      # at least two spans, and the second span's words must land after
      # the silence gap on the original timeline (jfk is ~11 s).
      silence = <<0::size(16_000 * 2 * 4)-unit(8)>>
      doubled = pcm <> silence <> pcm

      assert {:ok, %WhisperCpp.Transcription{segments: [_ | _] = segs, text: text}} =
               WhisperCpp.transcribe(model_ref, {:pcm_f32, doubled},
                 language: "en",
                 n_threads: 4,
                 vad_model_path: vad
               )

      assert text =~ "country"
      assert List.last(segs).end > 13.0
      assert List.last(segs).end < 25.0
    end

    test "a missing VAD model file is rejected", %{model_path: model, pcm: pcm} do
      {:ok, model_ref} = WhisperCpp.load_model(model)

      assert {:error, %WhisperCpp.Error{reason: :invalid_request} = error} =
               WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm}, vad_model_path: "/nonexistent/vad.bin")

      assert error.message =~ "vad_model_path"
    end
  end

  test "beam search decodes correctly", %{model_path: model, pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(model)

    assert {:ok, %WhisperCpp.Transcription{text: text}} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm},
               language: "en",
               n_threads: 4,
               beam_size: 2
             )

    assert text =~ "country"
  end

  test "translate is rejected on English-only models", %{model_path: model, pcm: pcm} do
    {:ok, model_ref} = WhisperCpp.load_model(model)

    assert {:error, %WhisperCpp.Error{reason: :invalid_request} = error} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm}, translate: true)

    assert error.message =~ "English-only"
  end

  test "non-finite PCM samples are rejected", %{model_path: model} do
    {:ok, model_ref} = WhisperCpp.load_model(model)
    pcm = <<0.5::little-float-32, 0x7FC0_0000::little-32, 0.5::little-float-32>>

    assert {:error, %WhisperCpp.Error{reason: :invalid_request} = error} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm}, language: "en")

    assert error.message =~ "non-finite"
  end

  test "sub-window audio returns a clean result instead of aborting the node", %{model_path: model} do
    {:ok, model_ref} = WhisperCpp.load_model(model)

    # 0.1 s of silence: shorter than whisper.cpp's 30 s window. whisper.cpp
    # pads short inputs, so this must come back as {:ok, _}, never a
    # SIGABRT inside ggml that would take the BEAM node down.
    short_pcm = <<0::size(1_600 * 4)-unit(8)>>

    assert {:ok, %WhisperCpp.Transcription{}} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, short_pcm}, language: "en", n_threads: 4)

    # One sample: shorter than the 200-sample reflect pad of the mel
    # spectrogram. It returns an empty transcription. Without ASan this
    # test cannot detect an out-of-bounds read in the pad.
    assert {:ok, %WhisperCpp.Transcription{segments: []}} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, <<0.0::little-float-32>>}, language: "en")

    assert {:error, %WhisperCpp.Error{reason: :invalid_request}} =
             WhisperCpp.transcribe(model_ref, {:pcm_f32, ""}, language: "en")
  end

  test "audio too short for language detection returns an empty transcription on a multilingual model" do
    {:ok, model_ref} = WhisperCpp.load_model(Fixtures.ensure_multilingual_model!())

    # Up to 40 samples the mel spectrogram has no frame to detect a
    # language on; 41 samples has one frame.
    for samples <- [1, 40, 41] do
      pcm = :binary.copy(<<0.0::little-float-32>>, samples)

      assert {:ok, %WhisperCpp.Transcription{text: "", segments: [], language: ""}} =
               WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm})

      assert {:ok, %WhisperCpp.Transcription{text: "", segments: [], language: "de"}} =
               WhisperCpp.transcribe(model_ref, {:pcm_f32, pcm}, language: "german")
    end
  end

  defp collect_progress(acc) do
    receive do
      {:whisper_progress, pct} -> collect_progress([pct | acc])
    after
      0 -> Enum.reverse(acc)
    end
  end

  defp silence(seconds), do: <<0::size(16_000 * seconds * 4)-unit(8)>>

  defp truncated_copy!(path, size, dir) do
    copy = Path.join(dir, Path.basename(path))
    File.write!(copy, binary_part(File.read!(path), 0, size))
    copy
  end

  defp rss_mb do
    [_, kb] = Regex.run(~r/^VmRSS:\s*(\d+)/m, File.read!("/proc/self/status"))
    div(String.to_integer(kb), 1024)
  end

  defp os_thread_count do
    [_, count] = Regex.run(~r/^Threads:\s*(\d+)$/m, File.read!("/proc/self/status"))
    String.to_integer(count)
  end
end
