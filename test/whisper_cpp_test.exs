defmodule WhisperCppTest do
  @moduledoc """
  Tests for the public `WhisperCpp` API: argument validation paths,
  transcription / segment / word payload mapping, and the
  `transcribe_slice/4` range-validation contract. Covers everything that
  can be checked without a loaded NIF; end-to-end behaviour lives in
  `test/integration_test.exs`.
  """

  use ExUnit.Case, async: true

  alias WhisperCpp.Error

  doctest WhisperCpp

  describe "load_model/2 validation" do
    test "rejects non-string paths" do
      assert {:error, %Error{reason: :invalid_request}} = WhisperCpp.load_model(123)
    end

    test "rejects empty paths" do
      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.load_model("   ")

      assert msg =~ "non-empty"
    end

    test "rejects a path that is not valid UTF-8" do
      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.load_model(<<0xFF, 0xFE>>)

      assert msg =~ "UTF-8"
    end

    test "rejects unknown options" do
      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.load_model("/tmp/whatever.bin", made_up: true)

      assert msg =~ "unknown option"
    end

    test "rejects invalid device" do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.load_model("/tmp/whatever.bin", device: :tpu)
    end
  end

  describe "transcribe/3 validation" do
    test "rejects non-model first argument" do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(%{not: :a_model}, "/tmp/audio.wav")
    end

    test "rejects audio with wrong byte alignment" do
      fake_model = %WhisperCpp.Model{
        ref: make_ref(),
        path: "fake",
        sampling_rate: 16_000,
        multilingual: false,
        n_vocab: 51_864,
        device: :cpu
      }

      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe(fake_model, {:pcm_f32, <<1, 2, 3>>})

      assert msg =~ "multiple of 4"
    end

    test "rejects empty PCM" do
      fake_model = %WhisperCpp.Model{
        ref: make_ref(),
        path: "fake",
        sampling_rate: 16_000,
        multilingual: false,
        n_vocab: 51_864,
        device: :cpu
      }

      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe(fake_model, {:pcm_f32, <<>>})

      assert msg =~ "empty"
    end

    test "rejects unknown options" do
      fake_model = %WhisperCpp.Model{
        ref: make_ref(),
        path: "fake",
        sampling_rate: 16_000,
        multilingual: false,
        n_vocab: 51_864,
        device: :cpu
      }

      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(fake_model, {:pcm_f32, <<0, 0, 0, 0>>}, made_up: true)
    end

    test "rejects bare binary input (typo'd path protection)" do
      fake_model = %WhisperCpp.Model{
        ref: make_ref(),
        path: "fake",
        sampling_rate: 16_000,
        multilingual: false,
        n_vocab: 51_864,
        device: :cpu
      }

      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe(fake_model, <<1, 2, 3, 4>>)

      assert msg =~ "{:pcm_f32, binary}"
    end

    test "rejects a string path (PCM-only contract)" do
      fake_model = %WhisperCpp.Model{
        ref: make_ref(),
        path: "fake",
        sampling_rate: 16_000,
        multilingual: false,
        n_vocab: 51_864,
        device: :cpu
      }

      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe(fake_model, "/some/audio.mp3")

      assert msg =~ "{:pcm_f32, binary}"
      assert msg =~ "decode files upstream"
    end
  end

  describe "transcribe/3 decoding option validation" do
    setup do
      {:ok,
       model: %WhisperCpp.Model{
         ref: make_ref(),
         path: "fake",
         sampling_rate: 16_000,
         multilingual: false,
         n_vocab: 51_864,
         device: :cpu
       },
       pcm: {:pcm_f32, <<0.0::little-float-32>>}}
    end

    test "rejects temperature above whisper's ladder ceiling", %{model: model, pcm: pcm} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(model, pcm, temperature: 1.5)
    end

    test "rejects thread counts past the GGML abort threshold", %{model: model, pcm: pcm} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(model, pcm, n_threads: 1_000)
    end

    test "rejects decoder counts past WHISPER_MAX_DECODERS", %{model: model, pcm: pcm} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(model, pcm, beam_size: 9)

      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(model, pcm, best_of: 9)
    end

    test "rejects integers past u32 and floats past f32", %{model: model, pcm: pcm} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(model, pcm, offset_ms: 5_000_000_000)

      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(model, pcm, logprob_thold: -1.0e300)
    end

    test "rejects integer thresholds outside i64", %{model: model, pcm: pcm} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(model, pcm, logprob_thold: 9_223_372_036_854_775_808)

      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(model, pcm, no_speech_thold: -9_223_372_036_854_775_809)
    end

    test "rejects a progress pid on another node", %{model: model, pcm: pcm} do
      node = "other@host"
      remote_pid = :erlang.binary_to_term(<<131, 88, 119, byte_size(node), node::binary, 1::32, 0::32, 1::32>>)

      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe(model, pcm, progress_pid: remote_pid)

      assert msg =~ "progress_pid"
    end

    test "rejects invalid UTF-8 in string options", %{model: model, pcm: pcm} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(model, pcm, language: <<0xFF, 0xFE>>)
    end

    test "rejects non-keyword option lists", %{model: model, pcm: pcm} do
      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe(model, pcm, [:bogus])

      assert msg =~ "keyword list"
    end
  end

  describe "transcribe/3 VAD option validation" do
    setup do
      {:ok,
       model: %WhisperCpp.Model{
         ref: make_ref(),
         path: "fake",
         sampling_rate: 16_000,
         multilingual: false,
         n_vocab: 51_864,
         device: :cpu
       },
       pcm: {:pcm_f32, <<0.0::little-float-32>>}}
    end

    test "rejects out-of-range vad_threshold", %{model: model, pcm: pcm} do
      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe(model, pcm, vad_model_path: "m.bin", vad_threshold: 1.5)

      assert msg =~ "vad_threshold"
    end

    test "rejects non-positive vad_min_speech_ms", %{model: model, pcm: pcm} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(model, pcm, vad_model_path: "m.bin", vad_min_speech_ms: 0)
    end

    test "rejects non-string vad_model_path", %{model: model, pcm: pcm} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(model, pcm, vad_model_path: 123)
    end

    test "rejects vad tuning without a vad model", %{model: model, pcm: pcm} do
      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe(model, pcm, vad_threshold: 0.7)

      assert msg =~ "no effect without :vad_model_path"
    end

    test "rejects duration_ms of zero", %{model: model, pcm: pcm} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe(model, pcm, duration_ms: 0)
    end
  end

  describe "transcribe_slice/4 short windows" do
    setup do
      {:ok,
       model: %WhisperCpp.Model{
         ref: make_ref(),
         path: "fake",
         sampling_rate: 16_000,
         multilingual: false,
         n_vocab: 51_864,
         device: :cpu
       },
       buffer: <<0::size(16_000 * 5 * 4)-unit(8)>>}
    end

    test "validates options before short-circuiting", %{model: model, buffer: buffer} do
      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe_slice(model, buffer, {0.0, 0.1}, bogus: 1)

      assert msg =~ "unknown option"
    end

    test "rejects short windows past the end of the buffer", %{model: model, buffer: buffer} do
      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe_slice(model, buffer, {100.0, 100.2})

      assert msg =~ "past the end"
    end

    test "rejects misaligned buffers on the short path", %{model: model} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe_slice(model, <<1, 2, 3>>, {0.0, 0.1})
    end

    test "keeps the pinned language on the empty result", %{buffer: buffer} do
      multilingual = %WhisperCpp.Model{
        ref: make_ref(),
        path: "fake",
        sampling_rate: 16_000,
        multilingual: true,
        n_vocab: 51_865,
        device: :cpu
      }

      assert {:ok, %WhisperCpp.Transcription{text: "", segments: [], language: "de"}} =
               WhisperCpp.transcribe_slice(multilingual, buffer, {0.0, 0.1}, language: "de")
    end

    test "rejects Cantonese on a multilingual model without it", %{model: model, buffer: buffer} do
      tiny = %{model | multilingual: true, n_vocab: 51_865}

      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe_slice(tiny, buffer, {0.0, 0.1}, language: "yue")

      assert msg =~ "Cantonese"

      assert {:ok, %WhisperCpp.Transcription{language: "yue"}} =
               WhisperCpp.transcribe_slice(%{tiny | n_vocab: 51_866}, buffer, {0.0, 0.1}, language: "yue")
    end

    test "rejects non-finite samples inside the short window only", %{model: model} do
      silence = <<0::size(16_000 * 4)-unit(8)>>

      for bad <- [<<0, 0, 0xC0, 0x7F>>, <<0, 0, 0x80, 0x7F>>, <<0, 0, 0x80, 0xFF>>] do
        buffer = silence <> bad <> silence

        assert {:error, %Error{reason: :invalid_request, message: msg, details: %{"sample_index" => "1000"}}} =
                 WhisperCpp.transcribe_slice(model, buffer, {0.9375, 1.0375})

        assert msg =~ "non-finite"

        assert {:ok, %WhisperCpp.Transcription{text: ""}} =
                 WhisperCpp.transcribe_slice(model, buffer, {0.0, 0.1})
      end
    end

    test "reports the language an empty native result reports", %{model: english_only, buffer: buffer} do
      multilingual = %{english_only | multilingual: true}

      for {model, language, expected} <- [
            {english_only, nil, "en"},
            {english_only, "auto", "en"},
            {english_only, "en", "en"},
            {english_only, "english", "en"},
            {multilingual, nil, ""},
            {multilingual, "auto", ""},
            {multilingual, "german", "de"}
          ] do
        assert {:ok, %WhisperCpp.Transcription{language: ^expected}} =
                 WhisperCpp.transcribe_slice(model, buffer, {0.0, 0.1}, language: language)
      end
    end

    test "applies model semantics on the short path", %{model: model, buffer: buffer} do
      # `model` is English-only: requests the native path rejects must
      # not succeed just because the window is short.
      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe_slice(model, buffer, {0.0, 0.1}, translate: true)

      assert msg =~ "English-only"

      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe_slice(model, buffer, {0.0, 0.1}, language: "klingon")

      assert msg =~ "unknown language"

      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe_slice(model, buffer, {0.0, 0.1}, language: "de")

      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe_slice(model, buffer, {0.0, 0.1}, vad_model_path: "/nonexistent/vad.bin")
    end
  end

  describe "transcribe_slice/4" do
    setup do
      {:ok,
       model: %WhisperCpp.Model{
         ref: make_ref(),
         path: "fake",
         sampling_rate: 16_000,
         multilingual: false,
         n_vocab: 51_864,
         device: :cpu
       },
       samples: :binary.copy(<<0::little-float-32>>, 16_000 * 5)}
    end

    test "returns empty transcription for slices under 0.3 s", %{model: m, samples: s} do
      assert {:ok, %WhisperCpp.Transcription{text: "", segments: [], duration_s: dur}} =
               WhisperCpp.transcribe_slice(m, s, {0.0, 0.1})

      assert_in_delta dur, 0.1, 1.0e-6
    end

    test "rejects negative start", %{model: m, samples: s} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe_slice(m, s, {-1.0, 2.0})
    end

    test "rejects inverted range (end before start)", %{model: m, samples: s} do
      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe_slice(m, s, {0.5, 0.4})

      assert msg =~ "greater than start"
    end

    test "rejects zero-length range", %{model: m, samples: s} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe_slice(m, s, {1.0, 1.0})
    end

    test "rejects fully-negative range", %{model: m, samples: s} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe_slice(m, s, {-1.0, -0.9})
    end

    test "rejects a window past the buffer end", %{model: m, samples: s} do
      # samples = 5 seconds; ask for [4.5, 7.0) which extends past the
      # buffer.
      assert {:error, %Error{reason: :invalid_request, message: msg}} =
               WhisperCpp.transcribe_slice(m, s, {4.5, 7.0})

      assert msg =~ "past the end"
    end

    test "rejects an end time too large to convert to samples", %{model: m, samples: s} do
      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe_slice(m, s, {0.0, 1.0e308})

      assert {:error, %Error{reason: :invalid_request}} =
               WhisperCpp.transcribe_slice(m, s, {0.0, Integer.pow(10, 400)})
    end

    test "accepts a short window that ends at the buffer end", %{model: m, samples: s} do
      assert {:ok, %WhisperCpp.Transcription{text: ""}} =
               WhisperCpp.transcribe_slice(m, s, {4.90003125, 5.0})
    end
  end

  describe "build_transcription/2" do
    test "concatenates space-prefixed segments without doubling spaces" do
      payload = %{
        language: "en",
        duration_s: 1.5,
        segments: [
          %{
            text: " Hello",
            start: 0.0,
            end: 0.5,
            no_speech_prob: 0.1,
            avg_logprob: -0.3,
            tokens: [1, 2],
            words: nil
          },
          %{
            text: " world",
            start: 0.6,
            end: 1.2,
            no_speech_prob: 0.1,
            avg_logprob: -0.4,
            tokens: [3, 4],
            words: nil
          }
        ]
      }

      transcription = WhisperCpp.build_transcription(payload, 0.0)
      assert transcription.text == "Hello world"
      assert transcription.language == "en"
      assert [%{text: " Hello"}, %{text: " world"}] = transcription.segments
    end

    test "shifts timestamps by offset" do
      payload = %{
        language: "en",
        duration_s: 1.0,
        segments: [
          %{
            text: "hi",
            start: 0.1,
            end: 0.5,
            no_speech_prob: 0.0,
            avg_logprob: -0.2,
            tokens: [1],
            words: [%{text: "hi", start: 0.1, end: 0.5, probability: 0.9}]
          }
        ]
      }

      transcription = WhisperCpp.build_transcription(payload, 5.0)
      [seg] = transcription.segments
      assert_in_delta seg.start, 5.1, 1.0e-6
      assert_in_delta seg.end, 5.5, 1.0e-6
      [w] = seg.words
      assert_in_delta w.start, 5.1, 1.0e-6
    end
  end
end
