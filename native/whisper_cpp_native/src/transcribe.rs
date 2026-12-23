//! Run-one-transcription glue between the NIF entry point and
//! `whisper-rs`. Owns the decoding strategy, parameter setting, and
//! segment/word collection.

use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, PoisonError, mpsc};

use crate::errors::{NativeError, inference_error, invalid_request};
use crate::vad::{self, VadOutcome};
use rustler::{Encoder, LocalPid, NifMap, OwnedEnv};
use whisper_rs::{FullParams, SamplingStrategy, WhisperState};

/// The options of one call, as `WhisperCpp` hands them over.
#[derive(NifMap)]
pub(crate) struct TranscribeRequest {
    pub(crate) language: Option<String>,
    pub(crate) translate: bool,
    pub(crate) initial_prompt: Option<String>,
    pub(crate) word_timestamps: bool,
    pub(crate) beam_size: Option<u32>,
    pub(crate) best_of: Option<u32>,
    pub(crate) temperature: Option<f32>,
    pub(crate) n_threads: Option<u32>,
    pub(crate) n_max_text_ctx: Option<u32>,
    pub(crate) offset_ms: Option<u32>,
    pub(crate) duration_ms: Option<u32>,
    pub(crate) no_speech_thold: Option<f32>,
    pub(crate) logprob_thold: Option<f32>,
    pub(crate) suppress_blank: Option<bool>,
    pub(crate) suppress_non_speech_tokens: Option<bool>,
    pub(crate) single_segment: Option<bool>,
    pub(crate) vad_model_path: Option<String>,
    pub(crate) vad_threshold: Option<f32>,
    pub(crate) vad_min_speech_ms: Option<u32>,
    pub(crate) vad_min_silence_ms: Option<u32>,
    pub(crate) vad_speech_pad_ms: Option<u32>,
}

/// The samples that `:offset_ms`/`:duration_ms` select from the buffer of
/// the caller.
#[derive(Debug)]
pub(crate) struct Window {
    pub(crate) samples: Vec<f32>,
    /// First sample of the window in the buffer.
    pub(crate) start: usize,
    /// Length of the whole buffer in samples.
    pub(crate) buffer_len: usize,
}

#[derive(NifMap)]
pub(crate) struct WordResult {
    pub(crate) text: String,
    pub(crate) start: f32,
    pub(crate) end: f32,
    pub(crate) probability: f32,
}

#[derive(NifMap)]
pub(crate) struct SegmentResult {
    pub(crate) text: String,
    pub(crate) start: f32,
    pub(crate) end: f32,
    pub(crate) no_speech_prob: f32,
    pub(crate) avg_logprob: f32,
    pub(crate) tokens: Vec<u32>,
    pub(crate) words: Option<Vec<WordResult>>,
}

#[derive(NifMap)]
pub(crate) struct TranscriptionResult {
    pub(crate) language: String,
    pub(crate) duration_s: f32,
    pub(crate) segments: Vec<SegmentResult>,
}

impl TranscriptionResult {
    /// A result without segments reports the resolved request, or "" when
    /// auto-detection never ran.
    fn empty(language: Option<String>, duration_s: f32) -> Self {
        Self {
            language: language.unwrap_or_default(),
            duration_s,
            segments: Vec::new(),
        }
    }
}

/// Saturating cast for `u32` count-like values handed to whisper-rs
/// APIs that use `i32`. Realistic values (thread counts, beam sizes,
/// millisecond offsets) never overflow.
#[inline]
pub(crate) fn u32_to_i32(n: u32) -> i32 {
    i32::try_from(n).unwrap_or(i32::MAX)
}

const LARGE_V3_N_VOCAB: usize = 51_866;

/// Resolve the caller's language request against whisper.cpp's language
/// table and the loaded model to its ISO code (`"german"` becomes
/// `"de"`). `Ok(None)` means auto-detect.
///
/// English-only checkpoints never auto-detect: whisper.cpp's detection
/// pass scores language tokens the model was not trained with, so `nil`
/// and `"auto"` resolve to `"en"` and any other language is rejected.
///
/// Cantonese came with large-v3. In an older vocabulary, whisper.cpp takes
/// the next token for it, which is `<|translate|>`, and returns English.
pub(crate) fn resolve_language(
    requested: Option<&str>,
    multilingual: bool,
    n_vocab: usize,
) -> Result<Option<String>, NativeError> {
    match requested {
        None | Some("auto") => {
            if multilingual {
                Ok(None)
            } else {
                Ok(Some("en".to_owned()))
            }
        }
        Some(lang) => {
            // Check NUL before `get_lang_id`: whisper-rs builds a CString
            // from the value and panics on embedded NUL bytes.
            let code = if lang.contains('\0') {
                None
            } else {
                whisper_rs::get_lang_id(lang).and_then(whisper_rs::get_lang_str)
            };
            let Some(code) = code else {
                return Err(invalid_request(format!(
                    "unknown language {lang:?}; pass an ISO 639-1 code whisper.cpp \
                     supports (e.g. \"de\"), a full language name (\"german\"), or \"auto\""
                )));
            };
            if !multilingual && code != "en" {
                return Err(invalid_request(format!(
                    "model is English-only; language {lang:?} is unavailable \
                     (use \"en\", \"auto\", or omit the option)"
                )));
            }
            if code == "yue" && n_vocab < LARGE_V3_N_VOCAB {
                return Err(invalid_request(
                    "model does not know Cantonese; use a large-v3 or large-v3-turbo model",
                ));
            }
            Ok(Some(code.to_owned()))
        }
    }
}

/// Build a `FullParams` from the request. Sampling strategy is beam-search
/// when `beam_size > 1`, otherwise greedy. `language: None` selects
/// whisper.cpp's auto-detection.
fn build_params<'a>(req: &'a TranscribeRequest, language: Option<&'a str>) -> FullParams<'a, 'a> {
    // whisper.cpp's default: 5 sampling candidates on the
    // temperature-fallback passes, in both greedy and beam mode.
    let best_of = u32_to_i32(req.best_of.unwrap_or(5));
    let strategy = match req.beam_size {
        Some(n) if n > 1 => SamplingStrategy::BeamSearch {
            beam_size: u32_to_i32(n),
            patience: -1.0,
        },
        _ => SamplingStrategy::Greedy { best_of },
    };

    let mut params = FullParams::new(strategy);
    // The constructor only writes the chosen strategy's struct, but
    // whisper.cpp reads greedy.best_of for fallback passes regardless.
    params.set_greedy_best_of(best_of);

    if let Some(t) = req.n_threads {
        params.set_n_threads(u32_to_i32(t));
    }
    if let Some(c) = req.n_max_text_ctx {
        params.set_n_max_text_ctx(u32_to_i32(c));
    }
    if let Some(t) = req.temperature {
        params.set_temperature(t);
    }
    if let Some(v) = req.no_speech_thold {
        params.set_no_speech_thold(v);
    }
    if let Some(v) = req.logprob_thold {
        params.set_logprob_thold(v);
    }
    if let Some(b) = req.suppress_blank {
        params.set_suppress_blank(b);
    }
    if let Some(b) = req.suppress_non_speech_tokens {
        params.set_suppress_nst(b);
    }
    if let Some(b) = req.single_segment {
        params.set_single_segment(b);
    }
    if req.translate {
        params.set_translate(true);
    }
    // `None` clears whisper.cpp's "en" default and turns on auto-detection.
    params.set_language(language);
    if let Some(ref prompt) = req.initial_prompt {
        params.set_initial_prompt(prompt);
    }

    params.set_token_timestamps(req.word_timestamps);

    params
}

/// Select the sample range that `:offset_ms`/`:duration_ms` describe on
/// the buffer, clamped to its length.
pub(crate) fn window(
    offset_ms: Option<u32>,
    duration_ms: Option<u32>,
    n_samples: usize,
) -> (usize, usize) {
    const SAMPLES_PER_MS: usize = 16;
    let start = (offset_ms.unwrap_or(0) as usize * SAMPLES_PER_MS).min(n_samples);
    let end = match duration_ms {
        Some(d) => start
            .saturating_add(d as usize * SAMPLES_PER_MS)
            .min(n_samples),
        None => n_samples,
    };
    (start, end)
}

/// Build the check that whisper.cpp polls: true once the caller raised its
/// abort handle or died. The BEAM lets a dirty NIF run on after its process
/// was killed, so nothing else stops an inference that nobody waits for.
pub(crate) fn cancel_check(
    abort_flag: Option<Arc<AtomicBool>>,
    caller: LocalPid,
) -> impl Fn() -> bool + 'static {
    // `enif_is_process_alive` is thread-safe and reads nothing from the
    // env, so the check may run on any thread of whisper.cpp.
    let env = OwnedEnv::new();
    move || {
        abort_flag
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::SeqCst))
            || !env.run(|env| env.is_process_alive(caller))
    }
}

/// Wire the cancellation and the optional progress callback onto the
/// `FullParams`.
///
/// Progress messages cannot be sent directly from the callback because
/// it fires on the dirty-CPU scheduler thread where
/// `OwnedEnv::send_and_clear` panics. A dedicated sender thread owns
/// the `OwnedEnv` and reads percentages off an `mpsc` channel; the
/// callback only forwards new values. The closure owns the channel's
/// only `Sender`, and the vendored whisper-rs frees the abort and
/// progress closures it installs when `FullParams` drops (inside
/// `state.full`), so the channel closes there and the thread exits.
fn install_callbacks(
    params: &mut FullParams<'_, '_>,
    cancelled: Rc<impl Fn() -> bool + 'static>,
    progress_pid: Option<LocalPid>,
) {
    params.set_abort_callback_safe(move || cancelled());

    let Some(pid) = progress_pid else { return };
    let (tx, rx) = mpsc::channel::<i32>();
    std::thread::spawn(move || {
        let mut owned = OwnedEnv::new();
        while let Ok(pct) = rx.recv() {
            let _ = owned.send_and_clear(&pid, |env| {
                let tag =
                    rustler::Atom::from_str(env, "whisper_progress").expect("atom name is valid");
                (tag, pct).encode(env)
            });
        }
    });
    let mut last: i32 = -1;
    params.set_progress_callback_safe(move |pct: i32| {
        // whisper.cpp can report past 100 on its last chunk; the
        // documented contract is 0..=100.
        let pct = pct.clamp(0, 100);
        if pct == last {
            return;
        }
        last = pct;
        // Receiver thread has exited if this errors; nothing to do.
        let _ = tx.send(pct);
    });
}

/// Transcribe the window of a PCM buffer. The context mutex is held only long
/// enough to call `create_state()`; `WhisperState` then carries its own
/// `Arc<WhisperInnerContext>`, so parallel transcribes on one loaded
/// model do not serialise.
pub(crate) fn transcribe_one(
    model: &crate::WhisperResource,
    window: Window,
    request: &TranscribeRequest,
    cancelled: impl Fn() -> bool + 'static,
    progress_pid: Option<LocalPid>,
) -> Result<TranscriptionResult, NativeError> {
    let token_eot = model.token_eot;
    let language = resolve_language(
        request.language.as_deref(),
        model.multilingual,
        model.n_vocab,
    )?;

    if request.translate && !model.multilingual {
        return Err(invalid_request(
            "model is English-only; translate has nothing to translate from",
        ));
    }

    // whisper-rs's `set_initial_prompt` panics on embedded NUL bytes
    // (CString conversion); reject them as a caller error instead.
    if let Some(ref prompt) = request.initial_prompt
        && prompt.contains('\0')
    {
        return Err(invalid_request("initial_prompt must not contain NUL bytes"));
    }

    // The NIF cuts the window on the original timeline and does not use the
    // offset of whisper.cpp, which windows the decode but not the language
    // detection and, with VAD, would window the silence-stripped buffer.
    let Window {
        samples,
        start: win_start,
        buffer_len,
    } = window;
    #[allow(clippy::cast_precision_loss)]
    let duration_s = buffer_len as f32 / 16_000.0_f32;

    // VAD runs before any whisper state exists: silence-only audio
    // returns the documented empty transcription without paying for an
    // encoder pass. Whisper only sees the filtered copy, so the original
    // buffer is freed instead of held through the whole inference.
    let (inference_samples, vad_ranges) = if let Some(ref path) = request.vad_model_path {
        match vad::filter_speech(path, request, &samples, win_start)? {
            // No detection ran; report the resolved request or none.
            VadOutcome::NoSpeech => {
                return Ok(TranscriptionResult::empty(language, duration_s));
            }
            VadOutcome::Speech { filtered, ranges } => {
                drop(samples);
                (filtered, Some(ranges))
            }
        }
    } else {
        (samples, None)
    };

    // whisper.cpp polls the abort callback only inside `full()`; honour
    // a cancellation before the call or during the VAD pass before paying
    // for the encoder.
    if cancelled() {
        return Ok(TranscriptionResult::empty(language, duration_s));
    }

    // whisper.cpp detects the language before it checks the length. Up to
    // 40 samples the mel spectrogram has no frame (`n_len_org = 1 +
    // (n - 200) / 160` is 0), so detection and `full()` fail. With a pinned
    // language the same audio decodes to nothing; return that result. An
    // empty window gives that result too, because whisper-rs rejects it.
    if inference_samples.is_empty() || (language.is_none() && inference_samples.len() <= 40) {
        return Ok(TranscriptionResult::empty(language, duration_s));
    }

    let mut state: WhisperState = {
        let ctx_guard = model.ctx.lock().unwrap_or_else(PoisonError::into_inner);
        ctx_guard
            .as_ref()
            .expect("whisper context is only taken in Drop")
            .create_state()
            .map_err(|e| inference_error(format!("failed to create whisper state: {e}")))?
    };

    let mut params = build_params(request, language.as_deref());
    let cancelled = Rc::new(cancelled);
    install_callbacks(&mut params, Rc::clone(&cancelled), progress_pid);

    // After a cancellation, fall through and return the segments produced
    // before it as a partial result.
    if let Err(e) = state.full(params, &inference_samples)
        && !cancelled()
    {
        return Err(inference_error(format!("whisper.cpp full() failed: {e}")));
    }

    let n_segments = usize::try_from(state.full_n_segments()).unwrap_or(0);

    // With no decoded segments there was no detection: report the resolved
    // request (or "" when auto-detect found nothing to detect) instead of
    // the state's lang_id default, which reads as a fabricated "en".
    let language = if n_segments == 0 {
        language.unwrap_or_default()
    } else {
        whisper_rs::get_lang_str(state.full_lang_id_from_state())
            .map(str::to_owned)
            .or(language)
            .unwrap_or_default()
    };

    let words = request
        .word_timestamps
        .then(|| WordSplit::for_output(&language, request.translate));
    let mut segments = Vec::with_capacity(n_segments);
    for seg in state.as_iter() {
        segments.push(extract_segment(&seg, words, token_eot)?);
    }

    // Report times on the original timeline. The VAD ranges carry the
    // window origin; without VAD whisper saw the window from its start.
    #[allow(clippy::cast_precision_loss)]
    let win_start_s = win_start as f32 / 16_000.0_f32;
    let to_original = |t: f32| match vad_ranges {
        Some(ref ranges) => vad::remap_seconds(ranges, t),
        None => t + win_start_s,
    };
    for seg in &mut segments {
        seg.start = to_original(seg.start);
        seg.end = to_original(seg.end);
        if let Some(ref mut words) = seg.words {
            for word in words {
                word.start = to_original(word.start);
                word.end = to_original(word.end);
            }
        }
    }

    Ok(TranscriptionResult {
        language,
        duration_s,
        segments,
    })
}

fn extract_segment(
    seg: &whisper_rs::WhisperSegment<'_>,
    words: Option<WordSplit>,
    token_eot: u32,
) -> Result<SegmentResult, NativeError> {
    let text = seg
        .to_str_lossy()
        .map(std::borrow::Cow::into_owned)
        .map_err(|e| inference_error(format!("failed to read segment text: {e}")))?;

    let start = cs_to_s(seg.start_timestamp());
    let end = cs_to_s(seg.end_timestamp());
    let no_speech_prob = seg.no_speech_probability();
    let n_tokens = seg.n_tokens();
    let token_cap = usize::try_from(n_tokens).unwrap_or(0);

    let mut tokens = Vec::with_capacity(token_cap);
    let mut total_logprob = 0.0_f32;
    let mut counted: u32 = 0;
    let mut word_tokens: Option<Vec<WordToken>> = words.map(|_| Vec::new());

    for t in 0..n_tokens {
        let Some(tok) = seg.get_token(t) else {
            continue;
        };
        let data = tok.token_data();
        let id = data.id;

        // Keep only text tokens: `id < token_eot` is the text/non-text boundary.
        if let Ok(u) = u32::try_from(id)
            && u < token_eot
        {
            tokens.push(u);
        }

        total_logprob += data.plog;
        counted += 1;

        if let Some(ref mut buf) = word_tokens {
            buf.push(WordToken {
                bytes: tok.to_bytes().map_or_default(<[u8]>::to_vec),
                t0: data.t0,
                t1: data.t1,
                p: data.p,
            });
        }
    }

    let words_acc = word_tokens
        .zip(words)
        .map(|(t, split)| assemble_words(t, split));

    #[allow(clippy::cast_precision_loss)]
    let avg_logprob = if counted > 0 {
        total_logprob / counted as f32
    } else {
        0.0
    };

    Ok(SegmentResult {
        text,
        start,
        end,
        no_speech_prob,
        avg_logprob,
        tokens,
        words: words_acc,
    })
}

/// One decoded token as fed to word assembly: raw text bytes plus
/// whisper.cpp's token-level timing and probability.
struct WordToken {
    bytes: Vec<u8>,
    t0: i64,
    t1: i64,
    p: f32,
}

/// Where word assembly starts a new word.
#[derive(Clone, Copy, Debug, PartialEq)]
enum WordSplit {
    /// At a token with a leading space.
    Space,
    /// At every token that does not continue a split codepoint.
    Codepoint,
}

impl WordSplit {
    /// Scripts without spaces between words split per token, like OpenAI
    /// whisper does for zh, ja, th, lo, my, and yue. A translation emits
    /// English whatever the source language.
    fn for_output(language: &str, translate: bool) -> Self {
        if !translate && matches!(language, "zh" | "ja" | "th" | "lo" | "my" | "yue") {
            Self::Codepoint
        } else {
            Self::Space
        }
    }
}

/// Punctuation that OpenAI whisper's `merge_punctuations` appends to the
/// previous word.
const APPENDED_PUNCTUATION: &str = "\"'.。,，!！?？:：”)]}、";

/// True when `bytes` is non-empty UTF-8 made only of chars in `set`.
fn only_chars(bytes: &[u8], set: &str) -> bool {
    std::str::from_utf8(bytes).is_ok_and(|s| !s.is_empty() && s.chars().all(|c| set.contains(c)))
}

/// Group decoded tokens into words. Token bytes are accumulated raw and
/// converted to UTF-8 once per finished word: Whisper's BPE regularly
/// splits a multibyte character across two tokens, so converting each
/// token on its own corrupts it (e.g. "schön" becomes "sch\u{FFFD}\u{FFFD}n").
fn assemble_words(tokens: Vec<WordToken>, split: WordSplit) -> Vec<WordResult> {
    struct WordAcc {
        bytes: Vec<u8>,
        start: f32,
        end: f32,
        probability: f32,
    }

    impl WordAcc {
        fn finish(self) -> WordResult {
            WordResult {
                text: String::from_utf8_lossy(&self.bytes).trim_start().to_owned(),
                start: self.start,
                end: self.end,
                probability: self.probability,
            }
        }
    }

    let mut words = Vec::new();
    let mut current: Option<WordAcc> = None;

    for tok in tokens {
        // Skip whisper.cpp special tokens for the word stream - they
        // carry no acoustic word content.
        if tok.bytes.starts_with(b"[_") || tok.bytes.starts_with(b"<|") {
            continue;
        }

        // A leading space byte cannot be a fragment of a split
        // codepoint: UTF-8 continuation bytes are always 0b10xx_xxxx.
        // Per-token splitting keeps trailing punctuation and a lone
        // space on the neighbouring word, as the space rule does.
        let starts_new_word = current.is_none()
            || match split {
                WordSplit::Space => tok.bytes.first() == Some(&b' '),
                WordSplit::Codepoint => {
                    tok.bytes.first().is_some_and(|b| b & 0xC0 != 0x80)
                        && !only_chars(&tok.bytes, APPENDED_PUNCTUATION)
                        && !current
                            .as_ref()
                            .is_some_and(|acc| only_chars(&acc.bytes, " "))
                }
            };

        if starts_new_word {
            if let Some(acc) = current.take() {
                words.push(acc.finish());
            }
            current = Some(WordAcc {
                start: cs_to_s(tok.t0),
                end: cs_to_s(tok.t1),
                probability: tok.p,
                bytes: tok.bytes,
            });
        } else if let Some(ref mut acc) = current {
            acc.bytes.extend_from_slice(&tok.bytes);
            acc.end = cs_to_s(tok.t1);
            // Worst-token probability, matching faster-whisper.
            acc.probability = acc.probability.min(tok.p);
        }
    }

    if let Some(acc) = current.take() {
        words.push(acc.finish());
    }

    words
}

/// whisper.cpp reports timestamps in centiseconds (10 ms units).
#[inline]
fn cs_to_s(cs: i64) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    let cs_f = cs as f32;
    cs_f / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_selects_offset_and_duration_in_samples() {
        const N: usize = 16_000 * 10;
        assert_eq!(window(None, None, N), (0, N));
        assert_eq!(window(Some(2_000), None, N), (32_000, N));
        assert_eq!(window(Some(2_000), Some(4_000), N), (32_000, 96_000));
        // clamped to the buffer
        assert_eq!(window(Some(20_000), Some(1_000), N), (N, N));
    }

    #[test]
    fn resolve_language_returns_the_iso_code_for_codes_and_full_names() {
        for (requested, multilingual, code) in [
            ("de", true, "de"),
            ("german", true, "de"),
            ("cantonese", true, "yue"),
            ("en", false, "en"),
            ("english", false, "en"),
        ] {
            assert_eq!(
                resolve_language(Some(requested), multilingual, LARGE_V3_N_VOCAB).unwrap(),
                Some(code.to_owned()),
                "{requested:?}"
            );
        }
    }

    #[test]
    fn resolve_language_maps_nil_and_auto_per_model() {
        assert_eq!(resolve_language(None, true, 51_865).unwrap(), None);
        assert_eq!(resolve_language(Some("auto"), true, 51_865).unwrap(), None);
        assert_eq!(
            resolve_language(None, false, 51_864).unwrap(),
            Some("en".to_owned())
        );
        assert_eq!(
            resolve_language(Some("auto"), false, 51_864).unwrap(),
            Some("en".to_owned())
        );
    }

    #[test]
    fn resolve_language_rejects_unknown_codes() {
        for bad in [
            "de-CH", "gsw", "klingon", "German", " ", "en\0", "\0", "de\0ch",
        ] {
            let err = resolve_language(Some(bad), true, 51_865).unwrap_err();
            assert_eq!(err.r#type, "invalid_request", "{bad:?}");
        }
    }

    #[test]
    fn resolve_language_rejects_non_english_on_english_only_models() {
        let err = resolve_language(Some("de"), false, 51_864).unwrap_err();
        assert_eq!(err.r#type, "invalid_request");
    }

    #[test]
    fn resolve_language_rejects_cantonese_before_large_v3() {
        for requested in ["yue", "cantonese"] {
            let err = resolve_language(Some(requested), true, 51_865).unwrap_err();
            assert_eq!(err.r#type, "invalid_request", "{requested:?}");
        }
    }

    fn word_token(bytes: &[u8], t0: i64, t1: i64, p: f32) -> WordToken {
        WordToken {
            bytes: bytes.to_vec(),
            t0,
            t1,
            p,
        }
    }

    #[test]
    fn assemble_words_reassembles_codepoints_split_across_tokens() {
        // "schön" with the "ö" (0xC3 0xB6) split across two BPE tokens.
        let words = assemble_words(
            vec![
                word_token(b" sch\xC3", 0, 10, 0.9),
                word_token(b"\xB6n", 10, 20, 0.8),
            ],
            WordSplit::Space,
        );

        assert_eq!(words.len(), 1);
        assert_eq!(words[0].text, "schön");
        assert!((words[0].start - 0.0).abs() < f32::EPSILON);
        assert!((words[0].end - 0.2).abs() < f32::EPSILON);
        assert!((words[0].probability - 0.8).abs() < f32::EPSILON);
    }

    #[test]
    fn assemble_words_splits_on_leading_space() {
        let words = assemble_words(
            vec![
                word_token(b" ask", 0, 10, 0.9),
                word_token(b" not", 10, 20, 0.7),
            ],
            WordSplit::Space,
        );

        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["ask", "not"]);
    }

    #[test]
    fn assemble_words_splits_unspaced_scripts_per_token() {
        // "你好世界。" with the "世" (0xE4 0xB8 0x96) split across two tokens.
        let words = assemble_words(
            vec![
                word_token("你好".as_bytes(), 0, 40, 0.9),
                word_token(b"\xE4\xB8", 40, 60, 0.8),
                word_token(b"\x96\xE7\x95\x8C", 60, 90, 0.7),
                word_token("。".as_bytes(), 90, 100, 0.9),
            ],
            WordSplit::Codepoint,
        );

        let spans: Vec<(&str, f32, f32)> = words
            .iter()
            .map(|w| (w.text.as_str(), w.start, w.end))
            .collect();
        assert_eq!(spans, [("你好", 0.0, 0.4), ("世界。", 0.4, 1.0)]);
        assert!((words[1].probability - 0.7).abs() < f32::EPSILON);
    }

    #[test]
    fn word_split_is_per_token_only_for_transcribed_unspaced_scripts() {
        assert_eq!(WordSplit::for_output("zh", false), WordSplit::Codepoint);
        assert_eq!(WordSplit::for_output("yue", false), WordSplit::Codepoint);
        assert_eq!(WordSplit::for_output("zh", true), WordSplit::Space);
        assert_eq!(WordSplit::for_output("de", false), WordSplit::Space);
        assert_eq!(WordSplit::for_output("", false), WordSplit::Space);
    }

    #[test]
    fn assemble_words_splits_japanese_kana_per_token() {
        let words = assemble_words(
            vec![
                word_token("こんにちは".as_bytes(), 0, 50, 0.9),
                word_token("、".as_bytes(), 50, 55, 0.9),
                word_token("世界".as_bytes(), 55, 90, 0.8),
            ],
            WordSplit::Codepoint,
        );

        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["こんにちは、", "世界"]);
    }

    #[test]
    fn assemble_words_joins_a_lone_space_token_to_the_next_word() {
        let words = assemble_words(
            vec![
                word_token("你好".as_bytes(), 0, 40, 0.9),
                word_token(b" ", 40, 45, 0.9),
                word_token("世界".as_bytes(), 45, 90, 0.8),
            ],
            WordSplit::Codepoint,
        );

        let spans: Vec<(&str, f32)> = words.iter().map(|w| (w.text.as_str(), w.start)).collect();
        assert_eq!(spans, [("你好", 0.0), ("世界", 0.4)]);
    }

    #[test]
    fn assemble_words_skips_special_tokens() {
        let words = assemble_words(
            vec![
                word_token(b"<|endoftext|>", 0, 0, 1.0),
                word_token(b"[_TT_50]", 0, 0, 1.0),
                word_token(b" hi", 0, 10, 0.9),
            ],
            WordSplit::Space,
        );

        assert_eq!(words.len(), 1);
        assert_eq!(words[0].text, "hi");
    }
}
