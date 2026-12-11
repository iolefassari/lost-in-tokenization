# Lost in tokenization

**Does lexical stress survive neural audio codecs and audio judges? Italian and English minimal pairs.**

Italian *àncora* ("anchor") and *ancóra* ("again") are spelled the same and differ only in which
syllable is stressed. Any system that goes through text cannot even represent the difference. Speech
language models avoid text: they operate on the discrete tokens of a neural audio codec. This project asks
whether those tokens keep lexical stress, where in the residual-VQ hierarchy it lives, and whether
audio models used as judges can hear it.

## Research questions

1. **Survival.** After an EnCodec, DAC or Mimi round trip, at a given bitrate, are the acoustic correlates of
   stress (F0, intensity, duration) still there?
2. **Localisation.** In which RVQ codebooks is stress linearly decodable? Is Mimi's first, "semantic"
   codebook (distilled from WavLM) stress-blind, as a phonetic-content code would be?
3. **Cue weighting.** When the cues are pulled apart (Fry-style cue transplant), which one carries the contrast,
   and which one does a codec lose first?
4. **Judges.** Do ASR (Whisper), audio-text embedding models (CLAP) and audio-language models pick the intended
   form? *(week 2, see roadmap)*

## Why Italian (and English)

In English, stress shift comes with vowel reduction: *REcord* `ɹˈɛkəɹd` vs *reCORD* `ɹəkˈɔɹd`. A model can
get these pairs right from the vowels alone. Italian has no vowel reduction: 17 of the 30 Italian contrasts are
segmentally identical (*àncora/ancóra*, *prìncipi/princìpi*, *sùbito/subìto*, *papa/papà*), so the contrast is
purely prosodic. English supplies the comparison case, and both languages are analysed on the full set and on the
`segments_identical` subset. See [`data/README.md`](data/README.md) for the inventory and transcription conventions,
and [`data/DECISIONS.md`](data/DECISIONS.md) for the review and every inclusion or exclusion.

## Design

**Stimuli.** Every form is read in two carrier sentences (*Dico ___ di nuovo* / *Ho scritto ___*;
*Say ___ again* / *I said ___*) by [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), driven **directly by
hand-curated phoneme strings** (IPA symbols in Kokoro's conventions), not by grapheme-to-phoneme conversion. The stress position is the one written in the data,
not a G2P guess for an ambiguous spelling. Kokoro's predicted durations give a phoneme alignment without a forced
aligner (one frame = 25 ms). Checked against the audio, the sounds come about 50 ms before the predicted boundaries,
and the alignment is corrected for this (`scripts/00_check_alignment.py`). Italian: 2 voices × 3 speaking rates;
English: 8 voices.

**Cue transplant.** Following Fry's classic experiments on the perception of stress (1955, 1958), each token is
resynthesised (PSOLA, Praat via `parselmouth`) with the other form's F0 contour, segment durations, intensity,
or all three, while its own segments are kept. A `resynth` condition (PSOLA with nothing changed) holds
resynthesis artefacts constant across conditions.

**Codecs.** All at 24 kHz, so no resampling is involved:

| codec | checkpoint | frame rate | codebooks | bitrates tested |
|---|---|---|---|---|
| EnCodec | `facebook/encodec_24khz` | 75 Hz | 32 × 1024 | 1.5 – 24 kbps |
| DAC | `descript/dac_24khz` | 75 Hz | 32 × 1024 | 1.5 – 24 kbps |
| Mimi | `kyutai/mimi` | 12.5 Hz | 32 × 2048 | 0.14 – 4.4 kbps (8 codebooks = 1.1 kbps, as in Moshi) |

Residual VQ is greedy, so each token is encoded once at full depth and every prefix of codebooks is decoded.

**Measurements.** For each syllable nucleus: duration, mean and peak F0 in semitones relative to the token's
median, and mean intensity. Stress is relative, so the features are *differences* between the two syllables
that alternate in a pair.

**Evaluation discipline.**
- Every classifier and probe is cross-validated **leaving whole words out** (grouped by set), so it is always
  tested on unseen words and cannot succeed by memorising them.
- **Surface-cue baseline:** a logistic regression on stress-blind word-level features (word and utterance
  duration, mean F0, intensity, spectral centroid). If it beats chance, the pair carries a confound, and this is
  reported.
- Probes are linear (logistic regression on mean code vectors per nucleus): a high score means stress is
  *linearly readable*, not merely present somewhere.

## Results (v2, 11 December 2026)

Synthetic speech: 1,324 tokens (684 Italian, 640 English) and their cue-transplant versions; three codecs at every
bitrate listed above. All scores are balanced accuracies on **unseen words** (leave-words-out cross-validation);
chance is 0.5. Tables and figures are in [`results/v2/`](results/v2).

> **v2 replaces v1.** The first run (v1, 10 December) took the phoneme boundaries from Kokoro's predicted durations
> as they are. Checked against the audio, the sounds come about 50 ms earlier, so v1 measured the second half of
> each vowel and the start of what follows. v2 corrects the alignment: the median distance between the boundaries
> and the starts and stops of voicing is now at most 10 ms, and the nucleus windows hold the most voicing where they
> are (89% voiced frames in English, 85% in Italian; `alignment_check*.csv`). English changes little. Italian changes
> in two places: F0 is a weaker cue than v1 showed, and the cue transplant now points to duration. The v1 tables are
> kept in [`results/v1/`](results/v1) for the record.

> **Error in the DAC rows, being corrected** (found on 11 December 2026, after v2 was uploaded). The code took
> DAC's frame rate from a stale field in the configuration file of `descript/dac_24khz` (512 samples per frame). The
> model's strides give 320 samples, that is 75 frames per second. Two things follow, in v1 and in v2:
>
> 1. **The DAC probes are withdrawn.** They read the code vectors too early: at five eighths of the time of each
>    vowel, counted from the start of the file. The DAC curves in the probe figure and the DAC rows of `probes.csv`
>    are not valid. The voice-identity control did not catch this: a voice can be told from any frame.
> 2. **DAC's bitrates are mislabelled.** The tables and the survival figure give 0.94 to 15 kbps for 2 to 32
>    codebooks; the right values are 1.5 to 24 kbps, the same as EnCodec.
>
> What does not change: the accuracies after a DAC round trip (point 2), which are measured on the decoded audio,
> and everything about EnCodec and Mimi. The code is fixed. It now checks, each time a waveform is encoded, that
> the number of code frames matches the frame rate, and, before the probes read any token, that the codes react
> to a test sound in the frame where the sound starts (`codec_frames.csv`). The probes are being rerun.

**1. The stimuli carry the contrast, mainly through duration.** A logistic classifier on cue differences recovers
the stressed syllable with 0.99 accuracy in Italian and 0.92 in English (0.98 / 0.79 on contrasts that differ only
in stress). Duration is the strongest single cue in both languages (AUC 0.89 in Italian, 0.94 in English), followed
by the F0 peak (0.83 / 0.79). Intensity is at chance in Italian (0.52) and moderate in English (0.73). The
stress-blind surface baseline is at chance for Italian (0.51) and slightly above it for English (0.57), consistent
with vowel reduction leaking into word-level features. With the late windows of v1 the F0 peak looked like the main
Italian cue (AUC 0.95).

**2. Survival: what F0 and intensity carry passes through all three codecs.** With F0 and intensity alone (duration
is preserved by construction, see Limitations) the original audio gives 0.73 in Italian and 0.71 in English. After a
codec round trip Italian stays between 0.73 and 0.77 at every bitrate of EnCodec (from 1.5 kbps), DAC (from
1.5 kbps) and Mimi (from 2 codebooks, 0.28 kbps). English stays between 0.67 and 0.73; the lowest values are
EnCodec at 1.5–3 kbps (0.67–0.68) and Mimi at 0.28 kbps (0.68). With the semantic codebook alone, Mimi's
reconstruction has almost no pitch: F0 is measurable on 10% of Italian and 5% of English tokens. Since F0 and
intensity carry less of the contrast than v1 suggested (0.73 against 0.89 in Italian), this test has less room to
show a loss.

![survival](results/v2/fig_survival.png)

**3. Localisation: stress is most readable from Mimi's semantic codebook, and in Italian not through the vowels.**
Linear probes on a single codebook peak at codebook 1 and decline with depth, to about 0.5 by codebooks 8–32.
Mimi's first codebook, the "semantic" one distilled from WavLM, gives 0.91 in Italian and 0.88 in English, although
its reconstruction carries almost no F0 (point 2). EnCodec's first codebook gives 0.85 in English but 0.74 in
Italian. DAC is left out of this comparison until its probes are rerun (see the note above). The two controls
announced in v1 are now in:

- **Stress-only contrasts.** On the 17 Italian contrasts whose segments are identical, Mimi's first codebook still
  gives 0.90 (0.89–0.96 with more codebooks), so its Italian result does not rest on vowel quality. Only 4 English
  contrasts have identical segments; on them Mimi's first codebook gives 0.56 and EnCodec's 0.69. The English result
  may rest on vowel reduction, and 4 contrasts are too few to say more.
- **Voice identity**, read from the same vectors as a positive control. EnCodec's first codebook identifies the 8
  English voices with 0.72 accuracy and Mimi's with 0.47 (chance 0.125); for the two Italian voices they give 0.99
  and 0.82. This control has a limit, which the DAC error exposed: it is passed wherever the vectors are read (DAC
  scored 0.78 while its frames were misread), so it says nothing about timing. Timing is now checked on its own.

![probes](results/v2/fig_probes.png)

**4. Cue weighting: both languages follow duration.** A classifier trained on natural tokens sides with the donor of
a single transplanted cue in 71% of English cases for duration, 16% for F0 and 14% for intensity; in Italian in 77%
for duration, 14% for F0 and 2% for intensity. All three cues together: 89% / 96%. Resynthesis alone barely changes
the classifier (0.91 / 0.99, against 0.92 / 0.99 on the original audio), and at the codecs' operating points
(EnCodec 6 kbps, DAC 8 codebooks, Mimi 1.1 kbps) every value stays within 0.02 of the original. In v1 Italian seemed
to need F0 and duration together (F0 55%, duration 29%); with the windows on the vowels this no longer holds.

![transplant](results/v2/fig_transplant.png)

These are results on synthetic speech, with a linear classifier standing in for a listener. They describe how
Kokoro realises stress and what the codecs keep of it, not yet how people or audio models perceive it.

## Repository layout

```
data/                minimal pairs (IT, EN), carriers, review table, decision log, data card
configs/             experiment.yaml: voices, rates, codecs, bitrates, probe settings
src/lostintok/
  phonemes.py        syllabified IPA, stress, sentence building
  alignment.py       phoneme timing from Kokoro's predicted durations
  synth.py           Kokoro synthesis from IPA (out-of-vocabulary symbols are an error, not silently dropped)
  manipulate.py      F0 / duration / intensity transplant (PSOLA)
  acoustics.py       nucleus-level correlates of stress
  codecs.py          one interface over EnCodec, DAC, Mimi (encode, decode prefixes, per-level code vectors)
  analysis.py        contrast rows, leave-words-out classifiers, transfer, surface baseline
  probes.py          per-codebook and prefix linear probes
scripts/01-05        synthesize → manipulate → measure → analyze → probe
scripts/00           check of the alignment against the audio (run after 01; also on the transplant stimuli)
scripts/03b          check that codec reconstructions are not shifted in time (run after 03)
notebooks/           Colab notebook (T4) running the whole pipeline
tests/               unit tests + an offline end-to-end run (toy synthesizer, tiny random codecs)
```

## Running it

On Colab (free T4 is enough): open [`notebooks/lost_in_tokenization.ipynb`](notebooks/lost_in_tokenization.ipynb).

Locally:

```bash
pip install -e ".[tts,dev]"
# on Python 3.13 Kokoro must be installed without its text front end, which is not used here:
pip install --no-deps --ignore-requires-python "kokoro==0.9.4"
python scripts/01_synthesize.py   # ~1,350 tokens
python scripts/02_manipulate.py   # ~6,900 transplant stimuli
python scripts/03_measure.py      # original audio + every codec x bitrate
python scripts/04_analyze.py
python scripts/05_probe.py
pytest -q                         # runs offline, no model downloads
```

Everything is written under the run folder (`runs/v2/` in the notebook: audio, manifests, measurements,
`results/*.csv`, figures). The tables and figures of each run are kept in `results/`: `v2` is current, `v1` was
measured with the uncorrected alignment.

## Status and roadmap

- [x] Minimal-pair inventory, transcription conventions, consistency check against eSpeak NG
- [x] Lexical and phonetic review of the Italian set (v0.2, see `data/DECISIONS.md`)
- [x] Listening pilot: broad /i u r/ vs eSpeak's [ɪ ʊ ɾ] as Kokoro input (both correct; /i u r/ kept)
- [x] Synthesis from IPA with free alignment; cue-transplant stimuli
- [x] Codec round trips, acoustic survival analysis, surface-cue baseline
- [x] RVQ probes (single codebook and prefixes)
- [ ] Expert listening check of the synthetic tokens (`synthesis_check.csv`)
- [x] First full run and results section (v1)
- [x] Alignment checked against the audio and corrected; full rerun (v2), which replaces v1
- [x] Probe controls: stress-only contrasts, and voice identity as a positive control
- [ ] **Rerun the probes with DAC's corrected frame rate**, with the timing checks (`00` on the transplant stimuli,
      `03b` on the codec reconstructions)
- [ ] **Judges**: Whisper (teacher-forced likelihood of the two spellings, on orthographically distinct pairs),
      CLAP zero-shot, an open audio-language model in forced choice with both option orders
      (position-swap stability is reported, and judges that fail a control set are excluded before the main
      results are examined)
- [ ] **Training**: a small stress classifier on frozen codec / CLAP features, launched with 🤗 Accelerate
      and an FSDP config (runs on one GPU, ready for more)
- [ ] Extension: Arabic, where vowel length and gemination are contrastive

## Limitations

- **Synthetic speech.** Kokoro may not realise stress the way speakers do, and Italian has only two Kokoro voices.
  Mitigations: acoustic check that each token carries the intended contrast (`results/cue_auc.csv`, codec
  `none`), an expert listening check, and leave-words-out evaluation. Natural recordings are the obvious next step.
- **Alignment.** Boundaries come from the synthesiser's durations, moved 50 ms earlier after a check against the
  audio. They are good to one or two frames (25–50 ms), so nucleus boundaries are approximate.
- **Duration survives by construction** in this design: codecs are frame-synchronous and intervals come from the
  synthesis alignment, so the codec analysis concentrates on F0 and intensity (`features = f0_int`).
- Linear probes give a lower bound on what the codes contain.

## Related work

- Yosha, Maimon & Adi (2026). *StressTest: Can YOUR Speech LM Handle the Stress?* Findings of ACL. Sentence stress
  in speech LMs, English only. [arXiv:2505.22765](https://arxiv.org/abs/2505.22765)
- Vigneaux & Cole (2026). *Probing neural audio codecs for distinctions among English nuclear tunes.*
  [arXiv:2603.14035](https://arxiv.org/abs/2603.14035)
- Ballier, Saloev, Pacquetet & Arnold (2026). *Is Prosody Encoded in the Neural Audio Codec Mimi?* Speech Prosody 2026.
- Manku et al. (2025). *EmergentTTS-Eval: Evaluating TTS Models on Complex Prosodic, Expressiveness, and Linguistic
  Challenges Using Model-as-a-Judge.* NeurIPS Datasets & Benchmarks. [arXiv:2505.23009](https://arxiv.org/abs/2505.23009)
- Fry, D. B. (1955). Duration and intensity as physical correlates of linguistic stress. *JASA* 27.
  Fry, D. B. (1958). Experiments in the perception of stress. *Language and Speech* 1.
- Défossez et al. (2022) EnCodec; Kumar et al. (2023) DAC; Défossez et al. (2024) Moshi / Mimi.

This project differs in looking at **lexical** (word-level) stress, in **Italian** as well as English, across
**three codecs and every codebook depth**, with cue transplant to separate F0, duration and intensity.

## Licence

Code: MIT. Data and generated audio: CC BY 4.0 (see `data/README.md`).
