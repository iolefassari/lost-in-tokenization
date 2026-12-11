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

## Results (v1, 10 December 2026)

> **Correction under way (11 December 2026).** The v1 run took the phoneme boundaries from Kokoro's predicted
> durations as they are. A check against the audio shows that the sounds come about 50 ms earlier: in v1 the window
> of a syllable nucleus (100 ms in the median) covered the second half of the vowel and the start of what follows.
> Moved 50 ms earlier, the windows hold 91% voiced frames instead of 71% in English and 87% instead of 76% in
> Italian (150 tokens; `scripts/00_check_alignment.py`). The alignment is now corrected and the pipeline is being
> rerun as v2. **Every number below was computed on the late windows and may change.** In a first look at 120
> tokens, the correction lowers the stressed-minus-unstressed difference in level from 6.9 to 3.0 dB in Italian
> (2.6 to 1.9 dB in English) and in mean F0 from 2.2 to 1.2 semitones in Italian (1.5 to 1.6 in English).

Synthetic speech: 1,324 tokens (684 Italian, 640 English) and 6,764 cue-transplant stimuli; three codecs at every
bitrate listed above. All scores are balanced accuracies on **unseen words** (leave-words-out cross-validation);
chance is 0.5. Tables are in [`results/v1/`](results/v1).

**1. The stimuli carry the contrast, and only through the intended cues.** A logistic classifier on cue
differences recovers the stressed syllable with 0.99 accuracy in Italian and 0.89 in English (0.98 / 0.87 on
contrasts that differ only in stress). Kokoro marks Italian stress mainly with the F0 peak (single-cue AUC 0.95)
and duration (0.89), English stress mainly with duration (0.94; F0 peak 0.81). Intensity is weak in both
(0.66–0.67). The stress-blind surface baseline is at chance for Italian (0.52) and slightly above it for English
(0.57), consistent with vowel reduction leaking into word-level features.

**2. Survival: F0 and intensity cues pass through EnCodec and DAC at every bitrate; Mimi needs four codebooks.**
Using F0 and intensity only (duration is preserved by construction, see Limitations), Italian stays at its
original level (0.89) after EnCodec from 1.5 kbps and DAC from 0.94 kbps (0.87–0.90). Mimi reaches it with 4–8
codebooks (0.55–1.1 kbps; 0.86 with 16–32), drops to 0.78 with two, and with the semantic codebook alone the reconstruction has
almost no pitch: F0 is measurable on 9% of Italian and 5% of English tokens. English is lower to begin with
(0.73) and shows a small loss with EnCodec at 1.5–6 kbps (0.67–0.69).

![survival](results/v1/fig_survival.png)

**3. Localisation: stress is most linearly readable from the first codebook.** Linear probes on a single
codebook peak at codebook 1 and decline with depth, to 0.5–0.6 by codebooks 8–32. Mimi's first codebook, the
"semantic" one distilled from WavLM, is the best single codebook in English (0.87) and on a par with EnCodec's
first in Italian (0.88 each), even though its reconstruction carries almost no F0 (point 2). EnCodec's first
codebook gives 0.77 in English. DAC is near chance at every level and prefix (0.47–0.64) although its
reconstructions keep the cues. **Two open controls, both in the next probe run.** (a) The semantic-codebook
result could rest on vowel quality (English reduction, Italian open/close mid vowels): the probes are repeated on
the contrasts that differ only in stress. (b) The DAC result is not yet a finding about DAC: its single-codebook
vectors have 8 dimensions (EnCodec 128, Mimi 256), and a positive control, voice identity read from the same
vectors (`probe_controls.csv`), has to show that the extraction itself is sound.

![probes](results/v1/fig_probes.png)

**4. Cue weighting: English follows duration, Italian needs F0 and duration together.** A classifier trained
on natural tokens sides with the donor of a single transplanted cue in 75% of English cases for duration, 21% for
F0 and 14% for intensity; in Italian 55% for F0, 29% for duration and 2% for intensity. All three cues together:
91% / 99%. Resynthesis alone changes nothing (0.89 / 0.99, as on the original audio), and at the codecs'
operating points (EnCodec 6 kbps, DAC 8 codebooks, Mimi 1.1 kbps) every value stays within 0.05 of the original.

![transplant](results/v1/fig_transplant.png)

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
scripts/00           check of the alignment against the audio (run after 01)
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

Everything is written under `runs/v1/` (audio, manifests, measurements, `results/*.csv`, figures). The v1 tables and figures are kept in `results/v1/`.

## Status and roadmap

- [x] Minimal-pair inventory, transcription conventions, consistency check against eSpeak NG
- [x] Lexical and phonetic review of the Italian set (v0.2, see `data/DECISIONS.md`)
- [x] Listening pilot: broad /i u r/ vs eSpeak's [ɪ ʊ ɾ] as Kokoro input (both correct; /i u r/ kept)
- [x] Synthesis from IPA with free alignment; cue-transplant stimuli
- [x] Codec round trips, acoustic survival analysis, surface-cue baseline
- [x] RVQ probes (single codebook and prefixes)
- [ ] Expert listening check of the synthetic tokens (`synthesis_check.csv`)
- [x] First full run and results section (v1)
- [ ] **Rerun with the corrected alignment (v2)**: v1 measured the nuclei about 50 ms late (see Results)
- [ ] Probe controls: stress-only contrasts, and voice identity as a positive control (code ready in `05_probe.py`)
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
