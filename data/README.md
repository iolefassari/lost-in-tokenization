# Data card: lexical-stress minimal pairs

| file | content |
|---|---|
| `pairs_it.csv` | 28 Italian sets (27 pairs + the triple *càpitano / capitàno / capitanò*), 57 forms, 30 contrasts |
| `pairs_en.csv` | 20 English noun/verb stress pairs, 40 forms |
| `carriers.csv` | two carrier sentences per language: target in medial and in phrase-final position |
| `ipa_review_it.csv` | our Italian phoneme strings next to eSpeak NG's output for the accented spelling |
| `DECISIONS.md` | every inclusion, exclusion and correction, with reasons and sources |

## Columns

`set_id`, `form` (A/B/C), `orth_marked` (spelling with didactic accents: *àncora*, *ancóra*, *pàpa*),
`orth_standard` (ordinary spelling: identical for homographs), `gloss`, `pos`,
`ipa` (phonemic input for Kokoro, syllabified, see below), `stressed_syl` (1-based, checked against `ipa`
by `load_pairs`), `syllabification` (Italian only: orthographic division, *nèt-ta-re*).

## Transcription conventions

* The `ipa` column uses IPA symbols in **Kokoro's conventions**: eSpeak-style for Italian, misaki-style for
  American English (capitals are misaki diphthongs: `A` = eɪ, `I` = aɪ, `O` = oʊ; `ᵊ` = syllabic schwa).
* The stress mark goes **immediately before the stressed vowel** (`an.kˈo.ra`), as Kokoro expects; standard
  IPA would place it before the syllable. `check_stress_mark_placement` rejects anything else.
* Syllables are separated by `.`, which is removed before synthesis (in Kokoro's vocabulary `.` is a
  punctuation token, not a syllable boundary). The dots only serve to locate syllable nuclei; geminates
  (`ː` after the consonant, `nˈɛ.tːa.re`) are attached to the following syllable there. The orthographic
  division is in `syllabification`.
* Italian: standard pronunciation, seven vowels, unstressed mid vowels close. Broad /i u r/ where eSpeak NG
  writes [ɪ ʊ ɾ]. With eSpeak's symbols *sùbito* and *subìto* would differ in a segment (`u` vs `ʊ`) as well as in
  stress. After this normalisation our strings are identical to eSpeak's in all 57 forms, and the stress position
  always agrees. Since `i/ɪ`, `u/ʊ`, `r/ɾ` are different Kokoro tokens, the choice was checked with a listening
  pilot (see `DECISIONS.md`).
* English: strings are copied from Kokoro's own lexicon (misaki `us_gold`, noun/verb entries).

## Kinds of contrast

Properties are defined **per contrast**, not per set: in the triple, *càpitano–capitàno* is purely prosodic,
while both contrasts with *capitanò* also change the final vowel.

| | segments identical (stress only) | segments also differ |
|---|---|---|
| **Italian** (30 contrasts) | 17, e.g. *àncora/ancóra*, *prìncipi/princìpi*, *sepàrati/separàti*, *papa/papà* | 13: stressed /ɛ ɔ/ vs unstressed /e o/ (*pèrdono/perdóno*), final *-ò* (*parlo/parlò*) |
| **English** (20 contrasts) | 4: *insult, increase, import, digest* | 16: stress shift + vowel reduction (*REcord* ɹˈɛkəɹd vs *reCORD* ɹəkˈɔɹd) |

This is why both languages are included. In English a stress shift usually comes with vowel reduction, so a
model can get *record* right from the vowels alone; Italian homographs isolate the prosodic contrast. All
analyses are also reported on the `segments_identical` subset.

8 Italian contrasts are spelled differently (*papa/papà*, *meta/metà*, *parlo/parlò*, *torno/tornò*, *pero/però*,
*lavoro/lavorò*, and *capitanò* against the other two forms). On these, an ASR judge can show what it heard,
provided written accents are kept in the evaluated text. Homographs need a stress-sensitive judgment.

## Review status

- [x] every form is a real word with the gloss given (Treccani, DiPI, Sabatini Coletti, Hoepli; see `DECISIONS.md`)
- [x] stressed syllable and vowel quality checked; variants documented (*méndico*)
- [x] syllable structure checked; IT11 excluded
- [x] listening pilot: `i/u` vs `ɪ/ʊ` (10 Dec 2026: both correct, broad /i u r/ kept; see `DECISIONS.md`)
- [ ] listening check of the synthesis: does each Kokoro token carry the intended stress? Failures go in
      `synthesis_check.csv` (item_id, heard_stress, comment)

## Licence

The inventory and the transcriptions are released under CC BY 4.0. Audio generated with Kokoro-82M
(Apache 2.0 weights) is released under CC BY 4.0 as well.
