# Data card: lexical-stress minimal pairs

| file | content |
|---|---|
| `pairs_it.csv` | 29 Italian sets (28 pairs + the triple *càpitano / capitàno / capitanò*), 59 forms |
| `pairs_en.csv` | 20 English noun/verb stress pairs, 40 forms |
| `carriers.csv` | two carrier sentences per language: target in medial and in phrase-final position |
| `ipa_review_it.csv` | our Italian transcriptions next to espeak-ng's, for expert review |

## Columns

`set_id`, `form` (A/B/C), `orth_marked` (spelling with didactic accents: *ancóra*, *àncora*),
`orth_standard` (ordinary spelling: identical for homographs), `gloss`, `pos`,
`ipa` (syllabified, see below), `stressed_syl` (1-based, checked against the IPA by `load_pairs`).

Derived at load time: `segments` (IPA without stress and dots), `segmental_diff` (do the forms of the set
differ in anything other than stress?), `orth_distinct` (does standard spelling tell the forms apart?).

## Transcription conventions

* Symbols are those of Kokoro-82M: espeak-ng style for Italian, misaki style for American English
  (capitals are misaki diphthongs: `A` = eɪ, `I` = aɪ, `O` = oʊ; `ᵊ` = syllabic schwa).
* Syllables are separated by `.`, which is removed before synthesis.
* The stress mark goes **immediately before the stressed vowel** (`an.kˈo.ra`), as Kokoro expects;
  `check_stress_mark_placement` rejects anything else.
* Gemination is written with `ː` after the consonant (`nˈɛ.tːa.re`).
* Italian: seven-vowel system, unstressed mid vowels are close. Where espeak-ng writes lax `ɪ ʊ` in unstressed
  syllables, or a tap `ɾ`, we write `i u r`. This is deliberate: espeak's choice would make *sùbito* and *subìto*
  differ in a segment (`u` vs `ʊ`) as well as in stress, a difference Italian phonology does not have.
  Stress position agrees with espeak-ng in all 59 forms (see `ipa_review_it.csv`).
* English: transcriptions are copied from Kokoro's own lexicon (misaki `us_gold`, noun/verb entries).

## What kinds of contrast are in the set

| | segments identical (pure stress) | segments differ |
|---|---|---|
| **Italian** | 15 sets, e.g. *àncora/ancóra*, *prìncipi/princìpi*, *papa/papà* | 14 sets: stressed open mid vowel vs. unstressed close one (*pèrdono/perdóno*), final *-ò* (*parlo/parlò*) |
| **English** | 4 sets: *insult, increase, import, digest* | 16 sets: stress shift + vowel reduction (*REcord* ɹˈɛkəɹd vs *reCORD* ɹəkˈɔɹd) |

This is the reason for having both languages: in English a stress shift usually comes with vowel
reduction, so a model can get *record* right from the vowels alone. Italian homographs isolate the
prosodic contrast. All analyses are also reported on the `segments_identical` subset.

In six Italian sets the two forms are spelled differently (*papa/papà*, *meta/metà*, *parlo/parlò*, *torno/tornò*,
*pero/però*, *lavoro/lavorò*), and in the triple *capitanò* is spelled differently from the other two forms.
These contrasts give the ASR judges a way to show what they heard.

## Review checklist (before freezing v1.0)

- [ ] every form is a real, current word with the gloss given
- [ ] stressed syllable and vowel quality (open/close *e*, *o*) checked against a dictionary (DOP / DiPI)
- [ ] syllabification consistent (it only matters for which frames count as a nucleus)
- [ ] listening check of the synthesis: does each Kokoro token carry the intended stress? Note failures in `synthesis_check.csv` (item_id, heard_stress, comment)
- [ ] decide on `ɪ/ʊ` vs `i/u` after listening to 2-3 words both ways (it does not affect the minimal-pair design, since both forms change together)

## Licence

The inventory and the transcriptions are released under CC BY 4.0. Audio generated with Kokoro-82M
(Apache 2.0 weights) is released under CC BY 4.0 as well.
