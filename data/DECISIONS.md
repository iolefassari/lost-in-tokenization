# Decision log: Italian stimulus inventory

Every change to the inventory is recorded here with its reason, so that results can always be traced back
to the version of the stimuli that produced them. Set IDs are never renumbered: an excluded set keeps its ID
retired.

## Listening pilot: /i u r/ vs [ɪ ʊ ɾ] (10 December 2026)

Kokoro read four words (*prìncipi, subìto, àuguri, però*) in both encodings, with both Italian voices
(`if_sara`, `im_nicola`), in the carrier *Dico ___ di nuovo*. Listener: native speaker with training in
phonetics. Result: both encodings are pronounced correctly, with the intended stress, by both voices.
Decision: **keep the broad /i u r/ for all words**. Since the audio does not favour eSpeak's symbols, the
deciding argument is the design: with /i u r/ the two members of a homograph pair differ only in stress
(with eSpeak's symbols *sùbito* has /u/ but *subìto* has [ʊ]).

## v0.2 — lexical and phonetic review (9 December 2026)

The review covered all 59 Italian forms. Sources: Treccani, DiPI, Sabatini Coletti, Hoepli and Olivetti.
The DOP could not be consulted (the site was unavailable), so the review is not a DOP validation. The phoneme
strings were also reproduced independently with eSpeak NG 1.52 through Misaki's `EspeakG2P(language='it')`
(59/59 identical), and every symbol was checked against Kokoro-82M's vocabulary.

| set | change | reason |
|---|---|---|
| IT11 *intùito / intuìto* | **excluded** | The noun is *in-tùi-to* (3 syllables), the participle *in-tu-ì-to* (4) (Sabatini Coletti). The pair changes syllable structure, so syllable-wise comparison of stress cues is not defined. |
| IT20 *sèparati → sepàrati* | form A replaced | *sèparo* is a rare, elevated variant; the common imperative is *sepàrati!* (Treccani). The contrast with *separàti* is now segmentally identical. |
| IT18 *mèndico → méndico* | vowel of form A | Treccani and Hoepli give close /e/; DiPI also admits /ɛ/. With /e/ the contrast with *mendìco* is segmentally identical. *Mendìco* (noun) is literary. |
| IT12 *àuguri* | gloss | Kept the pronunciation; gloss changed from "augurs" to the everyday verb form *(tu) àuguri*, "you wish (someone well)". |
| IT08 *càpito* | gloss | "I turn up / arrive by chance" instead of "I happen to be". |
| IT24, IT26, IT27 | `orth_marked` | Didactic accents added for uniformity: *pàpa, pàrlo, tórno*. `orth_standard` is unchanged. |
| all | new column `syllabification` | Orthographic syllable division (*nèt-ta-re*, *nòc-cio-lo*). The dots in `ipa` are a computational convention used only to locate nuclei: geminates are attached to the following syllable there. |

Result: 28 sets (27 pairs + the triple IT05), 57 forms, 30 contrasts. 17 contrasts are segmentally identical
(stress only); 13 also involve a standard vowel-quality alternation (stressed /ɛ ɔ/ vs unstressed /e o/,
final *-ò*). Segmental identity is now computed **per contrast**: in the triple, *càpitano–capitàno* is purely
prosodic, while the two contrasts with *capitanò* also change the final vowel.

Forms kept with a note:
- *àgitati!* — grammatical, pragmatically odd as an invitation to become anxious.
- *rùbino*, *àbitino* — regular present subjunctives, natural in everyday sentences (*temo che mi rubino la bici*).
- *péro* — the ordinary name of the pear tree.
- *nettàre*, *mendìco* — less frequent or literary.

## v0.1 — initial selection

Selection criteria: both forms are real Italian words, with the same base letters and different stress
positions; homographs (stress not written) are the core of the set, and pairs with distinct spelling
(*papa/papà*) are added so that ASR judges can show what they heard.

Candidates excluded at selection time:

| candidate | reason |
|---|---|
| *èsito* (noun) / *èsito* (I hesitate) | same stress: no contrast |
| *tèmpera* (noun) / *tèmpera* (verb) | same stress: no contrast |
| *règia / regìa* | different syllable structure: the *i* is orthographic in *règia*, a vowel in *regìa* |
| *vìola / viòla* | the noun may be pronounced with a glide or with hiatus; excluded because of this variability |
| *pàttina / pattìna* | not added at selection (*pattìna*, a strip of fabric, is rare); a valid, segmentally identical pair if needed |

## Transcription conventions (all versions)

- The `ipa` column is the **phonemic input for Kokoro**, written in IPA symbols but following the
  Kokoro/eSpeak convention of placing the stress mark immediately before the stressed vowel (standard IPA
  places it before the syllable).
- Broad transcription: /i u r/ where eSpeak writes [ɪ ʊ ɾ]. These are distinct tokens for Kokoro (IDs 51/102,
  63/135, 60/125), so the choice changes the model input; it was confirmed by the listening pilot of
  10 December 2026 (above) and applies to all words.
- Agreement with eSpeak's output for the accented spelling is a consistency check, not an independent
  lexical validation: the accented input already fixes stress and part of the vowel quality.
