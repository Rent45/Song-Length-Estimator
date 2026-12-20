# Predicting a Song's Length from Its Title

Does a song's title tell you anything about how long the song is? This project tests that on a personal library of about 3,100 MP3 files. It trains three models on the title text alone and compares them on a held-out test set. Every model returns a **median duration** and a **95% interval**.

| Model | Description |
|---|---|
| **Baseline** | Always predicts the median duration |
| **Ridge** | Linear regression on character n-grams (TF-IDF) |
| **Network** | A small character-level CNN trained from scratch, which also predicts its own uncertainty |

Everything lives in one notebook, [`The_song_length_generator.ipynb`](The_song_length_generator.ipynb). It also exports a small browser demo (a title box and a button) that runs without a server.

## Results

All models were refitted on train + validation and scored once on the held-out test set (465 titles).

| Model | MAE (s) | MAE (log) | NLL | 95% coverage | Median interval (s) |
|---|---|---|---|---|---|
| Baseline (median) | 60.2 | 0.391 | -0.157 | 96.8% | 312 |
| Ridge, char n-grams (1-5), alpha 3 | **54.3** | **0.351** | **-0.250** | 96.3% | 288 |
| Network (from scratch) | 56.2 | 0.365 | -0.210 | 92.9% | 254 |

MAE is the mean absolute error of the median prediction. NLL is the Gaussian negative log-likelihood on log-seconds (lower is better, and it can be negative). Coverage is the share of true durations inside the 95% interval.

**Takeaways**

- **The signal is real but modest.** Ridge is about 10% better than always guessing the median, and the network about 7%. A typical prediction is off by about a minute.
- **A linear model beats the small network** at this data size (about 2,600 training titles). The network has to discover the useful patterns on its own, while ridge gets thousands of ready-made n-gram features.
- **Intervals are wide for every model,** several minutes. A title cannot pin a song down to within a minute.
- **The network's per-title uncertainty** gives about 12% narrower intervals than ridge's constant spread, at slightly lower coverage (92.9%). It does not improve the NLL over ridge.

## What the models actually learned

Cue words like "Intro" or "Radio Edit" are **not** learned in any useful way. The strongest ridge weights show where the signal comes from:

- **Punctuation and formatting.** `(`, `)`, `/`, `|` and `2` push predictions up. Titles with brackets, features, remix tags or part numbers tend to be longer.
- **One recurring series.** The strongest "shorter" n-grams are all fragments of the same word, the name of a game soundtrack made of many short tracks. This is memorisation of a recurring series, not a general rule. Because a random split puts siblings of such tracks in both train and test, part of ridge's gain may come from this kind of memorisation.
- **Script.** Japanese titles are about 5% of the data and have a higher median duration (171 to 206 s against 124 s for Latin-only titles).

Other findings from the custom-title experiments:

- "Intro" and "Interlude" are predicted at the library's median (about 2:04), so those cues are not picked up. "Symphony" and "Sonata" are not recognised either, because classical music is almost absent from the library.
- Only `(Live)` and `(Instrumental)` consistently lengthen the prediction in both models, which matches real-world habits. `(Radio Edit)` also lengthens it, which is the opposite of what the tag means, so the models are probably not reading the words.

## Limitations

- **The split is random.** Near-duplicate titles (versions of the same song, tracks from the same album) can appear in both train and test, which may flatter all models slightly. Grouping the split by artist was considered and skipped.
- **It is a personal library** with many game and anime soundtracks, and the results may not carry over to other collections.
- **Small data.** The test set has 465 titles, and single-split numbers move by a few seconds (the validation and test baselines differ by about 4 s). Hyperparameters were tuned on validation with only a handful of configurations and three seeds each.
- **Japanese is thin.** Only about 150 titles contain Japanese text, and most kanji are too rare to learn individually.

## Dataset

The data is not included. The notebook reads either:

- a folder of `.mp3` files in `data/` (sub-folders are fine), where titles come from the ID3 tags (falling back to the filename) and durations from the audio via `mutagen`, or
- a file `data/titles.csv` with the columns `title` and `duration` (in seconds), and optionally `artist`.

The author's library had 3,121 MP3 files, of which 3,098 could be read (3,026 titles from tags, 72 from filenames). The median duration is 126 s, and durations range from 6 s to 104 minutes. The artist is only loaded for inspection and is never a model input.

## Method

1. **Cleaning.** Repair mojibake (for example Cyrillic tags decoded as Latin-1), apply NFKC normalisation, lowercase, remove invisible characters such as the byte-order mark, and strip accents from Latin letters only so Japanese kana keep their dakuten.
2. **Target.** `log(duration in seconds)`, because durations are right-skewed.
3. **Network input.** Characters as integer IDs, padded to 111 characters. Characters seen fewer than 3 times in the training titles become `<UNK>`, and rare kanji become `<KANJI>`, so a title still shows that it is kanji-heavy. The vocabulary is built from the training split only.
4. **Network.** Embedding, 1D convolution (window of 3), masked max-pooling (padding can never win), a dense layer, dropout, and two outputs: the predicted log-duration `mu` and the log-variance. The activation is a smooth leaky ReLU with a learnable slope and corner roundness. The final network has about 2,000 parameters.
5. **Loss.** Gaussian negative log-likelihood, so the network is rewarded for being right and for knowing when it is unsure. The output layer starts at the baseline.
6. **Ridge.** TF-IDF over character n-grams (1 to 5) within words, a closed-form ridge fit (`alpha = 3`, chosen by 5-fold cross-validation on the training set), and one constant σ taken from cross-validated residuals.
7. **Prediction.** `exp(mu)` is the median duration, and `exp(mu ± 1.96 σ)` is the 95% interval.
8. **Evaluation.** A random 70/15/15 split. Hyperparameters were tuned on validation only. Then every model was refitted on train + validation and scored once on test.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook The_song_length_generator.ipynb
```

Put your data in `data/` first (see [Dataset](#dataset)), then run all cells from top to bottom. It takes a few minutes on a laptop CPU, and no GPU is needed. The random seed is fixed in the setup cell.

Example titles and artists from your library, and the n-gram weights printed in section 8.4, are hidden by default (`SHOW_SAMPLES = False` in the setup cell). The stored outputs were produced that way, so the notebook can be shared without exposing a personal music collection.

## Browser demo

Section 9 of the notebook writes `models/ridge.json`, `models/network.json` and `web/song_length_predictor.html`. The HTML file is a single self-contained page built from `web/template.html`. Open it in any browser, type a title and press **Predict** to see both models' median and 95% interval side by side. It re-implements the cleaning, the n-gram features and the network's forward pass in JavaScript, and agrees with the notebook's predictions to about 1e-5 in log-duration.

The generated files contain the n-gram vocabulary of your training titles, which can reveal what is in your library, so they are listed in `.gitignore`. Remove those lines only if you want to publish them, for example to host the demo on GitHub Pages.

## Repository layout

```
.
├── The_song_length_generator.ipynb   # the whole project: data, models, evaluation, export
├── README.md
├── requirements.txt
├── .gitignore
├── data/                             # put your .mp3 files or titles.csv here (not tracked)
├── web/
│   └── template.html                 # page template filled in by section 9
└── models/                           # generated by section 9 (not tracked)
```
