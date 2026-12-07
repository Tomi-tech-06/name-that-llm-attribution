# Name That LLM — Attribution Pipeline Study

A Kaggle NLP study of 18-class language model attribution through community Transformer reader ensembles, token likelihoods and within-family refinement.

[Competition](https://www.kaggle.com/competitions/name-that-llm)

## System overview (original Kaggle pipeline)

```mermaid
flowchart TD
    A[Text passage] --> B[Community reader ensemble]
    B --> C[18-class base logits]
    C --> D[Selective GLM likelihood scoring]
    D --> E[PB-115 features and calibrated LR/LightGBM]
    C --> F[Stylometric sibling residual]
    E --> G[Guarded sibling odds and protected decisions]
    F --> G
    G --> H[Typographic filtering]
    H --> I[ID-aligned model predictions]
```

The original notebook integrates Qwen, Llama, DeBERTa and additional community reader assets. GLM-5.3 and GLM-5.3-Flash score selected passages (configured maximum coverage 40%). PB-115 combines 54 likelihood features and 61 paired-token features. The sibling-odds experiment uses weight 0.55 and a top-two logit margin below 0.8 for within-family changes. Typographic rules are empirical training-set observations rather than universal properties of language models.

## Scope of work

- Study and reproduce a community inference stack rather than claim original pretraining or full ensemble authorship.
- Examine PB-115 features, calibrated probability blending, stylometry and sibling-model disambiguation.
- Audit punctuation patterns on the labeled training set.
- Document grouped validation by `prompt_id` and the resource constraints of the intended dual-T4 Kaggle scoring environment.

## Recorded evidence

| Observation | Result |
|---|---:|
| Labeled training passages | 2,699 |
| Target classes | 18 |
| PB-115 feature count | 115 |
| Spaced em-dash | 86 |
| Curly quotes | 607 |
| Em-dash | 1,052 |
| Em-dash and curly quote overlap | 132 |
| Curly quotes in Claude/GLM | 0 |
| Em-dash in Gemini | 1 |

The earlier leaderboard screenshot shows provisional rank 203/7,171 (top 2.83%) in November 2026. The exact notebook version corresponding to that rank is unverified. The 0.724 reference score belongs to the upstream lumibee solution, not an independently verified score of this adaptation.

The saved notebook ran `FAST_COMMIT=True`: prefit votes passed on three rows and PB-115 smoke testing passed on five rows. Full scoring rerun logs are not available. The original grouped-validation diagnostic stopped with `NameError: name 'Path' is not defined`; no cross-validation accuracy is claimed.

## Run the portable audits

```bash
python -m pip install -r requirements.txt
python src/audit.py --train data/train.csv
```

For the optional 5-fold prompt-grouped diagnostic, obtain the original PB-115 feature assets through their permitted source. Place `spec.json`, `flash_features.csv`, `glm53_features.csv` and `paired_token_features.parquet` in `artifacts/pb115/`:

```bash
python src/audit.py --train data/train.csv --pb115-dir artifacts/pb115
```

The new utility imports `Path` explicitly, fits scalers and logistic regression only within each training fold, and reports balanced accuracy for 18-class and GLM-vs-other classification. It has not been run against the original feature dataset. No new accuracy is reported. The notebook `notebooks/analysis.ipynb` exposes these audits as a lightweight entry point.

## Reproducing the full competition inference

The full original notebook depends on many separately mounted Kaggle datasets, models, adapters, offline wheels and an embedded upstream payload. It is not a standalone local application. The public portfolio intentionally excludes those assets and full upstream source. Refer to the credited notebooks and restore the original permitted Kaggle inputs and GPU environment if reproducing the entire stack.

## Credits

- [lumibee: PB-115 likelihood pipeline](https://www.kaggle.com/code/lumibee/0-724-pb-115-likelihood-unlocked-glm-coverage), [PB-115 features](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)
- [ranjeet258: Sibling Odds](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds)
- [estopadilla: GLM likelihood stage](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix)
- [dennis6886: Guarded Fable return](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return)
- [lightningv08: GSQ reader integration](https://www.kaggle.com/code/lightningv08/0-724-glm-pb115-sibling-odds-qwen3-8-27b)
- [alexchilton: leaderboard experiment analysis](https://www.kaggle.com/code/alexchilton/name-that-llm-0-722-what-moved-the-board)
- Additional credits from the original notebook: areebbb, goodpjw, zayd88903, dhruvtibarewal, ozertuu, lbjyang, feiyu26, jamesliebel.

No competition data, model weights, adapters, third-party payloads or upstream code are distributed here. Check each source's license and competition rules before republishing the original notebook.

## Verification status

The new audit functions were smoke-tested with synthetic data. The grouped estimator was checked with synthetic in-memory features; parquet asset loading was not executed in the preparation environment because the parquet engine was unavailable. Install `pyarrow` from the requirements before using PB-115 assets. The actual competition data and complete scoring pipeline were not rerun.
