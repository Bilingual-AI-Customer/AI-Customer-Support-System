# Modeling

Complaint classification on the Bitext Customer Support dataset (English), 11 categories.
Two models are compared: a TF-IDF + Logistic Regression baseline and a fine-tuned BERT (`bert-base-uncased`).
Input data comes from `../data/processed/`.

## Notebooks (run on Google Colab, T4 GPU)
| Notebook | What it does |
|---|---|
| `notebooks/01_baseline_and_bert.ipynb` | Trains both models on the original training data and evaluates them on three sets |
| `notebooks/02_retrain_with_realistic_data.ipynb` | Same pipeline with 290 extra realistic training examples added; also saves the trained BERT model |

The files each notebook asks you to upload are listed at the top of the notebook.

## Evaluation sets
1. **Original test** (`test.csv`, 4,815 sentences)
2. **Hard subset** (1,275 test sentences whose closest training sentence has TF-IDF cosine similarity < 0.7). It is rebuilt inside the notebooks; `data/hard_subset.csv` is kept for reference.
3. **Realistic set** (`data/realistic_test_draft.csv`, 110 customer-style messages)

## Results (accuracy / macro-F1)

Round 1: original training data

| Set | TF-IDF + LR | BERT |
|---|---|---|
| Original test | 0.9990 / 0.9991 | 0.9994 / 0.9995 |
| Hard subset | 0.9984 / 0.9978 | 0.9992 / 0.9988 |
| Realistic | 0.7545 / 0.7573 | 0.8091 / 0.8016 |

Final: with 290 extra realistic training examples

| Set | TF-IDF + LR | BERT |
|---|---|---|
| Original test | 0.9983 / 0.9981 | 0.9996 / 0.9997 |
| Hard subset | 0.9961 / 0.9944 | 0.9992 / 0.9988 |
| Realistic | 0.9182 / 0.9176 | 0.9545 / 0.9543 |

Raw tables: `results/comparison_1_original_data.csv` and `results/comparison_2_final.csv`.

## Key findings
- Bitext is synthetic and template-based, so both models reach about 99.9% on the original test set. This does not reflect real customer messages.
- On realistic phrasing the scores drop to 75% (TF-IDF) and 81% (BERT). Many words common in real messages (for example "card", "bank", "rejected") barely appear in the training data.
- Adding 290 realistic examples raises the realistic scores to 92% and 95% without hurting the original test set. Data quality and diversity mattered more than the choice of model.
- BERT is better than the baseline on all three sets, but the gap on the original test set is very small.

## Limitations
- The realistic set and the extra training examples (`data/extra_train_realistic_v2.csv`) were written by hand with the help of an AI assistant, in a similar style, and their labels were not independently reviewed. The realistic scores are therefore approximate and likely optimistic. An independent test written by other people is needed for an unbiased estimate.
- The realistic set is small (110 messages).
- The classifier is closed-set: it always assigns one of the 11 categories, so out-of-scope messages (for example "who is Mohamed Salah") are still assigned a category.
- English only.
- Trained model weights are not stored in this repository.
