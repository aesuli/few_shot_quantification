# Few-Shot Quantification

Quantification is the task of estimating the prevalence of classes in an unlabeled population sample. 
Most quantification methods assume the availability of substantial labeled data, to learn through supervised learning a quantification model that is then used to predict prevalences of the unlabeled samples, similarly to standard classification pipelines.

This work explores *few-shot quantification*, i.e., prevalence estimation when only $n$ labeled examples per class are available, with $n\leq 10$ down to the extreme one-shot setting. 
This scenario models applications in which labeling is expensive or time-critical (e.g., monitoring the prevalence of emerging, fast-evolving phenomena), and the quantifier must be built from a handful of class representatives.

We benchmark seven well-known quantification methods in this scenario and propose five different approaches tailored to the few-shot setting. 
Experiments on binary and multiclass quantification datasets show that few-shot quantification is substantially harder than the data-rich setting: on binary datasets, in the one-shot case the best methods reach MRAE $=15.35$ and MAE $=0.22$, whereas with full training data the best values drop to MRAE $=0.44$ and MAE $=0.04$.
The ranking of methods depends on the target measure, the number of labeled examples, and the type of data.
State-of-the-art quantification methods, designed for the data-rich scenario, struggle in the few-shot scenario, indicating that few-shot quantification is a novel open problem that requires different techniques than the data-rich case.

## Methods

- Baselines (QuaPy, with Logistic Regression): CC, PCC, ACC, PACC, EMQ, DyS, KDEyML.
- Methods designed for few-shot quantification: FSNN (`fsnnq.py`), FSPL (`fsplq.py`), FSMM (`fsmmq.py`), FSGMM (`fsgmmq.py`), FSGPEM (`fsgpemq.py`).

## Datasets

- Main experiments: 27 binary and 20 multiclass UCI datasets distributed through QuaPy.
- Optimization of parameters: three binary (Mammographic, Semeion, German) and three multiclass (Maternal Health Risk, Dry Bean, Isolet) UCI datasets.
- Text experiment: Review Kindle, Review IMDb, and TweetEval (positive vs negative), with TF-IDF and with the dense representations of three embedding models (`BAAI/bge-base-en-v1.5`, `Alibaba-NLP/gte-modernbert-base`, `Qwen/Qwen3-Embedding-0.6B`); Review HP with TF-IDF is used for the optimization of parameters.

The datasets are downloaded by QuaPy on first use; TweetEval is downloaded from the [TweetEval repository](https://github.com/cardiffnlp/tweeteval).
The lists of datasets are in `experiment_utils.py`.

## Running the experiments

```
pip install -r requirements.txt
pip install -r requirements-embeddings.txt   # only for the text experiment
```

1. Optimization of the parameters of FSMM, FSPL, FSGMM, and FSGPEM on the optimization datasets.
   Every configuration is tested with ten few-shot samples for each few-shot size, with the same protocol of the main experiments (step 2); on each optimization dataset the configurations are ranked by their error, and the configuration with the best mean rank across the datasets of the group (binary UCI, multiclass UCI, text) is selected, separately for MAE and MRAE.
   ```
   python optimization.py
   ```
   Output: `results/tuning_rankings/` (the selected configurations are printed at the end).

2. Main experiments on the UCI datasets, with few-shot sizes $n\in\{1,2,3,5,10,100\}$ (ten few-shot samples each) and the full training set.
   Test samples are generated with APP (binary datasets: 100 test samples for each of 21 prevalence values) and with its variant based on the Kraemer algorithm (multiclass datasets: 100 test samples).
   FSMM, FSPL, FSGMM, and FSGPEM are run twice, with the configurations selected for MRAE and for MAE.
   ```
   python few_shot_experiments.py
   ```
   Output: one file for each dataset, few-shot size, method, and few-shot sample in `results/<dataset>/`.

3. Text experiment (the embeddings are computed on first use and cached in `embeddings/`).
   ```
   python text_experiments.py
   ```
   Output: `results_text/<dataset>__<representation>/`.

4. Validation of the optimization procedure: all the configurations tested on the UCI evaluation datasets (this breaks the few-shot assumption, and is used only to compare the selected configurations with the best and the average ones).
   ```
   python optimization_actual_datasets.py
   ```
   Output: `results/actual_dataset_tuning_rankings/`.

All the scripts accept `--method` and `--dataset` to run a single method or dataset; existing results are skipped (use `--overwrite` to replace them).

## Tables and figures

The scripts write LaTeX tables and PDF figures to `tables/` (the tables use the macros in `tables/macros.tex` and the `siunitx` package):

- `generate_tables.py`: MRAE and MAE on the binary and multiclass UCI datasets, computation times, detailed results on each dataset.
- `generate_critical_difference_diagrams.py`: Friedman tests, Critical Difference diagrams, distribution of the ranks of the methods.
- `generate_text_tables.py`: text experiment, methods for each representation and comparison of the representations.
- `generate_optimization_effectiveness_table.py`: improvement of the optimization procedure, comparison with the default configurations, stability of the selection (`--fspl-correlation` also computes the correlation between the improvement of FSPL and the properties of the datasets).
- `generate_optimization_summary_table.py`: configurations selected by the optimization procedure.
