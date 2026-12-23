# Customer churn evaluation

Start with [the report](REPORT.md) and [saved results](evaluation_results/). Reviewing them requires no installation, private CSVs or repeat scoring.

## Working from a checkout

Run the following from the repository root, where `evaluation/`, `X_train.csv` and `best_model.joblib` sit together. The original evaluation used an isolated Linux environment with Python 3.12. For reproduction, start in a fresh Python 3.12 environment with no secrets and use the pinned packages.

    python -m pip install -r evaluation/requirements.txt
    python evaluation/evaluation.py --help

The help command checks the entry point without scoring. A separate local check on Windows with Python 3.15, scikit-learn 1.10.0 and joblib 1.5.3 reloaded the verified pipeline and predicted one synthetic customer. That check used compatible local libraries and did not repeat the held-out evaluation. The pins target Python 3.12.

## Exploring the data

Open [churn_eda.ipynb](../churn_eda.ipynb) to review the saved plots. To reproduce the plots, open the repository root in Jupyter or VS Code with notebook support, select the environment with the requirements above as the kernel, and run the cells in order from the root. The notebook reads `cleaned_churn_data.csv` by relative path and uses seaborn for plots.

The original EDA summarized the full cleaned dataset, including rows later used for testing. Neither the tuning script nor the evaluation script reads the notebook or its descriptive plots. Model fitting and cross-validation used only training rows. Prior exposure to full-data summaries may have influenced human decisions, so we cannot claim a completely unseen test set.

## Independent reproduction only

The reviewed training snapshot is `87e4b6873913e3c2f615821e1a913c3a7765ba38`. Use the checkout containing this evaluation folder and the original data and model files. Leave the saved results in place. Only load trusted joblib files, which can execute code. Disconnect the isolated environment from the network after setup.

Only if an independent evaluation is authorized, create a new empty directory from the repository root. Stop if it already exists.

    mkdir reproduction
    cd reproduction
    python ../evaluation/evaluation.py ..

The final `..` points to the repository root. The script checks the cleaned data, training split and model bytes before scoring. It writes to `reproduction/evaluation_results/` and refuses to score if `evaluation_results/` already exists in the working directory. Stop on any failed check. Do not remove the guard, repeat the run to tune the model or commit duplicate results.

## Saved pipeline

`churun_pipeline.py` defines preprocessing. `model_tuning.py` saved the fitted winner as `best_model.joblib`. Neither script needs to run for review. [churn_pipeline.joblib](evaluation_results/churn_pipeline.joblib) is a byte-identical copy. Supply the 19 columns of `X_train.csv` in order, excluding `customerID` and `Churn`. Class 1 means churn. [metrics.json](evaluation_results/metrics.json) records the training commit and model SHA-256.
