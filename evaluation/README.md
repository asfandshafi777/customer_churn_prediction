# Abdullah's handoff
Open REPORT.md first. The completed run is in evaluation_results. No rerun or private CSV files are needed. Submit the existing results and keep the test set closed.

## Reproduction only
The entry point was tested in an isolated Linux cloud workspace with Python 3.12. Use a fresh isolated environment with no secrets. Joblib files can execute code. Only use trusted artifacts. Install dependencies before disconnecting the environment from the network. From the unpacked folder, prepare the source with these commands.

    git clone https://github.com/asfandshafi777/customer_churn_prediction.git team
    git -C team checkout --detach 87e4b6873913e3c2f615821e1a913c3a7765ba38
    python -m pip install -r requirements.txt

Only for an authorized independent reproduction, run from an empty working directory beside the supplied results.

    mkdir reproduction
    cd reproduction
    python ../evaluation.py ../team

The script refuses to score when evaluation_results already exists in the working directory. It verifies the cleaned data, training split and model bytes. A failed check means stop and check versions and files. Do not adjust the model using these scores.

## Team integration
Ali's churun_pipeline.py defines preprocessing. Asjad's model_tuning.py saved the winning fitted pipeline as best_model.joblib. Neither script needs to run. The final churn_pipeline.joblib is a verified byte-for-byte copy. Feed it a DataFrame with the same 19 columns as X_train.csv, excluding customerID and Churn. Class 1 means churn. metrics.json records the source commit and SHA-256. The plot and classification report contain aggregate counts only.
