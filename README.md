# Credit Card Fraud Detection

Scores card transactions for fraud with a scikit-learn model and a Streamlit app.

Dataset: "Credit Card Fraud Detection" by the ULB Machine Learning Group, on Kaggle.

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Results
- Model: Random Forest
- Test PR-AUC: 0.833
- Precision (fraud): 88.9%
- Recall (fraud): 75.8%

**Live demo:** https://credit-card-fraud-detection-eyipipxm4zke6kecg2vt2g.streamlit.app/

The demo sample contains extra fraud cases so that detections are visible.
