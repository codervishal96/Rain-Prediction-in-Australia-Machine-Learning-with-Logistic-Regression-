# Rain Prediction in Australia

Predicts whether it will rain tomorrow using logistic regression.

| Accuracy | Precision (rain) | Recall (rain) | ROC AUC |
|---|---|---|---|
| 0.854 | 0.744 | 0.518 | 0.877 |

## Files
- `rain_prediction.ipynb`: data cleaning, visualization, modelling, evaluation
- `train_model.py`: trains the model and saves `model.joblib`
- `app.py`: Streamlit web app
- `weatherAUS.csv`: dataset

## Run locally (Python 3.12)
    pip install -r requirements.txt
    python train_model.py
    streamlit run app.py

The notebook also needs `matplotlib`, `seaborn` and `jupyter`.
