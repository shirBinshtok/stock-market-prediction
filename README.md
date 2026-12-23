# Predicting NASDAQ direction with an LSTM

Can the last 10 trading days tell us if the NASDAQ Composite will rise or fall tomorrow?
I built this as the final project of my M.Sc. in Computer Science (The Open University, 2024).

## What I did

1. **Data:** daily NASDAQ Composite prices, 2014-2023, joined with the US Dollar Index, the federal funds rate and the unemployment rate.
2. **Features:** moving averages, RSI, MACD, CCI, ATR, Bollinger Bands, returns and momentum. I kept the 10 features with a correlation of at least 0.1 with the target.
3. **Split by date:** 70% train, 15% validation, 15% test, with no shuffling.
4. **Model:** a stacked LSTM in Keras (6 layers, dropout 0.2) that reads windows of 10 days.
5. **Tuning:** a search over 7 network sizes, scored on the validation set.

## Results

Test set of 361 trading days:

| | Accuracy |
|---|---|
| LSTM | 54.0% |
| Always guessing "rise" | 52.1% |

For the "rise" class: precision 0.54, recall 0.84, F1 0.65.

The gap over the simple guess is about 7 days out of 361, too small to call a real edge. The high recall also shows that the model says "rise" most of the time. Daily market direction is close to random, and price-based features alone did not change that.

## What I would do differently

- **Fix a data leak.** The scaler and the feature selection were fitted on all the data, before the split. They should be fitted on the training set only.
- **Start with baselines.** Compare to a simple guess and to logistic regression before building a deep network.
- **Use walk-forward validation.** Test on several time periods, not only the last one.
- **Try a smaller network.** Six LSTM layers are a lot for about 1,700 training days.

## Run it

Python 3.10:

```bash
pip install -r requirements.txt
jupyter notebook nasdaq_lstm_prediction.ipynb
```

The data files are not included. See [Data/README.md](Data/README.md) for the files the notebook expects.
The saved outputs in the notebook are from my original run.
