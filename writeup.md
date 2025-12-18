# Fine-Tuning a Hugging Face Time-Series Forecasting Model

## Goal
This project fine-tunes a Hugging Face time-series forecasting model using the Trainer API on a large time-series dataset (>500K total observations).

## Dataset
I used sktime.datasets.ForecastingData to load a Monash Forecasting Repository dataset. The dataset is `traffic_hourly_dataset` (hourly frequency), which contains many related time series. In the notebook, I verified dataset size by summing the lengths across all series and confirmed the total number of observations is greater than 500,000.

## Forecasting Task Setup
The forecasting task is: given a window of past values (context), predict the next `prediction_length` time steps (forecast horizon).

To train a deep model, I converted the datainto many sliding-window training examples. Each training example includes:
- `past_values` (context window)
- `future_values` (target horizon)
- time features (calendar/positional signals like hour-of-day plus an “age” feature)
- observed masks (to handle missing/padded values)

This is why the notebook includes a transformation/windowing step before training.

## Model and Architecture
The model is a Transformer-based forecasting model (Time Series Transformer). Architecturally, this falls under the Transformer family discussed in the survey (as opposed to CNN-based or LSTM/RNN-based models). The main idea is that attention mechanisms can learn dependencies across time, which is useful for hourly traffic data where there are repeated daily/weekly patterns and potentially longer-range effects.

- The model encodes the historical context.
- It learns representations using attention rather than only recurrence.
- It produces a forecast for the next horizon.

## Training with Hugging Face Trainer
I fine-tuned the model using Hugging Face’s Trainer API:
- The training dataset yields batches containing the model’s required tensors (past/future values, time features, masks).
- I ran a limited number of fine-tuning steps to keep runtime reasonable for a class assignment.

## Connection to the Survey Paper
The survey emphasizes that time-series forecasting includes multiple deep learning architecture families (CNN, RNN/LSTM, Transformers) and highlights challenges like non-stationarity (patterns changing over time), time encoding/representation, and generalization under distribution shift.

This project does the following:
- Using a Transformer architecture (one major modern family in the survey).
- Includeing time features, which the survey discusses as important for forecasting performance.
- Working with a realistic traffic dataset where distribution shift and changing patterns are plausible

