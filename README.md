# Coffee Drying AI

🌐 Languages: [English](README.md) | [Tiếng Việt](README.vi.md)

This project simulates and predicts the coffee drying process using a GRU/RNN model.

The system predicts two continuous values:

- `current_moisture`: the current moisture level of the coffee beans.
- `remaining_turn_time`: the remaining time until the next coffee turning operation.

All time-related variables in this implementation are represented as **durations in minutes**, not absolute timestamps.

- [video demo](https://drive.google.com/file/d/1LsRRhuVZYwgr7IBfuDyiKRd3JYx9uRG0/view?usp=sharing)
---

## 1. Project Structure

```text
coffee-drying-ai/
│
├── generator/
│   ├── __init__.py
│   ├── config.py
│   ├── weather.py
│   ├── drying.py
│   ├── simulator.py
│   └── generate_dataset.py
│
├── dataset/
│   ├── __init__.py
│   ├── dataset.py
│   └── sliding_window.py
│
├── models/
│   ├── __init__.py
│   └── gru.py
│
├── data/
│   ├── full.csv
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
│
├── checkpoints/
│   └── best_gru.pt
│
├── figures/
│
├── demo.py
├── train.py
├── evaluate.py
├── predict.py
├── plot_dataset.py
├── sample_input.json
├── environment.yml
├── requirements.txt
├── README.md
└── README.vi.md
```

---

## 2. Problem Definition

This project is formulated as a **multivariate time-series regression** problem.

The model does not classify the drying process as `good` or `bad`. Instead, it learns from environmental sensor time-series data and scalar prediction inputs to estimate:

```text
current_moisture
remaining_turn_time
```

Recommendations such as:

```text
Turn the coffee immediately.
Continue drying.
The coffee is dry enough to finish the drying process.
```

are derived using rule-based logic in `predict.py` or `demo.py`. They are not direct classification labels predicted by the model.

---

## 3. Report-Aligned Prediction Input

The current version uses the input structure aligned with the project report:

```text
Scalar input of one prediction sample
+
Environmental sensor time-series
```

### 3.1 Scalar Input

Each prediction sample has 4 scalar input variables:

```text
historical_bean_moisture
coffee_layer_thickness
previous_turn_time
prediction_time
```

Meaning:

| Input | Description | Unit |
|---|---|---|
| `historical_bean_moisture` | Moisture level of the coffee beans measured exactly 15 minutes before the prediction time | % |
| `coffee_layer_thickness` | Physical thickness of the coffee layer spread for drying | cm |
| `previous_turn_time` | Most recent coffee turning time, represented as minutes from the start of the drying session | minutes |
| `prediction_time` | Current prediction time, represented as minutes from the start of the drying session | minutes |

Note: `previous_turn_time` and `prediction_time` are **duration-based time variables**, not datetime/timestamp values.

Example:

```json
{
  "historical_bean_moisture": 42.5,
  "coffee_layer_thickness": 4.0,
  "previous_turn_time": 90.0,
  "prediction_time": 135.0
}
```

### 3.2 Environmental Sensor Time-Series

The environmental sensor time-series contains exactly 3 features:

```text
air_humidity
temperature
ventilation
```

Each record is collected at a fixed 15-minute interval.

Example:

```json
[
  {
    "air_humidity": 84.2,
    "temperature": 25.1,
    "ventilation": 1.4
  },
  {
    "air_humidity": 79.8,
    "temperature": 27.6,
    "ventilation": 1.8
  }
]
```

With the default `window_size = 8`, the input time-series must contain at least 8 recent sensor records.

---

## 4. Model Output

The model predicts 2 continuous values:

```text
current_moisture
remaining_turn_time
```

Meaning:

| Output | Description | Unit |
|---|---|---|
| `current_moisture` | Predicted current moisture level of the coffee beans at prediction time | % |
| `remaining_turn_time` | Estimated remaining time until the next coffee turning operation | minutes |

The model does not output an absolute timestamp.

---

## 5. Model Input Format

The current GRU model receives **two inputs**.

### 5.1 Sensor Sequence Input

```text
sensor_sequence.shape = (batch_size, window_size, 3)
```

The 3 features are:

```text
air_humidity
temperature
ventilation
```

Example with `batch_size = 64` and `window_size = 8`:

```text
(64, 8, 3)
```

### 5.2 Scalar Feature Input

```text
scalar_features.shape = (batch_size, 4)
```

The 4 scalar features are:

```text
historical_bean_moisture
coffee_layer_thickness
previous_turn_time
prediction_time
```

Example:

```text
(64, 4)
```

### 5.3 Model Architecture

```text
Environmental sensor time-series
shape = (batch_size, window_size, 3)
        ↓
      GRU branch

Scalar sample features
shape = (batch_size, 4)
        ↓
      MLP branch

GRU embedding + scalar embedding
        ↓
Regression head
        ↓
current_moisture, remaining_turn_time
```

Important: the model does **not** put all 7 features into one time-series. The time-series contains only the 3 environmental sensor features.

---

## 6. Dataset Storage

The CSV files are stored in a compact format:

```text
session_id
drying_time
elapsed_turn_time
temperature
air_humidity
ventilation
coffee_layer_thickness
previous_moisture
current_moisture
remaining_turn_time
```

During model input construction, `dataset/sliding_window.py` automatically maps the compact CSV columns into the report-level input format:

| CSV column | Report-level input |
|---|---|
| `previous_moisture` | `historical_bean_moisture` |
| `coffee_layer_thickness` | `coffee_layer_thickness` |
| `drying_time - elapsed_turn_time` | `previous_turn_time` |
| `drying_time` | `prediction_time` |
| `air_humidity`, `temperature`, `ventilation` | environmental sensor time-series |

In other words, the CSV format can remain compact, while the prediction interface still follows:

```text
scalar input + environmental sensor time-series
```

---

## 7. Setup with Conda

Create the Conda environment:

```bash
conda env create -f environment.yml
```

Activate the environment:

```bash
conda activate coffee-drying-ai
```

If the environment already exists and dependencies need to be updated:

```bash
conda env update -f environment.yml --prune
conda activate coffee-drying-ai
```

Check Python:

```bash
python --version
```

---

## 8. Generate Dataset

Generate the synthetic dataset:

```bash
python -m generator.generate_dataset
```

After running the command, the `data/` directory will contain:

```text
data/full.csv
data/train.csv
data/validation.csv
data/test.csv
```

The dataset is split by `session_id`, not randomly by rows, to avoid data leakage between train, validation, and test sets.

---

## 9. Run Simulator Demo

Run the coffee drying simulator demo:

```bash
python demo.py --steps 20
```

Run it more slowly for easier observation:

```bash
python demo.py --steps 20 --delay 0.5
```

The demo prints one simulated step every 15 minutes:

```text
Drying time          :       0 min
Elapsed turn time    :       0 min
Temperature          :   24.61 °C
Air humidity         :   85.40 %
Ventilation          :    1.59 m/s
Layer thickness      :    4.63 cm
Previous moisture    :   57.74 %
Current moisture     :   57.62 %
Remaining turn time  :   96.20 min
Recommendation       : Continue drying, no need to turn yet.
```

`demo.py` uses the simulator logic. It is not the GRU model output.

---

## 10. Train GRU Model

Because the current model uses a two-input architecture, checkpoints from the old single-input model are not compatible. If you trained a previous version, remove the old checkpoint first:

```bash
rm -f checkpoints/best_gru.pt
```

Train the model:

```bash
python train.py --epochs 30
```

You can change the number of epochs:

```bash
python train.py --epochs 50
```

The best checkpoint will be saved to:

```text
checkpoints/best_gru.pt
```

The checkpoint stores:

```text
model_state_dict
sensor_scaler
scalar_scaler
target_scaler
sensor_columns
scalar_columns
target_columns
window_size
model_config
```

---

## 11. Evaluate Model

Evaluate the model on the test set:

```bash
python evaluate.py
```

Expected output format:

```text
========================================================================
Evaluation on test set
========================================================================
Samples: 1200

Current Moisture Prediction
MAE  : 0.xxx %
RMSE : 0.xxx %

Remaining Turn Time Prediction
MAE  : x.xxx minutes
RMSE : x.xxx minutes
========================================================================
```

Main metrics:

- MAE/RMSE for `current_moisture`, measured in `%`.
- MAE/RMSE for `remaining_turn_time`, measured in `minutes`.

---

## 12. Run Prediction Demo

After training the model, run inference from CSV:

```bash
python predict.py
```

Select a specific session:

```bash
python predict.py --csv data/test.csv --session_id 3
```

Select a specific target row in a session:

```bash
python predict.py --csv data/test.csv --session_id 3 --target_index 20
```

Expected output format:

```text
========================================================================
REPORT-ALIGNED GRU PREDICTION
========================================================================
Session ID: 3

Scalar input
------------------------------------------------------------------------
Historical bean moisture : 44.520 %
Coffee layer thickness   : 4.800 cm
Previous turn time       : 135.000 min
Prediction time          : 180.000 min

Environmental sensor time-series
------------------------------------------------------------------------
Features: air_humidity, temperature, ventilation | Length: 8

Prediction
------------------------------------------------------------------------
Predicted current moisture  : 44.103 %
Predicted remaining turn    : 18.420 min

Ground truth from CSV
------------------------------------------------------------------------
Actual current moisture     : 44.010 %
Actual remaining turn       : 17.905 min

Absolute error
------------------------------------------------------------------------
Moisture error              : 0.093 %
Turn time error             : 0.515 min

Recommendation
------------------------------------------------------------------------
Continue drying, no need to turn yet.
========================================================================
```

---

## 13. Predict from Report-Level JSON Input

You can also pass a report-aligned input through a JSON file.

Example `sample_input.json`:

```json
{
  "historical_bean_moisture": 42.5,
  "coffee_layer_thickness": 4.0,
  "previous_turn_time": 90.0,
  "prediction_time": 135.0,
  "environmental_sensor_time_series": [
    {
      "air_humidity": 84.2,
      "temperature": 25.1,
      "ventilation": 1.4
    },
    {
      "air_humidity": 79.8,
      "temperature": 27.6,
      "ventilation": 1.8
    },
    {
      "air_humidity": 76.1,
      "temperature": 28.2,
      "ventilation": 1.9
    },
    {
      "air_humidity": 72.3,
      "temperature": 30.2,
      "ventilation": 2.1
    },
    {
      "air_humidity": 68.0,
      "temperature": 31.5,
      "ventilation": 2.3
    },
    {
      "air_humidity": 65.4,
      "temperature": 32.1,
      "ventilation": 2.4
    },
    {
      "air_humidity": 62.7,
      "temperature": 33.0,
      "ventilation": 2.5
    },
    {
      "air_humidity": 60.2,
      "temperature": 34.1,
      "ventilation": 2.6
    }
  ]
}
```

Run prediction from JSON:

```bash
python predict.py --input_json sample_input.json
```

This JSON file represents the correct prediction interface:

```text
4 scalar inputs
+
environmental sensor time-series with 3 features
```

---

## 14. Plot Dataset

Plot the generated data for inspection:

```bash
python plot_dataset.py --session_id 0
```

The figures will be saved to:

```text
figures/
```

Generated plots include:

```text
session_0_temperature.png
session_0_humidity.png
session_0_moisture.png
session_0_remaining_turn.png
```

---

## 15. Full Pipeline

Run the full project pipeline from the beginning:

```bash
conda activate coffee-drying-ai

python -m generator.generate_dataset
python demo.py --steps 20
rm -f checkpoints/best_gru.pt
python train.py --epochs 30
python evaluate.py
python predict.py
python predict.py --input_json sample_input.json
python plot_dataset.py --session_id 0
```

---

## 16. Troubleshooting

### CSV files not found

If the dataset does not exist, run:

```bash
python -m generator.generate_dataset
```

### Checkpoint not found

If the checkpoint does not exist, train the model first:

```bash
python train.py --epochs 30
```

### Incompatible checkpoint

If you previously trained the old single-input model, the checkpoint may fail to load.

Fix:

```bash
rm -f checkpoints/best_gru.pt
python train.py --epochs 30
```

### JSON input does not have enough sensor records

If you see an error like:

```text
environmental_sensor_time_series must contain at least 8 records
```

make sure the JSON file contains at least `window_size` environmental sensor records.

Default:

```text
window_size = 8
```

### Import error

Make sure you run commands from the project root:

```text
coffee-drying-ai/
```

Correct example:

```bash
python -m generator.generate_dataset
```

Do not run `generate_dataset.py` directly from inside the `generator/` directory.

---

## 17. Current Version Notes

This version updates the model input structure to:

```text
Scalar input:
    historical_bean_moisture
    coffee_layer_thickness
    previous_turn_time
    prediction_time

Time-series input:
    air_humidity
    temperature
    ventilation
```

The model receives two inputs:

```python
prediction = model(sensor_sequence, scalar_features)
```

instead of putting all 7 features into a single time-series.