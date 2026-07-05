# Coffee Drying AI

🌐 Languages: [English](README.md) | [Tiếng Việt](README.vi.md)

Project mô phỏng và dự đoán quá trình phơi cà phê bằng mô hình GRU/RNN.

Hệ thống dự đoán hai giá trị liên tục:

- `current_moisture`: độ ẩm hiện tại của hạt cà phê.
- `remaining_turn_time`: thời gian còn lại đến lần đảo cà phê tiếp theo.

Toàn bộ biến thời gian trong implementation này là **khoảng thời gian tính bằng phút**, không dùng timestamp tuyệt đối.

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
````

---

## 2. Bài toán

Đây là bài toán **multivariate time-series regression**.

Model không phân loại quá trình phơi là `good` hay `bad`. Thay vào đó, model học từ dữ liệu cảm biến môi trường theo thời gian và các thông tin thủ công của một lần dự đoán để dự đoán:

```text
current_moisture
remaining_turn_time
```

Các khuyến nghị như:

```text
Nên đảo cà phê ngay.
Tiếp tục phơi.
Có thể kết thúc phơi.
```

được suy ra bằng rule-based logic trong `predict.py` hoặc `demo.py`, không phải nhãn trực tiếp của model.

---

## 3. Input đúng khi chạy predict

Phiên bản hiện tại dùng input đúng theo cấu trúc đã chốt:

```text
Scalar input của một sample
+
Environmental sensor time-series
```

### 3.1 Scalar input

Một sample dự đoán có 4 scalar input:

```text
historical_bean_moisture
coffee_layer_thickness
previous_turn_time
prediction_time
```

Ý nghĩa:

| Input                      | Ý nghĩa                                                            | Đơn vị |
| -------------------------- | ------------------------------------------------------------------ | ------ |
| `historical_bean_moisture` | Độ ẩm của hạt được đo đúng 15 phút trước thời điểm dự đoán         | %      |
| `coffee_layer_thickness`   | Độ dày lớp cà phê được trải trên sân/phơi                          | cm     |
| `previous_turn_time`       | Thời điểm đảo gần nhất, biểu diễn bằng số phút từ lúc bắt đầu phơi | phút   |
| `prediction_time`          | Thời điểm cần dự đoán, biểu diễn bằng số phút từ lúc bắt đầu phơi  | phút   |

Lưu ý: `previous_turn_time` và `prediction_time` là **duration-based time**, không phải datetime/timestamp.

Ví dụ:

```json
{
  "historical_bean_moisture": 42.5,
  "coffee_layer_thickness": 4.0,
  "previous_turn_time": 90.0,
  "prediction_time": 135.0
}
```

### 3.2 Environmental sensor time-series

Time-series chỉ có đúng 3 feature môi trường:

```text
air_humidity
temperature
ventilation
```

Mỗi record cách nhau 15 phút.

Ví dụ:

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

Với `window_size = 8`, input time-series cần có ít nhất 8 record gần nhất.

---

## 4. Output của model

Model dự đoán 2 giá trị:

```text
current_moisture
remaining_turn_time
```

Ý nghĩa:

| Output                | Ý nghĩa                                             | Đơn vị |
| --------------------- | --------------------------------------------------- | ------ |
| `current_moisture`    | Độ ẩm hiện tại của hạt cà phê tại thời điểm dự đoán | %      |
| `remaining_turn_time` | Thời gian còn lại đến lần đảo cà phê tiếp theo      | phút   |

Model không output timestamp tuyệt đối.

---

## 5. Model Input Format

Model GRU hiện tại nhận **hai input**.

### 5.1 Sensor sequence input

```text
sensor_sequence.shape = (batch_size, window_size, 3)
```

Trong đó 3 feature là:

```text
air_humidity
temperature
ventilation
```

Ví dụ với `batch_size = 64` và `window_size = 8`:

```text
(64, 8, 3)
```

### 5.2 Scalar feature input

```text
scalar_features.shape = (batch_size, 4)
```

Trong đó 4 feature là:

```text
historical_bean_moisture
coffee_layer_thickness
previous_turn_time
prediction_time
```

Ví dụ:

```text
(64, 4)
```

### 5.3 Kiến trúc model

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

Điểm quan trọng: **không đưa 7 feature vào cùng một time-series**. Time-series chỉ chứa 3 feature môi trường.

---

## 6. Dataset Storage

CSV vẫn được lưu dạng gọn để dễ đọc và tiết kiệm bộ nhớ:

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

Trong quá trình build input cho model, `dataset/sliding_window.py` tự chuyển từ CSV sang input đúng theo report:

| CSV column                                   | Report-level input               |
| -------------------------------------------- | -------------------------------- |
| `previous_moisture`                          | `historical_bean_moisture`       |
| `coffee_layer_thickness`                     | `coffee_layer_thickness`         |
| `drying_time - elapsed_turn_time`            | `previous_turn_time`             |
| `drying_time`                                | `prediction_time`                |
| `air_humidity`, `temperature`, `ventilation` | environmental sensor time-series |

Nói cách khác, format CSV có thể gọn, nhưng input khi chạy `predict` vẫn đúng cấu trúc:

```text
scalar input + environmental sensor time-series
```

---

## 7. Setup with Conda

Tạo môi trường Conda:

```bash
conda env create -f environment.yml
```

Kích hoạt môi trường:

```bash
conda activate coffee-drying-ai
```

Nếu environment đã tồn tại và cần cập nhật package:

```bash
conda env update -f environment.yml --prune
conda activate coffee-drying-ai
```

Kiểm tra Python:

```bash
python --version
```

---

## 8. Generate Dataset

Sinh dữ liệu giả lập:

```bash
python -m generator.generate_dataset
```

Sau khi chạy xong, thư mục `data/` sẽ có:

```text
data/full.csv
data/train.csv
data/validation.csv
data/test.csv
```

Dataset được chia theo `session_id`, không chia ngẫu nhiên theo từng dòng, để tránh data leakage giữa train, validation và test.

---

## 9. Run Simulator Demo

Chạy demo mô phỏng quá trình phơi cà phê:

```bash
python demo.py --steps 20
```

Chạy chậm hơn để dễ quan sát:

```bash
python demo.py --steps 20 --delay 0.5
```

Demo sẽ in ra từng bước mô phỏng cách nhau 15 phút:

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
Recommendation       : Tiếp tục phơi, chưa cần đảo.
```

`demo.py` dùng logic simulator, chưa phải output của model GRU.

---

## 10. Train GRU Model

Vì model hiện tại đã đổi sang kiến trúc hai input, checkpoint cũ không còn tương thích. Nếu đã từng train bằng kiến trúc cũ, nên xóa checkpoint cũ trước:

```bash
rm -f checkpoints/best_gru.pt
```

Huấn luyện mô hình:

```bash
python train.py --epochs 30
```

Có thể chỉnh số epoch:

```bash
python train.py --epochs 50
```

Sau khi train, checkpoint tốt nhất sẽ được lưu tại:

```text
checkpoints/best_gru.pt
```

Checkpoint lưu các thành phần cần thiết:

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

Đánh giá mô hình trên test set:

```bash
python evaluate.py
```

Kết quả sẽ có dạng:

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

Các metric chính:

* MAE/RMSE cho `current_moisture`, đơn vị `%`.
* MAE/RMSE cho `remaining_turn_time`, đơn vị `minutes`.

---

## 12. Run Prediction Demo

Sau khi đã train model, chạy inference demo từ CSV:

```bash
python predict.py
```

Chọn một session cụ thể:

```bash
python predict.py --csv data/test.csv --session_id 3
```

Chọn một dòng cụ thể trong session:

```bash
python predict.py --csv data/test.csv --session_id 3 --target_index 20
```

Output sẽ có dạng:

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
Tiếp tục phơi, chưa cần đảo.
========================================================================
```

---

## 13. Predict từ JSON input đúng report

Có thể truyền input đúng report qua file JSON.

Ví dụ `sample_input.json`:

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

Chạy predict từ JSON:

```bash
python predict.py --input_json sample_input.json
```

JSON này thể hiện đúng interface của hàm predict:

```text
4 scalar inputs
+
environmental sensor time-series gồm 3 feature
```

---

## 14. Plot Dataset

Vẽ biểu đồ kiểm tra dữ liệu:

```bash
python plot_dataset.py --session_id 0
```

Các hình sẽ được lưu trong thư mục:

```text
figures/
```

Bao gồm:

```text
session_0_temperature.png
session_0_humidity.png
session_0_moisture.png
session_0_remaining_turn.png
```

---

## 15. Full Pipeline

Chạy toàn bộ project từ đầu:

```bash
conda activate coffee-drying-ai

python -m generator.generate_dataset
python demo.py --steps 20
rm -f checkpoints/best_gru.pt
python train.py --epochs 300
python evaluate.py
python predict.py
python predict.py --input_json sample_input.json
python plot_dataset.py --session_id 0
```

---

## 16. Troubleshooting

### Lỗi không tìm thấy file CSV

Nếu gặp lỗi dataset chưa tồn tại, hãy chạy:

```bash
python -m generator.generate_dataset
```

### Lỗi không tìm thấy checkpoint

Nếu gặp lỗi checkpoint chưa tồn tại, hãy train model trước:

```bash
python train.py --epochs 30
```

### Lỗi checkpoint không tương thích

Nếu trước đó đã train bằng phiên bản model cũ, checkpoint có thể không load được.

Cách xử lý:

```bash
rm -f checkpoints/best_gru.pt
python train.py --epochs 30
```

### Lỗi input JSON thiếu sensor record

Nếu gặp lỗi dạng:

```text
environmental_sensor_time_series must contain at least 8 records
```

hãy đảm bảo file JSON có ít nhất `window_size` record cảm biến môi trường.

Mặc định:

```text
window_size = 8
```

### Lỗi import module

Hãy chắc chắn bạn đang chạy lệnh từ thư mục gốc project:

```text
coffee-drying-ai/
```

Ví dụ đúng:

```bash
python -m generator.generate_dataset
```

Không chạy trực tiếp file này từ bên trong thư mục `generator/`.

---

## 17. Ghi chú phiên bản hiện tại

Phiên bản này đã sửa input model theo đúng cấu trúc:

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

Model nhận hai input:

```python
prediction = model(sensor_sequence, scalar_features)
```

thay vì đưa toàn bộ 7 feature vào cùng một time-series.
