# Coffee Drying AI

🌐 Languages: [English](README.md) | [Tiếng Việt](README.vi.md)

Project mô phỏng và dự đoán quá trình phơi cà phê bằng mô hình GRU/RNN.

Mục tiêu của hệ thống là dự đoán:

- Độ ẩm hiện tại của hạt cà phê.
- Thời gian còn lại đến lần đảo cà phê tiếp theo.

Project sử dụng dữ liệu giả lập được sinh theo chuỗi thời gian 15 phút/lần, sau đó huấn luyện mô hình GRU để dự đoán hai giá trị đầu ra.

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
├── environment.yml
└── README.md
````

---

## 2. Input and Output

Trong implementation này, toàn bộ biến thời gian được biểu diễn dưới dạng **khoảng thời gian**, đơn vị là **phút**.

Không dùng timestamp tuyệt đối.

### Input features

Mỗi timestep có các feature sau:

```text
drying_time
elapsed_turn_time
temperature
air_humidity
ventilation
coffee_layer_thickness
previous_moisture
```

Ý nghĩa:

| Feature                  | Ý nghĩa                              | Đơn vị |
| ------------------------ | ------------------------------------ | ------ |
| `drying_time`            | Tổng thời gian đã phơi               | phút   |
| `elapsed_turn_time`      | Thời gian từ lần đảo cà phê gần nhất | phút   |
| `temperature`            | Nhiệt độ môi trường                  | °C     |
| `air_humidity`           | Độ ẩm không khí                      | %      |
| `ventilation`            | Mức thông gió                        | m/s    |
| `coffee_layer_thickness` | Độ dày lớp cà phê                    | cm     |
| `previous_moisture`      | Độ ẩm của hạt ở 15 phút trước        | %      |

### Output targets

```text
current_moisture
remaining_turn_time
```

Ý nghĩa:

| Output                | Ý nghĩa                                 | Đơn vị |
| --------------------- | --------------------------------------- | ------ |
| `current_moisture`    | Độ ẩm hiện tại của hạt cà phê           | %      |
| `remaining_turn_time` | Thời gian còn lại đến lần đảo tiếp theo | phút   |

---

## 3. Model Input Format

Mô hình GRU nhận input dạng sliding window:

```text
(batch_size, window_size, num_features)
```

Ví dụ với `window_size = 8`:

```text
(64, 8, 7)
```

Trong đó:

* `64` là batch size.
* `8` là số timestep quá khứ.
* `7` là số feature tại mỗi timestep.

Environmental sensor time-series được biểu diễn trực tiếp trong chiều `window_size` của tensor đầu vào.

---

## 4. Setup with Conda

Tạo file `environment.yml`:

```yaml
name: coffee-drying-ai
channels:
  - conda-forge
dependencies:
  - python=3.10
  - numpy
  - pandas
  - scikit-learn
  - matplotlib
  - tqdm
  - pip
  - pip:
      - torch
```

Tạo môi trường Conda:

```bash
conda env create -f environment.yml
```

Kích hoạt môi trường:

```bash
conda activate coffee-drying-ai
```

Kiểm tra Python:

```bash
python --version
```

---

## 5. Generate Dataset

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

## 6. Run Simulator Demo

Chạy demo mô phỏng quá trình phơi cà phê:

```bash
python demo.py --steps 20
```

Chạy chậm hơn để dễ quan sát:

```bash
python demo.py --steps 20 --delay 0.5
```

Demo sẽ in ra từng bước mô phỏng cách nhau 15 phút, ví dụ:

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

---

## 7. Train GRU Model

Huấn luyện mô hình GRU:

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

---

## 8. Evaluate Model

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

* MAE cho `current_moisture`, đơn vị `%`.
* RMSE cho `current_moisture`, đơn vị `%`.
* MAE cho `remaining_turn_time`, đơn vị `minutes`.
* RMSE cho `remaining_turn_time`, đơn vị `minutes`.

---

## 9. Run Prediction Demo

Sau khi đã train model, chạy inference demo:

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
GRU INFERENCE DEMO
========================================================================

Latest observed input
------------------------------------------------------------------------
Session ID             : 3
Drying time            : 180 min
Elapsed turn time      : 45 min
Temperature            : 31.42 °C
Air humidity           : 61.20 %
Ventilation            : 2.11 m/s
Layer thickness        : 4.80 cm
Previous moisture      : 44.52 %

Prediction
------------------------------------------------------------------------
Predicted moisture     : 44.103 %
Predicted turn time    : 18.420 min

Ground truth in CSV
------------------------------------------------------------------------
Actual moisture        : 44.010 %
Actual turn time       : 17.905 min

Absolute error
------------------------------------------------------------------------
Moisture error         : 0.093 %
Turn time error        : 0.515 min

Recommendation
------------------------------------------------------------------------
Tiếp tục phơi, chưa cần đảo.
========================================================================
```

---

## 10. Plot Dataset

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

## 11. Full Pipeline

Chạy toàn bộ project từ đầu:

```bash
conda activate coffee-drying-ai

python -m generator.generate_dataset
python demo.py --steps 20
python train.py --epochs 30
python evaluate.py
python predict.py
python plot_dataset.py --session_id 0
```

---

## 12. Notes

Project này dùng dữ liệu giả lập để phục vụ demo thuật toán.

Pipeline chính:

```text
Synthetic coffee drying process
        ↓
Time-series dataset
        ↓
Sliding window construction
        ↓
GRU regression model
        ↓
Predicted current moisture
        ↓
Predicted remaining turn time
```

Toàn bộ bài toán được xem là bài toán **multivariate time-series regression**, không phải classification.

Model không dự đoán nhãn như `good` hoặc `bad`. Thay vào đó, model dự đoán hai giá trị liên tục:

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

được suy ra từ output của model bằng rule-based logic trong phần demo/predict.

---

## 13. Troubleshooting

### Lỗi không tìm thấy file CSV

Nếu gặp lỗi:

```text
Dataset not found
```

hãy chạy:

```bash
python -m generator.generate_dataset
```

### Lỗi không tìm thấy checkpoint

Nếu gặp lỗi:

```text
Checkpoint not found
```

hãy train model trước:

```bash
python train.py --epochs 30
```

### Lỗi import module

Hãy chắc chắn bạn đang chạy lệnh từ thư mục gốc project:

```bash
coffee-drying-ai/
```

Ví dụ đúng:

```bash
python -m generator.generate_dataset
```

Không chạy trực tiếp file này từ bên trong thư mục `generator/`.

### Cập nhật Conda environment

Nếu đã có environment rồi nhưng thêm package mới, chạy:

```bash
conda env update -f environment.yml --prune
conda activate coffee-drying-ai
```

````

Nên đặt file này ở:

```text
coffee-drying-ai/README.md
````

Phần quan trọng nhất trong README là mình đã ghi rõ:

```text
All time variables are durations in minutes, not absolute timestamps.
```

và phần input của model được mô tả là:

```text
scalar features + environmental sensor time-series
```

nhưng time-series được biểu diễn bằng `window_size` của tensor GRU, không phải một input rời khác.
