# MRINN
A Market-Rule-Informed Neural Network for Efficient Imbalance Electricity Price Forecasting

**Accepted to Advanced Engineering Informatics 2026 (IF=11.5)**.

Project page: https://runyao-yu.github.io/MRINN/

Paper link: https://www.sciencedirect.com/science/article/pii/S1474034626007755

![Description of Image](static/images/MRINN_model.png)


---


## 🚀 Quick Start
 
The project directory is structured as follows:

    ├── Data/
    ├── Figure/
    ├── library_imbalance/
    │   └── data.py/
    │   └── model.py/
    │   └── evaluation.py/
    ├── MRINN_Tutorial.ipynb

Go through `MRINN_Tutorial.ipynb` to understand the usage, e.g.:
- `Imbalance.load_data()` to read data;
- `Imbalance.build_MRINN()` to initialize the model;
- `Imbalance.make_inference()` to make forecasts;
- `Imbalance.evaluate_performance()` to produce various testing metrics.

## 💾 Installation Requirements

The file **`requirements.txt`** lists all dependencies with fixed versions used in this project. 
- The recommended **Python version** is **3.10**, since TensorFlow 2.16.2 officially supports only Python 3.10 – 3.11. 
- Required Packages:

```txt
tensorflow==2.16.2
numpy==1.26.4
pandas==2.2.2
scikit-learn==1.5.2