# 🏀 NBA Draft Prediction from NCAA Player Statistics

> **Cornell Tech — Practical Applications of Machine Learning (PAML) Team Project**

Can NCAA player statistics help identify future NBA draft picks?

This project builds an end-to-end machine learning pipeline to predict whether an NCAA player-season will result in a **first-round selection, second-round selection, or no draft selection**, using only publicly available college basketball statistics.

Three classifiers — **Logistic Regression, K-Nearest Neighbors (KNN), and a shallow Multi-Layer Perceptron (MLP)** — were implemented from scratch using NumPy and Pandas and evaluated under severe class imbalance. The final system is deployed through an interactive Streamlit application for player exploration, draft projection, counterfactual simulation, and model evaluation.

**Best model:** MLP — **0.531 Macro-F1 / 0.952 multiclass AUROC**

[Live Streamlit Demo](https://predicting-nba-draft-from-ncaa-player-statistics.streamlit.app) · [Final Project Report](reports/PAML_Final_Project.pdf)

---

## Key Results

| Model               |  Macro-F1 | Multiclass AUROC |  Accuracy | Drafted Recall |
| ------------------- | --------: | ---------------: | --------: | -------------: |
| Logistic Regression |     0.443 |            0.942 |     0.947 |      **0.740** |
| KNN                 |     0.470 |            0.722 |     0.968 |          0.560 |
| **MLP**             | **0.531** |        **0.952** | **0.979** |          0.640 |

The **MLP was selected for deployment** because it achieved the strongest overall balance between minority-class performance and class separability.

Because more than 97% of player-seasons are undrafted, accuracy alone is highly misleading. Model selection therefore emphasized **Macro-F1, multiclass AUROC, drafted-player recall, and per-class error analysis**.

Validation-based decision threshold tuning was also used to improve detection of rare drafted players.

---

## My Contributions — Pin-Yeh Lai

This was a six-person Cornell Tech team project. My primary technical responsibility was **exploratory data analysis and comprehensive model error analysis**.

### Exploratory Data Analysis

I analyzed the processed NCAA player dataset to identify patterns that informed preprocessing, model design, and evaluation:

* Analyzed the extreme **draft-class imbalance**, confirming that approximately 97% of player-seasons were undrafted and motivating the use of Macro-F1, AUROC, and class-aware evaluation rather than raw accuracy.
* Investigated relationships between raw scoring and advanced efficiency metrics, identifying an **elite performance cluster** while also observing substantial overlap between drafted and undrafted players.
* Identified extreme statistical outliers and potential data-entry anomalies that supported additional data-cleaning decisions.
* Examined **historical draft-rate stability across seasons**, including the abnormal behavior around the 2020 season.
* Evaluated engineered features such as `Freshman_Star`, `Elite_Recruit`, `Scoring_Gravity`, and `Playmaker_Usg` to determine whether they captured meaningful draft-related signals beyond raw box-score statistics.

The EDA is available in [`Final_Project_EDA.ipynb`](Final_Project_EDA.ipynb).

### Error Analysis

I conducted detailed post-evaluation analysis across Logistic Regression, KNN, and MLP predictions to identify systematic failure modes:

* Compared confusion matrices across all three classifiers.
* Analyzed **false positives**, where statistically strong NCAA players were incorrectly predicted as drafted.
* Examined confusion between **first-round and second-round selections**, whose statistical profiles often overlap.
* Quantified **missed drafted players** and studied the recall/precision trade-off introduced by decision-threshold tuning.
* Connected model errors to limitations of the public NCAA feature set, including the absence of factors such as athletic measurements, positional scarcity, team needs, and scouting information.

The analysis helped characterize where the system can function as a useful screening tool and where statistical prediction should be supplemented by additional scouting information.

---

## Dataset

The project uses the public **College Basketball 2009–2021 + NBA Advanced Stats** dataset.

The unit of analysis is a **player-season**.

| Split      | Seasons       | Player-Seasons |
| ---------- | ------------- | -------------: |
| Train      | 2009–2017     |         16,846 |
| Validation | 2018–2019     |          3,643 |
| Test       | 2020–2021     |          4,956 |
| **Total**  | **2009–2021** |     **25,445** |

The processed dataset contains **67 columns**, including:

* 64 numerical features
* 3 categorical features
* Player and team information
* Box-score statistics
* Advanced efficiency metrics
* Recruiting information
* Engineered prospect indicators

### Target

| Label | Draft Outcome |
| ----: | ------------- |
|   `0` | Undrafted     |
|   `1` | Second Round  |
|   `2` | First Round   |

One of the central modeling challenges is **extreme class imbalance**: drafted players represent only a small fraction of all NCAA player-seasons.

---

## Machine Learning Pipeline

```text
Raw NCAA + Draft Data
        │
        ▼
Data Cleaning & Label Construction
        │
        ▼
Exploratory Data Analysis
        │
        ▼
Feature Engineering
        │
        ▼
Train / Validation / Test
Time-Aware Split
        │
        ├───────────────┬───────────────┐
        ▼               ▼               ▼
 Logistic Reg.         KNN             MLP
        │               │               │
        └───────────────┴───────────────┘
                        │
                        ▼
              Validation Tuning
                        │
                        ▼
                 Test Evaluation
                        │
                        ▼
                 Error Analysis
                        │
                        ▼
               Streamlit Deployment
```

Preprocessing includes:

* Schema cleanup and missing-value auditing
* Median imputation for numerical variables
* `Unknown` category handling for categorical variables
* One-hot encoding
* Z-score normalization using training-set statistics only
* Leakage checks
* Feature engineering
* Chronological train/validation/test splitting

After preprocessing and one-hot encoding, each player-season is represented by approximately **460 model inputs**.

---

## Models

All three classifiers were implemented without high-level machine learning frameworks such as scikit-learn, PyTorch, or TensorFlow.

### Logistic Regression

A multinomial softmax regression baseline with:

* Weighted multiclass cross-entropy
* Mini-batch gradient descent
* L2 regularization
* Gradient clipping
* Class weighting
* Validation-based hyperparameter selection

Logistic regression produced the **highest drafted-player recall (74%)**, although at the cost of substantially more false positives.

### K-Nearest Neighbors

A custom KNN classifier using:

* Euclidean distance
* Batched NumPy distance computation
* `argpartition`-based neighbor selection
* Distance-weighted voting
* Custom class vote weighting
* Validation-based selection of `k`

The best configuration used **k = 3**.

### Multi-Layer Perceptron — Selected Model

A shallow neural network consisting of:

```text
Input (~460 features)
        ↓
Dense (64)
        ↓
ReLU
        ↓
Dense (3)
        ↓
Softmax
```

Training included:

* Weighted multiclass cross-entropy
* Adam optimization
* L2 regularization
* Early stopping
* Hyperparameter grid search
* Alternative focal-loss experiments
* Decision-threshold tuning

The selected MLP achieved:

* **Macro-F1: 0.5306**
* **Multiclass AUROC: 0.9520**
* **Accuracy: 0.9786**
* **Drafted-Any F1: 0.3975**
* **Drafted-Any Recall: 0.6400**

---

## Error Analysis

The test-set results reveal several important failure modes.

### False Positives

Lowering classification thresholds improves drafted-player recall but increases the number of undrafted players incorrectly flagged as prospects.

With tuned thresholds:

* Logistic Regression: 238 false positives
* KNN: 129 false positives
* **MLP: 79 false positives**

The MLP produced the strongest precision-recall trade-off of the three models.

### First-Round vs. Second-Round Confusion

Distinguishing between draft rounds proved substantially harder than distinguishing broadly between drafted and undrafted players.

College statistical profiles for first- and second-round prospects overlap considerably, while important real-world factors — such as athleticism, team fit, positional scarcity, and scouting evaluation — are not represented in the public dataset.

### Missed Drafted Players

Even the selected MLP missed 18 of the 50 drafted players in the test set.

This highlights an important limitation of the system: it is better suited as a **first-pass screening and decision-support tool** than as a replacement for human scouting.

---

## Interactive Streamlit Application

The project includes a multi-page Streamlit application that loads the trained MLP and preprocessing artifacts for interactive exploration.

### Data Overview

Explore:

* Draft-class distributions
* Player statistical profiles
* Recruiting information
* Conference and role breakdowns
* Feature distributions

### Draft Projection

Search historical players from the test cohort and inspect:

* Predicted draft class
* Class probabilities
* Player statistical profile
* Comparison against class-level benchmarks

### What-if Simulator

Create a hypothetical prospect and modify:

* Points
* Rebounds
* Assists
* Shooting efficiency
* Usage
* BPM
* Height
* Recruiting rank
* Conference
* Position / role

The modified feature vector is passed through the same preprocessing and MLP inference pipeline used for historical players.

### Model Evaluation

Inspect:

* Model-level metrics
* Confusion matrices
* Per-class precision, recall, and F1
* Training curves
* Prediction probability distributions

---

## Project Structure

```text
NBA-Draft-Prediction-from-NCAA-Statistics/
│
├── dataset/
│   ├── NBA_Train.csv
│   ├── NBA_Validation.csv
│   └── NBA_Test.csv
│
├── models/
│   ├── mlp_from_scratch.py
│   ├── mlp_inference.py
│   ├── knn_baseline.py
│   └── knn_inference.py
│
├── outputs/
│   ├── mlp/
│   ├── knn/
│   └── LogisticRegression/
│
├── evaluation/
│   ├── evaluate_all.py
│   └── results/
│
├── Streamlit App/
│   ├── app.py
│   ├── pages/
│   ├── models/
│   ├── outputs/
│   └── requirements.txt
│
├── reports/
│   ├── PAML_Final_Project.pdf
│   └── NBA Draft Prediction Project.pdf
│
├── Data processing.ipynb
├── Final_Project_EDA.ipynb
├── KNN_experiments.ipynb
├── logistice regression.ipynb
├── mlp_from_scratch.ipynb
└── README.md
```

---

## Running the Application Locally

### Requirements

* Python 3.10+
* NumPy
* Pandas
* Streamlit
* Plotly

Clone the repository and enter the Streamlit directory:

```bash
git clone https://github.com/PinYehLai/NBA-Draft-Prediction-from-NCAA-Statistics.git
cd NBA-Draft-Prediction-from-NCAA-Statistics/"Streamlit App"
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

The application will run locally at:

```text
http://localhost:8501
```

---

## Reproducing the Experiments

The primary experiment entry points are the project notebooks:

| Task                      | Notebook                     |
| ------------------------- | ---------------------------- |
| Data preprocessing        | `Data processing.ipynb`      |
| Exploratory data analysis | `Final_Project_EDA.ipynb`    |
| Logistic Regression       | `logistice regression.ipynb` |
| KNN                       | `KNN_experiments.ipynb`      |
| MLP                       | `mlp_from_scratch.ipynb`     |

Unified model evaluation can be run with:

```bash
python evaluation/evaluate_all.py
```

Evaluation outputs are saved under:

```text
evaluation/results/
```

---

## Team & Attribution

This project was completed as a six-person team project at **Cornell Tech**.

| Team Member     | Primary Technical Contribution                                              |
| --------------- | --------------------------------------------------------------------------- |
| Xinda Ding      | Logistic Regression implementation and baseline evaluation                  |
| Pin-Hsuan Lai   | Data ingestion, preprocessing pipeline, and Streamlit front-end development |
| **Pin-Yeh Lai** | **Exploratory data analysis and comprehensive error analysis**              |
| Je-Wei Tsao     | Evaluation framework, metrics, result analysis, and project integration     |
| Yui To Wong     | MLP implementation, training, and hyperparameter search                     |
| Changyi Zhou    | KNN implementation, distance computation, and weighted voting               |

The repository presents the complete collaborative project. Individual responsibilities are listed explicitly to accurately represent each contributor's work.

For additional methodology, experiments, and discussion, see the [`Final Project Report`](reports/PAML_Final_Project.pdf).
