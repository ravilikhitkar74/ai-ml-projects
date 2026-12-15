# AI, Machine Learning & Deep Learning Projects

A curated portfolio of 12 end-to-end Computer Vision, Natural Language Processing, Predictive & Sequence Modeling, and Exploratory Data Analysis projects built with Python, TensorFlow, Keras, and Scikit-learn.

## Projects Overview

### Computer Vision
| Project | Model / Approach | Dataset & Key Results | Notebook |
| :--- | :--- | :--- | :--- |
| **Indian Landmark Recognition** | MobileNetV2 Transfer Learning + Data Augmentation | **89.71%** val accuracy (90.14% peak) across 22 Indian monuments (3,372 train / 933 test images) | [View Notebook](./computer-vision/landmark_detection_mobilenetv2.ipynb.ipynb) |
| **Pet Breed Classification** | MobileNetV2 Transfer Learning + Data Augmentation | **85.42%** val accuracy (86.10% peak) across 37 breeds (Oxford-IIIT Pet) | [View Notebook](./computer-vision/pet_breed_classification_mobilenetv2.ipynb) |
| **Object Detection** | Pre-trained SSD MobileNet V2 (TF Hub), OpenCV | Multi-object bounding-box detection (0.5 confidence threshold) | [View Notebook](./computer-vision/object_detection_ssd_mobilenet.ipynb) |

### Natural Language Processing (NLP)
| Project | Model / Approach | Dataset & Key Results | Notebook |
| :--- | :--- | :--- | :--- |
| **SMS Spam Classifier (Deep Learning)** | Keras Neural Net (`Embedding` + `GlobalAveragePooling1D` + `Dense`) | **98.92%** val accuracy (99.10% peak) on UCI SMS Spam dataset | [View Notebook](./nlp/sms_spam_classifier_keras.ipynb) |
| **SMS Spam Classifier (Classical ML)** | Multinomial Naive Bayes + TF-IDF + NLTK Stemming | **97.29%** test accuracy on UCI SMS Spam dataset | [View Notebook](./nlp/sms_spam_classifier_naive_bayes.ipynb) |
| **Hate Speech & Offensive Language Detection** | Random Forest + TF-IDF + NLTK Preprocessing | **89.45%** test accuracy across 4,957 test tweets (3-class classification) | [View Notebook](./nlp/hate_speech_detection_rf.ipynb) |

### Predictive & Sequence Modeling
| Project | Model / Approach | Dataset & Key Results | Notebook |
| :--- | :--- | :--- | :--- |
| **Bike Sharing Demand Forecasting** | Random Forest Regressor (Log-Target) | **0.9450 R²** (0.9481 log scale), **41.72 RMSE** across 17,379 hourly UCI records | [View Notebook](./predictive-modeling/bike_sharing_demand_rf.ipynb) |
| **Food Order Demand Forecasting** | Random Forest Regressor + Multi-table Merge + Feature Engineering | **0.8395 R²**, **0.4916 RMSLE**, **71.71 MAE** across 456,548 records | [View Notebook](./predictive-modeling/food_order_demand_rf.ipynb) |
| **Human Action Recognition** | Stacked 2-Layer LSTM + BatchNorm + EarlyStopping | **90.70%** test accuracy (**0.91** weighted F1) across 6 activities (UCI HAR: 7,352 train / 2,947 test sequences) | [View Notebook](./predictive-modeling/human_action_recognition_lstm.ipynb) |
| **Diabetes Prediction** | Logistic Regression + `StandardScaler` + Mean Imputation | **75.32%** test accuracy on Pima Indians Diabetes dataset (768 records) | [View Notebook](./predictive-modeling/diabetes_prediction_logreg.ipynb) |
| **Heart Failure Mortality Prediction** | Random Forest + `GridSearchCV` (5-fold CV) + Feature Importance | **73.33%** test accuracy on UCI Heart Failure Clinical Records dataset | [View Notebook](./predictive-modeling/heart_failure_mortality_rf_gridsearch.ipynb) |

### Exploratory Data Analysis (Finance)
| Project | Tools & Techniques | Dataset & Scope | Notebook |
| :--- | :--- | :--- | :--- |
| **Home Credit Default Risk EDA** | Pandas, Matplotlib, Seaborn, Anomaly & Missing-Value Handling | **307,511 loan records**, 74 cleaned features, multi-factor default visualizations & correlation heatmap | [View Notebook](./exploratory-data-analysis/home_credit_default_risk_eda.ipynb) |

## Tech Stack
- **Deep Learning & CV:** TensorFlow, Keras, TensorFlow Hub, TensorFlow Datasets (TFDS), OpenCV, Pillow
- **Machine Learning & NLP:** Scikit-learn, NLTK, TF-IDF, GridSearchCV
- **Data Analysis & Visualization:** Pandas, NumPy, Matplotlib, Seaborn

## How to Run
1. Open any `.ipynb` file in **Kaggle**, **Google Colab**, or **Jupyter Notebook** with Internet enabled.
2. If running locally, install the required packages:
   ```bash
   pip install tensorflow tensorflow-hub tensorflow-datasets opencv-python pillow scikit-learn nltk pandas numpy matplotlib seaborn kagglehub
   ```
3. Run all cells sequentially. Most notebooks automatically fetch their datasets; for Kaggle-attached CSV notebooks (Diabetes, Hate Speech, SMS Spam Naive Bayes, Home Credit), attach the corresponding Kaggle dataset or place the CSV in the notebook directory.
