import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression

from sklearn.feature_extraction.text import TfidfVectorizer

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical


# -------------------------------
# Detect Problem Type
# -------------------------------
def detect_problem_type(y):
    if pd.api.types.is_numeric_dtype(y):
        if y.nunique() < 20:
            return "classification"
        return "regression"
    return "classification"


# -------------------------------
# NULL HANDLING
# -------------------------------
def handle_missing_values(X, threshold=0.4):
    null_percent = X.isnull().mean()
    drop_cols = null_percent[null_percent > threshold].index.tolist()
    X = X.drop(columns=drop_cols)
    return X, drop_cols


# -------------------------------
# PREPROCESSOR (FIXED)
# -------------------------------
def build_preprocessor(X):

    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    # Detect text columns (high cardinality)
    text_cols = [col for col in cat_cols if X[col].nunique() > 50]
    cat_cols = [col for col in cat_cols if col not in text_cols]

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = [
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols)
    ]

    # ✅ TF-IDF for text columns (memory safe)
    for col in text_cols:
        transformers.append(
            (f"text_{col}", TfidfVectorizer(max_features=300), col)
        )

    return ColumnTransformer(transformers)


# -------------------------------
# MODELS (OPTIMIZED)
# -------------------------------
def get_models(problem_type):
    if problem_type == "classification":
        return {
            "RandomForest": RandomForestClassifier(
                n_estimators=50,
                max_depth=10,
                n_jobs=-1
            ),
            "LogisticRegression": LogisticRegression(max_iter=1000)
        }
    else:
        return {
            "RandomForest": RandomForestRegressor(
                n_estimators=50,
                max_depth=10,
                n_jobs=-1
            ),
            "LinearRegression": LinearRegression()
        }


# -------------------------------
# ANN MODEL
# -------------------------------
def build_ann(input_dim, problem_type, num_classes=None):
    model = Sequential([
        Dense(64, activation='relu', input_dim=input_dim),
        Dropout(0.2),
        Dense(32, activation='relu')
    ])

    if problem_type == "classification":
        if num_classes == 2:
            model.add(Dense(1, activation='sigmoid'))
            model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
        else:
            model.add(Dense(num_classes, activation='softmax'))
            model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    else:
        model.add(Dense(1))
        model.compile(loss='mse', optimizer='adam', metrics=['mse'])

    return model


# -------------------------------
# MAIN AUTOML
# -------------------------------
def run_automl(df, target, problem_choice="Auto", epochs=10, batch_size=32):

    df = df.copy()
    df = df.dropna(how="all")
    df = df.dropna(subset=[target])

    X = df.drop(columns=[target])
    y = df[target]

    # NULL STRATEGY
    X, dropped_cols = handle_missing_values(X, threshold=0.4)

    # Problem type
    problem_type = detect_problem_type(y) if problem_choice == "Auto" else problem_choice.lower()

    # Encode target
    label_encoder = None
    if problem_type == "classification":
        if y.dtype == "object" or str(y.dtype).startswith("string"):
            label_encoder = LabelEncoder()
            y = label_encoder.fit_transform(y)

    # Preprocessing
    preprocessor = build_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Final NaN safety (works with sparse too)
    X_train_processed = np.nan_to_num(X_train_processed)
    X_test_processed = np.nan_to_num(X_test_processed)

    y_train = np.nan_to_num(y_train)
    y_test = np.nan_to_num(y_test)

    models = get_models(problem_type)

    results = {}
    best_score = -np.inf
    best_model = None
    best_name = None

    # Train ML models
    for name, model in models.items():
        model.fit(X_train_processed, y_train)
        preds = model.predict(X_test_processed)

        if problem_type == "classification":
            score = accuracy_score(y_test, preds)
        else:
            score = -np.sqrt(mean_squared_error(y_test, preds))

        results[name] = score

        if score > best_score:
            best_score = score
            best_model = model
            best_name = name

    # -------------------------------
    # ANN (SAFE MODE)
    # -------------------------------
    if X_train_processed.shape[1] < 2000:   # 🔥 prevent memory crash
        X_dense = X_train_processed.toarray() if hasattr(X_train_processed, "toarray") else X_train_processed
        X_test_dense = X_test_processed.toarray() if hasattr(X_test_processed, "toarray") else X_test_processed

        input_dim = X_dense.shape[1]

        if problem_type == "classification":
            num_classes = len(np.unique(y_train))
            ann = build_ann(input_dim, problem_type, num_classes)

            y_train_ann = to_categorical(y_train) if num_classes > 2 else y_train

            ann.fit(X_dense, y_train_ann, epochs=epochs, batch_size=batch_size, verbose=0)

            preds = ann.predict(X_test_dense)

            if num_classes > 2:
                preds = np.argmax(preds, axis=1)
            else:
                preds = (preds > 0.5).astype(int).flatten()

            score = accuracy_score(y_test, preds)

        else:
            ann = build_ann(input_dim, problem_type)
            ann.fit(X_dense, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

            preds = ann.predict(X_test_dense).flatten()
            score = -np.sqrt(mean_squared_error(y_test, preds))

        results["ANN"] = score

        if score > best_score:
            best_model = ann
            best_name = "ANN"

    else:
        print("⚠️ Skipping ANN (too many features)")

    return results, best_model, best_name, problem_type, preprocessor, label_encoder, dropped_cols