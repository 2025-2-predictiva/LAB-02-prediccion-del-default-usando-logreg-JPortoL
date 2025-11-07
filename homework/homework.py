# flake8: noqa: E501
#
# En este dataset se desea pronosticar el default (pago) del cliente el próximo
# mes a partir de 23 variables explicativas.
#
#   LIMIT_BAL: Monto del credito otorgado. Incluye el credito individual y el
#              credito familiar (suplementario).
#         SEX: Genero (1=male; 2=female).
#   EDUCATION: Educacion (0=N/A; 1=graduate school; 2=university; 3=high school; 4=others).
#    MARRIAGE: Estado civil (0=N/A; 1=married; 2=single; 3=others).
#         AGE: Edad (years).
#       PAY_0: Historia de pagos pasados. Estado del pago en septiembre, 2005.
#       PAY_2: Historia de pagos pasados. Estado del pago en agosto, 2005.
#       PAY_3: Historia de pagos pasados. Estado del pago en julio, 2005.
#       PAY_4: Historia de pagos pasados. Estado del pago en junio, 2005.
#       PAY_5: Historia de pagos pasados. Estado del pago en mayo, 2005.
#       PAY_6: Historia de pagos pasados. Estado del pago en abril, 2005.
#   BILL_AMT1: Historia de pagos pasados. Monto a pagar en septiembre, 2005.
#   BILL_AMT2: Historia de pagos pasados. Monto a pagar en agosto, 2005.
#   BILL_AMT3: Historia de pagos pasados. Monto a pagar en julio, 2005.
#   BILL_AMT4: Historia de pagos pasados. Monto a pagar en junio, 2005.
#   BILL_AMT5: Historia de pagos pasados. Monto a pagar en mayo, 2005.
#   BILL_AMT6: Historia de pagos pasados. Monto a pagar en abril, 2005.
#    PAY_AMT1: Historia de pagos pasados. Monto pagado en septiembre, 2005.
#    PAY_AMT2: Historia de pagos pasados. Monto pagado en agosto, 2005.
#    PAY_AMT3: Historia de pagos pasados. Monto pagado en julio, 2005.
#    PAY_AMT4: Historia de pagos pasados. Monto pagado en junio, 2005.
#    PAY_AMT5: Historia de pagos pasados. Monto pagado en mayo, 2005.
#    PAY_AMT6: Historia de pagos pasados. Monto pagado en abril, 2005.
#
# La variable "default payment next month" corresponde a la variable objetivo.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# clasificación están descritos a continuación.
#
#
# Paso 1.
# Realice la limpieza de los datasets:
# - Renombre la columna "default payment next month" a "default".
# - Remueva la columna "ID".
# - Elimine los registros con informacion no disponible.
# - Para la columna EDUCATION, valores > 4 indican niveles superiores
#   de educación, agrupe estos valores en la categoría "others".
#
# Renombre la columna "default payment next month" a "default"
# y remueva la columna "ID".
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Escala las demas variables al intervalo [0, 1].
# - Selecciona las K mejores caracteristicas.
# - Ajusta un modelo de regresion logistica.
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use la función de precision
# balanceada para medir la precisión del modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas de precision, precision balanceada, recall,
# y f1-score para los conjuntos de entrenamiento y prueba.
# Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# Este diccionario tiene un campo para indicar si es el conjunto
# de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'metrics', 'dataset': 'train', 'precision': 0.8, 'balanced_accuracy': 0.7, 'recall': 0.9, 'f1_score': 0.85}
# {'type': 'metrics', 'dataset': 'test', 'precision': 0.7, 'balanced_accuracy': 0.6, 'recall': 0.8, 'f1_score': 0.75}
#
#
# Paso 7.
# Calcule las matrices de confusion para los conjuntos de entrenamiento y
# prueba. Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'cm_matrix', 'dataset': 'train', 'true_0': {"predicted_0": 15562, "predicte_1": 666}, 'true_1': {"predicted_0": 3333, "predicted_1": 1444}}
# {'type': 'cm_matrix', 'dataset': 'test', 'true_0': {"predicted_0": 15562, "predicte_1": 650}, 'true_1': {"predicted_0": 2490, "predicted_1": 1420}}
#

import pandas as pd
import numpy as np

#Paso 1: Carga y limpieza de datos
def load_data(file_path):
    return pd.read_csv(file_path, compression='zip')

def clean_data(df):
    df.rename(columns={'default payment next month': 'default'}, inplace=True)
    df.drop(columns=['ID'], inplace=True)

    df['EDUCATION'] = df['EDUCATION'].apply(lambda x: x if x <= 4 else 4)
    df.dropna(inplace=True)

    return df

# Paso 2: División de datos
def split_data(df):
    X = df.drop(columns=['default'])
    y = df['default']
    return X, y

# Paso 3

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif, f_classif, f_regression, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer

def create_pipeline(k='all', C=1.0, cols=None):
    categorical_cols = ['SEX', 'EDUCATION', 'MARRIAGE']
    numerical_cols = [c for c in cols if c not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[("categoria", 
                       OneHotEncoder(handle_unknown="ignore"),
                         categorical_cols)],
                         remainder=MinMaxScaler())

    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("feature_selection", SelectKBest(score_func=chi2, k=20)),
            ("classifier", LogisticRegression(max_iter=200, random_state=42)),
        ]
    )
    return pipeline

# Paso 4

from sklearn.model_selection import GridSearchCV

# Paso 4
def optimize_hyperparameters(pipeline, X_train, y_train):
    param_grid = {
        "feature_selection__k": range(1, 11), 
        "classifier__C": [0.1, 1, 10, 100], 
        "classifier__solver": ["liblinear","lbfgs"],
    }
    grid_search = GridSearchCV(pipeline,
                                param_grid=param_grid,
                                cv=10,
                                scoring='balanced_accuracy',
                                n_jobs=-1,
                                verbose=2,
                                refit=True)
    grid_search.fit(X_train, y_train)
    return grid_search

# paso 5

import gzip
import pickle
import os


def save_model(model):
    os.makedirs('files/models', exist_ok=True)
    with gzip.open('files/models/model.pkl.gz', 'wb') as file:
        pickle.dump(model, file)

# Paso 6

from sklearn.metrics import precision_score, balanced_accuracy_score, recall_score, f1_score, confusion_matrix
import json

def save_metrics(model, X, y, dataset_type, file_path, mode):
    y_pred = model.predict(X)
    metrics = {
        'type': 'metrics',
        'dataset': dataset_type,
        'precision': precision_score(y, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y, y_pred),
        'recall': recall_score(y, y_pred),
        'f1_score': f1_score(y, y_pred)
    }

    with open(file_path, mode) as f:
        f.write(json.dumps(metrics) + '\n')

def save_confusion_matrix(model, X, y, dataset_type, file_path, mode):
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred)

    cm_dict = {
        'type': 'cm_matrix',
        'dataset': dataset_type,
        'true_0': {'predicted_0': int(cm[0, 0]), 'predicted_1': int(cm[0, 1])},
        'true_1': {'predicted_0': int(cm[1, 0]), 'predicted_1': int(cm[1, 1])}
    }

    with open(file_path, mode) as f:
        f.write(json.dumps(cm_dict) + '\n')


# Correr los pasos

if __name__ == "__main__":
    dir_train = "files/input/train_data.csv.zip"
    dir_test = "files/input/test_data.csv.zip"
    train_df = load_data(dir_train)
    test_df = load_data(dir_test)
    train_df = clean_data(train_df)
    test_df = clean_data(test_df)

    print("Datos cargados y limpiados.")
    print("Train data:" , train_df.head())
    print("Test data:" , test_df.head())

    X_train, y_train = split_data(train_df)
    X_test, y_test = split_data(test_df)
    print("Datos divididos en características y etiquetas.")
    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)


    pipeline = create_pipeline(cols=X_train.columns.tolist())
    print("Pipeline creado:", pipeline)

    grid_search = optimize_hyperparameters(pipeline, X_train, y_train)
    print("Mejores hiperparámetros encontrados:", grid_search.best_params_)

    model = grid_search
    save_model(model)
    print("Modelo guardado en 'files/models/model.pkl.gz'.")

    output_file = "files/output/metrics.json"

    # limpiar archivo si existe
    open(output_file, 'w').close()

    # primero métricas
    save_metrics(model, X_train, y_train, 'train', output_file, 'w')
    save_metrics(model, X_test, y_test, 'test', output_file, 'a')

    # luego matrices
    save_confusion_matrix(model, X_train, y_train, 'train', output_file, 'a')
    save_confusion_matrix(model, X_test, y_test, 'test', output_file, 'a')


