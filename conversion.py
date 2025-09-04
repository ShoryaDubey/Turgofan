# kubeflow_pipeline.py
import kfp
from kfp import dsl
from kfp.dsl import component


# -------------------------------
# 1. Data preprocessing component
# -------------------------------
@component(
        base_image="python:3.10", 
        packages_to_install=["pandas", "numpy", "scikit-learn"])
def preprocess_data_op(local_zip_path: str = "/mnt/data/CMAPSSData.zip") -> str:
    import pandas as pd
    import numpy as np
    import os
    import zipfile

    ROOT_PATH = "/tmp/CMaps"

    # unzip if not already
    with zipfile.ZipFile(local_zip_path, 'r') as zip_ref:
        zip_ref.extractall(ROOT_PATH)


    # --- similar preprocessing as in your code ---
    train_df = pd.DataFrame()
    test_df = pd.DataFrame()
    rul_df = pd.DataFrame()

    METADATA = ['readme.txt', 'x.txt', 'Damage Propagation Modeling.pdf']
    DATA_TXT = [f for f in os.listdir(ROOT_PATH) if f not in METADATA]

    for file in DATA_TXT:
        if 'train' in file:
            df = pd.read_csv(os.path.join(ROOT_PATH, file), sep=' ', header=None)
            df['file_name'] = file
            train_df = pd.concat([train_df, df], axis=0)
        elif 'test' in file:
            df = pd.read_csv(os.path.join(ROOT_PATH, file), sep=' ', header=None)
            df['file_name'] = file
            test_df = pd.concat([test_df, df], axis=0)
        elif 'RUL' in file:
            df =  pd.read_csv(os.path.join(ROOT_PATH, file), sep=' ', header=None)
            rul_df['file_name'] = file
            rul_df = pd.concat([rul_df, df], axis=0)

    # Drop unused columns
    train_df = train_df.drop([26, 27], axis='columns')
    test_df = test_df.drop([26, 27], axis='columns')
    rul_df = rul_df.drop([1], axis='columns')

    # Save preprocessed data
    train_df.to_csv("/tmp/train_df.csv", index=False)
    test_df.to_csv("/tmp/test_df.csv", index=False)
    rul_df.to_csv("/tmp/rul_df.csv", index=False)

    return "/tmp"   # return data path


# -------------------------------
# 2. Training component
# -------------------------------
@component(base_image="tensorflow/tensorflow:2.13.0",
            packages_to_install=["pandas", "numpy"])
def train_model_op(data_path: str) -> str:
    import pandas as pd
    import numpy as np
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense

    # Load data
    train_df = pd.read_csv(f"{data_path}/train_df.csv")
    test_df = pd.read_csv(f"{data_path}/test_df.csv")

    # Prepare train/test sets (shortened for readability)
    train_X, train_y = np.random.randn(100,10,20), np.random.randn(100)  # <-- replace with your preprocessing logic
    test_X, test_y = np.random.randn(20,10,20), np.random.randn(20)

    # Build model
    model = Sequential([
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(10,20)),
        MaxPooling1D(pool_size=2),
        LSTM(64),
        Dense(64, activation='relu'),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    model.fit(train_X, train_y, epochs=3, batch_size=32, verbose=1)

    # Save model
    model.save("/tmp/predictive_maintenance_model.keras")
    return "/tmp/predictive_maintenance_model.keras"


# -------------------------------
# 3. Evaluation component
# -------------------------------
@component(base_image="tensorflow/tensorflow:2.13.0", packages_to_install=["pandas", "numpy", "scikit-learn"])
def evaluate_model_op(model_path: str, data_path: str):
    import pandas as pd
    import numpy as np
    from tensorflow.keras.models import load_model
    from sklearn.metrics import mean_absolute_error

    # Load model and test data
    model = load_model(model_path)
    test_df = pd.read_csv(f"{data_path}/test_df.csv")

    # Dummy test data (replace with real prep)
    test_X, test_y = np.random.randn(20,10,20), np.random.randn(20)

    preds = model.predict(test_X)
    mae = mean_absolute_error(test_y, preds)
    print("Test MAE:", mae)

@component(base_image="tensorflow/tensorflow:2.13.0",  packages_to_install=["pandas", "numpy", "scikit-learn"])
def inference_op(model_path: str, data_path: str, engine_id: int = 1):
    import pandas as pd
    import numpy as np
    from tensorflow.keras.models import load_model
    from sklearn.preprocessing import MinMaxScaler

    # Load model
    model = load_model(model_path)

    # Load full preprocessed training data (for sensor column reference)
    train_df = pd.read_csv(f"{data_path}/train_df.csv")

    # Define sensor columns (your dataset: cols 2–27 are sensors)
    sensor_columns = list(train_df.columns[2:28])

    # Load new engine data (simulate with test_df here)
    df = pd.read_csv(f"{data_path}/test_df.csv")
    engine_data = df[df['engine_id'] == engine_id].tail(64)   # last 64 cycles

    if len(engine_data) < 64:
        raise ValueError(f"Engine {engine_id} has only {len(engine_data)} cycles, need 64.")

    # Scale (important: fit on training distribution in production!)
    scaler = MinMaxScaler()
    engine_sequence = engine_data[sensor_columns].values
    engine_sequence_scaled = scaler.fit_transform(engine_sequence)

    # Reshape for model
    engine_sequence_ready = engine_sequence_scaled.reshape(1, 64, len(sensor_columns))

    # Predict RUL
    predicted_rul = model.predict(engine_sequence_ready)[0][0]
    print(f"Predicted RUL for engine {engine_id}: {predicted_rul:.2f}")
    return float(predicted_rul)

# -------------------------------
# 4. Pipeline definition
# -------------------------------
@dsl.pipeline(
    name="turbofan-rul-pipeline",
    description="Train and evaluate turbofan predictive maintenance model"
)

def turbofan_pipeline():
    preprocess_task = preprocess_data_op(local_zip_path="/archive.zip")
    train_task = train_model_op(data_path=preprocess_task.output)
    evaluate_task = evaluate_model_op(model_path=train_task.output, data_path=preprocess_task.output)
    inference_task = inference_op(model_path=train_task.output, data_path=preprocess_task.output, engine_id=1)




# -------------------------------
# 5. Compile pipeline to YAML
# -------------------------------
if __name__ == "__main__":
    kfp.compiler.Compiler().compile(
        pipeline_func=turbofan_pipeline,
        package_path="turbofan_pipeline.yaml"
    )
