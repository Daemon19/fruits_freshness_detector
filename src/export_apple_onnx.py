"""Export the apple quality Keras model to ONNX for browser inference."""

import json
import os
import sys

import tensorflow as tf
import tf2onnx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERAS_PATH = os.path.join(ROOT, "src", "models", "apple_quality_model.keras")
ONNX_PATH = os.path.join(ROOT, "webapp", "models", "apple_quality.onnx")
CLASSES_PATH = os.path.join(ROOT, "webapp", "models", "apple_tfjs", "classes.json")


def main():
    if not os.path.exists(KERAS_PATH):
        print(f"Model not found: {KERAS_PATH}", file=sys.stderr)
        sys.exit(1)

    model = tf.keras.models.load_model(KERAS_PATH)
    input_signature = (tf.TensorSpec((None, 128, 128, 3), tf.float32, name="input"),)
    tf2onnx.convert.from_keras(
        model,
        input_signature=input_signature,
        opset=13,
        output_path=ONNX_PATH,
    )

    os.makedirs(os.path.dirname(CLASSES_PATH), exist_ok=True)
    with open(CLASSES_PATH, "w", encoding="utf-8") as handle:
        json.dump(["fresh", "rotten"], handle)

    print(f"Exported ONNX model to {ONNX_PATH}")


if __name__ == "__main__":
    main()
