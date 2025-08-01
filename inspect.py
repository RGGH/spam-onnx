import onnxruntime as ort
import numpy as np

def inspect_onnx_model_outputs(model_path="spam_model.onnx"):
    """
    Loads an ONNX model and prints details about its inputs and outputs.
    This helps in debugging issues related to model signature.
    """
    try:
        session = ort.InferenceSession(model_path)

        print(f"--- ONNX Model: {model_path} ---")

        # Inspect Inputs
        print("\n--- Model Inputs ---")
        for i, input_meta in enumerate(session.get_inputs()):
            print(f"Input {i}:")
            print(f"  Name: {input_meta.name}")
            print(f"  Type: {input_meta.type}")
            print(f"  Shape: {input_meta.shape}")

        # Inspect Outputs
        print("\n--- Model Outputs ---")
        for i, output_meta in enumerate(session.get_outputs()):
            print(f"Output {i}:")
            print(f"  Name: {output_meta.name}")
            print(f"  Type: {output_meta.type}")
            print(f"  Shape: {output_meta.shape}")

        # Optional: Run a dummy inference to see actual output values
        print("\n--- Dummy Inference Test ---")
        # Create a dummy input based on the expected input type (StringTensorType([None, 1]))
        # The input name should match the model's input name (e.g., 'input')
        dummy_input_name = session.get_inputs()[0].name
        dummy_text = np.array(["test message"]).reshape(1, 1)
        dummy_feeds = {dummy_input_name: dummy_text}

        print(f"Running inference with dummy input: '{dummy_text[0][0]}'")
        dummy_output = session.run(None, dummy_feeds) # None means get all outputs

        for i, output_val in enumerate(dummy_output):
            output_name = session.get_outputs()[i].name
            print(f"Output '{output_name}' (from dummy inference):")
            print(f"  Value: {output_val}")
            print(f"  Type (Python): {type(output_val)}")
            print(f"  Shape (Python): {output_val.shape}")

    except Exception as e:
        print(f"An error occurred: {e}")
        print("Please ensure 'spam_model.onnx' exists in the same directory.")

if __name__ == "__main__":
    inspect_onnx_model_outputs()


