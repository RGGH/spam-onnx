from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType
from skl2onnx.common.data_types import Int64TensorType

# Use this for initial types:
initial_types = [('input', StringTensorType([None, 1]))]

# When converting, ask for predicted labels output
onnx_model = convert_sklearn(model, initial_types=initial_types, options={id(model): {'zipmap': False}})

# Save the model
with open("spam_model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

