9const labels = ["ham", "spam"]; // index 0 = ham, 1 = spam

async function runModel() {
  const text = document.getElementById("inputText").value;
  const resultEl = document.getElementById("result");

  if (!text) {
    resultEl.textContent = "Please enter some text";
    return;
  }

  const input = text.toLowerCase();

  try {
    const session = await ort.InferenceSession.create("spam_model.onnx");
    const tensor = new ort.Tensor("string", [input], [1, 1]);
    const feeds = { input: tensor };
    const output = await session.run(feeds);

    // Debug output shape
    console.log("Output keys:", Object.keys(output));

    // Try to find output tensor with numeric class index
    let outputTensor = null;
    for (const key of Object.keys(output)) {
      if (output[key] && output[key].data) {
        outputTensor = output[key];
        break;
      }
    }

    if (!outputTensor) {
      throw new Error("No tensor output found.");
    }

    const classIndex = outputTensor.data[0];
    resultEl.textContent = labels[classIndex];
  } catch (err) {
    resultEl.textContent = "Error: " + err.message;
    console.error(err);
  }
}

