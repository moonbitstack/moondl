name = "moonbitstack/moondl"

version = "0.2.1"

readme = "README.md"

repository = "https://github.com/moonbitstack/moondl"

license = "Apache-2.0"

keywords = [
  "deep-learning",
  "neural-network",
  "pytorch",
  "keras",
  "flax",
  "optax",
  "mamba",
  "kan",
  "moonbit",
]

description = "Isomorphic deep learning framework in MoonBit built over moonjax and moonggml: OOP/split-merge/Functional modules, nn/ssm/kan/gen/lnn/snn/sci layers, stateless opt, Trainer, 6D dist, and ONNX/GGUF/GGML export."

import {
  "moonbitstack/moonjax@0.2.0",
  "moonbitstack/moonggml@0.1.2",
  "moonbitstack/moonvec@0.2.3",
  "moonbitstack/moondata@0.3.0",
  "moonbitstack/moonstat@0.2.0",
  "moonbitstack/moondask@0.1.3",
  "moonbitstack/moongraph@0.3.4",
  "moonbitstack/moonknob@0.3.1",
  "moonbitstack/moongguf@0.1.4",
  "moonbitstack/moononnx@0.1.2",
  "moonbitstack/moonrand@0.2.3",
  "moonbitstack/moonast@0.3.3",
  "moonbitlang/parser@0.4.9",
  "moonbitstack/moonsft@0.1.1",
  "moonbitstack/moonopt@0.2.0",
  "moonbitstack/moonsym@0.1.2",
  "moonbitstack/moonjson@0.5.4",
  "moonbitstack/moonnum@0.4.2",
  "moonbitstack/moontile@0.1.2",
  "moonbitstack/moonvar@0.3.5",
}

source = "src"
