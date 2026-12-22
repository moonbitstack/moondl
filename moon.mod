name = "moonbitstack/moondl"

version = "0.3.0"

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
  "paddlepaddle",
  "jittor",
  "kornia",
  "transformer",
  "mamba",
  "moe",
  "kan",
  "lnn",
  "snn",
  "diffusion",
  "peft",
  "dp-sgd",
]

description = "Isomorphic deep learning framework built over moonjax and moonggml: OOP/NNX split-merge/Functional modules, nn/attn/moe/ssm/kan/gen/lnn/snn/sci layers, stateless opt, Trainer, 6D dist, and ONNX/GGUF/GGML export."

import {
  "moonbitstack/moonjax@0.3.0",
  "moonbitstack/moonggml@0.1.5",
  "moonbitstack/moonvec@0.2.5",
  "moonbitstack/moondata@0.3.2",
  "moonbitstack/moonstat@0.2.2",
  "moonbitstack/moondask@0.1.6",
  "moonbitstack/moongraph@0.3.6",
  "moonbitstack/moonknob@0.3.1",
  "moonbitstack/moongguf@0.1.7",
  "moonbitstack/moononnx@0.1.5",
  "moonbitstack/moonrand@0.2.3",
  "moonbitstack/moonast@0.3.3",
  "moonbitlang/parser@0.4.9",
  "moonbitstack/moonsft@0.1.4",
  "moonbitstack/moonopt@0.2.2",
  "moonbitstack/moonsym@0.1.5",
  "moonbitstack/moonjson@0.5.5",
  "moonbitstack/moonnum@0.4.3",
  "moonbitstack/moontile@0.1.5",
  "moonbitstack/moonvar@0.3.5",
}

source = "src"
