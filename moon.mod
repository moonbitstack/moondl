name = "moonbitstack/moondl"

version = "0.4.1"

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
  "moonbitstack/moonjax@0.4.0",
  "moonbitstack/moonggml@0.2.0",
  "moonbitstack/moonvec@0.3.0",
  "moonbitstack/moondata@0.4.0",
  "moonbitstack/moonstat@0.3.0",
  "moonbitstack/moondask@0.2.0",
  "moonbitstack/moongraph@0.5.0",
  "moonbitstack/moonknob@0.5.0",
  "moonbitstack/moongguf@0.2.0",
  "moonbitstack/moononnx@0.2.0",
  "moonbitstack/moonrand@0.5.0",
  "moonbitstack/moonast@0.6.0",
  "moonbitlang/parser@0.4.9",
  "moonbitstack/moonsft@0.2.0",
  "moonbitstack/moonopt@0.3.0",
  "moonbitstack/moonsym@0.2.0",
  "moonbitstack/moonjson@0.8.0",
  "moonbitstack/moonnum@0.7.0",
  "moonbitstack/moontile@0.2.0",
  "moonbitstack/moonvar@0.6.0",
}

source = "src"
