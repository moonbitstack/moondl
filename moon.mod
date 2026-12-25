name = "moonbitstack/moondl"

version = "0.3.1"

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
  "moonbitstack/moonjax@0.3.1",
  "moonbitstack/moonggml@0.1.6",
  "moonbitstack/moonvec@0.2.6",
  "moonbitstack/moondata@0.3.3",
  "moonbitstack/moonstat@0.2.3",
  "moonbitstack/moondask@0.1.7",
  "moonbitstack/moongraph@0.4.1",
  "moonbitstack/moonknob@0.4.0",
  "moonbitstack/moongguf@0.1.8",
  "moonbitstack/moononnx@0.1.6",
  "moonbitstack/moonrand@0.3.1",
  "moonbitstack/moonast@0.4.0",
  "moonbitlang/parser@0.4.9",
  "moonbitstack/moonsft@0.1.5",
  "moonbitstack/moonopt@0.2.3",
  "moonbitstack/moonsym@0.1.6",
  "moonbitstack/moonjson@0.6.1",
  "moonbitstack/moonnum@0.5.0",
  "moonbitstack/moontile@0.1.6",
  "moonbitstack/moonvar@0.4.0",
}

source = "src"
