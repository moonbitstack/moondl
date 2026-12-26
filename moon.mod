name = "moonbitstack/moondl"

version = "0.3.2"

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
  "moonbitstack/moonjax@0.3.2",
  "moonbitstack/moonggml@0.1.7",
  "moonbitstack/moonvec@0.2.7",
  "moonbitstack/moondata@0.3.4",
  "moonbitstack/moonstat@0.2.4",
  "moonbitstack/moondask@0.1.8",
  "moonbitstack/moongraph@0.4.2",
  "moonbitstack/moonknob@0.4.0",
  "moonbitstack/moongguf@0.1.9",
  "moonbitstack/moononnx@0.1.7",
  "moonbitstack/moonrand@0.4.0",
  "moonbitstack/moonast@0.5.0",
  "moonbitlang/parser@0.4.9",
  "moonbitstack/moonsft@0.1.6",
  "moonbitstack/moonopt@0.2.4",
  "moonbitstack/moonsym@0.1.7",
  "moonbitstack/moonjson@0.7.0",
  "moonbitstack/moonnum@0.6.1",
  "moonbitstack/moontile@0.1.7",
  "moonbitstack/moonvar@0.5.0",
}

source = "src"
