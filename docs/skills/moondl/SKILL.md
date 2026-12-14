---
name: moondl
description: Isomorphic deep learning framework in MoonBit (Module OOP/split-merge/Functional, nn/ssm/kan/gen/lnn/snn/sci, stateless opt, Trainer, 6D dist, and ONNX/GGUF/GGML export).
---

# moondl

Use `moonbitstack/moondl` for deep learning model definition, training, and export over `moonjax` and `moonggml`.

```mbt
test "skill moondl trainer" {
  let m = @moondl.Linear::new(2, 2)
  let ds = @moondl.TensorDataset::new([[1.0, 0.0], [0.0, 1.0]], [0.0, 1.0])
  let tr = @moondl.Trainer::new(m, @moondl.sgd(lr=0.1))
  let hist = tr.fit(@moondl.DataLoader::new(ds, batch_size=2), epochs=2)
  assert_eq(hist.length(), 2)
}
```
