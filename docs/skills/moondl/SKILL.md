---
name: moondl
description: Isomorphic deep learning framework in MoonBit (Module OOP/split-merge/Functional, nn/attn/moe/ssm/kan/gen/lnn/snn/sci, stateless GradTransform optimizers, Trainer, 6D dist, and ONNX/Safetensors/GGUF/GGML export).
---

# moondl

Use `moonbitstack/moondl` to build, train, prove, and export neural networks across `wasm`, `wasm-gc`, `js`, and `native`.

## Subpackages

| Subpackage | Role |
| :---: | :--- |
| `module` | `Role` (`Param`/`State`/`Rng`/`AuxLoss`), `Slot`, `StateDict`, `Module`, `Sequential`, `Functional`, `apply_pure` |
| `nn` / `attn` / `moe` | `Linear`, `Conv1d`/`Conv2d`, `LayerNorm`/`RmsNorm`, `SwiGLU`, `GruCell`, `LinearChainCrf`, `SelfAttn`, `GroupedQueryAttn`, `Mla`, `SparseMoE` |
| `ssm` / `kan` / `gen` | `MambaBlock`, `SelectiveSsm`, `KanLinear`, `BSplineKanLinear`, `Vae`, `DdpmScheduler`, `flow_matching_loss` |
| `lnn` / `snn` / `sci` | `LtcCell`, `CfcCell`, `LifNeuron`, `LifLayer`, `stdp_update`, `SpectralConv1d`, `DeepONet`, `neural_ode_rk4` |
| `opt` / `data` / `train` | `sgd`, `adamw`, `lion`, `muon`, `clip_by_global_norm`, `freeze_prefixes`, `warmup_cosine_schedule`, `AmpScaler`, `TensorDataset`, `DataLoader`, `Trainer` |
| `dist` / `compress` / `export` / `laws` | 6D sharding helpers, pruning/quantization, `save_state_dict_safetensors`, `export_mlp_onnx`, `export_state_dict_ggml`, 22 Z3-proved `moon prove` invariants |

## Three isomorphic views of one module

```moonbit
import {
  "moonbitstack/moondl",
  "moonbitstack/moonjax/spec" @jax_spec,
}
```

```mbt
test "skill isomorphic views" {
  let seq = @moondl.Sequential::new([
    @moondl.layer(@moondl.Linear::new(2, 4, seed=1UL)),
    @moondl.layer(@moondl.Linear::new(4, 2, seed=2UL)),
  ])
  let x = @jax_spec.Tensor::from_array([1.0, 0.0, 0.0, 1.0], shape=[2, 2])
  let y_oop = @moondl.Module::forward(seq, x)
  let sd = @moondl.Module::split(seq, prefix="")
  let y_pure = @moondl.apply_pure(seq, sd, x)
  assert_eq(y_oop.to_doubles(), y_pure.to_doubles())
  let fg = @moondl.Functional::new()
  let _ = fg.add_node("fc1", @moondl.layer(@moondl.Linear::new(2, 4, seed=1UL)))
  let _ = fg.add_node("fc2", @moondl.layer(@moondl.Linear::new(4, 2, seed=2UL)))
  assert_eq(fg.build([2, 2]), [2, 2])
}
```

## Composable stateless optimizers (`GradTransform`)

```mbt
test "skill optimizer chain and schedule" {
  let m = @moondl.Linear::new(2, 2, seed=3UL)
  let opt = @moondl.chain([
    @moondl.clip_by_global_norm(max_norm=1.0),
    @moondl.adamw(lr=@moondl.warmup_cosine_schedule(1, 2, 10, 0.05)),
  ])
  let ds = @moondl.TensorDataset::new([[1.0, 0.0], [0.0, 1.0]], [0.0, 1.0])
  let tr = @moondl.Trainer::new(m, opt)
  let hist = tr.fit(@moondl.DataLoader::new(ds, batch_size=2), epochs=2)
  assert_eq(hist.length(), 2)
  let _ = @moondl.sgd(lr=0.1, momentum=0.9)
  let _ = @moondl.lion(lr=0.001)
  let _ = @moondl.muon(lr=0.02, ns_steps=5)
}
```

## Export to Safetensors, ONNX, and GGML

```mbt
test "skill export bridges" {
  let l1 = @moondl.Linear::new(2, 3, seed=4UL)
  let l2 = @moondl.Linear::new(3, 2, seed=5UL)
  let sd = @moondl.Module::split(l1, prefix="fc1")
  let bytes = @moondl.save_state_dict_safetensors(sd)
  let (restored, _) = @moondl.load_state_dict_safetensors(bytes[:])
  assert_eq(restored.param_count(), sd.param_count())
  let proto = @moondl.export_mlp_onnx([l1, l2], name="mlp", batch_size=1L)
  assert_true(proto.graph.unwrap().node.length() >= 2)
  let ggml = @moondl.export_state_dict_ggml(sd)
  assert_true(ggml.contains("fc1.weight"))
}
```
