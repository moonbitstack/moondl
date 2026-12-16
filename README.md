# moondl

Isomorphic deep learning framework in MoonBit built over `moonjax` and `moonggml` (OOP `Module`, `split`/`merge`, `Functional` symbolic DAG with lazy `build`, `nn`/`ssm`/`kan`/`gen`/`lnn`/`snn`/`sci` layers, stateless `opt`, `Trainer`, 6D `dist`, and `moononnx`/`moongguf`/`moonggml` export).

## Packages

| Package | Responsibility |
| :---: | :--- |
| `module` | `Role`, `Slot`, `StateDict` (`split`/`merge`), `Module` trait, `Sequential`, `Functional` (`build`), `#dl.module` AST generator |
| `nn` | `Linear`, `Conv2d`, `LayerNorm`, `RmsNorm`, `Dropout`, `Embedding`, `MultiHeadAttn`, `TransformerBlock`, `SparseMoE`, activations, initialisers |
| `ssm` / `kan` / `gen` / `lnn` / `snn` / `sci` | `MambaBlock`, `KanLinear`, `Vae`/`DdpmScheduler`, `CfcCell`, `LifNeuron`, `pinn_residual`/`neural_ode_rk4`/`SpectralConv1d` |
| `opt` / `data` / `train` | Stateless `GradTransform` (`sgd`, `adamw`, `clip_by_global_norm`, `warmup_cosine_schedule`), `DataLoader`, `Trainer`, `Callback` |
| `dist` / `export` / `laws` | 6D `MeshSpec`/`all_reduce_mean`/`pp_1f1b_schedule`, ONNX/GGUF/GGML export, formally proved `moon prove` laws |

## Quick Start

```mbt
test "readme quick start" {
  let model = @moondl.Sequential::new([
    @moondl.layer(@moondl.Linear::new(2, 4)),
    @moondl.layer(@moondl.Linear::new(4, 2)),
  ])
  let ds = @moondl.TensorDataset::new([[1.0, 0.0], [0.0, 1.0]], [0.0, 1.0])
  let loader = @moondl.DataLoader::new(ds, batch_size=2)
  let trainer = @moondl.Trainer::new(model, @moondl.adamw(lr=0.05))
  let hist = trainer.fit(loader, epochs=2)
  assert_eq(hist.length(), 2)
}
```

## Consistency

| Operator / Loop | Reference | Max Error |
| :---: | :---: | :---: |
| 2-layer MLP forward & backward `grad` | `PyTorch 2.11.0` | `< 1e-9` |
| 3-step `AdamW` loss & updated weights | `PyTorch 2.11.0` | `< 1e-8` |
| `LayerNorm` & `Conv2d` | `PyTorch 2.11.0` | `< 1e-9` |
| Manual `train_step` vs `Trainer::fit` | Internal parity | `< 1e-12` |

## Conformance

- Autograd, Linear/Conv/Attention layers, and AdamW/Muon optimizer invariants proved in `src/laws` (`moon prove src/laws`) and cross-checked against PyTorch (`scripts/verify_dl_ref.py`).

## Licence

Apache-2.0. See [LICENSE](LICENSE).
