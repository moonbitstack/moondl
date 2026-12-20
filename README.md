# moondl

Isomorphic deep learning framework in MoonBit built over `moonjax` and `moonggml` (OOP `Module`, pure `split`/`merge`, `Functional` DAG with lazy `build`, `nn`/`ssm`/`kan`/`gen`/`lnn`/`snn`/`sci` layers, composable `opt` transforms, `Trainer`, 6D `dist` helpers, and `moononnx`/`moongguf`/`moonsft`/`moonggml` export).

## Packages

| Package | Responsibility |
| :---: | :--- |
| `module` | `Role`, `Slot`, `StateDict` (`split`/`merge`), `Module` trait, `Sequential` (`summary`), `Functional` (`build`), `#dl.module` AST generator |
| `nn` | `Linear`, `Conv1d`, `Conv2d`, `LayerNorm`, `RmsNorm`, `BatchNorm1d`, `GroupNorm`, `Dropout`, `Embedding`, `apply_rope`, `MultiHeadAttn`, `GroupedQueryAttn`, `TransformerBlock`, `SparseMoE`, activations, initialisers |
| `ssm` / `kan` / `gen` / `lnn` / `snn` / `sci` | `MambaBlock`, `SelectiveSsm`, `KanLinear`, `BSplineKanLinear`, `Vae`/`vae_elbo_loss`/`DdpmScheduler` (`add_noise`/`ddim_step`)/`flow_matching_loss`, `CfcCell`/`LtcCell`, `LifNeuron`/`LifLayer`/`stdp_update`, `pinn_residual`/`neural_ode_rk4`/`SpectralConv1d`/`DeepONet` |
| `opt` / `data` / `train` | Stateless `GradTransform` (`sgd`, `adamw`, `lion`, `muon`, `chain`, `freeze_prefixes`, `clip_by_global_norm`, `warmup_cosine_schedule`, `AmpScaler`), `TensorDataset` (`map_features`/`train_val_split`), `DataLoader`, `mse_loss`/`cross_entropy_loss`/`huber_loss`/`bce_with_logits_loss`, `Trainer` (`fit`/`fit_regression`/`evaluate`/`predict`), `Callback` |
| `dist` / `export` / `laws` | `MeshSpec`, `all_reduce_mean`, `dp_average_state_dicts`, `zero_shard_params`/`zero_unshard_params`, `tp_column_row_forward`, `pp_1f1b_stage_schedule`, ONNX `export_mlp_onnx`/`export_linear_layer_onnx`, Safetensors `save_state_dict_safetensors`/`load_state_dict_safetensors`, GGML `export_state_dict_ggml`, formally proved `moon prove` laws |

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
| `LayerNorm`, `RMSNorm`, `BatchNorm1d`, `GroupNorm` | `PyTorch 2.11.0` | `< 1e-9` |
| `Conv1d`, `Conv2d`, `apply_rope` | `PyTorch 2.11.0` | `< 1e-9` |
| `leaky_relu`, `elu`, `softplus`, `silu`, `gelu` | `PyTorch 2.11.0` | `< 1e-9` |
| `huber_loss`, `bce_with_logits_loss`, `vae_elbo_loss`, `Lion`, `SGD` momentum | `PyTorch 2.11.0` | `< 1e-9` |
| OOP `Sequential` vs `apply_pure` vs `Functional`, `train_step` vs `Trainer::fit` | Internal parity | `< 1e-12` |

## Conformance

- Automated verification runs on `ubuntu-26.04`, `macos-26`, and `windows-2025` for `wasm`, `wasm-gc`, `js`, and `native` (51 tests across all 4 targets), with `src/laws` formally proved by `moon prove src/laws` and cross-checked against PyTorch 2.11.0 (`scripts/verify_dl_ref.py`).

## Licence

Apache-2.0. See [LICENSE](LICENSE).
