# moondl

Isomorphic deep learning framework in MoonBit built over `moonjax` and `moonggml` (OOP `Module`, pure `split`/`merge`, `Functional` DAG with lazy `build`, `nn`/`ssm`/`kan`/`gen`/`lnn`/`snn`/`sci` layers, composable `opt` transforms, `Trainer`, 6D `dist` helpers, and `moononnx`/`moongguf`/`moonsft`/`moonggml` export).

## Packages

| Package | Responsibility |
| :---: | :--- |
| `module` | `Role` (`Param`/`State`/`Rng`/`AuxLoss`), `Slot`, `StateDict` (`#alias("_[_]")`), `TrainCtx`, `InferenceCache`, `SequenceLayer`, `Module`, `Sequential`, `ModuleList`, `ModuleDict`, `Residual`, `RematLayer`, `DeqLayer`, `Functional`, `StaticModel`/`to_static`, `#dl.module` AST generator |
| `nn` / `attn` / `moe` | `Linear`/`SwiGLU`/`DepthwiseSeparableConv1d`/`RepConv`/`SeBlock`/`FeatureFusionKind`/`GruCell`/`LinearChainCrf`, `scaled_dot_product_attn`/`flash_attn_tiled`/`SelfAttn`/`CrossAttn`/`MultiHeadLatentAttn`/`linear_attn`/`bidaf_attn`/`window_attn_1d`/`TransformerEncoderLayer`, 3-axis orthogonal `MoeContainer` (`Shared`/`PositionalSplit`/`SemiDynamic` × `Dense`/`TopK` × `Fuse`/`Concat`) |
| `ssm` / `kan` / `gen` / `lnn` / `snn` / `sci` | `MambaBlock`/`Mamba2SsdBlock`/`RwkvBlock`/`RetNetBlock`/`TestTimeMemory`, `KanLinear`/`BasisKanLinear`/`distill_symbolic`, `Vae`/`DdpmScheduler`/`GanObjective`/`ControlNetZeroConv`/`SpacetimeDiTBlock`/`consistency_loss`, `LtcCell`/`ltc_multistep`/`CfcCell`/`auto_ncp`, `LifLayer`/`spike_fn` (surrogate `custom_vjp`)/`rate_encode`/`tet_loss`/`r_stdp_update`, `Fno1d`/`diff_opt_eq_qp`/`DeepONet` |
| `arch` / `opt` / `data` / `train` | `ResNetBlock`/`SpikingResNetBlock`/`ViT`/`GptLM`/`ClipDualEncoder`/`detr_bipartite_match`, `sgd`/`adamw`/`lion`/`muon`/`rgd_orthogonal`/`ema_weights`/`galore_project_rank1`/`schedule_free_step`/PEFT (`LoraLinear`/`QloraLinear`/`DoraLinear`/`ia3_scale`), `TensorDataset`/`mixup`/`spec_augment`, `dpo_loss`/`ipo_loss`/`orpo_loss`/`simpo_loss`/`siglip_loss` & `@moonstat/metrics` delegation |
| `compress` / `dist` / `export` / `auto` / `laws` | `lsq_fake_quant`/`awq_quantize_4bit`/`prune_2_4`/`wanda_prune`/`distill_kl_loss`/`slerp_merge`/`ties_merge`/`dare_merge`/`verify_linear_ibp_robustness`/`verify_relu_unit_lower_bound`/`to_moonbit_source`, `zero_shard_grads`/`ep_dispatch_indices`, `with_tracing_ctx`/`export_to_ggml_tensors`, `tune_lr_pso`/`tune_hpo_tpe_asha`/`DartsSupernet`/`maml_adapt`/`reptile_update`/`proto_logits`, formally proved `moon prove` laws |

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
