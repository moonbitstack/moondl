<p align="center">
  <a href="https://moonbitstack.github.io/moondl/">
    <img src="docs/assets/logo.svg" width="72" height="72" alt="moondl logo">
  </a>
</p>

<h1 align="center">moondl</h1>

<p align="center">Isomorphic deep learning framework in MoonBit: one module, three views, a full spectrum of layers, stateless optimizers, hybrid parallelism and deployment export.</p>

<p align="center">
  <a href="https://moonbitstack.github.io/moondl/"><b>Home</b></a> ·
  <a href="https://moonbitstack.github.io/moondl/guide.html"><b>Guide</b></a> ·
  <a href="https://moonbitstack.github.io/moondl/api.html"><b>API</b></a> ·
  <a href="https://moonbitstack.github.io/moondl/showcase.html"><b>Workbench</b></a> ·
  <a href="https://mooncakes.io/docs/moonbitstack/moondl"><b>mooncakes</b></a>
</p>

## What it does

- **Isomorphic modules.** A network built as stateful OOP, as pure `split`/`merge` functions over a `StateDict` of `Param` / `State` / `Rng` slots, or as a `Functional` symbolic DAG with lazy `build(in_shape)` shares the same parameters and produces bit-identical results.
- **Layer families.** Dense, convolutional, attention, mixture-of-experts, state-space, Kolmogorov–Arnold, generative, liquid, spiking, scientific and vision/language architecture blocks implement one module contract.
- **Stateless training.** `GradTransform` values (`sgd`, `adamw`, `lion`, `muon`, `clip_by_global_norm`, `warmup_cosine_schedule`, PEFT adapters) compose freely; a hand-written `train_step` matches `Trainer::fit` exactly.
- **Data, distribution and export.** `TensorDataset` / `DataLoader` batching and mixing, six-axis distributed helpers, quantisation/compression utilities and in-memory Safetensors, ONNX, GGUF and GGML bridges.
- **Four targets.** `wasm`, `wasm-gc`, `js` and `native` are all supported.

## Packages

| Package | Responsibility |
| :---: | :--- |
| `module` | `Role` (`Param`/`State`/`Rng`/`AuxLoss`), `Slot`, `StateDict` (`#alias("_[_]")`), `TrainCtx`, `InferenceCache`, `SequenceLayer`, `Module`, `Sequential`, `ModuleList`, `ModuleDict`, `Residual`, `RematLayer`, `DeqLayer`, `Functional`, `StaticModel`/`to_static`, `#dl.module` AST generator |
| `nn` / `attn` / `moe` | `Linear`/`SwiGLU`/`DepthwiseSeparableConv1d`/`RepConv`/`SeBlock`/`FeatureFusionKind`/`GruCell`/`LinearChainCrf`, `scaled_dot_product_attn`/`flash_attn_tiled`/`SelfAttn`/`CrossAttn`/`MultiHeadLatentAttn`/`linear_attn`/`bidaf_attn`/`window_attn_1d`/`TransformerEncoderLayer`, 3-axis orthogonal `MoeContainer` (`Shared`/`PositionalSplit`/`SemiDynamic` × `Dense`/`TopK` × `Fuse`/`Concat`) |
| `ssm` / `kan` / `gen` / `lnn` / `snn` / `sci` | `MambaBlock`/`Mamba2SsdBlock`/`RwkvBlock`/`RetNetBlock`/`TestTimeMemory`, `KanLinear`/`BasisKanLinear`/`distill_symbolic`, `Vae`/`DdpmScheduler`/`GanObjective`/`ControlNetZeroConv`/`SpacetimeDiTBlock`/`consistency_loss`, `LtcCell`/`ltc_multistep`/`CfcCell`/`auto_ncp`, `LifLayer`/`spike_fn` (surrogate `custom_vjp`)/`rate_encode`/`tet_loss`/`r_stdp_update`, `Fno1d`/`diff_opt_eq_qp`/`DeepONet` |
| `arch` / `opt` / `data` / `train` | `ResNetBlock`/`SpikingResNetBlock`/`ViT`/`GptLM`/`ClipDualEncoder`/`detr_bipartite_match`, `sgd`/`adamw`/`lion`/`muon`/`rgd_orthogonal`/`ema_weights`/`galore_project_rank1`/`schedule_free_step`/PEFT (`LoraLinear`/`QloraLinear`/`DoraLinear`/`ia3_scale`), `TensorDataset`/`mixup`/`spec_augment`, `dpo_loss`/`ipo_loss`/`orpo_loss`/`simpo_loss`/`siglip_loss` & `@moonstat/metrics` delegation |
| `compress` / `dist` / `export` / `auto` / `laws` | `lsq_fake_quant`/`awq_quantize_4bit`/`prune_2_4`/`wanda_prune`/`distill_kl_loss`/`slerp_merge`/`ties_merge`/`dare_merge`/`verify_linear_ibp_robustness`/`verify_relu_unit_lower_bound`/`to_moonbit_source`, `zero_shard_grads`/`ep_dispatch_indices`, `with_tracing_ctx`/`export_to_ggml_tensors`, `tune_lr_pso`/`tune_hpo_tpe_asha`/`DartsSupernet`/`maml_adapt`/`reptile_update`/`proto_logits`, formally proved `moon prove` laws |

## Install

```sh
moon add moonbitstack/moondl
```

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

## Three views of one module

```moonbit
import {
  "moonbitstack/moondl",
  "moonbitstack/moonjax/spec" @jax_spec,
}
```

```mbt
test "readme three views" {
  let seq = @moondl.Sequential::new([
    @moondl.layer(@moondl.Linear::new(2, 3, seed=7UL)),
    @moondl.layer(@moondl.Linear::new(3, 2, seed=8UL)),
  ])
  let x = @jax_spec.Tensor::from_array([1.0, 2.0, -1.0, 0.5], shape=[2, 2])
  let a = @moondl.Module::forward(seq, x)
  let sd = @moondl.Module::split(seq, prefix="")
  let b = @moondl.apply_pure(seq, sd, x)
  assert_eq(a.to_doubles(), b.to_doubles())
  let graph = @moondl.Functional::new()
  let _ = graph.add_node("fc1", @moondl.layer(@moondl.Linear::new(2, 3, seed=7UL)))
  let _ = graph.add_node("fc2", @moondl.layer(@moondl.Linear::new(3, 2, seed=8UL)))
  assert_eq(graph.build([2, 2]), [2, 2])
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

## Examples

| Example | Purpose | Run command |
| :---: | :--- | :--- |
| `src/examples/01-xor-train` | End-to-end MLP training loop on XOR | `moon run src/examples/01-xor-train --target native` |
| `src/examples/02-isomorphic-parity` | OOP vs `split`/`merge` vs `Functional` parity | `moon run src/examples/02-isomorphic-parity --target native` |
| `src/examples/03-modern-blocks` | Modern layer families (`GQA`, `Mamba`, `KAN`, `LIF`, `FNO`) | `moon run src/examples/03-modern-blocks --target native` |
| `src/examples/04-export-and-dist` | Safetensors, ONNX, GGML export and sharding helpers | `moon run src/examples/04-export-and-dist --target native` |
| `src/examples/browser` | JS workbench engine bundle for `docs/showcase.html` | `moon build --target js --release src/examples/browser` |

## Machine-checked laws

All 22 invariants in `src/laws/laws.mbt` are proved via `moon prove src/laws` (Z3):

- **Shape & convolution bounds:** `conv_out_dim`, `conv1d_out_len`, `conv_transpose_out_dim`, `rope_even_dim_pairs`, `linear_param_count`.
- **Batching, partitioning & scheduling:** `num_batches`, `shard_size`, `train_val_partition_exact`, `pp_1f1b_total_events`, `pp_1f1b_warmup_bounded`, `sequence_packer_cu_seqlens_disjoint`.
- **MoE, attention & sparsity:** `moe_positional_split_sum_exact`, `aux_free_load_sum_exact`, `prune_2_4_max_nonzeros`, `ep_capacity_nonnegative`, `ring_cp_causal_no_future`, `mla_latent_compression_strict`.
- **Quantization, storage & stability:** `sft_shard_offset_disjoint`, `mxfp4_block_aligned`, `clamp_prob_milli`, `knob_merge_idempotent`, `neftune_alpha_positive`.

## Conformance

- Automated verification runs on `ubuntu-26.04`, `macos-26`, and `windows-2025` for `wasm`, `wasm-gc`, `js`, and `native` (80 tests across all 4 targets), with `src/laws` formally proved by `moon prove src/laws` and cross-checked against PyTorch 2.11.0 (`scripts/verify_dl_ref.py`).

## Licence

Apache-2.0. See [LICENSE](LICENSE).
