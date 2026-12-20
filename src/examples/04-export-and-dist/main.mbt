///|
fn main {
  try {
    let l1 = @moondl.Linear::new(4, 6, seed=1UL)
    let l2 = @moondl.Linear::new(6, 2, seed=2UL)
    let seq = @moondl.Sequential::new([@moondl.layer(l1), @moondl.layer(l2)])
    let sd = @moondl.Module::split(seq, prefix="")
    let sft = @moondl.save_state_dict_safetensors(
      sd,
      metadata=Map([("model", "mlp")]),
    )
    let (loaded, _) = @moondl.load_state_dict_safetensors(sft[:])
    let onnx = @moondl.export_mlp_onnx([l1, l2])
    let wire = @onnx_proto.encode_model(onnx)
    let report = @onnx_verify.verify_model(@onnx_proto.decode_model(wire[:]))
    let sched = @moondl.pp_1f1b_stage_schedule(0, 3, 6)
    let ggml_map = @moondl.export_state_dict_ggml(loaded)
    println(
      "04-export-and-dist OK: sft_bytes=\{sft.length()}, onnx_out_dim=\{report.shapes["y"].dims[1]}, ggml_tensors=\{ggml_map.length()}, pp_events=\{sched.length()}",
    )
  } catch {
    _ => abort("04-export-and-dist failed")
  }
}
