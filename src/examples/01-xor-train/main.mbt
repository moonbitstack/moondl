///|
fn main {
  try {
    let x = @jax_spec.Tensor::from_array(
      [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
      shape=[4, 2],
    )
    let y : Array[Int32] = [0, 1, 1, 0]
    let model = @moondl.Sequential::new([
      @moondl.layer(@moondl.Linear::new(2, 4, seed=7UL)),
      @moondl.layer(@moondl.Linear::new(4, 2, seed=8UL)),
    ])
    let ds = @moondl.TensorDataset::new(
      [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
      [0.0, 1.0, 1.0, 0.0],
    )
    let loader = @moondl.DataLoader::new(ds, batch_size=4)
    let trainer = @moondl.Trainer::new(model, @moondl.adamw(lr=0.05))
    let hist = trainer.fit(loader, epochs=5)
    let preds = trainer.predict(x)
    let acc = @moondl.accuracy(preds, y)
    let onnx = @moondl.export_linear_onnx()
    let _gguf = @moondl.build_gguf_file()
    let ggml_t = @moondl.to_ggml_tensor(preds, name="preds")
    println(
      "01-xor-train OK: last_loss=\{hist[hist.length() - 1]}, acc=\{acc}, onnx_nodes=\{onnx.graph.unwrap().node.length()}, ggml=\{ggml_t.n_elements()}",
    )
  } catch {
    _ => abort("01-xor-train failed")
  }
}
