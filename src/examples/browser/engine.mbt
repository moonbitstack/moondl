///|
/// Glue package for the browser workbench on the documentation site. It is not part of the
/// published module: it only parses a small JSON description, builds a real moondl model,
/// trains it on the built-in two-dimensional classification task and returns the run as JSON.

///|
priv struct ActLayer {
  kind : String
}

///|
impl @moondl.Module for ActLayer with fn forward(self, x) {
  match self.kind {
    "relu" => @moondl.relu(x)
    "silu" => @moondl.silu(x)
    _ => @moondl.gelu(x)
  }
}

///|
impl @moondl.Module for ActLayer with fn split(_self, prefix~) {
  let _ = prefix
  @moondl.StateDict::empty()
}

///|
impl @moondl.Module for ActLayer with fn merge(self, sd, prefix~) {
  let _ = sd
  let _ = prefix
  self
}

///|
impl @moondl.Module for ActLayer with fn summary_name(self) {
  match self.kind {
    "relu" => "ReLU"
    "silu" => "SiLU"
    _ => "GELU"
  }
}

///|
fn err_json(msg : String) -> String {
  @moonjson.dumps(
    Json::object(
      Map([("ok", Json::boolean(false)), ("error", Json::string(msg))]),
    ),
  )
}

///|
fn spec_string(spec : Json, key : String, fallback : String) -> String {
  match @moonjson.get_string(spec, key) {
    Some(s) => s
    None => fallback
  }
}

///|
fn spec_int(spec : Json, key : String, fallback : Int32) -> Int32 {
  match @moonjson.get_int(spec, key) {
    Some(v) => v
    None => fallback
  }
}

///|
fn spec_double(spec : Json, key : String, fallback : Double) -> Double {
  match @moonjson.get_double(spec, key) {
    Some(v) => v
    None => fallback
  }
}

///|
fn validate_specs(specs : Array[Json]) -> String? {
  if specs.length() == 0 {
    return Some("add at least one layer")
  }
  if specs.length() > 24 {
    return Some("too many layers (max 24)")
  }
  let mut width = 2
  let mut i = 0
  for spec in specs {
    let op = spec_string(spec, "op", "linear")
    if op == "linear" {
      let out = spec_int(spec, "out", 8)
      if out < 1 || out > 64 {
        return Some("layer \{i}: Linear width must be 1..64")
      }
      width = out
    } else if op == "kan" {
      let out = spec_int(spec, "out", 8)
      let degree = spec_int(spec, "degree", 4)
      if out < 1 || out > 64 {
        return Some("layer \{i}: KanLinear width must be 1..64")
      }
      if degree < 1 || degree > 8 {
        return Some("layer \{i}: KanLinear degree must be 1..8")
      }
      width = out
    } else if op == "mamba" {
      let state = spec_int(spec, "state", 4)
      if state < 1 || state > 16 {
        return Some("layer \{i}: MambaBlock state must be 1..16")
      }
    } else if op == "dropout" {
      let rate = spec_double(spec, "rate", 0.1)
      if rate < 0.0 || rate >= 0.9 {
        return Some("layer \{i}: Dropout rate must be in [0, 0.9)")
      }
    } else if op == "gelu" ||
      op == "relu" ||
      op == "silu" ||
      op == "layernorm" ||
      op == "rmsnorm" {
      ()
    } else {
      return Some("layer \{i}: unknown layer type \{op}")
    }
    i = i + 1
  }
  if width != 2 {
    return Some("last layer must output 2 logits (current width is \{width})")
  }
  None
}

///|
fn build_layers(
  specs : Array[Json],
  seed : UInt64,
) -> (Array[@moondl.Layer], Array[String], Array[String]) raise @jax_spec.Refused {
  let layers : Array[@moondl.Layer] = []
  let labels : Array[String] = []
  let ops : Array[String] = []
  let mut width = 2
  let mut idx = 0
  for spec in specs {
    let op = spec_string(spec, "op", "linear")
    if op == "linear" {
      let out = spec_int(spec, "out", 8)
      let layer = @moondl.layer(
        @moondl.Linear::new(width, out, seed=seed + idx.to_uint64()),
      )
      layers.push(layer)
      labels.push("Linear \{width}→\{out}")
      ops.push("linear")
      width = out
    } else if op == "kan" {
      let out = spec_int(spec, "out", 8)
      let degree = spec_int(spec, "degree", 4)
      layers.push(@moondl.layer(@moondl.KanLinear::new(width, out, degree~)))
      labels.push("KanLinear \{width}→\{out} · degree \{degree}")
      ops.push("kan")
      width = out
    } else if op == "mamba" {
      let state = spec_int(spec, "state", 4)
      layers.push(
        @moondl.layer(@moondl.MambaBlock::new(width, state_dim=state)),
      )
      labels.push("MambaBlock \{width} · state \{state}")
      ops.push("mamba")
    } else if op == "gelu" || op == "relu" || op == "silu" {
      let act : ActLayer = { kind: op, }
      layers.push(@moondl.layer(act))
      labels.push(
        match op {
          "relu" => "ReLU"
          "silu" => "SiLU"
          _ => "GELU"
        },
      )
      ops.push(op)
    } else if op == "layernorm" {
      layers.push(@moondl.layer(@moondl.LayerNorm::new(width)))
      labels.push("LayerNorm \{width}")
      ops.push("layernorm")
    } else if op == "rmsnorm" {
      layers.push(@moondl.layer(@moondl.RmsNorm::new(width)))
      labels.push("RmsNorm \{width}")
      ops.push("rmsnorm")
    } else {
      let rate = spec_double(spec, "rate", 0.1)
      layers.push(@moondl.layer(@moondl.Dropout::new(rate~, training=true)))
      labels.push("Dropout \{rate}")
      ops.push("dropout")
    }
    idx = idx + 1
  }
  (layers, labels, ops)
}

///|
fn[M : @moondl.Module, O : @moondl.GradTransform] train_model(
  model : M,
  opt : O,
  loader : @moondl.DataLoader,
  x : @jax_spec.Tensor,
  steps : Int32,
) -> (Array[Double], @jax_spec.Tensor) raise @jax_spec.Refused {
  let trainer = @moondl.Trainer::new(model, opt)
  let losses = trainer.fit(loader, epochs=steps)
  let logits = trainer.predict(x)
  (losses, logits)
}

///|
fn xor_features() -> Array[Array[Double]] {
  [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
    [0.15, 0.85],
    [0.85, 0.15],
    [0.15, 0.15],
    [0.85, 0.85],
  ]
}

///|
fn xor_targets() -> Array[Int32] {
  [0, 1, 1, 0, 1, 1, 0, 0]
}

///|
fn result_json(
  mode : String,
  opt_name : String,
  lr : Double,
  steps : Int32,
  params : Int32,
  summary : String,
  labels : Array[String],
  ops : Array[String],
  losses : Array[Double],
  logits : @jax_spec.Tensor,
  targets : Array[Int32],
  final_loss : Double,
) -> String {
  let loss_json : Array[Json] = []
  for v in losses {
    loss_json.push(Json::number(v))
  }
  let label_json : Array[Json] = []
  for s in labels {
    label_json.push(Json::string(s))
  }
  let op_json : Array[Json] = []
  for s in ops {
    op_json.push(Json::string(s))
  }
  let target_json : Array[Json] = []
  for t in targets {
    target_json.push(Json::number(t.to_double()))
  }
  let vals = logits.to_doubles() catch { _ => [] }
  let preds : Array[Int32] = []
  let pred_json : Array[Json] = []
  let mut correct = 0
  for i = 0; i < targets.length(); i = i + 1 {
    let mut best = 0
    let mut best_v = vals[i * 2]
    if vals[i * 2 + 1] > best_v {
      best = 1
      best_v = vals[i * 2 + 1]
    }
    let _ = best_v
    preds.push(best)
    pred_json.push(Json::number(best.to_double()))
    if best == targets[i] {
      correct = correct + 1
    }
  }
  let acc = correct.to_double() / targets.length().to_double()
  let obj = Json::object(
    Map([
      ("ok", Json::boolean(true)),
      ("mode", Json::string(mode)),
      ("optimizer", Json::string(opt_name)),
      ("lr", Json::number(lr)),
      ("steps", Json::number(steps.to_double())),
      ("params", Json::number(params.to_double())),
      ("accuracy", Json::number(acc)),
      ("initial_loss", Json::number(losses[0])),
      ("final_loss", Json::number(final_loss)),
      ("summary", Json::string(summary)),
      ("layers", Json::array(label_json)),
      ("ops", Json::array(op_json)),
      ("losses", Json::array(loss_json)),
      ("predictions", Json::array(pred_json)),
      ("targets", Json::array(target_json)),
    ]),
  )
  @moonjson.dumps(obj)
}

///|
fn run_doc(doc : Json, forced_mode : String?) -> String raise @jax_spec.Refused {
  let mode = match forced_mode {
    Some(m) => m
    None => spec_string(doc, "mode", "sequential")
  }
  if mode != "sequential" && mode != "functional" {
    return err_json("mode must be sequential or functional")
  }
  let specs = match @moonjson.get_array(doc, "layers") {
    Some(a) => a
    None => return err_json("layers array is required")
  }
  match validate_specs(specs) {
    Some(msg) => return err_json(msg)
    None => ()
  }
  let lr = spec_double(doc, "lr", 0.05)
  if lr <= 0.0 || lr > 2.0 {
    return err_json("learning rate must be in (0, 2]")
  }
  let steps = spec_int(doc, "steps", 48)
  if steps < 1 || steps > 240 {
    return err_json("steps must be 1..240")
  }
  let opt_name = spec_string(doc, "optimizer", "adamw")
  if opt_name != "adamw" && opt_name != "sgd" {
    return err_json("optimizer must be adamw or sgd")
  }
  let seed_i = spec_int(doc, "seed", 7)
  let seed = seed_i.to_uint64()
  let (layers, labels, ops) = build_layers(specs, seed)
  let features = xor_features()
  let targets = xor_targets()
  let x = @jax_spec.Tensor::from_array(
    [
      0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.15, 0.85, 0.85, 0.15, 0.15, 0.15,
      0.85, 0.85,
    ],
    shape=[8, 2],
  )
  let ds = @moondl.TensorDataset::new(
    features,
    [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
    num_classes=2,
  )
  let loader = @moondl.DataLoader::new(ds, batch_size=8)
  if mode == "sequential" {
    let model = @moondl.Sequential::new(layers)
    let params = @moondl.Module::split(model, prefix="").param_count()
    let summary = model.summary(in_shape=[8, 2])
    let (losses, logits) = if opt_name == "sgd" {
      train_model(model, @moondl.sgd(lr~, momentum=0.9), loader, x, steps)
    } else {
      train_model(model, @moondl.adamw(lr~), loader, x, steps)
    }
    let final_loss = @moondl.cross_entropy_loss(logits, targets).item()
    result_json(
      mode, opt_name, lr, steps, params, summary, labels, ops, losses, logits, targets,
      final_loss,
    )
  } else {
    let model = @moondl.Functional::new()
    let mut idx = 0
    for l in layers {
      let _ = model.add_node("l\{idx}", l)
      idx = idx + 1
    }
    let _out_shape = model.build([8, 2])
    let params = @moondl.Module::split(model, prefix="").param_count()
    let sb = StringBuilder()
    sb.write_string("Functional(nodes=\{layers.length()}, params=\{params})\n")
    let mut cur = @jax_spec.Tensor::symbolic([8, 2])
    for i = 0; i < layers.length(); i = i + 1 {
      let out = @moondl.Module::forward(layers[i], cur)
      cur = out
      sb.write_string(
        "  [\{i}] \{labels[i]} -> \{@debug.to_string(out.shape())}\n",
      )
    }
    let summary = sb.to_string()
    let (losses, logits) = if opt_name == "sgd" {
      train_model(model, @moondl.sgd(lr~, momentum=0.9), loader, x, steps)
    } else {
      train_model(model, @moondl.adamw(lr~), loader, x, steps)
    }
    let final_loss = @moondl.cross_entropy_loss(logits, targets).item()
    result_json(
      mode, opt_name, lr, steps, params, summary, labels, ops, losses, logits, targets,
      final_loss,
    )
  }
}

///|
/// Run one experiment inside the browser and return losses, accuracy and architecture as JSON.
#export_name("engine_run")
pub fn engine_run(config_json : String) -> String {
  try {
    let doc = @moonjson.loads(config_json[:], flavor=@moonjson.relaxed)
    run_doc(doc, None)
  } catch {
    e => err_json("engine error: " + e.to_string())
  }
}

///|
/// Compare the sequential and functional views of the same layer list; returns both loss series.
#export_name("engine_compare")
pub fn engine_compare(config_json : String) -> String {
  try {
    let doc = @moonjson.loads(config_json[:], flavor=@moonjson.relaxed)
    let a = run_doc(doc, Some("sequential"))
    let b = run_doc(doc, Some("functional"))
    let ja = @moonjson.loads(a[:], flavor=@moonjson.relaxed)
    let jb = @moonjson.loads(b[:], flavor=@moonjson.relaxed)
    match @moonjson.get_array(ja, "losses") {
      Some(la) =>
        match @moonjson.get_array(jb, "losses") {
          Some(lb) => {
            if la.length() != lb.length() || la.length() == 0 {
              return err_json("loss histories do not match in length")
            }
            let mut max_diff = 0.0
            for i = 0; i < la.length(); i = i + 1 {
              let va = @moonjson.as_double(la[i]).unwrap_or(0.0)
              let vb = @moonjson.as_double(lb[i]).unwrap_or(0.0)
              let d = (va - vb).abs()
              if d > max_diff {
                max_diff = d
              }
            }
            @moonjson.dumps(
              Json::object(
                Map([
                  ("ok", Json::boolean(true)),
                  ("max_loss_diff", Json::number(max_diff)),
                  (
                    "sequential_final",
                    Json::number(
                      @moonjson.as_double(la[la.length() - 1]).unwrap_or(0.0),
                    ),
                  ),
                  (
                    "functional_final",
                    Json::number(
                      @moonjson.as_double(lb[lb.length() - 1]).unwrap_or(0.0),
                    ),
                  ),
                  ("steps", Json::number(la.length().to_double())),
                ]),
              ),
            )
          }
          None => err_json("functional run failed")
        }
      None => err_json("sequential run failed")
    }
  } catch {
    e => err_json("engine error: " + e.to_string())
  }
}

///|
/// Describe the layer palette, presets and defaults the workbench UI renders.
#export_name("engine_catalog")
pub fn engine_catalog() -> String {
  let mlp = Json::array([
    Json::object(
      Map([("op", Json::string("linear")), ("out", Json::number(8.0))]),
    ),
    Json::object(Map([("op", Json::string("gelu"))])),
    Json::object(
      Map([("op", Json::string("linear")), ("out", Json::number(2.0))]),
    ),
  ])
  let ssm = Json::array([
    Json::object(
      Map([("op", Json::string("linear")), ("out", Json::number(8.0))]),
    ),
    Json::object(
      Map([("op", Json::string("mamba")), ("state", Json::number(4.0))]),
    ),
    Json::object(Map([("op", Json::string("gelu"))])),
    Json::object(
      Map([("op", Json::string("linear")), ("out", Json::number(2.0))]),
    ),
  ])
  let kan = Json::array([
    Json::object(
      Map([
        ("op", Json::string("kan")),
        ("out", Json::number(8.0)),
        ("degree", Json::number(4.0)),
      ]),
    ),
    Json::object(Map([("op", Json::string("gelu"))])),
    Json::object(
      Map([("op", Json::string("linear")), ("out", Json::number(2.0))]),
    ),
  ])
  let catalog = Json::object(
    Map([
      (
        "families",
        Json::array([
          Json::object(
            Map([
              ("id", Json::string("mlp")),
              ("label", Json::string("MLP")),
              ("layers", mlp),
              (
                "note",
                Json::string(
                  "Two dense layers with a GELU between them. Each step runs a real forward pass, backward pass and optimizer update in the compiled library.",
                ),
              ),
            ]),
          ),
          Json::object(
            Map([
              ("id", Json::string("ssm")),
              ("label", Json::string("SSM")),
              ("layers", ssm),
              (
                "note",
                Json::string(
                  "A MambaBlock scans a hidden state of width 4, followed by GELU and a projection back to two logits.",
                ),
              ),
            ]),
          ),
          Json::object(
            Map([
              ("id", Json::string("kan")),
              ("label", Json::string("KAN")),
              ("layers", kan),
              (
                "note",
                Json::string(
                  "Chebyshev polynomial edges of degree 4 stand in for fixed activations; only the edge coefficients are trained.",
                ),
              ),
            ]),
          ),
        ]),
      ),
      (
        "ops",
        Json::array([
          Json::object(
            Map([
              ("op", Json::string("linear")),
              ("label", Json::string("Linear")),
              ("param", Json::string("out")),
            ]),
          ),
          Json::object(
            Map([
              ("op", Json::string("gelu")),
              ("label", Json::string("GELU")),
              ("param", Json::string("")),
            ]),
          ),
          Json::object(
            Map([
              ("op", Json::string("relu")),
              ("label", Json::string("ReLU")),
              ("param", Json::string("")),
            ]),
          ),
          Json::object(
            Map([
              ("op", Json::string("silu")),
              ("label", Json::string("SiLU")),
              ("param", Json::string("")),
            ]),
          ),
          Json::object(
            Map([
              ("op", Json::string("layernorm")),
              ("label", Json::string("LayerNorm")),
              ("param", Json::string("")),
            ]),
          ),
          Json::object(
            Map([
              ("op", Json::string("rmsnorm")),
              ("label", Json::string("RmsNorm")),
              ("param", Json::string("")),
            ]),
          ),
          Json::object(
            Map([
              ("op", Json::string("dropout")),
              ("label", Json::string("Dropout")),
              ("param", Json::string("rate")),
            ]),
          ),
          Json::object(
            Map([
              ("op", Json::string("mamba")),
              ("label", Json::string("MambaBlock")),
              ("param", Json::string("state")),
            ]),
          ),
          Json::object(
            Map([
              ("op", Json::string("kan")),
              ("label", Json::string("KanLinear")),
              ("param", Json::string("out,degree")),
            ]),
          ),
        ]),
      ),
      (
        "modes",
        Json::array([Json::string("sequential"), Json::string("functional")]),
      ),
      ("optimizers", Json::array([Json::string("adamw"), Json::string("sgd")])),
      (
        "defaults",
        Json::object(
          Map([
            ("lr", Json::number(0.05)),
            ("steps", Json::number(48)),
            ("hidden", Json::number(8)),
            ("mode", Json::string("sequential")),
            ("optimizer", Json::string("adamw")),
            ("family", Json::string("mlp")),
          ]),
        ),
      ),
    ]),
  )
  @moonjson.dumps(catalog)
}
