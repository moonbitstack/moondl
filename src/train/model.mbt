///|
/// Mean squared error between predictions and targets.
pub fn mse_loss(
  pred : @jax_spec.Tensor,
  target : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let diff = pred - target
  (diff * diff).mean()
}

///|
/// Mean cross-entropy between logits and integer class targets.
pub fn cross_entropy_loss(
  logits : @jax_spec.Tensor,
  targets : Array[Int32],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = logits.shape()
  let n = sh[0].to_int()
  let c = sh[1].to_int()
  if n != targets.length() || n == 0 {
    raise @jax_spec.ShapeMismatch("cross_entropy_loss batch mismatch")
  }
  let lsm = @nn.log_softmax(logits)
  let oh = Array::make(n * c, 0.0)
  for i = 0; i < n; i = i + 1 {
    let cls = targets[i].to_int()
    if cls < 0 || cls >= c {
      raise @jax_spec.InvalidAxis("class index \{cls} out of [0, \{c})")
    }
    oh[i * c + cls] = 1.0
  }
  let one_hot = @jax_spec.Tensor::from_array(oh, shape=sh)
  -(lsm * one_hot).sum() / @jax_spec.Tensor::scalar(n.to_double())
}

///|
/// Argmax classification accuracy of logits against integer targets.
pub fn accuracy(
  logits : @jax_spec.Tensor,
  targets : Array[Int32],
) -> Double raise @jax_spec.Refused {
  let sh = logits.shape()
  let n = sh[0].to_int()
  let c = sh[1].to_int()
  let vals = logits.to_doubles()
  let mut correct = 0
  for i = 0; i < n; i = i + 1 {
    let mut best_j = 0
    let mut best_v = vals[i * c]
    for j = 1; j < c; j = j + 1 {
      let v = vals[i * c + j]
      if v > best_v {
        best_v = v
        best_j = j
      }
    }
    if best_j == targets[i].to_int() {
      correct = correct + 1
    }
  }
  correct.to_double() / n.to_double()
}

///|
/// Open training lifecycle callback contract (`EarlyStopping`, `JsonlCallback`, or custom).
pub(open) trait Callback {
  fn on_epoch_end(Self, epoch : Int32, loss : Double) -> Bool
}

///|
/// Callback that records each epoch as a JSON line in memory.
pub struct JsonlCallback {
  logs : Array[String]
}

///|
/// Create an empty JSONL callback.
pub fn JsonlCallback::new() -> JsonlCallback {
  { logs: [], }
}

///|
pub impl Callback for JsonlCallback with fn on_epoch_end(self, epoch, loss) {
  let rec : Json = Json::object(
    Map([
      ("epoch", Json::number(epoch.to_double())),
      ("loss", Json::number(loss)),
    ]),
  )
  self.logs.push(@moonjson.dumps(rec))
  true
}

///|
/// Callback that stops training when the loss stops improving for `patience` epochs.
pub struct EarlyStopping {
  patience : Int32
  min_delta : Double
  mut best : Double
  mut wait : Int32
}

///|
/// Create an early-stopping callback with patience and minimum improvement delta.
pub fn EarlyStopping::new(
  patience~ : Int32 = 5,
  min_delta~ : Double = 1.0e-6,
) -> EarlyStopping {
  { patience, min_delta, best: 1.0e18, wait: 0, }
}

///|
pub impl Callback for EarlyStopping with fn on_epoch_end(self, _epoch, loss) {
  if loss < self.best - self.min_delta {
    self.best = loss
    self.wait = 0
    true
  } else {
    self.wait = self.wait + 1
    self.wait < self.patience
  }
}

///|
/// Single manual training step matching `Trainer::fit` bit-for-bit on the same seed.
pub fn[M : @dl_mod.Module, O : @opt.GradTransform] train_step(
  model : M,
  opt : O,
  opt_state : @opt.OptState,
  x : @jax_spec.Tensor,
  targets : Array[Int32],
) -> (M, Double) raise @jax_spec.Refused {
  let sd = @dl_mod.Module::split(model, prefix="")
  let param_entries = sd.params()
  let names : Array[String] = []
  let p_arr : Array[@jax_spec.Tensor] = []
  for pe in param_entries {
    names.push(pe.0)
    p_arr.push(pe.1)
  }
  let eval_loss = (ps : Array[@jax_spec.Tensor]) => {
    let cur_sd = @dl_mod.StateDict::empty()
    for i = 0; i < names.length(); i = i + 1 {
      cur_sd.insert(names[i], @dl_mod.Param, ps[i])
    }
    let logits = @dl_mod.apply_pure(model, cur_sd, x)
    cross_entropy_loss(logits, targets)
  }
  let loss_val = eval_loss(p_arr).item()
  let grad_arr = @moonjax.grad_pytree(eval_loss, p_arr)
  let grads : Map[String, @jax_spec.Tensor] = Map([])
  for i = 0; i < names.length(); i = i + 1 {
    grads[names[i]] = grad_arr[i]
  }
  let updates = @opt.GradTransform::update(opt, grads, sd, opt_state)
  let next_sd = @opt.apply_updates(sd, updates)
  let next_model = @dl_mod.Module::merge(model, next_sd, prefix="")
  (next_model, loss_val)
}

///|
/// Training driver pairing a module with an optimizer and optional callbacks.
pub struct Trainer[M, O] {
  mut model : M
  opt : O
  opt_state : @opt.OptState
  callbacks : Array[&Callback]
}

///|
/// Create a trainer for a module and optimizer with optional callbacks.
pub fn[M, O] Trainer::new(
  model : M,
  opt : O,
  callbacks~ : Array[&Callback] = [],
) -> Trainer[M, O] {
  { model, opt, opt_state: @opt.OptState::new(), callbacks, }
}

///|
/// Train over a `DataLoader` for `epochs` and return the loss history (one value per epoch).
pub fn[M : @dl_mod.Module, O : @opt.GradTransform] Trainer::fit(
  self : Trainer[M, O],
  loader : @data.DataLoader,
  epochs~ : Int32 = 1,
) -> Array[Double] raise @jax_spec.Refused {
  let history : Array[Double] = []
  for ep = 0; ep < epochs.to_int(); ep = ep + 1 {
    let mut ep_loss = 0.0
    let batches = loader.batches()
    for b in batches {
      let (next_m, ls) = train_step(
        self.model,
        self.opt,
        self.opt_state,
        b.0,
        b.1,
      )
      self.model = next_m
      ep_loss = ep_loss + ls
    }
    let avg = if batches.length() == 0 {
      0.0
    } else {
      ep_loss / batches.length().to_double()
    }
    history.push(avg)
    let mut keep_going = true
    for cb in self.callbacks {
      if !cb.on_epoch_end(ep, avg) {
        keep_going = false
      }
    }
    if !keep_going {
      break
    }
  }
  history
}

///|
/// Run the current trained module on `x`.
pub fn[M : @dl_mod.Module, O] Trainer::predict(
  self : Trainer[M, O],
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @dl_mod.Module::forward(self.model, x)
}

///|
/// Huber (smooth L1) loss with threshold `delta`.
pub fn huber_loss(
  pred : @jax_spec.Tensor,
  target : @jax_spec.Tensor,
  delta~ : Double = 1.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if delta <= 0.0 {
    raise @jax_spec.InvalidArgument("huber_loss: delta must be > 0")
  }
  let diff = (pred - target).abs()
  let dv = diff.to_doubles()
  let out : Array[Double] = []
  for a in dv {
    if a <= delta {
      out.push(0.5 * a * a)
    } else {
      out.push(delta * (a - 0.5 * delta))
    }
  }
  let n = out.length().to_double()
  let mut s = 0.0
  for v in out {
    s = s + v
  }
  @jax_spec.Tensor::scalar(s / n)
}

///|
/// Numerically stable binary cross-entropy loss directly from raw logits.
pub fn bce_with_logits_loss(
  logits : @jax_spec.Tensor,
  targets : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let lv = logits.to_doubles()
  let tv = targets.to_doubles()
  if lv.length() != tv.length() || lv.length() == 0 {
    raise @jax_spec.ShapeMismatch("bce_with_logits_loss: shape mismatch")
  }
  let mut s = 0.0
  for i = 0; i < lv.length(); i = i + 1 {
    let x = lv[i]
    let y = tv[i]
    let m = if x > 0.0 { x } else { 0.0 }
    let loss_i = m - x * y + @math.ln(1.0 + @math.exp(-x.abs()))
    s = s + loss_i
  }
  @jax_spec.Tensor::scalar(s / lv.length().to_double())
}

///|
/// Single manual regression training step minimizing MSE loss.
pub fn[M : @dl_mod.Module, O : @opt.GradTransform] train_step_regression(
  model : M,
  opt : O,
  opt_state : @opt.OptState,
  x : @jax_spec.Tensor,
  targets : @jax_spec.Tensor,
) -> (M, Double) raise @jax_spec.Refused {
  let sd = @dl_mod.Module::split(model, prefix="")
  let param_entries = sd.params()
  let names : Array[String] = []
  let p_arr : Array[@jax_spec.Tensor] = []
  for pe in param_entries {
    names.push(pe.0)
    p_arr.push(pe.1)
  }
  let eval_loss = (ps : Array[@jax_spec.Tensor]) => {
    let cur_sd = @dl_mod.StateDict::empty()
    for i = 0; i < names.length(); i = i + 1 {
      cur_sd.insert(names[i], @dl_mod.Param, ps[i])
    }
    let pred = @dl_mod.apply_pure(model, cur_sd, x)
    mse_loss(pred, targets)
  }
  let loss_val = eval_loss(p_arr).item()
  let grad_arr = @moonjax.grad_pytree(eval_loss, p_arr)
  let grads : Map[String, @jax_spec.Tensor] = Map([])
  for i = 0; i < names.length(); i = i + 1 {
    grads[names[i]] = grad_arr[i]
  }
  let updates = @opt.GradTransform::update(opt, grads, sd, opt_state)
  let next_sd = @opt.apply_updates(sd, updates)
  let next_model = @dl_mod.Module::merge(model, next_sd, prefix="")
  (next_model, loss_val)
}

///|
/// Fit regression model on `(x, y)` tensor batches with callbacks.
pub fn[M : @dl_mod.Module, O : @opt.GradTransform] Trainer::fit_regression(
  self : Trainer[M, O],
  x : @jax_spec.Tensor,
  targets : @jax_spec.Tensor,
  epochs~ : Int32 = 1,
) -> Array[Double] raise @jax_spec.Refused {
  let history : Array[Double] = []
  for ep = 0; ep < epochs.to_int(); ep = ep + 1 {
    let (next_m, ls) = train_step_regression(
      self.model,
      self.opt,
      self.opt_state,
      x,
      targets,
    )
    self.model = next_m
    history.push(ls)
    let mut keep_going = true
    for cb in self.callbacks {
      if !cb.on_epoch_end(ep, ls) {
        keep_going = false
      }
    }
    if !keep_going {
      break
    }
  }
  history
}

///|
/// Evaluate classification `(avg_loss, avg_accuracy)` over a `DataLoader`.
pub fn[M : @dl_mod.Module, O] Trainer::evaluate(
  self : Trainer[M, O],
  loader : @data.DataLoader,
) -> (Double, Double) raise @jax_spec.Refused {
  let batches = loader.batches()
  if batches.length() == 0 {
    return (0.0, 0.0)
  }
  let mut tot_loss = 0.0
  let mut tot_acc = 0.0
  for b in batches {
    let logits = @dl_mod.Module::forward(self.model, b.0)
    tot_loss = tot_loss + cross_entropy_loss(logits, b.1).item()
    tot_acc = tot_acc + accuracy(logits, b.1)
  }
  let n = batches.length().to_double()
  (tot_loss / n, tot_acc / n)
}

///|
/// Callback that aborts training immediately on non-finite (`NaN`/`Inf`) epoch loss.
pub struct NanGuard {
  mut tripped : Bool
}

///|
/// Create a `NanGuard` callback.
pub fn NanGuard::new() -> NanGuard {
  { tripped: false, }
}

///|
pub impl Callback for NanGuard with fn on_epoch_end(self, _epoch, loss) {
  if loss.is_nan() || loss.is_inf() {
    self.tripped = true
    false
  } else {
    true
  }
}

///|
/// Callback decaying an adaptive learning rate when validation/train loss plateaus.
pub struct PlateauLr {
  mut lr : Double
  factor : Double
  patience : Int32
  min_lr : Double
  mut best : Double
  mut wait : Int32
}

///|
/// Create a `PlateauLr` callback.
pub fn PlateauLr::new(
  lr : Double,
  factor~ : Double = 0.5,
  patience~ : Int32 = 3,
  min_lr~ : Double = 1.0e-6,
) -> PlateauLr {
  { lr, factor, patience, min_lr, best: 1.0e18, wait: 0, }
}

///|
pub impl Callback for PlateauLr with fn on_epoch_end(self, _epoch, loss) {
  if loss < self.best {
    self.best = loss
    self.wait = 0
  } else {
    self.wait = self.wait + 1
    if self.wait >= self.patience {
      let next = self.lr * self.factor
      self.lr = if next < self.min_lr { self.min_lr } else { next }
      self.wait = 0
    }
  }
  true
}

///|
/// Callback tracking the best epoch and loss snapshot for checkpoint selection.
pub struct Checkpoint {
  mut best_epoch : Int32
  mut best_loss : Double
}

///|
/// Create a `Checkpoint` tracking callback.
pub fn Checkpoint::new() -> Checkpoint {
  { best_epoch: -1, best_loss: 1.0e18, }
}

///|
pub impl Callback for Checkpoint with fn on_epoch_end(self, epoch, loss) {
  if loss < self.best_loss {
    self.best_loss = loss
    self.best_epoch = epoch
  }
  true
}
