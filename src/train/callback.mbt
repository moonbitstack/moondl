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
