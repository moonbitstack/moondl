///|
/// Ordered list container implementing `Module`.
pub struct ModuleList {
  items : Array[Layer]
}

///|
/// Create an indexed list of modules from an array of layers.
pub fn ModuleList::new(items : Array[Layer]) -> ModuleList {
  { items, }
}

///|
pub impl Module for ModuleList with fn forward(self, x) {
  let mut h = x
  for m in self.items {
    h = Module::forward(m, h)
  }
  h
}

///|
pub impl Module for ModuleList with fn split(self, prefix~) {
  let out = StateDict::empty()
  for i = 0; i < self.items.length(); i = i + 1 {
    let sub = Module::split(self.items[i], prefix="\{prefix}.\{i}")
    for k, s in sub.entries {
      out.entries[k] = s
    }
  }
  out
}

///|
pub impl Module for ModuleList with fn merge(self, sd, prefix~) {
  let next : Array[Layer] = []
  for i = 0; i < self.items.length(); i = i + 1 {
    next.push(Module::merge(self.items[i], sd, prefix="\{prefix}.\{i}"))
  }
  { items: next, }
}

///|
pub impl Module for ModuleList with fn summary_name(_self) {
  "ModuleList"
}

///|
/// Named map container implementing `Module`.
pub struct ModuleDict {
  items : Map[String, Layer]
}

///|
/// Create a name-indexed dictionary of modules.
pub fn ModuleDict::new(items : Map[String, Layer]) -> ModuleDict {
  { items, }
}

///|
pub impl Module for ModuleDict with fn forward(self, x) {
  let keys : Array[String] = []
  for k in self.items.keys() {
    keys.push(k)
  }
  keys.sort()
  let mut h = x
  for k in keys {
    h = Module::forward(self.items[k], h)
  }
  h
}

///|
pub impl Module for ModuleDict with fn split(self, prefix~) {
  let out = StateDict::empty()
  for k, m in self.items {
    let sub = Module::split(m, prefix="\{prefix}.\{k}")
    for sk, s in sub.entries {
      out.entries[sk] = s
    }
  }
  out
}

///|
pub impl Module for ModuleDict with fn merge(self, sd, prefix~) {
  let next : Map[String, Layer] = Map([])
  for k, m in self.items {
    next[k] = Module::merge(m, sd, prefix="\{prefix}.\{k}")
  }
  { items: next, }
}

///|
pub impl Module for ModuleDict with fn summary_name(_self) {
  "ModuleDict"
}

///|
/// Residual skip wrapper `x + inner(x)`.
pub struct Residual {
  inner : Layer
}

///|
/// Wrap a layer as a residual branch with a skip connection.
pub fn Residual::new(inner : Layer) -> Residual {
  { inner, }
}

///|
pub impl Module for Residual with fn forward(self, x) {
  x + Module::forward(self.inner, x)
}

///|
pub impl Module for Residual with fn split(self, prefix~) {
  Module::split(self.inner, prefix~)
}

///|
pub impl Module for Residual with fn merge(self, sd, prefix~) {
  { inner: Module::merge(self.inner, sd, prefix~), }
}

///|
pub impl Module for Residual with fn summary_name(_self) {
  "Residual"
}

///|
/// Activation-checkpointed wrapper delegating through `@jax_trace.checkpoint`.
pub struct RematLayer {
  inner : Layer
}

///|
/// Wrap a layer for gradient checkpointing (rematerialisation).
pub fn RematLayer::new(inner : Layer) -> RematLayer {
  { inner, }
}

///|
pub impl Module for RematLayer with fn forward(self, x) {
  @jax_trace.checkpoint(z => Module::forward(self.inner, z), x)
}

///|
pub impl Module for RematLayer with fn split(self, prefix~) {
  Module::split(self.inner, prefix~)
}

///|
pub impl Module for RematLayer with fn merge(self, sd, prefix~) {
  { inner: Module::merge(self.inner, sd, prefix~), }
}

///|
pub impl Module for RematLayer with fn summary_name(_self) {
  "RematLayer"
}

///|
/// Implicit Deep Equilibrium layer solving `z* = alpha * tanh(z* + x) + beta` via `@jax_trace.fixed_point`.
pub struct DeqLayer {
  dim : Int32
  alpha : @jax_spec.Tensor
  beta : @jax_spec.Tensor
  tol : Double
  max_iter : Int32
}

///|
/// Wrap a module as a deep equilibrium layer solver.
pub fn DeqLayer::new(
  dim : Int32,
  alpha~ : Double = 0.5,
  tol~ : Double = 1.0e-7,
  max_iter~ : Int32 = 100,
) -> DeqLayer raise @jax_spec.Refused {
  {
    dim,
    alpha: @jax_spec.Tensor::from_array(Array::make(dim, alpha), shape=[dim]),
    beta: @jax_spec.Tensor::zeros([dim]),
    tol,
    max_iter,
  }
}

///|
pub impl Module for DeqLayer with fn forward(self, x) {
  let packed = @jax_spec.concat([self.alpha, self.beta, x], axis=0)
  let d = self.dim
  let init = @jax_spec.Tensor::zeros([d])
  @jax_trace.fixed_point(
    (z, p) => {
      let a = p.slice_axis(start=0, end=d, axis=0)
      let b = p.slice_axis(start=d, end=2 * d, axis=0)
      let inp = p.slice_axis(start=2 * d, end=3 * d, axis=0)
      a * (z + inp).tanh() + b
    },
    init,
    packed,
    tol=self.tol,
    max_iter=self.max_iter,
  )
}

///|
pub impl Module for DeqLayer with fn split(self, prefix~) {
  let sd = StateDict::empty()
  sd.insert("\{prefix}.alpha", Param, self.alpha)
  sd.insert("\{prefix}.beta", Param, self.beta)
  sd
}

///|
pub impl Module for DeqLayer with fn merge(self, sd, prefix~) {
  {
    dim: self.dim,
    alpha: sd.get("\{prefix}.alpha").unwrap_or(self.alpha),
    beta: sd.get("\{prefix}.beta").unwrap_or(self.beta),
    tol: self.tol,
    max_iter: self.max_iter,
  }
}

///|
pub impl Module for DeqLayer with fn summary_name(_self) {
  "DeqLayer"
}

///|
/// Homogeneous depth-folded module applying a shared `Layer` block `depth` times (`Flax Linen` `nn.scan` style).
pub struct ScanLayers {
  block : Layer
  depth : Int32
  residual : Bool
}

///|
/// Construct a `ScanLayers` container repeating `block` `depth` times.
pub fn ScanLayers::new(
  block : Layer,
  depth : Int32,
  residual~ : Bool = false,
) -> ScanLayers raise @jax_spec.Refused {
  if depth <= 0 {
    raise @jax_spec.InvalidArgument("ScanLayers: depth must be > 0")
  }
  { block, depth, residual, }
}

///|
pub impl Module for ScanLayers with fn forward(self, x) {
  let mut h = x
  for _i = 0; _i < self.depth; _i = _i + 1 {
    let y = Module::forward(self.block, h)
    h = if self.residual { h + y } else { y }
  }
  h
}

///|
pub impl Module for ScanLayers with fn split(self, prefix~) {
  Module::split(self.block, prefix~)
}

///|
pub impl Module for ScanLayers with fn merge(self, sd, prefix~) {
  {
    block: Module::merge(self.block, sd, prefix~),
    depth: self.depth,
    residual: self.residual,
  }
}

///|
pub impl Module for ScanLayers with fn summary_name(self) {
  "ScanLayers(depth=\{self.depth}, block=\{Module::summary_name(self.block)})"
}
