///|
/// Mutable runtime execution context carrying training/tracing flags and accumulated auxiliary losses.
pub struct TrainCtx {
  mut training : Bool
  mut tracing : Bool
  aux_losses : Array[(String, @jax_spec.Tensor)]
  sown : Map[String, Array[@jax_spec.Tensor]]
}

///|
/// Create a training context carrying training/tracing flags and auxiliary losses.
pub fn TrainCtx::new(
  training~ : Bool = true,
  tracing~ : Bool = false,
) -> TrainCtx {
  { training, tracing, aux_losses: [], sown: Map([]), }
}

///|
/// Harvest an intermediate activation or metric tensor under `name` (Flax Linen `sow`).
pub fn TrainCtx::sow(
  self : TrainCtx,
  name : String,
  value : @jax_spec.Tensor,
) -> Unit {
  match self.sown.get(name) {
    Some(arr) => arr.push(value)
    None => self.sown[name] = [value]
  }
}

///|
/// Retrieve all tensors previously sown under `name`.
pub fn TrainCtx::get_sown(
  self : TrainCtx,
  name : String,
) -> Array[@jax_spec.Tensor] {
  self.sown.get(name).unwrap_or([])
}

///|
/// Clear all sown intermediate collections.
pub fn TrainCtx::clear_sown(self : TrainCtx) -> Unit {
  self.sown.clear()
}

///|
/// Set whether layers should run in training mode.
pub fn TrainCtx::set_training(self : TrainCtx, value : Bool) -> Unit {
  self.training = value
}

///|
/// Set whether symbolic tracing is active in this context.
pub fn TrainCtx::set_tracing(self : TrainCtx, value : Bool) -> Unit {
  self.tracing = value
}

///|
/// Accumulate an auxiliary loss term for the current step.
pub fn TrainCtx::add_aux_loss(
  self : TrainCtx,
  name : String,
  loss : @jax_spec.Tensor,
) -> Unit {
  self.aux_losses.push((name, loss))
}

///|
/// Reset the accumulated auxiliary losses.
pub fn TrainCtx::clear_aux_losses(self : TrainCtx) -> Unit {
  self.aux_losses.clear()
}

///|
/// Return the scalar sum of accumulated auxiliary losses.
pub fn TrainCtx::total_aux_loss(self : TrainCtx) -> @jax_spec.Tensor {
  if self.aux_losses.is_empty() {
    return @jax_spec.Tensor::scalar(0.0)
  }
  let mut acc = self.aux_losses[0].1
  for i = 1; i < self.aux_losses.length(); i = i + 1 {
    acc = acc + self.aux_losses[i].1
  }
  acc
}

///|
/// Keyed polymorphic inference cache unifying KV attention caches, SSM states, LNN states, and SNN potentials.
pub struct InferenceCache {
  kv : Map[String, (@jax_spec.Tensor, @jax_spec.Tensor)]
  states : Map[String, @jax_spec.Tensor]
}

///|
/// Create an empty autoregressive inference cache.
pub fn InferenceCache::new() -> InferenceCache {
  { kv: Map([]), states: Map([]), }
}

///|
/// Read the cached recurrent state at a layer index.
pub fn InferenceCache::get_state(
  self : InferenceCache,
  key : String,
) -> @jax_spec.Tensor? {
  self.states.get(key)
}

///|
/// Store a recurrent state for a layer index.
pub fn InferenceCache::set_state(
  self : InferenceCache,
  key : String,
  value : @jax_spec.Tensor,
) -> Unit {
  self.states[key] = value
}

///|
/// Read the cached key/value tensors for a layer index.
pub fn InferenceCache::get_kv(
  self : InferenceCache,
  key : String,
) -> (@jax_spec.Tensor, @jax_spec.Tensor)? {
  self.kv.get(key)
}

///|
/// Append new key/value tensors to a layer cache.
pub fn InferenceCache::append_kv(
  self : InferenceCache,
  key : String,
  k : @jax_spec.Tensor,
  v : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  match self.kv.get(key) {
    None => {
      self.kv[key] = (k, v)
      (k, v)
    }
    Some((prev_k, prev_v)) => {
      let nk = @jax_spec.concat([prev_k, k], axis=0)
      let nv = @jax_spec.concat([prev_v, v], axis=0)
      self.kv[key] = (nk, nv)
      (nk, nv)
    }
  }
}

///|
/// Clear all cached states and key/value tensors.
pub fn InferenceCache::clear(self : InferenceCache) -> Unit {
  self.kv.clear()
  self.states.clear()
}

///|
/// Cross-cutting causal stateful sequence contract unifying attention, RNN, SSM, LNN, and SNN layers.
pub(open) trait SequenceLayer {
  fn init_state(Self, batch : Int32) -> @jax_spec.Tensor raise @jax_spec.Refused
  fn step(Self, x : @jax_spec.Tensor, state : @jax_spec.Tensor) -> (
    @jax_spec.Tensor,
    @jax_spec.Tensor,
  ) raise @jax_spec.Refused
  fn forward_seq(Self, xs : Array[@jax_spec.Tensor], init : @jax_spec.Tensor) -> (
    Array[@jax_spec.Tensor],
    @jax_spec.Tensor,
  ) raise @jax_spec.Refused
}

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
/// Statically compiled `Module` backed by an E-Graph-optimized `moonjax` `Jaxpr` and `@jax_jit.CompiledFn`.
/// Parameters are passed explicitly as traced `invars` so zero non-scalar literals escape into `Jaxpr`.
pub struct StaticModel {
  jaxpr : @jax_ir.Jaxpr
  param_keys : Array[String]
  param_vals : Array[@jax_spec.Tensor]
  compiled : @jax_jit.CompiledFn
}

///|
/// Trace `m` with explicit parameter `invars`, apply E-Graph stabilization + CSE + DCE, and bind a JIT runner.
pub fn[M : Module] to_static(
  m : M,
  in_shape : Array[Int32],
  dtype~ : @jax_spec.DType = F64,
) -> StaticModel raise @jax_spec.Refused {
  let sd = Module::split(m, prefix="m")
  let param_keys : Array[String] = []
  for k in sd.entries.keys() {
    param_keys.push(k)
  }
  param_keys.sort()
  let param_vals : Array[@jax_spec.Tensor] = []
  let param_roles : Array[Role] = []
  let avals : Array[@jax_spec.ShapedArray] = []
  for k in param_keys {
    let slot = sd.entries[k]
    param_vals.push(slot.value)
    param_roles.push(slot.role)
    avals.push(slot.value.aval())
  }
  avals.push(@jax_spec.ShapedArray::new(in_shape, dtype~))
  let n_params = param_keys.length()
  let jaxpr = @jax_trace.make_jaxpr(
      ins => {
        let tmp = StateDict::empty()
        for i = 0; i < n_params; i = i + 1 {
          tmp.insert(param_keys[i], param_roles[i], ins[i])
        }
        let rebuilt = Module::merge(m, tmp, prefix="m")
        [Module::forward(rebuilt, ins[n_params])]
      },
      avals,
    )
    .optimize_egraph()
    .cse()
    .dce()
  let compiled = @jax_jit.jit(ins => @jax_ir.eval_jaxpr(jaxpr, ins[:]))
  { jaxpr, param_keys, param_vals, compiled, }
}

///|
/// Run the captured static computation on an input tensor.
pub fn StaticModel::forward(
  self : StaticModel,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let args = self.param_vals.copy()
  args.push(x)
  self.compiled.call(args[:])[0]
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
