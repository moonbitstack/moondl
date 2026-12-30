///|
/// Transformer encoder layer (Pre-LN self-attention + GELU FFN).
pub struct TransformerEncoderLayer {
  ln1 : @nn.LayerNorm
  attn : SelfAttn
  ln2 : @nn.LayerNorm
  ff1 : @nn.Linear
  ff2 : @nn.Linear
}

///|
/// Create a pre-norm Transformer encoder layer.
pub fn TransformerEncoderLayer::new(
  dim : Int32,
  ff_dim~ : Int32,
  seed~ : UInt64 = 300UL,
) -> TransformerEncoderLayer raise @jax_spec.Refused {
  {
    ln1: @nn.LayerNorm::new(dim),
    attn: SelfAttn::new(dim, causal=false, seed~),
    ln2: @nn.LayerNorm::new(dim),
    ff1: @nn.Linear::new(dim, ff_dim, seed=seed + 10UL),
    ff2: @nn.Linear::new(ff_dim, dim, seed=seed + 20UL),
  }
}

///|
pub impl @dl_mod.Module for TransformerEncoderLayer with fn forward(self, x) {
  let h1 = x +
    @dl_mod.Module::forward(self.attn, @dl_mod.Module::forward(self.ln1, x))
  let f = @nn.gelu(
    @dl_mod.Module::forward(self.ff1, @dl_mod.Module::forward(self.ln2, h1)),
  )
  h1 + @dl_mod.Module::forward(self.ff2, f)
}

///|
pub impl @dl_mod.Module for TransformerEncoderLayer with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  for k, s in @dl_mod.Module::split(self.ln1, prefix="\{prefix}.ln1").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.attn, prefix="\{prefix}.attn").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.ln2, prefix="\{prefix}.ln2").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.ff1, prefix="\{prefix}.ff1").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.ff2, prefix="\{prefix}.ff2").entries {
    sd.entries[k] = s
  }
  sd
}

///|
pub impl @dl_mod.Module for TransformerEncoderLayer with fn merge(
  self,
  sd,
  prefix~,
) {
  {
    ln1: @dl_mod.Module::merge(self.ln1, sd, prefix="\{prefix}.ln1"),
    attn: @dl_mod.Module::merge(self.attn, sd, prefix="\{prefix}.attn"),
    ln2: @dl_mod.Module::merge(self.ln2, sd, prefix="\{prefix}.ln2"),
    ff1: @dl_mod.Module::merge(self.ff1, sd, prefix="\{prefix}.ff1"),
    ff2: @dl_mod.Module::merge(self.ff2, sd, prefix="\{prefix}.ff2"),
  }
}

///|
pub impl @dl_mod.Module for TransformerEncoderLayer with fn summary_name(_self) {
  "TransformerEncoderLayer"
}

///|
/// Pre-norm Transformer block: attention, residual, feed-forward and residual.
pub struct TransformerBlock {
  ln1 : @nn.LayerNorm
  attn : MultiHeadAttn
  ln2 : @nn.LayerNorm
  ff1 : @nn.Linear
  ff2 : @nn.Linear
}

///|
/// Create a Transformer block over `dim` features.
pub fn TransformerBlock::new(
  dim : Int32,
  num_heads~ : Int32 = 4,
  seed~ : UInt64 = 42UL,
) -> TransformerBlock raise @jax_spec.Refused {
  {
    ln1: @nn.LayerNorm::new(dim),
    attn: MultiHeadAttn::new(dim, num_heads~, seed~),
    ln2: @nn.LayerNorm::new(dim),
    ff1: @nn.Linear::new(dim, dim * 4, seed=seed + 10UL),
    ff2: @nn.Linear::new(dim * 4, dim, seed=seed + 11UL),
  }
}

///|
pub impl @dl_mod.Module for TransformerBlock with fn forward(self, x) {
  let h = x +
    @dl_mod.Module::forward(self.attn, @dl_mod.Module::forward(self.ln1, x))
  let f = @dl_mod.Module::forward(
    self.ff2,
    @nn.gelu(
      @dl_mod.Module::forward(self.ff1, @dl_mod.Module::forward(self.ln2, h)),
    ),
  )
  h + f
}

///|
pub impl @dl_mod.Module for TransformerBlock with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  for k, s in @dl_mod.Module::split(self.ln1, prefix="\{p}ln1").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.attn, prefix="\{p}attn").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.ln2, prefix="\{p}ln2").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.ff1, prefix="\{p}ff1").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.ff2, prefix="\{p}ff2").entries {
    sd.entries[k] = s
  }
  sd
}

///|
pub impl @dl_mod.Module for TransformerBlock with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    ln1: @dl_mod.Module::merge(self.ln1, sd, prefix="\{p}ln1"),
    attn: @dl_mod.Module::merge(self.attn, sd, prefix="\{p}attn"),
    ln2: @dl_mod.Module::merge(self.ln2, sd, prefix="\{p}ln2"),
    ff1: @dl_mod.Module::merge(self.ff1, sd, prefix="\{p}ff1"),
    ff2: @dl_mod.Module::merge(self.ff2, sd, prefix="\{p}ff2"),
  }
}

///|
pub impl @dl_mod.Module for TransformerBlock with fn summary_name(_self) {
  "TransformerBlock"
}
