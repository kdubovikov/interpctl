"""Reference implementations of linear-recurrent layers (delta rule / gated delta rule, RWKV-7 DPLR, an explicit fp32
softmax for fla's attention, and the query-geometry solver) that the state / kernel ops build on. Torch only; the `fla`
extra is needed only to load fla models."""
