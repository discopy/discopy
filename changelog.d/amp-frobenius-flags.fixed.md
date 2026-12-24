Arbitrary `frobenius.Box`, `tensor.Box` and `quantum.circuit.Box` generators
no longer claim to preserve copying or discarding. Set `is_deterministic=True`
and `is_affine=True` respectively when those laws hold. Quantum gates retain
their causality declarations. `MixedState` and `Encode` with reset bits or
without fresh qubits no longer claim to preserve discarding
([next#115](https://github.com/rel-int/discopy-next/issues/115)).
