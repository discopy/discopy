`discopy.photonic` converts to and from pyzx and discopy circuits through
`discopy.quantum.zx` only, with the functors `photonic.core.zx.diagram2zx` and
`photonic.qubits.zx2qubits`: `ZXDiagram` and its forked `from_pyzx`/`to_pyzx`
are gone, a pyzx graph keeps its scalar, and `Rx`, `Ry` and `Rz` keep their
global phase. `quantum.zx` gains `ZBox`, pyzx's `Z_BOX`, and `gate2zx` takes
`Ry`, `U1`, `CY`, the controlled `Ry` and the daggers of gates, raising
`NotImplementedError` on any other
([next#1088](https://github.com/rel-int/discopy-next/pull/1088)).
