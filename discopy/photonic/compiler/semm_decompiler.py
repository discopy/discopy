"""Decompiler for SEMM machine

Implements a decompiler routine that converts a list of instructions back into
a fusion network. This may be used as one way to check the correctness of
compilation pipelines.

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    ValidationError

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        decompile_to_fusion_network
"""

from discopy.photonic.compiler.mbqc import Fusion, FusionNetwork, Measurement
from discopy.photonic.compiler.patterns import (
    FusionOp,
    Instruction,
    MeasureOp,
    NextNodeOp
)


class ValidationError(Exception):
    """Thrown when machine believes the instructions is invalid"""


class SemmDecompiler:
    """A single emitter machine with unlimited measurement devices

    This machine can measure as many photons in parallel as it wants.
    It can only fuse one pair of photons at a time (though measurements may
    happen concurrently).
    """

    # Time increases with every instruction performed and hence corresponds to
    # a new photon entering the machine
    time: int

    path: list[int]

    # The nodes that are measured at a given timestamp.
    # Key: the time of measurement
    # Value: a list of Node IDs and their measurements
    measurements: dict[int, list[tuple[int, Measurement]]]

    # Records the photons in the delay loop which will later be fused
    # Key: time the photon will enter the device again
    # Value: the node the photon belongs to
    delayed_fusions: dict[int, int]

    # Fusions between two Node IDs ordered chronologically
    fusions: list[Fusion]

    def __init__(self):
        """Initialises the machine and sets the id of the current node being
        operated on"""
        self.time = 0
        self.path = []
        self.measurements = {}
        self.delayed_fusions = {}
        self.fusions = []

    def current_node(self) -> int:
        """The node the machine is operating on, i.e. the one the last
        ``next_node`` progressed to"""
        if not self.path:
            raise ValidationError(
                "no node to operate on, the machine is at no node yet"
            )

        return self.path[-1]

    def measure(self, m: Measurement):
        """Measures the incoming photon"""
        node = self.current_node()
        self.time += 1

        self.__record_measurement(self.time, node, m)

    def __record_measurement(self, time: int, node: int, m: Measurement):
        if self.__node_has_been_measured(node):
            raise ValidationError(f"already measured node {node}")

        measurements = self.measurements.get(time, [])
        measurements.append((node, m))
        self.measurements[time] = measurements

    # A measurement is recorded at the time its photon is measured, which a
    # delay puts in the future, so every time is read and not only the past.
    def __node_has_been_measured(self, node: int):
        return any(measured == node
                   for measurements in self.measurements.values()
                   for measured, _ in measurements)

    def fuse(self, fusion_type: str):
        """Fuses the incoming node with an incoming delayed photon"""
        node = self.current_node()
        self.time += 1

        if self.time not in self.delayed_fusions:
            raise ValidationError(
                f"no photon exiting delay loop at time {self.time}"
            )

        # The node the delayed photon belongs to, which leaves the loop here
        fusion_node = self.delayed_fusions.pop(self.time)

        self.fusions.append(Fusion(node, fusion_node, fusion_type))

    def delay_then_fuse(self, delay: int):
        """Delays the incoming photon, which leaves the delay loop ``delay``
        photons later to be fused by :meth:`fuse`"""
        node = self.current_node()
        self.time += 1

        delay_until = self.time + delay

        if delay_until in self.delayed_fusions:
            raise ValidationError(
                f"can't fuse node {node} at time {delay_until} as"
                + f" node {self.delayed_fusions[delay_until]} will be fused"
            )

        self.delayed_fusions[delay_until] = node

    def delay_then_measure(self, delay: int, m: Measurement):
        """Delays the photon then measures it"""
        node = self.current_node()
        self.time += 1

        self.__record_measurement(self.time + delay, node, m)

    def next_node(self, node_id: int):
        """Progresses to the next node.

        Sets the id of the next node. This is just used for bookkeeping and
        helps us convert the instructions back into a fusion network."""

        self.path.append(node_id)

    def fusion_network(self) -> FusionNetwork:
        """Outputs the Fusion pattern implemented by the operations"""

        if self.delayed_fusions:
            pending = ", ".join(
                f"node {node} at time {time}"
                for time, node in sorted(self.delayed_fusions.items()))
            raise ValidationError(
                f"no photon exits the delay loop to fuse {pending}"
            )

        measurements: list[tuple[int, Measurement]] = []
        chronological_order = sorted(self.measurements.keys())

        for t in chronological_order:
            for m in self.measurements[t]:
                measurements.append(m)

        measurement_dict = {meas[0]: meas[1] for meas in measurements}
        return FusionNetwork(self.path, measurement_dict, self.fusions)


def decompile_to_fusion_network(
    instructions: list[Instruction],
) -> FusionNetwork:
    """Converts the instructions back into a fusion network

    Example
    -------
    >>> from discopy.photonic.compiler.mbqc import FusionNetwork, Measurement
    >>> from .semm import fn_to_semm
    >>> from discopy.photonic.compiler.semm_decompiler import (
    ...     decompile_to_fusion_network)
    >>> m = {i: Measurement(0.5 * i, "XY") for i in range(3)}
    >>> fn = FusionNetwork([0, 1, 2], m, [Fusion(0, 2, "X")])
    >>>
    >>> # We impose any partial order on the nodes for demonstrative purposes
    >>> def order(n: int) -> list[int]:
    ...     return list(range(n, 3))
    >>>
    >>> ins = fn_to_semm(fn, order)
    >>> fn_decompiled = decompile_to_fusion_network(ins)
    >>> assert fn == fn_decompiled
    """
    machine = SemmDecompiler()

    for ins in instructions:
        if isinstance(ins, FusionOp):
            if ins.delay == 0:
                machine.fuse(ins.fusion_type)
            else:
                machine.delay_then_fuse(ins.delay)
        elif isinstance(ins, MeasureOp):
            if ins.delay == 0:
                machine.measure(ins.measurement)
            else:
                machine.delay_then_measure(ins.delay, ins.measurement)
        elif isinstance(ins, NextNodeOp):
            machine.next_node(ins.node_id)

    return machine.fusion_network()
