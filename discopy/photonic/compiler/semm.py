"""Functions for compiling a fusion network into instructions executable on a
single emitter multiple measure (SEMM) machine

.. autosummary::
    :template: function.rst
    :nosignatures:
    :toctree:

    compile_to_semm
    decompile_from_semm

"""

from copy import deepcopy

import networkx as nx

from discopy.photonic.compiler.mbqc import (
    Fusion,
    FusionNetwork,
    Measurement,
    OpenGraph,
    PartialOrder,
    add_fusion_order,
    fn_to_open_graph,
    get_fused_neighbours
)
from discopy.photonic.compiler.path_cover import find_min_path_cover
from discopy.photonic.compiler.patterns import (
    FusionOp,
    Instruction,
    MeasureOp,
    NextNodeOp
)
from discopy.photonic.compiler.semm_decompiler import (
    decompile_to_fusion_network)


def compile_to_semm(
    g: OpenGraph,
) -> list[Instruction]:
    """Compiles a graph to a single emitter many measurement device

    Example
    -------
    >>> import networkx as nx
    >>> g = nx.Graph([(0, 1), (1, 2)])
    >>> from discopy.photonic.compiler.mbqc import (
    ...     OpenGraph, Measurement, FusionNetwork)
    >>>
    >>> meas = {i: Measurement(i, "XY") for i in range(2)}
    >>> inputs = [0]
    >>> outputs = [2]
    >>>
    >>> og = OpenGraph(g, meas, inputs, outputs)
    >>> from discopy.photonic.compiler.semm import compile_to_semm
    >>> from discopy.photonic.compiler.patterns import (
    ...    FusionOp,
    ...    MeasureOp,
    ...    NextNodeOp,
    ...    Instruction,
    ... )
    >>> instructions = compile_to_semm(og)
    >>> assert instructions == [
    ...     NextNodeOp(node_id=0),
    ...     MeasureOp(delay=0, measurement=meas[0]),
    ...     NextNodeOp(node_id=1),
    ...     MeasureOp(delay=0, measurement=meas[1]),
    ...     NextNodeOp(node_id=2),
    ... ]
    >>> assert decompile_from_semm(instructions, inputs, outputs).isclose(og)
    """
    sfn = compile_to_fusion_network(g)
    gflow = g.find_gflow()
    if gflow is None:
        raise ValueError("Graph does not have gflow")

    # The breaks that join the paths of the cover into one resource state are
    # no nodes of the graph, so the gflow orders nothing about them: each is
    # measured out to cut the state, with no node of the graph in its past.
    gflow_order = gflow.partial_order()
    breaks = set(sfn.path) - set(gflow.layers)

    def order(node: int) -> list[int]:
        return [node] if node in breaks else gflow_order(node)

    # Add the fusion ordering (induced by the corrections needing to be
    # performed from the fusions) to the partial order induced by gflow
    order_with_fusions = add_fusion_order(sfn.fusions, order)

    ins = fn_to_semm(sfn, order_with_fusions)
    return ins


def decompile_from_semm(
    ins: list[Instruction],
    inputs: set[int],
    outputs: set[int],
) -> OpenGraph:
    """Decompiles from instructions on an SEMM device back into an open
    graph

    Example
    -------
    >>> from discopy.photonic.compiler.mbqc import (
    ...     OpenGraph, Measurement, FusionNetwork)
    >>> from discopy.photonic.compiler.semm import decompile_from_semm
    >>> from discopy.photonic.compiler.patterns import (
    ...    FusionOp,
    ...    MeasureOp,
    ...    NextNodeOp,
    ...    Instruction,
    ... )
    >>> meas = {i: Measurement(0.5*i, "XY") for i in range(2)}
    >>> ins = [
    ...     NextNodeOp(node_id=0),
    ...     MeasureOp(delay=0, measurement=meas[0]),
    ...     NextNodeOp(node_id=1),
    ...     MeasureOp(delay=0, measurement=meas[1]),
    ...     NextNodeOp(node_id=2),
    ... ]
    >>>
    >>> import networkx as nx
    >>> g = nx.Graph([(0, 1), (1, 2)])
    >>>
    >>> inputs = {0}
    >>> outputs = {2}
    >>>
    >>> og = OpenGraph(g, meas, inputs, outputs)
    >>> assert decompile_from_semm(ins, inputs, outputs).isclose(og)
    """
    sfn = decompile_to_fusion_network(ins)
    g = fn_to_open_graph(sfn, inputs, outputs)
    return g


def fn_to_semm(fn: FusionNetwork, order: PartialOrder) -> list[Instruction]:
    """Compiles the fusion network into a series of instructions that can be
    executed on a single emitter/multi measurement machine.

    Assumes any additional correction induces by the fusions have already been
    incorporated into the given partial order.
    """

    c = get_creation_times(fn)
    m = get_measurement_times(fn, order, c)
    f = _get_fusion_photons(fn)

    ins: list[Instruction] = []

    photon = 0
    for v in fn.path:
        ins.append(NextNodeOp(v))

        # One photon for each fusion of the node, in the order of `fusions`
        for fusion in fn.fusions:
            if not fusion.contains(v):
                continue
            photon += 1
            pair = f[photon]

            delay = max(0, pair - photon)
            ins.append(FusionOp(delay, fusion.fusion_type))

        # Node "v" is an output, and therefore isn't measured
        if v not in fn.measurements:
            continue

        # Calculate measurement delay
        photon += 1
        measurement = fn.measurements[v]
        delay = max(0, m[v] - c[v])
        ins.append(MeasureOp(delay, measurement))

    return ins


# Convert the fusions between nodes into fusions beteen specific photons
# There are more optimisations I could perform here to reduce the delay, but
# for now we will choose an arbitrary order for simplicity
#
# If photon 1 fuses with photon 5, then there will be two entries in the
# returned dictionary. 1: 5, and 5: 1
#
# The photons are numbered by the same walk over the path as `fn_to_semm`,
# rather than computed from the creation times: the machine emits one photon
# per fusion of a node and then one to measure it, which an output has not.
def _get_fusion_photons(fn: FusionNetwork) -> dict[int, int]:
    photon = 0
    photons: dict[tuple[int, int], list[int]] = {}

    for node in fn.path:
        for nbr in get_fused_neighbours(fn.fusions, node):
            photon += 1
            photons.setdefault((node, nbr), []).append(photon)
        photon += node in fn.measurements

    # Two nodes may be fused more than once, so the photons of a pair are
    # paired up by occurrence: both sides list them in the order of `fusions`.
    return {one: other
            for (node, nbr), ones in photons.items()
            for one, other in zip(ones, photons[nbr, node])}


# Returns the number of fusion edges a node has
def _num_fusions(fusions: list[Fusion], node: int) -> int:
    return sum(fusion.contains(node) for fusion in fusions)


def get_creation_times(fn: FusionNetwork) -> dict[int, int]:
    """Returns the creation time of the measurement photon of every node,
    keyed by node ID: the path of a fusion network is a list of node IDs in
    the order the resource state emits them, which is not the order of the
    IDs themselves as soon as its paths are joined."""
    acc = 0
    c = {}
    for node in fn.path:
        # One photon for each fusion, and one measurement photon, which an
        # output has not: it is not measured, so the machine emits nothing
        # for it and the next node's photons come straight after.
        acc += _num_fusions(fn.fusions, node)\
            + (node in fn.measurements)
        c[node] = acc

    return c


def get_measurement_times(
    fn: FusionNetwork, order: PartialOrder, c: dict[int, int]
) -> dict[int, int]:
    """Returns the time the measurement photon of a given node can be
    measured, keyed by node ID as :func:`get_creation_times` is"""

    m: dict[int, int] = {}

    # Recursively evaluate all the measurement times
    def get_measurement(node: int) -> int:
        if node in m:
            return m[node]

        past = order(node)
        # Don't want to recurse forever
        past.remove(node)

        if len(past) == 0:
            m[node] = c[node]
            return m[node]

        latest_past_measurement = 0
        if len(past) != 0:
            latest_past_measurement = max(get_measurement(u) for u in past) + 1

        m[node] = max(c[node], latest_past_measurement)
        return m[node]

    for v in fn.path:
        get_measurement(v)

    return m


def compile_to_fusion_network(og: OpenGraph) -> FusionNetwork:
    """Compiles an open graph into a fusion network for FBQC with LRS"""

    pc = find_min_path_cover(og.inside)
    path, new_vertices = _join_paths(pc)

    fusions = _calculate_x_fusions(og.inside, pc)

    meas = deepcopy(og.measurements)

    # Add in all the breaks in the linear resource state: measuring a photon
    # in Z cuts it out of the state, with the two edges of the path.
    for i in new_vertices:
        meas[i] = Measurement(0, "XZ")

    return FusionNetwork(path, meas, fusions)


# Calculates the X fusions required to implement the graph given the path cover
def _calculate_x_fusions(g: nx.Graph, paths: list[list[int]]) -> list[Fusion]:
    path_cover_edges: set[tuple[int, int]] = set()

    for path in paths:
        edges = _path_to_edges(path)
        path_cover_edges = path_cover_edges.union(edges)

    graph_edges = g.edges()

    # The edges are all bidirectional so lets keep them in sorted order
    # so they correct remove the edges in the line before
    graph_edges_sorted = {_sorted_tuple(a, b) for a, b in graph_edges}
    path_cover_edges_sorted = {
        _sorted_tuple(a, b) for a, b in path_cover_edges
    }

    remaining_edges = list(graph_edges_sorted - path_cover_edges_sorted)

    fusions = [Fusion(e[0], e[1], "X") for e in remaining_edges]
    return fusions


# Returns a tuple sorted in ascending order
def _sorted_tuple(a: int, b: int) -> tuple[int, int]:
    return (min(a, b), max(a, b))


# Converts a path [1, 4, 6, 3] to a list of the individual edges [1, 4], [4,
# 6], [6, 3]
def _path_to_edges(path: list[int]) -> list[tuple[int, int]]:
    return [(path[i], path[i + 1]) for i in range(len(path) - 1)]


# Joins paths together with an additional vertex.
# Returns the fully joined path along with a list containing the IDs of the
# newly added vertices.
# For example: if we were given [[0, 1], [2, 3]], it would use a new node 4 to
# join the two paths and return [[0, 1, 4, 2, 3], [4]]
def _join_paths(paths: list[list[int]]) -> tuple[list[int], list[int]]:
    total_path = paths[0]
    next_vertex = max(max(p) for p in paths) + 1
    new_vertices = []

    for p in paths[1:]:
        total_path.append(next_vertex)
        total_path.extend(p)
        new_vertices.append(next_vertex)
        next_vertex += 1

    return (total_path, new_vertices)
