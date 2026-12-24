# -*- coding: utf-8 -*-

"""
discopy error messages.
"""

TYPE_ERROR = "Expected {}, got {} instead."
NOT_COMPOSABLE = "{} does not compose with {}: {} != {}."
NOT_PARALLEL = "Expected parallel arrows, got {} and {} instead."
NOT_AN_IMAGE = (
    "The image of {} goes from {} to {}, expected from {} to {}.")
WHISKER_BY_HIGHER = (
    "Cannot whisker {} by {}, a cell of higher dimension: whisker the "
    "higher cell instead, e.g. with @.")
ONLY_REVERSED = "A {} is not sliced, only reversed with [::-1]."
NOT_GLOBULAR = "Expected a globular box, got boundaries {} -> {} and {} -> {}."
NOT_A_SQUARE = "Expected the boundary of a square, got {} -> {}."
NOT_HORIZONTAL = "Expected horizontal wires only, got {}."
NOT_ONE_DIAGONAL = (
    "Expected horizontal wires along the {} diagonal, got {} -> {}.")
NOT_A_STAIRCASE = (
    "Expected a staircase of vertical and horizontal wires along one "
    "diagonal, got {}.")
NOT_A_DOUBLE_WIRE = "Expected a {}, got {!r}."

NOT_ON_DOUBLE_DRAWINGS = "A double drawing takes no {} yet."
NOT_ATOMIC = "Expected {} of length 1, got length {} instead."
NOT_CONNECTED = "{} is not boundary-connected."
NOT_TRACEABLE = "Cannot trace {} with {}."
NO_FIXED_POINT = (
    "No fixed point from {}: the iterates cycle every {} steps.")
NOT_REFLEXIVE = (
    "No fixed point from {}: the iterate {!r} is not equal to itself.")
NO_OUTPUT = "No output from {}: the loop feeds {} back forever."
SEEDED_TRACE = (
    "A trace of Python functions iterates from the default values of its "
    "memory, so its fixed point depends on where it starts and may not "
    "exist: a morphism does not slide around it, tracing a tensor one "
    "factor at a time restarts the inner iteration, and iterates that cycle "
    "raise Divergence, see rel-int/discopy-next#1001.")
NOT_UNCURRIABLE = "Cannot uncurry {} of the {} objects in the exponent of {}."
NEGATIVE_STEPS = "Expected a non-negative number of steps, got {} instead."
UNEQUAL_BOUNDARIES = "Expected boundaries of equal length, got {} and {}."
PLANAR_YANKING = "A planar traced category has no braid to yank."
FREE_YANKING = (
    "A free trace is a bubble and a free twist a box: the free balanced "
    "diagrams are not quotiented by the yanking axiom.")
FREE_TWIST = (
    "A free twist is a box: the free balanced diagrams are not quotiented "
    "by the naturality of the twist.")
FREE_CURL = (
    "A free cup or cap has no twist count yet: the free ribbon diagrams do "
    "not identify a braid closed by a cup or a cap with the cup or the cap "
    "and a twist, see rel-int/discopy-next#1133.")
NOT_FEEDBACK = (
    "Cannot loop {} around {}, expected {} as its domain and codomain.")
STREAM_WAIT = (
    "A morphism slides through the wait of streams only up to extensional "
    "equivalence: f >> wait runs each step of f a step before wait >> f.d.")
STREAM_SLIDING = (
    "A morphism slides along the feedback of streams only up to extensional "
    "equivalence, see discopy.feedback.")
STREAM_HEAD = (
    "A stream whose first step {} writes the memory {} has no head: "
    "{} cannot discard it.")
STREAM_HEAD_MEMORY = (
    "A stream whose first step {} reads the memory {} has no head: no step "
    "before it writes that memory.")
STREAM_HEAD_PARTIAL = (
    "The head of a stream is partial: a stream whose first step reads a "
    "memory has none, nor one that writes a memory its category cannot "
    "discard, see Stream.head.")
NO_DELAY = (
    "A pregroup type has no delay: a pregroup grammar has no time steps, "
    "see rel-int/discopy-next#1053.")
FEEDBACK_FORMS = (
    "Feed back either a number of objects n or a memory dom, cod, mem.")
NOT_SPLITTABLE = "Cannot split {} atoms off {}."
NOT_ADJOINT = "{} and {} are not adjoints."
NOT_EXPONENTIAL = "Expected {} to have an exponential type, got {}."
NOT_MAPPING_OR_CALLABLE = "Expected a Mapping or a Callable, got {!r}."
NOT_RIGID_ADJOINT = "{} is not the left adjoint of {}, maybe you meant to use"\
                    " a pivotal type rather than a rigid one?"
MISSING_TYPES_FOR_EMPTY_SUM = "Empty sum needs a domain and codomain."
NO_SUMS_DRAWN = "A free category draws no sums: its laws of sums add the "\
    "terms they are given, and a sum under a trace has no hypergraph."
NOT_MULTIPLICATIVE = "{} has no {}: that of {} is for the sum."
MISSING_ARGUMENT = "{} needs a {} to be built."
NO_ALGEBRA = "The homs of {} are not algebras of the monad {}."
NOT_ONE_TYPE = "A channel goes from one type to one type, got {} -> {}."
MATRIX_REPEAT_ERROR = "The reflexive transitive closure is only defined for "\
                      "square boolean matrices."
MATRIX_RESOLVENT_ERROR = "The resolvent is only defined for square matrices "\
                         "over a field, i.e. float or complex: a Matrix[int] "\
                         "can be cast to float first."
MATRIX_SINGULAR = "id - D is singular: the trace over a field is partial."
MATRIX_ORDER_ERROR = "Matrices over {} have no pointwise order."
BOX_IS_MIXED = "Pure boxes can have only digits or only qudits as dom and cod."
LAYERS_MUST_HAVE_A_BOX = "Layers must have at least one box."
LAYERS_SHARED_LOCATIONS = (
    "Boxes in the same layer must have disjoint locations, "
    "got shared locations: {}.")
NOT_MERGEABLE = "Layers {} and {} cannot be merged."
LAYERS_DO_NOT_MONOID = (
    "A layer tensors as a monoid but does not compose: compose diagrams.")
LAYERS_DO_NOT_COMPOSE = "Compose diagrams, not layers: {}."
INTERCHANGER_ERROR = "Boxes {} and {} do not commute."
LOCATIONS_NOT_A_STRING = "The locations of a box are a set of names, "\
                         "not the string {!r}: write {{{!r}}}."
SYMMETRIC_INTERCHANGE = (
    "From symmetric categories on, interchanging and the naturality of "
    "the swap hold only for boxes with disjoint locations, so the "
    "strategies draw no box with locations yet.")
NO_BRAID_TO_SLIDE = "Box {} at layer {} has no braid to slide through."
NO_PERMUTATION_TO_SLIDE = (
    "Box {} has no permutation {} to slide through at wire {}.")
NOT_FUSING = (
    "Spiders {} and {} do not fuse at wire {}: they need one type, no "
    "phase and a wire between them.")
NOT_CROSSING = "{} has no legs {} and {} to cross, or it has a phase."
NOT_AN_ACTIVE_PAIR = "Agent {} at layer {} is in no active pair."
NO_INTERACTION = "Agents {} and {} do not interact."
RULE_RAISED = "The rule of {} and {} raised: {}"
NOT_A_SNAKE = "Layers {} and {} are not a snake."
NO_END = "The wire from box {} at layer {} ends on the boundary."
CLOSED_LOOP = "The wire from box {} at layer {} is a closed loop."
NOT_TAUT = "The wire from box {} at layer {} cannot be pulled taut."
NOT_CONVEX = "Boxes {} and {} cannot pass each other."
NOT_A_TWIST = "Layers {} and {} are not a swap and its cup or cap."
NOT_A_BRAID_PAIR = "Layers {} and {} are not a braid and its inverse."
NOT_ONE_MOVE = "{} and {} are not one move apart."
NOT_ONE_BOX = "Layers {} and {} of {} do not have one box each."
NOT_ONE_BOX_EACH = "{} does not have one box in each layer."
NOT_BOXES = "Expected some indices of boxes of {}, got {}."
NOT_EXACT = (
    "{} and {} substitute no box but differ as hypergraphs: not an "
    "exact move.")
NOT_A_LAMBDA_TERM = (
    "Expected a variable, a constant, an application or an abstraction, "
    "got {} instead.")
NOT_ABSTRACT = (
    "Expected the net of a term under the abstract algorithm, "
    "got {} at {}.")
NO_HEAD_VARIABLE = "No head variable under {} abstractions."
NOT_ONE_BOX_IN = "Layer {} of the context of {} does not have one box."
IN_A_HOLE = "Layer {} of {} is in a hole."
NOT_ONE_STEP = "{} does not have one step."
CONTEXT_IS_A_REWRITE = "The context of {} is a rewrite, not a diagram."
NOT_EASING = 'easing must be "rewrite", "steady" or "move", not {!r}.'
NOT_TWEEN = "tween must be a positive integer, not {}."
NOT_CAPTIONS = "Expected {} captions, or one more, got {}."
TRACED_TIME_STEP = "A traced box has no time step, its delay is the identity."
NOT_INTERCHANGED = "{} and {} are not equal up to interchange."
WRONG_PERMUTATION = "Expected a permutation of length {}, got {}."
NOT_A_PERMUTATION = "Expected a permutation of range({}), got {}."
NOT_A_SWAP = "Expected the swap [1, 0], got {}."
NOT_A_MATCHING = "Expected a perfect matching of {} + {} points, got {}."
NOT_PLUMBING = "Expected crossings, cups, caps and twists, got {}."
NOT_PLANAR = "Expected a matching with no crossing, got {}."
NOT_A_CROSSING = "Expected a crossing of {} wires, got {}."
WRONG_FUNCTION = "Expected a function of length {}, got {}."
NOT_A_FUNCTION = "Expected a function to range({}), got {}."
ZERO_DISTANCE_CONTROLLED = "Zero-distance controlled gates are ill-defined."
REAL_SQRT_IS_SELF_ADJOINT = "The dagger of a real square root is itself."
WRONG_DOM = "Expected inside.dom == {}, got {} instead."
WRONG_COD = "Expected inside.cod == {}, got {} instead."
NOT_FROBENIUS = \
    "{} has no spiders, cups or caps to downgrade this hypergraph."
NOT_RIGID = "{} has no cups or caps for the wiring of this map."
NOT_TRACED = "{} has no traces for the cycles of this map."
DRAWING_DAGGER_LAYOUT = (
    "A drawing is compared on the nose, positions included: composition "
    "aligns wires from the top down and a tensor puts its left boxes first, "
    "so the reflection of a composite or a tensor can be laid out with "
    "other positions or box indices.")
DRAWING_PLUMBING = (
    "A drawing is compared on the nose: a permutation is drawn as one box, "
    "so a composite of two is not the one they compose to, nor a swap then "
    "its inverse the identity, and a box slid through a swap is drawn "
    "elsewhere.")
ONLY_SWAP_INVERSE = "Only a swap has an inverse: a function has no dagger."
NO_PLANAR_NORMAL_FORM = (
    "The law belongs to the category, but equality compares the layers of "
    "the two sides one by one, and they differ: a hypergraph is faithful "
    "only from symmetric categories on, and there is no normal form for "
    "this doctrine yet.")
NOT_BOUNDARY_CONNECTED = (
    "A rigid law is compared on the nose: its sides have a normal form only "
    "when they are boundary-connected, which they need not be.")
COLOURED_QUOTIENT = (
    "{} is coloured: a hypergraph or a map is symmetric, and a swap is "
    "ill-typed across 0-cells, so it would lose its colours.")
COLOURED_STAIRCASE = (
    "The regions of a staircase are coloured, which a hypergraph or a map "
    "refuses: it is symmetric, and a swap is ill-typed across 0-cells.")
NO_VALUES = "{} has no sample of values, see testable.values."
NO_DAGGER = "There is no dagger here, so the dagger laws do not apply."
SWAP_INVOLUTION = (
    "The inverse of a swap is the swap the other way, see swapping.")
PAIR_LENGTH = (
    "A pair of types has no single number of atoms for a trace or a curry "
    "to count.")
PAIR_TYPES = "A pair of types is checked as the boundary of its diagrams."
PARA_REPARAM = (
    "A parametric map is equal only up to the reparametrisations that "
    "permute its parameters, which its hypergraph compares in order.")
NO_ROTATION = (
    "There is no rotation of a morphism here, so its laws do not apply.")
PARA_CURRY = "A closed category curries no map with coparameters."
PARA_CURRY_COPAR = (
    "A closed category cannot curry a map with coparameters {}, as its "
    "exponential would swallow them.")
LENS_NATURALITY = (
    "A Markov lens is a unit and associative, and its tensor the composite "
    "of its whiskerings, only up to the naturality of copy and discard, "
    "which a hypergraph does not decide.")
LENS_BRAID_NATURALITY = (
    "A Markov braid copies its input for its put, so a Markov lens is "
    "natural in it only up to the naturality of copy, which a hypergraph "
    "does not decide.")
PRISM_NATURALITY = (
    "A prism is a unit and associative, and its tensor the composite of its "
    "whiskerings, only up to the naturality of merge and noise, which a "
    "hypergraph does not decide.")
PRISM_BRAID_NATURALITY = (
    "A prism braid merges its build with its residual, so a prism is "
    "natural in it only up to the naturality of merge, which a hypergraph "
    "does not decide.")
NO_SWAP = "{} is not symmetric, it has no swaps."
NOT_BALANCED_TRACED = "{} is not a balanced traced category."
NOT_SYMMETRIC_CATEGORY = "{} is not a symmetric category."
NOT_INDEXING = "Expected a functor into cat.Functor, got {} instead."
NO_INDEXING = (
    "A Grothendieck category needs an indexing functor, use Grothendieck(F).")
NO_BRAID = "{} is not braided, it has no braids."
NO_TWIST = "{} is not balanced, it has no twists."
NO_BRAID_GROUP = (
    "A free braid does not slide past a box: the free braided diagrams "
    "compare each run of braids up to the braid group, not up to the "
    "naturality of the braid.")
NO_CUPS = "{} is not rigid, it has no cups or caps."
NO_SUMS = "{} has no sums, it encodes a single diagram."
NO_PHASES = "{} has no phases on its spiders: a phase is an endomorphism "\
    "that slides through every leg of a spider, see is_phase."
NOT_A_MORPHISM = "This wiring is no morphism of {}: {}."
MERGE_IS_A_BOX = (
    "A merge is a box of the hypergraph of a Markov category that is not a "
    "hypergraph category, compared on the nose: a spider for both copy and "
    "merge would prove the Frobenius law.")
HYPERGRAPH_MARKOV_HAS_NO_DAGGER = (
    "A hypergraph of a Markov category that is not a hypergraph category "
    "has no dagger: the dagger of a copy, a spider, is a merge, which it "
    "keeps as a box.")
NOT_INVERTIBLE = "{} has no inverse, it is not sqrt(2) ** n times a phase."
NOT_SYMMETRIC = "{} has no swaps to downgrade this map."
NOT_MARKOV = "{} has no copy or discard."
NOT_COMARKOV = "{} has no merge or noise."
NOT_A_DAGGER = "{} has no dagger: {} is not a dagger category."
NO_SUCH_SPIDER = "The only spiders of {} are its {}."
NOT_ACYCLIC = "{} has a directed cycle, its boxes cannot be ordered."

FREE_CURRY = (
    "A free curry is a bubble, which a hypergraph keeps as a box: nothing "
    "evaluates it.")
FREE_FEEDBACK = (
    "A free feedback is a bubble, which a hypergraph keeps as a box: nothing "
    "slides into it.")
FREE_WAIT = (
    "A free wait is a box: the free feedback diagrams are not quotiented by "
    "its naturality, a box does not slide through it.")
FREE_WAIT_SWAP = (
    "A free wait is a box and a free feedback a bubble: the free symmetric "
    "feedback diagrams are not quotiented by the wait being the feedback of "
    "the swap.")
RIGID_TYPE_HAS_NO_DAGGER = "Rigid types have no dagger, use pivotal instead."
TRACE_HAS_NO_ROTATION = (
    "A trace rotates only in a pivotal category, {} has no rotation.")
NO_TRACE = (
    "{} has no trace, only a delayed feedback: an undelayed trace has no "
    "image there, e.g. no stream, see rel-int/discopy-next#843.")
FEEDBACK_HAS_NO_ROTATION = (
    "Feedback and feedforward have no rotation, only a trace does: the "
    "half-turn of a delayed feedback would feed its memory forward in time.")
MARKOV_IS_AFFINE = (
    "Every box of {} is affine, discarding being natural: {} is not.")
CARTESIAN_IS_DETERMINISTIC = (
    "Every box of cartesian.Diagram is deterministic, copying being natural.")
NO_SYMMETRIC_CLOSED_TERMS = (
    "A symmetric closed type has no terms yet, "
    "see discopy.closed.copydiscard.")

MAP_HAS_NO_ADJOINTS = (
    "A map is compact whatever category hosts it, but a host that is not "
    "rigid has no adjoints or curries for the laws to quantify over.")
MAP_HAS_NO_SPIDERS = (
    "A map has no spiders: it keeps a copy or a merge as a box where a "
    "hypergraph merges its wires.")
STR_SPLITS_LAYERS = (
    "A string tensors the boxes of a layer one after the other, so that a "
    "layer of several boxes, as a hypergraph decodes to, reads back as "
    "several layers, equal to it only up to interchange.")
NO_TYPE_PARAMETER = (
    "{} has no type parameter to subscript, declare one as in class C[name].")
PERMUTATION_NEEDS_DOM = (
    "{} has no default boundary for a permutation of {} wires: give its "
    "types, the doms of permutation or the dom of from_permutation.")
SUBSCRIPTED_SUBCLASS = (
    "{} subclasses a subscripted class, its type parameters are already "
    "taken.")
NOT_PROGRESSIVE = "No line sweeps the map down meeting each box with its "\
    "inputs side by side, past the cut {}."
NOT_DOWNWARD = "{} has cups, caps or loops: its wires do not all go down."
NO_DESIGNATED_DAGGER = (
    "Its braids, cups or spiders are outside its designated dagger "
    "subcategory, of which the unitarity and dagger laws say nothing.")
NAT_HAS_NO_ADJOINTS = (
    "The objects of a cospan of finite sets are numbers, with no adjoints "
    "for the laws and rules of rigid and closed categories to quantify over.")
FREE_SPHERICAL = (
    "A free trace is a bubble: the free diagrams keep the left and the right "
    "trace of an endomorphism apart.")
FREE_SCALAR = "A free scalar is a box: it slides on the map of a diagram, "\
    "not on the nose."
NOT_LEFT_MONOGAMOUS = "{} is not left-monogamous."
NOT_RIGHT_MONOGAMOUS = "{} is not right-monogamous."
NOT_CAUSAL = "{} is not causal."
NOT_BIJECTIVE = "{} is not bijective: a spider has neither zero nor two legs."
NOT_AN_INVOLUTION = \
    "Expected a fixpoint-free involution, got edges {} instead."
NOT_PLUGGABLE = "Cannot plug {} into a map with codomain {}: expected a box "\
                "with one input and two outputs, and a map with one output."
NOT_AN_INDEX = "Expected an index in range({}), got {} instead."
WRONG_NUMBER_OF_WIRES = "Expected {} wires for {}, got {} instead."
WRONG_NUMBER_OF_BOUNDARIES = \
    "Expected one boundary of wires for each of {} boxes, got {} instead."
MISSING_BOXES_AND_OFFSETS = (
    "Decoding needs either boxes and offsets, or the two of them zipped.")
OVERLAPPING_BOXES = (
    "{} at offset {} overlaps the box on its left, which ends at {}.")
CURRY_HAS_NO_DAGGER = "A curry has no dagger."
EVAL_HAS_NO_DAGGER = "An evaluation has no dagger."
COMBINATOR_HAS_NO_DAGGER = (
    "A crossed composition has no dagger: no combinator goes back from its "
    "codomain to its domain (next#720).")
BANG_HAS_NO_DAGGER = (
    "{} has no dagger: !L* has no rule from its codomain back to its domain.")
LAXATOR_ARITY = (
    "A laxator takes two types, or none for the unit, got {}.")
NOT_BANGED = (
    "{} is not banged: only a type !x is copied by contraction and "
    "discarded by weakening.")
NEGATIVE_COPIES = "Expected a number of copies, got {}."
WIRING_OUT_OF_RANGE = "Expected indices of the wires of {}, got {}."
NOT_SHARED = "Expected banged variables to share, got {}."
PHOTONIC_FEEDBACK = (
    "A photonic feedback takes its memory undelayed and no number, so the "
    "wait raises (next#803).")
PHOTONIC_STRING = (
    "The string and repr of a ZW ZBox whose amplitudes are a function, e.g. "
    "ZBox(1, 2), do not read back: no string of a function does (next#812).")
PHOTONIC_HYPERGRAPH_STRING = (
    "The string of a photonic hypergraph is that of its diagram, which reads "
    "back as a diagram, not as the hypergraph (next#812).")
CHANNEL_SUBSCRIPT = (
    "A channel is over a dagger compact category, e.g. Channel[Tensor[float]]"
    ", got {!r} instead.")
CHANNEL_BOUNDARY = "Expected {!r} to go from the double of {} to that of {}."
CHANNEL_NO_SPIDERS = (
    "{} has no classical wires: copying, measuring, encoding and discarding "
    "them are spiders, which {} does not have.")
CQ_TRACE = (
    "A channel is traced over a memory mem, e.g. trace(mem=C(Dim(2))): "
    "a CQ has no length to count n objects of.")
FREE_BANG = (
    "A free bang is a bubble and its structure boxes, which a hypergraph "
    "keeps as boxes: nothing cancels, merges or slides through them.")
NAME_CLASH = "{!r} names two things in the string of {}."
WRONG_SIDE = "Expected left={} for {}, got left={} instead."
NOT_JSON_SERIALISABLE = "Object of type {} is not JSON serialisable."
NO_TREE_CALLABLE = "{} has no tree: its {} is a Python callable, which "\
    "JSON cannot hold."
NO_TREE_DRAWING = "A drawing has no tree: it is the layout of a diagram, "\
    "which to_drawing recomputes."
NO_TREE_PARAMS = "A tensor functor with params or a contractor has no "\
    "tree: they go to the einsum of a backend verbatim, which a file should "\
    "not reach."
NO_DATAFLOW = "{} is no abc.DataflowCategory, whose head, tail and "\
    "followed-by a dataflow functor sends those of its domain to, e.g. "\
    "discopy.stream.Stream."
NO_TREE_STREAM = "A stream has no tree: its later is what a Python callable "\
    "returns or, for a constant stream, itself, which JSON cannot hold."
NO_SUCH_TYPE = "No type named {!r} in builtins or numpy, so the name of the "\
               "class it parameterises cannot be resolved."
NO_SUCH_CLASS = "No class of DisCoPy is named {!r}."

NO_COMMON_BOUNDARY = "A bubble needs a {} given when its args do not "\
    "all share one, they have [{}]."
NOT_REWRITABLE = (
    "{} is not rewritable: double-pushout rewriting is sound over a "
    "hypergraph category, and over a symmetric one for monogamous acyclic "
    "hypergraphs.")
NOT_A_HOLE = "Cannot plug {} into {}: its boundary is not the hole's."
NOT_LEFT_LINEAR = (
    "{} is not left-linear: rewriting in place needs a left side with "
    "boxes and with its boundary wires on distinct spiders.")
NOT_GRAPHLIKE = "{} is not a green or red spider, a Hadamard or a scalar."
NOT_SHARING = (
    "{} is not a diagram with sharing, i.e. a left-monogamous acyclic "
    "hypergraph: a spider has no producer or several, or a box depends on "
    "itself.")
NOT_CARTESIAN = (
    "{} is not cartesian, i.e. deterministic and affine: an effect is "
    "context, which a rewrite keeps, as a section that chooses a producer "
    "for each class would decorrelate a stochastic one.")
NOT_A_BOUNDARY = "{} does not have the types of the spiders {} -> {}."
NOT_A_REGION = (
    "The boxes {} do not compute the spiders {} -> {}: they cannot all fire "
    "in some order from the classes of the domain, or do not reach those of "
    "the codomain.")
NOT_A_PATTERN = (
    "{} is not a pattern, i.e. a cartesian diagram with sharing whose "
    "codomain is produced by its boxes: a variable alone matches anything.")
NOT_A_RULE = (
    "{} = {} is not a rule: its sides are cartesian diagrams of one type, the "
    "left a pattern and the right reading only the inputs the left reads.")

LAYOUT_LENGTH = "A layout of {} coordinates was given, {} expected."
LAYOUT_NOT_FEASIBLE = "This layout does not draw the same diagram."
LAYOUT_NOT_A_BOX = (
    "An open program lays out the drawing of one box, not of a bubble or "
    "a frame.")
LAYOUT_INFEASIBLE = "The open program of this diagram is {}."
LAYOUT_WEIGHTS = "The weights of a layout cannot be negative."
OPTIMISED_DAGGER = (
    "An optimised drawing has no dagger: lay out the dagger of the diagram.")
PLANAR_NOT_PIVOTAL = (
    "A pivotal layout draws boxes, cups and caps, not swaps or spiders.")
SIMULATE_ONE_WIRE = (
    "A box slides through one wire at a time, which crosses each of its "
    "wires by one braid, all over or all under.")
PLANAR_LOOP = "A pivotal layout does not draw closed loops yet."
POLYGON_OPEN = "A polygon layout draws closed diagrams: trace this one."
POLYGON_TREE = (
    "A polygon layout needs all regions but the outside to be cycles of "
    "boxes, glued along wires into a tree.")
POLYGON_OVERLAP = "A polygon layout of this diagram has overlapping wires."
PLANAR_START = (
    "The monoidal layout this pivotal layout starts from is not valid.")
NO_INTERPOLATION = "These drawings are not of diagrams one move apart."
STRETCH_LENGTHS = (
    "Give a scale for each gap between columns and between rows, and for "
    "the width and the height of each box.")
NOT_ONE_OUTPUT = "Expected exactly one output, got {}: a term has one."
NOT_APPLICABLE = "{} of stack {} does not apply to {} of stack {} and type {}."
NOT_OUTERMOST = (
    "Expected a kappa outermost or bound by a let, got {}: below closed, "
    "there is no exponential to type an abstraction anywhere else.")
NOTHING_TO_BIND = (
    "Expected a variable to bind over the stack of {}: a kappa of no "
    "variable has nothing to join it.")
NOT_A_LET = (
    "Expected the kappa of a body with no stack, of the type of {}, got {}.")
NOT_A_BLOCK = "Expected a block of variables next to the stack of {}, got {}."
STATEMENTS_DO_NOT_COMMUTE = (
    "A statement binding several outputs or none stays in a normal form "
    "where it stands, e.g. as an argument, and two of them do not commute: "
    "a diagram reads back as the canonical form instead.")
NO_HIGHEST_LEVEL = "Expected one level above the others, got {}."
MIXED_LEVELS = "Expected a type of {}, got one of {} instead."
NO_LEVEL = "Expected a codomain of {}, got {}, which cannot map {}."
NOT_REQUIRED = "{} requires a codomain of {}, got {}."
NOT_DISTINCT = "Expected distinct variables to bind in {}, got {}."
NOT_FREE = "Expected distinct free variables of {}, got {}."
NOT_FREE_OR_BANGED = (
    "Expected distinct variables to bind in {}, each free in it or banged, "
    "got {}.")
NOT_THE_VARIABLE = "Expected the free variable of {}, with no stack, got {}."
NO_OFFSET = (
    "Expected an offset for the abstraction of no variable in {}, which "
    "has no stack to say where it stands.")
WRONG_OFFSET = "Expected offset {} for the abstraction of {} in {}, got {}."
MIXED_DIRECTIONS = (
    "The args of {} are drawn in different directions, left to right and "
    "top to bottom: a bubble draws them all in one.")
NOT_FED_BACK = "Expected the outputs of {} to be fed back into {}."
NO_TUPLE = (
    "Expected a term, got a tuple: terms are side by side only from feedback "
    "up.")
NOT_FED_FORWARD = (
    "Expected the last inputs of the binder of {} to be the state {} delayed,"
    " and its body to output the state last.")
NOT_FIXED = (
    "Expected the expression of the fixpoint of {} to be of that type, "
    "got {}.")
MATRIX_SHAPE = "Expected {} rows of {} entries, got {} instead."
NEGATIVE_PATHS = "Expected a natural number of paths, got {} instead."
ILL_TYPED_PATH = "There is no path from {} to {}."
OPAQUE_TRACE = (
    "A trace is a box of the paths normal form of a biproduct diagram: "
    "deciding its laws needs the rational series of the paths around its "
    "loop.")
OUT_OF_RANGE = "Expected indices below {}, got {} instead."

CQ_HAS_NO_WIRES = (
    "A CQ type is a classical and a quantum block, not a list of wires: a "
    "channel is traced over a CQ memory alone, and the law or rule splits "
    "a type into wires.")
NAT_HAS_NO_EXP = (
    "{} has no exponential: a Nat is the free monoid on one generator, "
    "take the exponential of the types of a closed level instead.")

NOT_IDEMPOTENT = "{} is not idempotent."
NOT_SELF_ADJOINT = "{} is not its own dagger."
NOT_ABSORBED = "{} is not absorbed by its domain and codomain."
KAROUBI_COUNT = (
    "{} is an idempotent, not a sequence of atoms to slice: only an "
    "identity, i.e. an object of the category, splits into atoms.")
NO_DAGGER_CATEGORY = "{} has no dagger."
NOT_ENDO = "Expected an endomorphism, got {} instead."
NO_MODALITY = (
    "{} is not a connective of a formula: read "
    "to_beta().to_formula() for a modality, to_beta(events=True) for "
    "events, a loop through a temporal.Model.")
