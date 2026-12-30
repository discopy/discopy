"""Plan a search of the law × category matrix in worker-seconds."""

from collections import defaultdict
from hashlib import sha256
from itertools import cycle
from random import Random

from proptest.report import CHECKED, DEFERRED, SKIPPED, XFAILED


def stream(root, node):
    return int.from_bytes(sha256(f"{root}\0{node}".encode()).digest()[:16])


def rounds(nodes, axis, rng):
    """Deal one random member of each group before a second of any."""
    groups = defaultdict(list)
    for node in nodes:
        groups[axis(node)].append(node)
    for group in groups.values():
        rng.shuffle(group)
    active = list(groups.values())
    while active:
        rng.shuffle(active)
        for group in active:
            yield group.pop()
        active = [group for group in active if group]


def sample(nodes, changed, history, rng):
    """Interleave independent permutations. Never weight by inverse cost."""
    uniform = sorted(nodes)
    rng.shuffle(uniform)
    previous = history.get("inventory", {})
    seen = history.get("seen", {})

    def priority(node):
        return (bool(previous) and previous.get(node) != DEFERRED,
                node in changed, -seen.get(node, 0))

    def pair(node):
        return node.split("[", 1)[1][:-1].rsplit(".", 1)

    lanes = [rounds(sorted(nodes), lambda n: pair(n)[1], rng),
             rounds(sorted(nodes), lambda n: pair(n)[0], rng),
             iter(sorted(uniform, key=priority, reverse=True)),
             iter(sorted(uniform, key=lambda n: seen.get(n, 0))),
             iter(uniform)]
    remaining = set(nodes)
    for lane in cycle(lanes):
        if not remaining:
            break
        node = next(n for n in lane if n in remaining)
        remaining.remove(node)
        yield node


COLD = {None: .2, "replay": .1, XFAILED: 2.5, DEFERRED: 1.7}
""" Costs per twenty examples with no history, measured on main: an off-matrix
test, the replay of a saved counterexample, the search of a declared failure
with nothing to replay, and a live cell. """

BROKEN_SHARE = .2
""" The share of what the mandatory cells leave that searches laws declared
broken and saved nothing, so that a fixed one is noticed in a few runs. """


def kind(node, inventory, failures):
    return "replay" if failures.get(node) else inventory[node]


def costs(inventory, failures, history):
    """Known costs, else the mean of their kind in history, else cold."""
    known = history.get("costs", {})
    previous = history.get("inventory", {})
    totals = defaultdict(list)
    for node, value in sorted(known.items()):
        if node in previous:
            totals[kind(node, previous, failures)].append(value)
    means = {k: sum(v) / len(v) for k, v in totals.items()}
    return {n: max(.01, known.get(n, means.get(
        kind(n, inventory, failures), COLD[kind(n, inventory, failures)])))
        for n, status in inventory.items() if status != SKIPPED}


def plan(root, inventory, changed, history, seconds, workers):
    """Inventory maps node ids to static outcomes, or None off matrix."""
    examples = 50 if seconds >= 3600 else 20
    saved = history.get("failures", {})
    dropped = sorted(n for n in saved if inventory.get(n, SKIPPED) == SKIPPED)
    for node in dropped:
        print(f"::warning::Dropped the saved counterexamples of {node}, "
              "which is skipped or gone")
    failures = {n: v for n, v in saved.items() if n not in dropped}
    if DEFERRED not in inventory.values():
        raise ValueError("No live cells: check collection and profile")
    mandatory = {n for n, status in inventory.items()
                 if status is None or n in failures}
    broken = {n for n, status in inventory.items()
              if status == XFAILED and n not in mandatory}
    candidates = {n for n, status in inventory.items()
                  if status == DEFERRED and n not in mandatory}
    cost = costs(inventory, failures, history)

    # Leave room for setup, collection, worker imbalance and shrinking.
    budget = (seconds - 45) * workers * .85
    spent = sum(cost[n] for n in sorted(mandatory))
    if spent > budget:
        print("::warning::Mandatory checks exceed the search budget")
    draws = dict.fromkeys(mandatory, 20)
    # A slow cell gets a shorter search, not a permanent veto on entry.
    allowance = max(0, budget - spent) / 5
    rng = Random(root)

    def fill(nodes, limit):
        nonlocal spent
        for node in sample(nodes, changed, history, rng):
            count = min(examples, max(1, int(20 * allowance / cost[node])))
            charge = cost[node] * count / 20
            if spent + charge <= limit:
                draws[node] = count
                spent += charge

    fill(broken, spent + max(0, budget - spent) * BROKEN_SHARE)
    fill(candidates, budget)
    sampled = len(draws) - len(mandatory)
    if not sampled:
        print("WARNING: mandatory checks exhaust the search budget")
    print(f"{len(mandatory)} mandatory, {sampled} sampled, "
          f"{spent:.1f} of {budget:.1f} worker-seconds")
    previous = history.get("inventory", {})
    removed = sorted(n for n, status in previous.items()
                     if status and n not in inventory)
    stopped = sorted(n for n, status in inventory.items()
                     if status in (SKIPPED, XFAILED)
                     and previous.get(n) == DEFERRED)
    return dict(root=root, inventory=inventory, failures=failures,
                dropped=dropped, removed=removed, stopped=stopped,
                seen=sorted(history.get("seen", {})),
                estimated=round(spent, 3), budget=budget,
                seeds={n: stream(root, n) for n in sorted(draws)},
                examples=draws)


def coverage(frozen, outcomes):
    """Passing live cells now and over the window, against today's matrix."""
    live = {n for n, status in frozen["inventory"].items()
            if status == DEFERRED}
    passed = {n for n in live if outcomes.get(n) in CHECKED}
    return dict(live=len(live), checked=len(passed),
                rolling=len(passed | (live & set(frozen["seen"]))),
                deferred=len(live - frozen["seeds"].keys()),
                removed=len(frozen["removed"]), stopped=len(frozen["stopped"]))


def history_of(runs):
    """Oldest first. Only completed green runs pay off coverage debt."""
    costs, seen, failures, inventory = {}, {}, {}, {}
    for index, (success, run) in enumerate(runs, 1):
        for node, blobs in run["failures"].items():
            failures[node] = sorted(set(failures.get(node, [])) | set(blobs))
        # A blob that no longer decodes leaves the history for good.
        for node, blobs in run.get("retired", {}).items():
            if left := sorted(set(failures.pop(node, [])) - set(blobs)):
                failures[node] = left
        if not success:
            continue
        inventory = run["inventory"]
        costs.update(run["costs"])
        for node, outcome in run["outcomes"].items():
            if outcome in CHECKED and inventory[node] is not None:
                seen[node] = index
    return dict(inventory=inventory, costs=costs, seen=seen, failures=failures)
