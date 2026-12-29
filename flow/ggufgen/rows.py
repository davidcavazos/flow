"""Derive the row count of each shared-input SPLIT landing.

The converter cats the source weights along rows. Their shapes are config-dependent, so one
synthetic checkpoint is not enough: perturb the converter-read integer hparams, rebuild the
weightless inventory on the meta device, and fit a small multilinear expression. A landing is
emitted only when every observation matches exactly; otherwise its curated fallback remains.
"""

import copy
import itertools
import math
from fractions import Fraction

try:
    from . import ast_pass
except ImportError:
    import ast_pass


def _section(config):
    return config.get("text_config", config)


def _value(config, key):
    return _section(config).get(key, config.get(key))


def _perturbed_value(value):
    return value * 2 if value else 1


def _perturbed(config, keys):
    out = copy.deepcopy(config)
    section = _section(out)
    for key in keys:
        value = _value(config, key)
        if not isinstance(value, int) or isinstance(value, bool):
            continue
        value = _perturbed_value(value)
        for target in (out, section):
            if key in target:
                target[key] = value
    return out


def _original_names(events):
    originals = {}
    for event in events:
        if event["kind"] != "filter" or not event.get("kept"):
            continue
        mapped = event.get("mapped")
        if mapped != event["name"]:
            originals.setdefault(mapped, event["name"])
    return originals


def _suffix(name):
    return "." + name.split(".", 2)[2] if name.startswith("blk.") else name


def _targets(events, inventory, merges, tensor_names):
    """Map each buffered merge part to its landing suffix and original HF tensor name."""
    originals = _original_names(events)
    tensors = inventory["tensors"]
    parts = {merged: names for merged, names, _ in merges}
    targets = {}
    seen = set()
    for event in events:
        if event["kind"] != "buffer":
            continue
        merged, idx, bid = event["merged"], event["idx"], event["bid"]
        if (merged, idx) in seen or bid is None or merged not in parts \
                or not 0 <= idx < len(parts[merged]):
            continue
        seen.add((merged, idx))
        part = parts[merged][idx]
        template = tensor_names.get(part)
        if not template:
            continue
        wire = template.format(bid=bid) + ".weight"
        mapped = event["name"]
        original = originals.get(mapped, mapped)
        source_shape = tensors.get(original, {}).get("shape")
        buffer_shape = event.get("shape")
        if source_shape and (not buffer_shape or buffer_shape[0] == source_shape[0]):
            targets[_suffix(wire)] = original
    return targets


def _expr_vars(expr):
    if not isinstance(expr, tuple) or not expr:
        return
    if expr[0] == "var":
        yield expr[1]
    elif expr[0] == "bin":
        yield from _expr_vars(expr[2])
        yield from _expr_vars(expr[3])
    elif expr[0] == "listcomp":
        yield expr[2]


def _candidate_keys(events, config):
    section = _section(config)
    keys = set()
    index = ast_pass.index_add_x(set(config) | set(section))
    for event in events:
        if event["kind"] != "writer":
            continue
        hit = ast_pass.lookup(index, event["location"])
        if not hit:
            continue
        keys.update(hit.get("hparams") or [])
        keys.update(_expr_vars(hit.get("expr")))
    return sorted(key for key in keys
                  if isinstance(section.get(key, config.get(key)), int)
                  and not isinstance(section.get(key, config.get(key)), bool))


def _row(inventory, name):
    try:
        return inventory["tensors"][name]["shape"][0]
    except (KeyError, IndexError, TypeError):
        return None


def _solve(matrix, values):
    """Exact Gaussian elimination; the observations are a square multilinear system."""
    n = len(values)
    a = [[Fraction(x) for x in row] + [Fraction(values[i])] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if a[r][col]), None)
        if pivot is None:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col]
        a[col] = [x / scale for x in a[col]]
        for r in range(n):
            if r == col:
                continue
            scale = a[r][col]
            if scale:
                a[r] = [x - scale * y for x, y in zip(a[r], a[col])]
    return [a[i][-1] for i in range(n)]


def _expression(monomials, coefficients):
    terms = [(m, c) for m, c in zip(monomials, coefficients) if c]
    if not terms or len(terms) > 4 or any(len(m) > 2 for m, _ in terms):
        return None
    if any(c.denominator != 1 for _, c in terms):
        return None
    out = []
    for monomial, coefficient in terms:
        coefficient = int(coefficient)
        atoms = [f'c["{key}"]' for key in monomial]
        if not atoms:
            out.append(str(coefficient))
        elif coefficient == 1:
            out.append(" * ".join(atoms))
        else:
            out.append(f"({coefficient} * " + " * ".join(atoms) + ")")
    return " + ".join(out)


def derive_split_rows(events, config, inventory, merges, tensor_names, inventory_builder,
                      available_keys=None):
    """Return ``{landing suffix: config expression}`` for cleanly fitted row counts.

    ``inventory_builder(config)`` returns the same inventory shape as ``synth._inventory``. The
    callback keeps this module independent of the synthetic-checkpoint machinery and makes the
    fitting logic testable with a tiny fake inventory.
    """
    targets = _targets(events, inventory, merges, tensor_names)
    if not targets:
        return {}
    candidates = _candidate_keys(events, config)
    cache = {(): inventory}

    def get_inventory(keys):
        if keys not in cache:
            try:
                cache[keys] = inventory_builder(_perturbed(config, keys))
            except Exception:
                cache[keys] = None
        return cache[keys]

    base = {suffix: _row(inventory, name) for suffix, name in targets.items()}
    if any(value is None for value in base.values()):
        return {}
    singles = {key: get_inventory((key,)) for key in candidates}
    if any(value is None for value in singles.values()):
        return {}  # an incomplete probe is not evidence for a formula

    out = {}
    for suffix, name in targets.items():
        affected = [key for key in candidates
                    if _row(singles[key], name) not in (None, base[suffix])]
        if not affected or len(affected) > 4:
            continue
        observations = [((), base[suffix])]
        complete = True
        for size in range(1, len(affected) + 1):
            for subset in itertools.combinations(affected, size):
                inv = singles[subset[0]] if size == 1 else get_inventory(subset)
                value = _row(inv, name) if inv is not None else None
                if value is None:
                    complete = False
                    break
                observations.append((subset, value))
            if not complete:
                break
        if not complete:
            continue
        monomials = [tuple(c) for size in range(len(affected) + 1)
                     for c in itertools.combinations(affected, size)]
        matrix = []
        for subset, _ in observations:
            values = {key: _perturbed_value(_value(config, key)) if key in subset
                      else _value(config, key) for key in affected}
            matrix.append([math.prod(values[key] for key in monomial)
                           for monomial in monomials])
        coefficients = _solve(matrix, [value for _, value in observations])
        if coefficients is not None:
            expr = _expression(monomials, coefficients)
            if expr and (available_keys is None or set(affected) <= available_keys):
                out[suffix] = expr
    return out
