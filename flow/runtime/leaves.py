"""The leaves the loader swaps in: mlx-kquant's, with the file replaced by an arena.

mlx-kquant's own installer keys on mlx-lm's classes and will not recognise mlx-vlm's, so every swap
here keys on the *module path* instead. Built once, at load; nothing here uses numpy, and the ids
cross to the host once per call because the LRU has to see them.

A leaf whose arena is the whole table needs no host at all and is mlx-kquant's again -- that is the
fast path, and it is what a resident model runs on.
"""

import mlx.core as mx
import mlx.nn as nn
import mlx_kquant as kq
from mlx.utils import tree_map_with_path
from mlx_kquant.nn import KQuantEmbedding, KQuantLinear, KQuantSwitchLinear


def _gather(x, slots, weight, scales, bias, codec):
    """mlx-kquant's matmul over wire bytes, one row of the result per row of ``x``. Built once, at
    import -- every streamed leaf calls it with its own arrays, so one graph serves the model."""
    y = kq.gather_qmm(x, weight, scales, codec, rhs_indices=slots, transpose=True)
    return y if bias is None else y + mx.expand_dims(bias[slots], -2)


GATHER = mx.compile(_gather)

# below this many rows per expert the segment kernel's fixed tile costs more than the per-row
# gather saves; measured crossover is a few rows per expert, so the floor is generous
SEG_MIN_ROWS_PER_EXPERT = 4


def _seg(x, slots, weight, scales, bias, codec, x_rows):
    """One GEMM per expert segment over expert-sorted ``slots``, where :func:`_gather` runs one
    matvec per row. 1.4-1.6x faster on a wide call; the tile map is built on the GPU, no host sync.
    """
    tiles = kq.seg_tile_rows(x.shape[0], weight.shape[0], x.shape[-1], codec)
    maps = kq.expert_tile_map(slots, weight.shape[0], tile_rows=tiles)
    y = kq.gather_qmm_seg(x, weight, scales, codec, *maps, tile_rows=tiles, x_rows=x_rows)
    return y if bias is None else y + mx.expand_dims(bias[slots], -2)


SEG = mx.compile(_seg)


# the compiled kernels cache on shape: a new row count is a recompile, and a streaming prefill
# hands every fit a different one. Counted, because it is a cost no cache knob touches.
SHAPES = set()


def matmul(x, slots, weight, scales, bias, codec, x_rows):
    """A gathered matmul over wire bytes: one GEMM per expert segment when the call is wide enough
    to tile and its slots ascend, one matvec per row otherwise. ``slots`` and ``x_rows`` are host
    lists -- the slot order is the kernel's precondition, and reading it off the GPU would sync.
    """
    rows, width = len(slots), x.shape[-1]
    SHAPES.add((rows, width, tuple(weight.shape)))
    x = x.reshape(-1, width)
    if (rows > 1 and all(a <= b for a, b in zip(slots, slots[1:]))
            and rows >= SEG_MIN_ROWS_PER_EXPERT * weight.shape[0]
            and mx.metal.is_available() and mx.default_device() == mx.Device(mx.gpu)):
        return SEG(x, mx.array(slots, dtype=mx.uint32), weight, scales, bias, codec,
                   None if x_rows is None else mx.array(x_rows, dtype=mx.int32))
    if x_rows is not None:
        x = mx.take(x, mx.array(x_rows, dtype=mx.int32), axis=0)
    return GATHER(x[:, None], mx.array(slots, dtype=mx.uint32),
                  weight, scales, bias, codec).reshape(rows, -1)


class ReorderedKQuantLinear(KQuantLinear):
    """A kquant leaf that keeps the file's own wire bytes and applies the converter's reorder to the
    activation instead of to the weight.

    On a quantized tensor a permuted axis costs a gather -- a copy the size of the tensor, of bytes
    the leaf only reads through anyway -- so the leaf keeps its bytes and moves the permutation to
    what the matmul multiplies them by: on the row axis it permutes its output (the same dot
    products, delivered in the model's order), on the packed axis its input (the inverse
    permutation, so every block still meets the column it was quantized against).

    A leaf that permutes its rows cannot have a bias -- the bias would take the permutation with it.
    """

    def __init__(self, in_dims, out_dims, bias, codec, perm_x=None, perm_y=None):
        super().__init__(in_dims, out_dims, bias, codec)
        # private, so the permutation stays out of the module's parameters
        self._perm_x = mx.array(perm_x, dtype=mx.int32) if perm_x is not None else None
        self._perm_y = mx.array(perm_y, dtype=mx.int32) if perm_y is not None else None

    def __call__(self, x, lora=None):
        if self._perm_x is not None:
            x = mx.take(x, self._perm_x, axis=-1)
        y = super().__call__(x, lora)
        return y if self._perm_y is None else mx.take(y, self._perm_y, axis=-1)


class StreamingSwitch(KQuantSwitchLinear):
    """mlx-kquant's switch leaf with the file replaced by an arena.

    The call contract is the engine's: rows of ``x`` correspond one-to-one with rows of ``indices``,
    so resolving the ids to slots and keeping everything in the same order is the whole job.
    """

    def __init__(self, n_experts, out_dims, in_dims, bias, codec, store, name):
        super().__init__(n_experts, out_dims, in_dims, bias, codec)
        self.store, self.tname, self.table = store, name, n_experts
        self.weight, self.view = store.arenas[name]
        self.arena = self.weight.shape[0]
        store.add_consumer(self)          # refreshed when the pool shrinks the store

    @property
    def num_experts(self):
        return self.weight.shape[0]

    def refresh(self):
        """Re-point at the store's (possibly resized) arena for this leaf's group."""
        self.weight, self.view = self.store.arenas[self.tname]
        self.arena = self.weight.shape[0]

    def __call__(self, x, indices, sorted_indices=False, x_rows=None):
        if self.table <= self.arena:            # the arena is the whole table: no host
            return super().__call__(x, indices, sorted_indices, x_rows)
        if len(set(self.store.host_ids(indices))) > self.arena:
            return self.in_fits(x, indices, x_rows)     # more experts than the arena holds
        ids = self.store.host_ids(indices)
        slots = mx.array(self.store.slots_for(self.tname, ids), dtype=mx.uint32)
        slots = slots.reshape(indices.shape if hasattr(indices, "shape") else (len(ids),))
        if x_rows is not None:      # the slots are in the incoming rows' order, not sorted
            x = mx.take(x.reshape(-1, x.shape[-1]), mx.array(x_rows).reshape(-1), axis=0)[:, None, :]
        return GATHER(x, slots, self.weight, self.scales, self.get("bias"), self.kquant_type)

    def in_fits(self, x, indices, x_rows):
        """The call routes to more experts than the arena holds (an unchunked prefill does), so run
        it in fits: at most an arena's worth at a time. Each fit's experts are read into a staging
        buffer while the previous fit's gather runs, so the SSD read hides behind compute; the gather
        reads the staging, not the LRU arena (a wide call hits the arena ~never anyway). The bytes
        read are the same; only where they land and when they are read change, and the rows stay in
        the asked order."""
        ids = self.store.host_ids(indices)
        self.store.fits += 1
        shape = mx.array(indices).shape
        xflat = x.reshape(-1, x.shape[-1])
        # which activation row each pair uses: one per pair when the call handed us sorted rows,
        # one per token broadcast over its experts otherwise
        paired = xflat.shape[0] == len(ids)
        pair_row = list(range(len(ids))) if paired else [
            i for i in range(xflat.shape[0]) for _ in range(len(ids) // xflat.shape[0])]
        fits, seen, cur = [], [], []
        for p, e in enumerate(ids):
            if e not in seen:
                if len(seen) == self.arena:               # this fit is full: start one
                    fits.append((seen, cur))
                    seen, cur = [], []
                seen.append(int(e))
            cur.append(p)                                 # the pairs this fit answers
        if cur:
            fits.append((seen, cur))
        out = []
        ahead = self.store.read_ahead

        def gather(experts, pairs, parity):
            weight, _ = self.store.staging(self.tname, parity)
            pos = {e: k for k, e in enumerate(experts)}   # expert -> its slot in the staging buffer
            return matmul(xflat, [pos[int(ids[p])] for p in pairs], weight, self.scales,
                          self.get("bias"), self.kquant_type, [pair_row[p] for p in pairs])

        if ahead <= 0:
            # synchronous: read each fit, then gather it -- the no-overlap baseline to A/B against
            for experts, pairs in fits:
                self.store.staging_wait(self.store.read_staging(self.tname, experts, 0))
                fit = gather(experts, pairs, 0)
                mx.eval(fit)
                out.append(fit)
        else:
            # Pipeline `ahead` reads: fit i+ahead's read is issued while fit i gathers, so the read
            # fit i+1 waits on has had `ahead` gathers' worth of evals to land. A read runs longer
            # than a gather and its threads only get the GIL once the main thread blocks on eval, so
            # one fit of slack is not enough. Buffers rotate mod (ahead+1), so a read never touches a
            # buffer a running or pending gather uses.
            reads = [None] * len(fits)
            for j in range(min(ahead, len(fits))):
                reads[j] = self.store.read_staging(self.tname, fits[j][0], j % (ahead + 1))
            self.store.staging_wait(reads[0])             # the first read has no gather to hide behind
            for i, (experts, pairs) in enumerate(fits):
                if i + ahead < len(fits):
                    reads[i + ahead] = self.store.read_staging(
                        self.tname, fits[i + ahead][0], (i + ahead) % (ahead + 1))
                fit = gather(experts, pairs, i % (ahead + 1))
                mx.eval(fit)                              # gather i done -> its staging buffer is free
                if i + 1 < len(fits):
                    self.store.staging_wait(reads[i + 1])  # fit i+1's read had `ahead` gathers to land
                out.append(fit)
        y = out[0] if len(out) == 1 else mx.concatenate(out)
        return y.reshape((len(ids), 1, y.shape[-1]) if paired else tuple(shape) + (y.shape[-1],))


class StreamingEmbedding(KQuantEmbedding):
    """mlx-kquant's embedding leaf with the table replaced by an arena.

    A token asks for a dozen rows of the n-gram table; mlx-vlm keeps it sharded so a lookup touches
    only the shards its indices fall in, and hands the leaf its rows on the host -- so the rows are
    already off the graph here, and the store can read them. ``offset`` is this shard's place in the
    whole table, the only thing the leaf adds, since the store wants the tensor's own row numbers.
    """

    def __init__(self, num_embeddings, dims, codec, store, name, offset):
        super().__init__(num_embeddings, dims, codec)   # scales stay the placeholder: this codec
        self.store, self.tname, self.offset = store, name, offset   # keeps its scale inside the wire
        self.weight, self.view = store.arenas[name]

    def __call__(self, x):
        rows = [self.offset + int(i) for i in mx.array(x).reshape(-1).tolist()]
        return super().__call__(mx.array(self.store.slots_for(self.tname, rows), dtype=mx.int32))


class StreamingAffineEmbedding(nn.Module):
    """The n-gram leaf for an affine-quantized table (mlx's): the packed rows, their scales and
    their biases are three store arenas, gathered by row and dequantized with mlx. The store serves
    each shard its own rows, so the indices ShardedEmbedding hands the leaf are already local and
    ``offset`` is where this shard sits in the whole table (zero when the store owns the shard).
    """

    def __init__(self, store, group, scales, biases, offset, group_size, bits):
        super().__init__()
        self.store, self.tname, self.offset = store, group, offset
        self.sg, self.bg = scales, biases
        self.group_size, self.bits = group_size, bits
        self.weight, _ = store.arenas[group]
        self._scales, _ = store.arenas[scales]
        self._biases, _ = store.arenas[biases]

    def __call__(self, x):
        rows = [self.offset + int(i) for i in mx.array(x).reshape(-1).tolist()]
        w = self.weight[mx.array(self.store.slots_for(self.tname, rows), dtype=mx.int32)]
        s = self._scales[mx.array(self.store.slots_for(self.sg, rows), dtype=mx.int32)]
        b = self._biases[mx.array(self.store.slots_for(self.bg, rows), dtype=mx.int32)]
        return mx.dequantize(w, s, b, group_size=self.group_size, bits=self.bits)


def install_ngram(model, swaps: dict, store) -> int:
    """Swap the n-gram table's leaves -- ``{leaf path: swap}`` from :func:`flow.runtime.stream.shards_for`.
    A codec table (a gguf) answers through mlx-kquant's gather, the file's wire bytes being the
    kernel's own; an affine triple (mlx) gathers packed rows, scales and biases from the store and
    dequantizes with mlx. Keyed on the module path like the rest of the swaps here."""
    from mlx_kquant.codec_geometry import CODEC_GEOMETRY
    from mlx.utils import tree_map_with_path

    n = [0]

    def replace(path, module):
        swap = swaps.get(f"{path}.weight")
        if swap is None or isinstance(module, (KQuantEmbedding, StreamingEmbedding)):
            return module               # not this table's leaf, or already streaming
        n[0] += 1
        if swap["codec"] in CODEC_GEOMETRY:
            shape = swap["shape"]
            return StreamingEmbedding(shape[0], shape[1], swap["codec"], store,
                                      swap["group"], swap["offset"])
        quant = swap["quant"]
        return StreamingAffineEmbedding(store, swap["group"], swap["scales"], swap["biases"],
                                        swap["offset"], quant["group_size"], quant["bits"])

    leaves = tree_map_with_path(replace, model.leaf_modules(), is_leaf=nn.Module.is_module)
    model.update_modules(leaves)
    return n[0]


# ------------------------------------------------------------------ the swaps (keyed on module path)

def install(model, swaps: dict, store=None) -> int:
    """Swap the leaves named by ``swaps`` -- ``{path: (tensor, codec, shape, row_offset)}``. With no
    store a swap is to mlx-kquant's own leaf: a resident leaf reading the file's wire bytes (its
    installer type-tests mlx-lm's classes, so this pass is what makes mlx-vlm's tree work)."""
    n = [0]

    def replace(path, module):
        if f"{path}.weight" not in swaps:
            return module
        name, codec, shape, offset = swaps[f"{path}.weight"]
        shape = tuple(module.weight.shape) if shape is None else tuple(shape)
        assert tuple(module.weight.shape) == shape, (path, module.weight.shape, shape)
        if isinstance(module, (KQuantLinear, KQuantEmbedding, KQuantSwitchLinear)):
            return module               # mlx-kquant's installer already put a kquant leaf here
        n[0] += 1
        if store is None:
            return (KQuantEmbedding(shape[0], shape[1], codec) if len(shape) == 2
                    else KQuantSwitchLinear(shape[0], shape[1], shape[2], "bias" in module, codec))
        if len(shape) == 2:
            return StreamingEmbedding(shape[0], shape[1], codec, store, name, offset)
        return StreamingSwitch(shape[0], shape[1], shape[2], "bias" in module, codec, store, name)

    leaves = tree_map_with_path(replace, model.leaf_modules(), is_leaf=nn.Module.is_module)
    model.update_modules(leaves)
    return n[0]


class ResidentKQuantSwitch(KQuantSwitchLinear):
    """The resident switch leaf, with the ``num_experts`` mlx-vlm's ``SwitchGLU`` reads off it.
    mlx-kquant's leaf takes the count but does not keep it; the streaming leaf keeps it as a
    property, and so does this."""

    @property
    def num_experts(self):
        return self.weight.shape[0]


def install_switches(model, per_tensor: dict) -> int:
    """3-D switch weights -> mlx-kquant's resident switch leaf. mlx-kquant's own installer type-tests
    mlx-lm's ``SwitchLinear`` and will not see mlx-vlm's, so this keys on the module path like the
    rest of the swaps here. ``per_tensor`` is ``{path.weight: codec}``."""
    from mlx.utils import tree_map_with_path

    n = [0]

    def replace(path, module):
        codec = per_tensor.get(f"{path}.weight")
        if codec is None or len(module.weight.shape) != 3:
            return module
        if isinstance(module, (KQuantLinear, KQuantEmbedding, KQuantSwitchLinear)):
            return module
        n_experts, out_dims, in_dims = module.weight.shape
        n[0] += 1
        return ResidentKQuantSwitch(n_experts, out_dims, in_dims, "bias" in module, codec)

    leaves = tree_map_with_path(replace, model.leaf_modules(), is_leaf=nn.Module.is_module)
    model.update_modules(leaves)
    return n[0]


def install_reordered(model, perms: dict) -> int:
    """Swap the leaves whose reorder the wire cannot do for the permuted ones -- ``perms`` maps a
    leaf's path to ``(out_dims, in_dims, codec, perm_x, perm_y)``. The weight stays mlx-kquant's own
    view of the file; the permutation runs on the activation."""
    n = [0]

    def replace(path, module):
        if f"{path}.weight" not in perms:
            return module
        n[0] += 1
        out_dims, in_dims, codec, perm_x, perm_y = perms[f"{path}.weight"]
        assert perm_y is None or "bias" not in module, f"{path}: a permuted leaf cannot have a bias"
        return ReorderedKQuantLinear(in_dims, out_dims, "bias" in module, codec, perm_x, perm_y)

    leaves = tree_map_with_path(replace, model.leaf_modules(), is_leaf=nn.Module.is_module)
    model.update_modules(leaves)
    return n[0]
