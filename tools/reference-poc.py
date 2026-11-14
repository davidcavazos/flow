#!/usr/bin/env python
"""THE GOLDEN REFERENCE: mlx-lm's own model code, running the GGUF through mlx-kquant.

This is the baseline, and it is frozen -- nothing gets optimized over it. mlx-lm's own
model code builds the graph, mlx-kquant's own ops dequantize on the fly and run the
matmuls, and the only code here is the loader and the report. mlx-lm's architecture file
is imported, not copied -- so the graph it builds and the ops it runs are exactly
mlx-lm's, and everything this file owns is the GGUF seam.

Everything comes out of the GGUF: the shapes, the codecs, the config (``text_args``, from
the ``qwen35.*`` metadata llama.cpp writes) and the tokenizer (the GGUF vocab, via
``flow.tokenizer`` -- the one repo import this file allows, plus ``flow.gguf`` for the
shape/val helpers). The HF-origin MLX-4bit checkpoint next door is a *requantization* of
these weights, so it drifts and cannot be the oracle; mlx-lm's own loader needs
safetensors and mlx-kquant's load patch only fires on a kquant config, so a GGUF has no
zero-custom-code load path in either library -- the adapter below is the minimum it takes.
The one number the GGUF cannot give back exactly is ``rms_norm_eps``, which arrives as the
f32-rounded 9.999999974752427e-07 of the HF ``1e-6``; it is worth a coin-flip token on a
long greedy run and nothing more.

What the loader has to do is only what the llama.cpp converter did on the way to disk
(``conversion/qwen.py``), undone -- it is not a plumbing choice:

  names      blk.N.*               -> model.layers.N.*   (mlx-lm module paths)
  norms      the five +1'd keys    -> passed through (mlx-lm's sanitize would add 1 again;
                                   load_weights does not call sanitize, so it stays honest)
  A_log      stored -exp(A_log_HF) -> log(-x)
  v-side     stored tiled, mlx-lm wants grouped -> unpermute  (a no-op when r == 1, i.e. 0.8B)
  conv1d     [C,K]                 -> (C,K,1) mlx layout

Everything else is shared, not copied: ``install_kquant_modules``, ``load_weights``,
``gated_delta_update``, ``initialize_rope``, the mask helpers.

Memory. One model resident, and the rule is the one flow follows: **never store a weight
-- read it from the mmap and compute on the fly** (dequantize -> matmul -> discard), so
the only memory paid for is the transient buffer of the op in flight. So the loader stores
mmap views and nothing else: no dequantize, no numpy (``np.array`` would pull the mmap
into CPU memory a second time), no forced ``eval``, and ``load_weights`` does not eval.

That rule is what the reference cannot keep on a model where ``r > 1`` (the 4B): mlx-lm's
own model code has no seam to reorder at use time, so the only place left to put the
converter's v-side reorder is on the stored weight -- which is a stored copy, and
``ssm_out``'s reorder runs along the *packed* axis so it cannot even be done on wire bytes.
The reference therefore pays stored copies on the 4B -- that is its footprint, and it is
not going to be optimized. The ``loader:`` line reports the accounting (mmap views vs
stored copies) so each rung can be charged for exactly what it stores.

Correctness. The answer streams to stdout, one chunk per token; the numbers go to stderr
after it finishes, so ``> file`` keeps only the answer -- and the ``sha256:`` row is what
the next rung gets diffed against. Greedy, seed 0, 256 tokens, the fixed prompt
(``.scratch/prompt.txt``) the behaviour table is keyed to. The degeneration gate is the
project's (``tools/poc_verify.py``): longest constant-period run, >= 8 is degeneration.
On the 0.8B the reference itself loops -- what matters there is byte agreement with the
recorded reference, not the chain. Ctrl-C stops the run and the block still prints, with
what the run had got to; the exit status is 130.

Timings and memory are ``flow/cli/schema.py``'s definitions (copied, not imported -- this
file owns nothing but mlx, mlx-lm and mlx-kquant), so these are the same numbers verify
gates on, including decode, whose rate is ``tokens - 1`` over its window because the first
token belongs to prefill. Both engines mmap the GGUF, so RSS includes file-backed pages the
OS may evict; the delta over the after-load sample is the honest number.

    tools/reference-poc.py MODEL.gguf -p "Tell me a short story" --max-tokens 256
    tools/reference-poc.py MODEL.gguf -o out.txt
    tools/reference-poc.py MODEL.gguf --temperature 0.8 --top-k 40 -s 0   # not greedy
"""

import argparse
import hashlib
import resource
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import psutil

import mlx_kquant as kq
from mlx_kquant.nn import install_kquant_modules
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tokenizer_utils import TokenizerWrapper

from flow.gguf import logical_dims, pyval            # the sanctioned repo imports
from flow.tokenizer import Tokenizer
from mlx_lm.models import qwen3_5 as arch

DEFAULT_PROMPT = """\
<|im_start|>user
Tell me a short story<|im_end|>
<|im_start|>assistant
<think>

</think>
"""

# The v-side tensors the converter reorders: axis, head_dim, and how many rows at the
# front are NOT v-side (qwen.py reorders only the V portion of qkv and conv1d).
REORDER = {".attn_gate.weight": (0, 128, 0), ".ssm_alpha.weight": (0, 1, 0),
           ".ssm_beta.weight": (0, 1, 0), ".ssm_a": (0, 1, 0),
           ".ssm_dt.bias": (0, 1, 0), ".ssm_out.weight": (1, 128, 0),
           ".attn_qkv.weight": (0, 128, "2kd"), ".ssm_conv1d.weight": (0, 128, "2kd")}

PLAIN = {"token_embd.weight": "model.embed_tokens.weight",
         "output_norm.weight": "model.norm.weight"}

SUFFIX = {".ffn_gate.weight": ".mlp.gate_proj.weight",
          ".ffn_up.weight": ".mlp.up_proj.weight",
          ".ffn_down.weight": ".mlp.down_proj.weight",
          ".attn_q.weight": ".self_attn.q_proj.weight",
          ".attn_k.weight": ".self_attn.k_proj.weight",
          ".attn_v.weight": ".self_attn.v_proj.weight",
          ".attn_output.weight": ".self_attn.o_proj.weight",
          ".attn_norm.weight": ".input_layernorm.weight",
          ".post_attention_norm.weight": ".post_attention_layernorm.weight",
          ".attn_q_norm.weight": ".self_attn.q_norm.weight",
          ".attn_k_norm.weight": ".self_attn.k_norm.weight",
          ".attn_qkv.weight": ".linear_attn.in_proj_qkv.weight",
          ".attn_gate.weight": ".linear_attn.in_proj_z.weight",
          ".ssm_conv1d.weight": ".linear_attn.conv1d.weight",
          ".ssm_norm.weight": ".linear_attn.norm.weight",
          ".ssm_out.weight": ".linear_attn.out_proj.weight",
          ".ssm_alpha.weight": ".linear_attn.in_proj_a.weight",
          ".ssm_beta.weight": ".linear_attn.in_proj_b.weight",
          ".ssm_a": ".linear_attn.A_log",
          ".ssm_dt.bias": ".linear_attn.dt_bias"}

WIDTH = 8          # the label column of the metrics block
GATE = 8           # a chain this long is degeneration
GRAY, RESET = "\033[90m", "\033[0m"
PROC = psutil.Process()


# ------------------------------------------------------------------------- the loader
def sfx(name):
    return "." + name.split(".", 2)[2] if name.startswith("blk.") else "." + name


def unpermute(t, k, r, head_dim, axis):
    """Tiled order -> grouped order (the inverse of the converter's _reorder_v_heads):
    the grouped slot g*r+j reads the tiled slot j*k+g, whole head blocks moving together."""
    assert t.shape[axis] == k * r * head_dim, f"cannot un-reorder {t.shape} on axis {axis}"
    blocks = [j * k + g for g in range(k) for j in range(r)]
    idx = [b * head_dim + d for b in blocks for d in range(head_dim)]
    return mx.take(t, mx.array(idx, dtype=mx.int32), axis=axis)


def permute_wire(arr, axis, hd, front_rows, k, r):
    """Undo the reorder on a quantized tensor. GGUF packs [logical_out, packed_bytes] and
    every wire row carries its own block scales (the scale array is a vestigial [1]), so
    when the reorder runs along the logical-out axis it is a permutation of whole
    self-contained rows and is EXACT -- and it can stay lazy, a graph node on the mmap view
    that gets recomputed per step instead of a stored copy.

    A reorder along the PACKED axis cannot be done on wire bytes at all (the rows are
    packed blocks), so it needs the dequantized array -- a stored copy, and the one place
    rung 0 breaks the rule. On the 4B that is ssm_out alone, and it has to come back as a
    plain float weight, not a wire tuple, because a KQuant leaf holds wire bytes."""
    data, scales, codec = arr
    if axis != 0:
        deq = kq.dequantize(data, scales, codec, dtype=mx.float32)
        return unpermute(deq, k, r, hd, axis), True
    idx = mx.array([b * hd + d for b in
                    [j * k + g for g in range(k) for j in range(r)] for d in range(hd)],
                   dtype=mx.int32)
    v = mx.take(data[front_rows:], idx, axis=0)
    out = mx.concatenate([data[:front_rows], v], axis=0) if front_rows else v
    return (out, scales, codec), False


def text_args(meta, shapes):
    """mlx-lm's ``TextModelArgs``, built from the GGUF metadata. Every field is llama.cpp's
    own ``qwen35.*`` key; the two it does not carry (``vocab_size``, the head split of the
    fused projections) come from the tensor shapes, and the v-side ``ssm.*`` keys are
    cross-checked against them."""
    g = lambda key, default=None: pyval(meta.get(f"qwen35.{key}", default))
    hidden = g("embedding_length")
    head_dim = g("attention.key_length")
    vocab = logical_dims(shapes, "token_embd.weight")[0]

    # the fused v-side projections are [q|k|v] rows, so the head counts fall out of them
    conv_dim = logical_dims(shapes, "blk.0.attn_qkv.weight")[0]
    value_dim = logical_dims(shapes, "blk.0.attn_gate.weight")[0]
    head_v_dim = g("ssm.state_size")
    num_v_heads = logical_dims(shapes, "blk.0.ssm_beta.weight")[0]
    num_k_heads = g("ssm.group_count")
    key_dim = (conv_dim - value_dim) // 2
    assert value_dim == g("ssm.inner_size"), "value_dim vs ssm.inner_size"
    assert key_dim % num_k_heads == 0, "key_dim not divisible by ssm.group_count"

    # the MTP block is the last one and mlx-lm's sanitize drops it, so the count shrinks
    n_blocks = g("block_count")
    if f"blk.{n_blocks - 1}.nextn.eh_proj.weight" in shapes:
        n_blocks -= 1

    return arch.TextModelArgs.from_dict({
        "model_type": "qwen3_5_text",
        "hidden_size": hidden,
        "intermediate_size": g("feed_forward_length"),
        "num_hidden_layers": n_blocks,
        "num_attention_heads": g("attention.head_count"),
        "num_key_value_heads": g("attention.head_count_kv"),
        "head_dim": head_dim,          # 256, not hidden/heads -- mlx-lm would derive 160
        "rms_norm_eps": g("attention.layer_norm_rms_epsilon"),
        "vocab_size": vocab,
        "max_position_embeddings": g("context_length"),
        "linear_num_value_heads": num_v_heads,
        "linear_num_key_heads": num_k_heads,
        "linear_key_head_dim": key_dim // num_k_heads,
        "linear_value_head_dim": head_v_dim,
        "linear_conv_kernel_dim": g("ssm.conv_kernel"),
        "full_attention_interval": g("full_attention_interval", 4),
        "tie_word_embeddings": "output.weight" not in shapes,
        "attention_bias": False,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": g("rope.freq_base", g("rope.theta", 10000.0)),
            "partial_rotary_factor": g("rope.dimension_count") / head_dim,
            "mrope_section": list(g("rope.dimension_sections", []))[:3],
        },
    })


class GGUFTokenizer:
    """``flow.tokenizer`` behind the interface mlx-lm's generate loop wants: ``get_vocab``,
    ``apply_chat_template``, ``eos_token_id``. The vocab is what the GGUF metadata carries;
    the chat template is the GGUF's own, rendered by flow's renderer."""

    def __init__(self, fields):
        self.tok = Tokenizer(fields)
        self.vocab = {t: i for i, t in enumerate(fields["tokenizer.ggml.tokens"])}
        self.eos_token_id = pyval(fields.get("tokenizer.ggml.eos_token_id", 0))
        self.bos_token = None
        self.chat_template = fields.get("tokenizer.chat_template")

    def get_vocab(self):
        return self.vocab

    def encode(self, text, add_special_tokens=True):
        return self.tok.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids):
        return self.tok.decode(list(ids))

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True,
                            tokenize=True, **kwargs):
        out = self.tok.render(messages, tools=tools,
                              add_generation_prompt=add_generation_prompt, **kwargs)
        return self.encode(out, add_special_tokens=False) if tokenize else out


def build(gguf_path):
    """mlx-lm's model class, with mlx-kquant's modules, loaded from the GGUF, plus the
    tokenizer it describes. Returns (model, loader_report, tokenizer)."""
    arrays, codecs, metadata, shapes = kq.load_gguf(gguf_path)
    ta = text_args(metadata, shapes)
    model = arch.TextModel(ta)
    k = ta.linear_num_key_heads
    r = ta.linear_num_value_heads // k

    def get(name):
        a = arrays[name]
        if name in codecs:
            s = arrays[f"{name.rsplit('.', 1)[0]}.scales"]
            return (a, s, codecs[name])
        return a

    def put(name, arr):
        """(path, array, stored) with the converter's conventions undone. `stored` is True
        when the array is no longer the mmap view -- i.e. when the loader broke the rule."""
        key = sfx(name)
        layer = f"model.layers.{name.split('.')[1]}" if name.startswith("blk.") else "model"
        if name in PLAIN:
            return PLAIN[name], arr, False
        path = layer + SUFFIX[key]
        quantized, stored = isinstance(arr, tuple), False
        # .ssm_a is a REORDER key AND needs the -exp() undone, so it is handled in one
        # place -- permuted exactly once. (The order is not an involution at k=16, r=2, so
        # a second pass through here scrambles the head order and the run goes to gibberish
        # -- which is exactly what this line cost the first time it was written.)
        if key == ".ssm_a":
            if r > 1:
                arr = unpermute(arr, k, r, 1, 0)
            return path, mx.log(-arr), stored or r > 1
        if r > 1 and key in REORDER:
            axis, hd, front = REORDER[key]
            front = 2 * ta.linear_key_head_dim * k if front == "2kd" else front
            if quantized:
                arr, stored = permute_wire(arr, axis, hd, front, k, r)
            else:
                if front:
                    arr = mx.concatenate([arr[:front], unpermute(arr[front:], k, r, hd,
                                                                 axis)], axis=axis)
                else:
                    arr = unpermute(arr, k, r, hd, axis)
                stored = True
        if key == ".ssm_conv1d.weight":
            arr = arr.reshape(*arr.shape, 1)               # mlx conv1d layout (a view)
        return path, arr, stored

    weights, per_tensor, stored = [], {}, []
    for name in shapes:
        if name not in arrays:
            continue
        if name.startswith("blk.") and int(name.split(".")[1]) >= ta.num_hidden_layers:
            continue  # the MTP block; mlx-lm's sanitize drops it too
        path, arr, was_stored = put(name, get(name))
        if was_stored:
            stored.append((path, arr))
        if isinstance(arr, tuple):                 # wire bytes + scales + codec
            per_tensor[path] = arr[2]
            weights.append((path, arr[0]))
            weights.append((path.rsplit(".", 1)[0] + ".scales", arr[1]))
        else:
            weights.append((path, arr))

    n = install_kquant_modules(model, per_tensor)
    model.load_weights(weights)          # does not eval; the views stay views
    # group the rule breaks by what they are, so the footprint is attributable per tensor
    def nbytes(a):
        """A wire triple (bytes, scales, codec) or a plain array -- both are leaves the
        loader did not hand over as an mmap view."""
        a = a[0] if isinstance(a, tuple) else a
        return a.size * a.dtype.size

    kinds = {}
    for path, a in stored:
        # the module leaf, e.g. model.layers.3.linear_attn.out_proj -> linear_attn.out_proj
        parts = path.split(".")
        key = ".".join(parts[3:]) if parts[:2] == ["model", "layers"] else path
        kinds[key] = kinds.get(key, [0, 0])
        kinds[key][0] += 1
        kinds[key][1] += nbytes(a)
    report = {"r": r, "modules": n, "tensors": len(weights),
              "stored_n": len(stored),
              "stored_bytes": sum(nbytes(a) for _, a in stored),
              "kinds": sorted(kinds.items(), key=lambda kv: -kv[1][1])}
    return model, report, TokenizerWrapper(GGUFTokenizer(metadata))


# ------------------------------------------------------------------------- the report
def now():
    """Monotonic clock reference for the harness timings."""
    return time.perf_counter()


def mem():
    """``(peak_rss, current_rss)`` in bytes -- resource's high-water mark, psutil's now."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cur = PROC.memory_info().rss
    return int(peak), int(cur)


def timing(*, ttft_s, wall_s, prompt_tokens, tokens):
    """Harness timings, defined as flow/cli/schema.py defines them."""
    decode_s = wall_s - ttft_s
    return {
        "ttft_s": ttft_s, "wall_s": wall_s,
        "prefill_s": ttft_s, "decode_s": decode_s,
        "prefill_tps": prompt_tokens / ttft_s if ttft_s else 0.0,
        "decode_tps": (tokens - 1) / decode_s if decode_s and tokens > 1 else 0.0,
    }


def chain(ids, max_period=64):
    """The project's degeneration gate: longest constant-period run, >= 8 is a loop."""
    best = (1, 0)
    for p in range(1, min(max_period, max(1, len(ids) // 3)) + 1):
        run = 0
        for i in range(len(ids) - p):
            if ids[i] == ids[p + i]:
                run += 1
                best = max(best, (run + 1, p))
            else:
                run = 0
    return best


def gray(text):
    """Colour on a terminal, plain on a pipe or into a file."""
    return f"{GRAY}{text}{RESET}" if sys.stderr.isatty() else text


def human_bytes(n):
    """The unit that fits: whole bytes, then two decimals under 10 of the unit and one
    above (1.23 GB, 9.99 GB, 10.0 GB, 123.4 GB). Decimal units, as verify uses."""
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if unit == "B" and n < 1000:
            return f"{int(n)} B"
        if n < 1000:
            return f"{n:.2f} {unit}" if n < 10 else f"{n:.1f} {unit}"
        n /= 1000.0
    return f"{n:.1f} PB"


def human_seconds(s):
    """0.42s, 8.3s, 2m 04s, 1h 02m 03s - whatever the number needs."""
    if s < 1:
        return f"{s:.2f}s"
    if s < 60:
        return f"{s:.1f}s"
    m, s = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def metrics(load, run, loader, ns):  # noqa: C901
    """The run's numbers, on stderr, so stdout stays the answer alone."""
    size, load_s = load
    c, p = chain(run["ids"])
    rows = [("load:", f"{human_bytes(size)} in {human_seconds(load_s)}"),
            ("prefill:", f"{run['prefill_tps']:.1f} tok/s, {run['prompt_tokens']} tokens "
                         f"in {human_seconds(run['prefill_s'])}"),
            ("decode:", f"{decode_rate(run, ns)}{run['decode_tps']:.1f} tok/s, "
                        f"{run['tokens']} tokens in {human_seconds(run['decode_s'])}"),
            ("peak:", f"{human_bytes(mx.get_peak_memory())} MLX, "
                      f"{human_bytes(mem()[0])} RSS "
                      f"(after load {human_bytes(run['rss_after_load'])})"),
            ("loader:", f"r={loader['r']} kquant modules {loader['modules']} "
                        f"tensors {loader['tensors']}"),
            ("stored:", f"{loader['stored_n']} copies = {human_bytes(loader['stored_bytes'])}"
                        + ("" if loader["kinds"] else " (none -- the rule holds)")),
            *[("", f"{k:<22} {v[0]:>4} x {human_bytes(v[1] / v[0])} = {human_bytes(v[1])}")
              for k, v in loader["kinds"]],
            ("chain:", f"{c} period {p} -> {'LOOPS' if c >= GATE else 'COHERENT'} "
                       f"(gate >= {GATE})"),
            ("sha256:", hashlib.sha256("".join(run["texts"]).encode()).hexdigest()[:16])]
    if run["stopped"]:
        rows.append(("stopped:", f"ctrl-c after {run['tokens']} tokens"))
    print(gray("-" * shutil.get_terminal_size((80, 24)).columns), file=sys.stderr)
    for label, value in rows:
        print(gray(f"{label:<{WIDTH}} {value}"), file=sys.stderr)


def decode_rate(run, ns):
    """>= means the sampler is not argmax, so the run is not comparable to a baseline."""
    return ">= " if ns.temperature > 0 else ""


# ------------------------------------------------------------------------- the run
def answer(ns, model, tok, prompt, sampler):
    """Stream one prompt to stdout, one chunk per token, and return what the run
    measured. A Ctrl-C ends the run where it stands and the numbers survive it."""
    from mlx_lm.generate import stream_generate
    start, first, stopped = now(), None, False
    ids, texts = [], []
    try:
        for i, chunk in enumerate(stream_generate(model, tok, prompt, ns.max_tokens,
                                                  sampler=sampler)):
            first = first or now()
            ids.append(chunk.token)
            texts.append(chunk.text)
            print(chunk.text, end="", flush=True)
            if i % 32 == 0 and (rss := PROC.memory_info().rss) > ns.guard * 1e6:
                print(f"warn: rss {human_bytes(rss)} over the {ns.guard} MB guard "
                      f"at token {i}", file=sys.stderr)
    except KeyboardInterrupt:
        stopped = True
    end = now()
    print(flush=True)                       # the answer ends on a line of its own
    prompt_tokens = len(tok.encode(prompt))
    return {"stopped": stopped, "tokens": len(ids), "prompt_tokens": prompt_tokens,
            "ids": ids,
            "texts": texts, "rss_after_load": ns.rss_after_load,
            **timing(ttft_s=(first or end) - start, wall_s=end - start,
                     prompt_tokens=prompt_tokens, tokens=len(ids)),
            "peak_rss": mem()[0]}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools/reference-poc.py")
    ap.add_argument("model_path", nargs="?", help="the GGUF")
    ap.add_argument("-m", "--model", dest="model_opt", default=None,
                    help="the GGUF (same as the positional)")
    ap.add_argument("-p", "--prompt", action="append", default=None,
                    help="a prompt to run; repeat for more than one")
    ap.add_argument("--max-tokens", type=int, default=256,
                    help="tokens to generate. Default: 256.")
    ap.add_argument("-s", "--seed", type=int, default=0,
                    help="rng seed, -1 is random (inert at --temperature 0)")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 is greedy -- the baselines are greedy")
    ap.add_argument("--top-k", type=int, default=0, help="0 disables it")
    ap.add_argument("--top-p", type=float, default=0.0, help="0 disables it")
    ap.add_argument("--min-p", type=float, default=0.0, help="0 disables it")
    ap.add_argument("--prompt-source", choices=("verbatim", "template"),
                    default="verbatim",
                    help="run each -p as given, or render it through the chat template")
    ap.add_argument("-o", "--out", default=None,
                    help="write each answer here (out.TXT for the n-th prompt)")
    ap.add_argument("--guard", type=int, default=6_000,
                    help="RSS ceiling in MB; shouts on stderr, never kills")
    ns = ap.parse_args(list(argv) if argv is not None else None)

    model_path = ns.model_opt or ns.model_path
    if not model_path:
        ap.error("a GGUF is required")
    prompts = ns.prompt if ns.prompt else [DEFAULT_PROMPT]
    if ns.seed >= 0:
        mx.random.seed(ns.seed)

    t0 = now()
    model, loader, tok = build(model_path)
    load_s = now() - t0
    ns.rss_after_load = mem()[1]
    print(f"reference: {model_path}\nsampler: "
          f"{'greedy' if ns.temperature == 0 else f'temp {ns.temperature}'}   "
          f"source: {ns.prompt_source}\n", file=sys.stderr)

    sampler = make_sampler(ns.temperature, ns.top_p, ns.min_p, top_k=ns.top_k)
    for i, text in enumerate(prompts):
        prompt = (tok.apply_chat_template([{"role": "user", "content": text}],
                                          add_generation_prompt=True, tokenize=False)
                  if ns.prompt_source == "template" else text)
        run = answer(ns, model, tok, prompt, sampler)
        if ns.out:
            Path(ns.out).write_text("".join(run["texts"]))
        metrics((Path(model_path).stat().st_size, load_s), run, loader, ns)
        if run["stopped"]:
            return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
