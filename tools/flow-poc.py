#!/usr/bin/env python
"""Flow on a production engine: the GGUF seam, and nothing else.

What is Flow's lives in ``flow/gguf.py`` and ``flow/tokenizer.py`` -- mlx-kquant's
mmap loader, the GGUF vocab, the chat-template renderer -- plus the name map and
the handful of conventions the llama.cpp converter applied on the way to disk,
undone. The model class, the module tree, the ops and the generation loop are the
engine's:

    vllm-mlx   the engine's own model wrapper; its text path is mlx-lm (default)
    mlx-vlm    the architecture library vllm-mlx itself defers to

The seam is one method: vllm-mlx's ``MLXLanguageModel.load`` is where the engine
would otherwise call ``mlx_lm.load`` on a directory of safetensors, and mlx-vlm's
``generate`` takes its model and processor as arguments -- so both take the pair
this file builds and run it with their own code. A checkpoint directory goes
through the engine's own loader untouched, which is what makes that comparison a
real one.

The GGUF conventions the seam has to undo, all of them the converter's:

  names      blk.N.*            -> the engine's module paths
  norms      already +1'd       -> pass through; no sanitize runs
  A_log      stored -exp(A_log) -> log(-x)
  conv1d     [C,K]              -> (C,K,1), mlx's layout
  v-side     stored tiled       -> unpermute to grouped (a no-op at r == 1)
  gate rows  stored flat       -> (1, n): the shared-expert gate is a 1-output Linear
  prefix     mlx-lm ``model.`` / mlx-vlm ``language_model.model.``

Sampling is the engine's own ``make_sampler`` on the CLI's parameters, so the
default (0.8 / 40 / 0.95 / 0.05) is not greedy and the ``sha256:`` row only
compares against the same command run twice. ``--temp 0`` is deterministic;
against ``tools/reference-poc.py``, whose run is greedy, it is not -- the
reference does not ``model.eval()``, and the gated-delta layers choose a
different path by that flag. ``--ctx-size`` is applied on the mlx-vlm engine;
vllm-mlx's wrapper does not forward a KV limit to the loop it delegates to.

    tools/flow-poc.py MODEL.gguf "Tell me a short story"
    tools/flow-poc.py MODEL.gguf "Tell me a short story" --engine mlx-vlm
    tools/flow-poc.py ~/models/Qwen3.5-0.8B-MLX-4bit "Tell me a short story"
"""

import argparse
import hashlib
import resource
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import psutil

import mlx_kquant as kq
from mlx_kquant.nn import install_kquant_modules

from flow.gguf import logical_dims, pyval
from flow.tokenizer import Tokenizer

ENGINES = ("vllm-mlx", "mlx-vlm")

# llama.cpp tensor name -> the engine's module path. The architecture file owns the
# module tree; this is only its own naming, inverted. Keys are the converter's.
SUFFIX = {
    ".ffn_gate.weight": ".mlp.gate_proj.weight",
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
    ".ssm_dt.bias": ".linear_attn.dt_bias",
    # the MoE block: the router gate, the stacked routed experts, and the shared
    # expert (resident, per the plan -- it is on every token)
    ".ffn_gate_inp.weight": ".mlp.gate.weight",
    ".ffn_gate_inp_shexp.weight": ".mlp.shared_expert_gate.weight",
    ".ffn_gate_exps.weight": ".mlp.switch_mlp.gate_proj.weight",
    ".ffn_up_exps.weight": ".mlp.switch_mlp.up_proj.weight",
    ".ffn_down_exps.weight": ".mlp.switch_mlp.down_proj.weight",
    ".ffn_gate_shexp.weight": ".mlp.shared_expert.gate_proj.weight",
    ".ffn_up_shexp.weight": ".mlp.shared_expert.up_proj.weight",
    ".ffn_down_shexp.weight": ".mlp.shared_expert.down_proj.weight",
}
PLAIN = {"token_embd.weight": "model.embed_tokens.weight",
         "output_norm.weight": "model.norm.weight",
         "output.weight": "lm_head.weight"}

# The v-side tensors the converter reorders: axis, head_dim, and the rows at the
# front that are not v-side (the qkv projection is [q | k | v], and only the V
# portion moves -- "2kd" is the [q | k] prefix width).
REORDER = {".attn_gate.weight": (0, 128, 0), ".ssm_alpha.weight": (0, 1, 0),
           ".ssm_beta.weight": (0, 1, 0), ".ssm_a": (0, 1, 0),
           ".ssm_dt.bias": (0, 1, 0), ".ssm_out.weight": (1, 128, 0),
           ".attn_qkv.weight": (0, 128, "2kd"), ".ssm_conv1d.weight": (0, 128, "2kd")}

WIDTH, GATE = 8, 8
GRAY, RESET = "\033[90m", "\033[0m"
PROC = psutil.Process()


# --------------------------------------------------------------------- the config
def config_from_gguf(meta, shapes):
    """The engine's model config, from the GGUF metadata: the keys llama.cpp writes
    under its architecture namespace, plus what only the tensor shapes know (the
    vocab, and the head split of the fused v-side projections)."""
    arch = meta["general.architecture"]
    g = lambda key, default=None: pyval(meta.get(f"{arch}.{key}", default))
    head_dim = g("attention.key_length")
    sections = [int(x) for x in (g("rope.dimension_sections") or [])][:3]
    rot = g("rope.dimension_count") or head_dim

    cfg = {
        "model_type": arch,
        "hidden_size": g("embedding_length"),
        "intermediate_size": g("feed_forward_length"),
        "num_hidden_layers": g("block_count"),
        "num_attention_heads": g("attention.head_count"),
        "num_key_value_heads": g("attention.head_count_kv"),
        "head_dim": head_dim,
        "rms_norm_eps": g("attention.layer_norm_rms_epsilon"),
        "vocab_size": logical_dims(shapes, "token_embd.weight")[0],
        "max_position_embeddings": g("context_length"),
        "tie_word_embeddings": "output.weight" not in shapes,
        "attention_bias": bool(g("attention.bias", False)),
        "eos_token_id": pyval(meta.get("tokenizer.ggml.eos_token_id")),
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": g("rope.freq_base", g("rope.theta", 10000.0)),
            "partial_rotary_factor": rot / head_dim,
            "mrope_section": sections or [11, 11, 10],
        },
    }

    # the gated-delta block, when the checkpoint has one: head counts and dims fall
    # out of the metadata and the fused projections' shapes
    if (inner := g("ssm.inner_size")) is not None:
        state = pyval(g("ssm.state_size"))
        cfg["linear_value_head_dim"] = state
        cfg["linear_num_value_heads"] = inner // state
        cfg["linear_num_key_heads"] = g("ssm.group_count")
        cfg["linear_conv_kernel_dim"] = g("ssm.conv_kernel")
        if "blk.0.attn_qkv.weight" in shapes:
            qkv = logical_dims(shapes, "blk.0.attn_qkv.weight")[0]
            kdim = (qkv - inner) // 2
            cfg["linear_key_head_dim"] = kdim // cfg["linear_num_key_heads"]
    if (experts := g("expert_count")) is not None:
        cfg["num_experts"] = int(pyval(experts))
        cfg["num_experts_per_tok"] = int(pyval(g("expert_used_count")))
        cfg["moe_intermediate_size"] = int(pyval(g("expert_feed_forward_length")))
        cfg["shared_expert_intermediate_size"] = int(
            pyval(g("expert_shared_feed_forward_length")))
    if (interval := g("full_attention_interval")) is not None:
        cfg["full_attention_interval"] = interval
    # a checkpoint can carry a multi-token-prediction block as its last block; the
    # engines' text models do not build it, so it is reported and left on disk
    n = g("block_count")
    if f"blk.{n - 1}.nextn.eh_proj.weight" in shapes:
        cfg["num_hidden_layers"] = n - 1
        cfg["mtp_block"] = n - 1
    return cfg


# ------------------------------------------------------------------- the GGUF seam
class GGUFTokenizer:
    """``flow.tokenizer`` behind the interface both engines want: ``get_vocab``,
    ``apply_chat_template``, ``encode``/``decode``, ``pad_token``/``eos_token``, and
    the HF-style ``__call__`` mlx-vlm's text-only input prep uses. The vocab is what
    the GGUF carries; the template is the GGUF's own, rendered by flow's renderer."""

    def __init__(self, fields):
        self.tok = Tokenizer(fields)
        self.fields = fields
        self.chat_template = fields.get("tokenizer.chat_template")
        self.eos_token_id = pyval(fields.get("tokenizer.ggml.eos_token_id"))
        self.bos_token_id = pyval(fields.get("tokenizer.ggml.bos_token_id"))
        self.pad_token = None
        self.pad_token_id = self.eos_token_id
        self.eos_token = None
        self.bos_token = None
        self.all_special_ids = []
        self.tokenizer = self

    def get_vocab(self):
        return {t: i for i, t in enumerate(self.fields["tokenizer.ggml.tokens"])}

    def encode(self, text, add_special_tokens=True):
        return self.tok.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids):
        return self.tok.decode(list(ids))

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True,
                            tokenize=True, **kwargs):
        out = self.tok.render(messages, tools=tools,
                              add_generation_prompt=add_generation_prompt, **kwargs)
        return self.encode(out, add_special_tokens=False) if tokenize else out

    def __call__(self, prompts, add_special_tokens=True, padding=True,
                 padding_side="left", return_tensors="mlx", **kwargs):
        batch = prompts if isinstance(prompts, list) else [prompts]
        ids = [self.encode(p, add_special_tokens=add_special_tokens) for p in batch]
        width = max(len(i) for i in ids)
        pad = self.pad_token_id if self.pad_token_id is not None else self.eos_token_id
        rows, mask = [], []
        for i in ids:
            gap = [pad] * (width - len(i))
            rows.append(gap + i if padding_side == "left" else i + gap)
            mask.append([0] * (width - len(i)) + [1] * len(i)
                        if padding_side == "left" else [1] * len(i) + [0] * (width - len(i)))
        return SimpleNamespace(input_ids=mx.array(rows), attention_mask=mx.array(mask))


def unpermute(t, k, r, head_dim, axis):
    """Tiled order -> grouped order, the converter's reorder inverted. Whole head
    blocks move together, so on wire bytes it is a permutation of self-contained
    rows and stays lazy; the one axis where it cannot (the packed axis of a quantized
    tensor, which is ``ssm_out``) has to run on dequantized bytes instead."""
    blocks = [j * k + g for g in range(k) for j in range(r)]
    idx = mx.array([b * head_dim + d for b in blocks for d in range(head_dim)],
                   dtype=mx.int32)
    return mx.take(t, idx, axis=axis)


def path_for(name, prefix=""):
    """The engine's module path a GGUF name maps to, or ``None`` when the name map
    does not cover it. ``prefix`` is the engine's own root: mlx-lm's plain text
    model wants ``""``, mlx-vlm and mlx-lm's ``qwen3_5_moe`` want
    ``"language_model."``."""
    key = "." + name.split(".", 2)[2] if name.startswith("blk.") else "." + name
    if key not in SUFFIX and name not in PLAIN:
        return None
    base = PLAIN[name] if name in PLAIN else \
        f"model.layers.{name.split('.')[1]}" + SUFFIX[key]
    return prefix + base


def weights_from_gguf(arrays, codecs, shapes, cfg, prefix="", skip_block=None):
    """(path, array) pairs, the per-tensor codec map the install seam keys on, and the
    paths that stopped being mmap views. Nothing is dequantized and nothing stored is
    copied -- the arrays are mmap views and the rewrites are graph nodes on them. The
    one exception is a reorder along the packed axis: it cannot be done on wire bytes,
    so it dequantizes, costs a copy, and leaves the leaf stock rather than kquant."""
    k = cfg.get("linear_num_key_heads")
    r = (cfg.get("linear_num_value_heads") or 0) // k if k else 1
    kd = cfg.get("linear_key_head_dim")

    per_tensor, weights, stored = {}, [], []
    for name in shapes:
        if name not in arrays:
            continue
        if name.startswith("blk.") and skip_block is not None \
                and int(name.split(".")[1]) == skip_block:
            continue                                        # the MTP block
        key = "." + name.split(".", 2)[2] if name.startswith("blk.") else "." + name
        path = path_for(name, prefix)
        if path is None:
            continue                                        # not in the name map

        quantized = name in codecs
        scales = arrays[f"{name.rsplit('.', 1)[0]}.scales"] if quantized else None
        data, was_stored = arrays[name], False

        if r > 1 and key in REORDER:
            axis, hd, front = REORDER[key]
            front = 2 * kd * k if front == "2kd" else front
            idx = mx.array([b * hd + d for b in
                            [j * k + g for g in range(k) for j in range(r)]
                            for d in range(hd)], dtype=mx.int32)
            if axis != 0:
                # along the packed axis it cannot be a wire permutation: the rows are
                # quant blocks, so this one runs on dequantized bytes, is a real copy,
                # and has to load onto the stock module -- a kquant leaf wants wire bytes
                data = unpermute(kq.dequantize(data, scales, codecs[name],
                                               dtype=mx.float32), k, r, hd, axis)
                quantized, was_stored = False, True
            else:
                # along the logical-out axis every row is a self-contained block, so
                # the reorder is a permutation of wire bytes and stays a lazy view
                moved = mx.take(data[front:], idx, axis=0)
                data = mx.concatenate([data[:front], moved], axis=0) if front else moved
        if key == ".ssm_a" and not quantized:     # stored -exp(A_log)
            data = mx.log(-data)                  # a graph node on the view, not a copy
        if key == ".ssm_conv1d.weight" and not quantized and data.ndim == 2:
            data = data.reshape(*data.shape, 1)   # mlx's conv layout (a view)
        if key == ".ffn_gate_inp_shexp.weight" and data.ndim == 1:
            data = data.reshape(1, *data.shape)   # a 1-output Linear, stored flat (a view)
        if was_stored:
            stored.append(path)

        if quantized:
            per_tensor[path] = codecs[name]
            weights.append((path, data))
            weights.append((path.rsplit(".", 1)[0] + ".scales", scales))
        else:
            weights.append((path, data))
    return weights, per_tensor, stored


def build(path, engine, template="auto"):
    """GGUF in, (model, tokenizer, report) out. The model class is the engine's, the
    weights are mmap views, and the tokenizer is flow's."""
    arrays, codecs, meta, shapes = kq.load_gguf(str(path))
    cfg = config_from_gguf(meta, shapes)

    if engine == "vllm-mlx":
        from mlx_lm.models import qwen3_5 as arch     # vllm-mlx's text path is mlx-lm
        model = arch.TextModel(arch.TextModelArgs.from_dict(cfg))
        prefix, strict = "", True
    else:
        from mlx_vlm.models import qwen3_5 as arch
        config = arch.ModelConfig.from_dict({
            "model_type": "qwen3_5", "text_config": arch.TextConfig.from_dict(cfg),
            "vision_config": arch.VisionConfig.from_dict({})})
        model = arch.Model(config)                  # the vision tower stays lazy
        prefix, strict = "language_model.", False

    weights, per_tensor, stored = weights_from_gguf(
        arrays, codecs, shapes, cfg, prefix, cfg.get("mtp_block"))
    n = install_kquant_modules(model, per_tensor)
    model.load_weights(weights, strict=strict)      # does not eval: views stay views
    model.eval()                                    # production convention

    tok = GGUFTokenizer(meta)
    if template != "auto":
        tok.chat_template = None if template == "off" else Path(template).read_text()
    if engine == "vllm-mlx":
        from mlx_lm.tokenizer_utils import TokenizerWrapper
    else:
        # mlx-vlm's generate drives a processor that carries its own stopping
        # criteria -- the engine's class, built on the vocab the GGUF ships
        from mlx_vlm.tokenizer_utils import TokenizerWrapper
        from mlx_vlm.utils import StoppingCriteria

        if tok.eos_token_id is not None:
            tok.stopping_criteria = StoppingCriteria([tok.eos_token_id], tokenizer=tok)
    return model, TokenizerWrapper(tok), {
        "engine": engine, "modules": n, "tensors": len(weights),
        "stored": stored, "arch": cfg["model_type"],
        "mtp": cfg.get("mtp_block") is not None, "r": (
            cfg.get("linear_num_value_heads") or 0) // (cfg.get("linear_num_key_heads") or 1)}


# ----------------------------------------------------------------------- the engine
class VllmMlx:
    """vllm-mlx's own model wrapper with only its ``load`` replaced -- the sampler,
    the logits processors and the streaming loop are the engine's."""

    def __init__(self, model, tokenizer):
        from vllm_mlx.models.llm import MLXLanguageModel

        self.impl = MLXLanguageModel("gguf")
        self.impl.model, self.impl.tokenizer = model, tokenizer
        self.impl._loaded = True

    def generate(self, prompt, ns, unlimited=10**9):
        return self.impl.stream_generate(
            prompt, max_tokens=ns.max_tokens or unlimited, temperature=ns.temp,
            top_p=ns.top_p, top_k=ns.top_k, min_p=ns.min_p)


class MlxVlm:
    """mlx-vlm's own generate, on the model and processor this file hands it."""

    def __init__(self, model, tokenizer):
        self.model, self.processor = model, tokenizer

    def generate(self, prompt, ns, unlimited=10**9):
        from mlx_vlm.generate import stream_generate

        return stream_generate(self.model, self.processor, prompt,
                               max_tokens=ns.max_tokens or unlimited,
                               temperature=ns.temp, top_p=ns.top_p, top_k=ns.top_k,
                               min_p=ns.min_p, max_kv_size=ns.ctx_size)


def run(engine, runner, tok, prompt, ns):
    """Stream one prompt to stdout, one chunk per token, through the engine. A
    Ctrl-C ends the run where it stands and the numbers survive it."""
    start, first, stopped = now(), None, False
    ids, texts = [], []
    counted = None
    try:
        for chunk in runner.generate(prompt, ns):
            first = first or now()
            if getattr(chunk, "prompt_tokens", 0):
                counted = chunk.prompt_tokens      # the engine's own count
            token = chunk.token if isinstance(chunk.token, int) else int(chunk.token)
            ids.append(token)
            texts.append(chunk.text)
            print(chunk.text, end="", flush=True)
            if (rss := PROC.memory_info().rss) > ns.guard * 1e6:
                print(f"warn: rss {human_bytes(rss)} over the {ns.guard} MB guard "
                      f"at token {len(ids)}", file=sys.stderr)
    except KeyboardInterrupt:
        stopped = True
    end = now()
    print(flush=True)
    if counted is None:
        counted = len(tok.encode(prompt)) if hasattr(tok, "encode") else 0
    n_prompt = counted
    ttft = (first or end) - start
    return {"stopped": stopped, "tokens": len(ids), "prompt_tokens": n_prompt,
            "ids": ids, "texts": texts, "ttft_s": ttft, "wall_s": end - start,
            "prefill_s": ttft, "decode_s": end - (first or end)}


# ------------------------------------------------------------------------ the report
def now():
    """Monotonic clock reference for the harness timings."""
    return time.perf_counter()


def mem():
    """``(peak_rss, current_rss)`` in bytes -- resource's high-water mark, psutil's now."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), PROC.memory_info().rss


def chain(ids, max_period=64):
    """The project's degeneration gate: longest constant-period run, >= 8 is a loop."""
    best = (1, 0)
    for p in range(1, min(max_period, max(1, len(ids) // 3)) + 1):
        run_ = 0
        for i in range(len(ids) - p):
            if ids[i] == ids[p + i]:
                run_ += 1
                best = max(best, (run_ + 1, p))
            else:
                run_ = 0
    return best


def gray(text):
    return f"{GRAY}{text}{RESET}" if sys.stderr.isatty() else text


def human_bytes(n):
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if unit == "B" and n < 1000:
            return f"{int(n)} B"
        if n < 1000:
            return f"{n:.2f} {unit}" if n < 10 else f"{n:.1f} {unit}"
        n /= 1000.0
    return f"{n:.1f} PB"


def human_seconds(s):
    if s < 1:
        return f"{s:.2f}s"
    if s < 60:
        return f"{s:.1f}s"
    m, s = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def checkpoint_size(path):
    """What the checkpoint costs on disk -- the file it is, or a directory's shards."""
    if path.is_file():
        return path.stat().st_size
    shards = list(path.glob("*.safetensors")) + list(path.glob("*.bin"))
    return sum(p.stat().st_size for p in shards)


def metrics(size, load_s, run_, loader, ns):
    """The run's numbers, on stderr, so stdout stays the answer alone."""
    c, p = chain(run_["ids"])
    sampler = "greedy" if ns.temp == 0 else f"temp {ns.temp} top_k {ns.top_k} top_p {ns.top_p} min_p {ns.min_p}"
    seed = "random" if ns.seed is None else ns.seed
    rate = (run_["tokens"] - 1) / run_["decode_s"] if run_["decode_s"] and run_["tokens"] > 1 else 0.0
    rows = [("load:", f"{human_bytes(size)} in {human_seconds(load_s)}"),
            ("prefill:", f"{run_['prompt_tokens'] / run_['prefill_s'] if run_['prefill_s'] else 0:.1f}"
                         f" tok/s, {run_['prompt_tokens']} tokens "
                         f"in {human_seconds(run_['prefill_s'])}"),
            ("decode:", f"{'>= ' if ns.temp else ''}{rate:.1f} tok/s, {run_['tokens']} tokens "
                        f"in {human_seconds(run_['decode_s'])}"),
            ("peak:", f"{human_bytes(mx.get_peak_memory())} MLX, {human_bytes(mem()[0])} RSS"),
            ("engine:", f"{loader['engine']} arch {loader['arch']} sampler {sampler} "
                        f"seed {seed} ctx {ns.ctx_size}"),
            ("loader:", f"kquant modules {loader['modules']} tensors {loader['tensors']} "
                        f"(r={loader['r']}{' mtp skipped' if loader['mtp'] else ''})"),
            ("stored:", f"{len(loader['stored'])} copies"
                        + ("" if not loader["stored"] else " -- " + ", ".join(loader["stored"][:4]))),
            ("chain:", f"{c} period {p} -> {'LOOPS' if c >= GATE else 'COHERENT'} "
                       f"(gate >= {GATE})"),
            ("sha256:", hashlib.sha256("".join(run_["texts"]).encode()).hexdigest()[:16])]
    if run_["stopped"]:
        rows.append(("stopped:", f"ctrl-c after {run_['tokens']} tokens"))
    print(gray("-" * shutil.get_terminal_size((80, 24)).columns), file=sys.stderr)
    for label, value in rows:
        print(gray(f"{label:<{WIDTH}} {value}"), file=sys.stderr)


# ---------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools/flow-poc.py")
    ap.add_argument("model", help="the GGUF, or a checkpoint directory")
    ap.add_argument("prompt", help="the prompt, or the user message")
    ap.add_argument("--engine", choices=ENGINES, default="vllm-mlx")
    ap.add_argument("-c", "--ctx-size", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=None, help="default unlimited")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("-s", "--seed", type=int, default=None, help="default random")
    ap.add_argument("--chat-template", default="auto",
                    help="auto (from the model), off (raw prompt), or a template path")
    ap.add_argument("--guard", type=int, default=6_000,
                    help="RSS ceiling in MB; shouts on stderr, never kills")
    ns = ap.parse_args(list(argv) if argv is not None else None)

    if ns.seed is not None:
        mx.random.seed(ns.seed)

    path = Path(ns.model).expanduser()
    t0 = now()
    native = path.is_dir()
    if native:
        # no seam: the engine's own loader, on its own checkpoint
        loader = {"engine": ns.engine, "arch": "checkpoint", "modules": 0,
                  "tensors": 0, "stored": [], "r": 0, "mtp": False}
        if ns.engine == "vllm-mlx":
            from mlx_lm import load
            model, tok = load(path)
            runner = VllmMlx(model, tok)
        else:
            from mlx_vlm import load
            model, tok = load(path)
            runner = MlxVlm(model, tok)
    else:
        model, tok, loader = build(path, ns.engine, ns.chat_template)
        runner = (VllmMlx if ns.engine == "vllm-mlx" else MlxVlm)(model, tok)
    load_s = now() - t0
    ns.rss_after_load = mem()[1]

    source = "template" if tok.chat_template else "raw"
    print(f"model:   {path}\nengine:  {ns.engine} ({'native loader' if native else 'gguf seam'})"
          f"\ntemplate: {ns.chat_template} -> {source}\nsampler: "
          f"{'greedy' if ns.temp == 0 else f'temp {ns.temp}'}   seed: "
          f"{'random' if ns.seed is None else ns.seed}\n", file=sys.stderr)
    if source == "template":
        prompt = tok.apply_chat_template([{"role": "user", "content": ns.prompt}],
                                         add_generation_prompt=True, tokenize=False)
    else:
        prompt = ns.prompt

    run_ = run(ns.engine, runner, tok, prompt, ns)
    metrics(checkpoint_size(path), load_s, run_, loader, ns)
    return 130 if run_["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
