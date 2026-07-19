"""Compare PageBrain PagedAttention and final logits with Hugging Face GPT-2.

This script compares both the prefill path and the cached decode path.  The
same Hugging Face attention module (and therefore the same weights) is used by
both implementations.  Top-1 agreement is reported only for the final
vocabulary logits, where the argmax corresponds to a predicted token.
"""

import argparse
import math
from argparse import Namespace
from dataclasses import dataclass

import torch
from transformers import GPT2LMHeadModel

from pagebrain.block import BlockManager
from pagebrain.cache import CacheManager
from pagebrain.config import PageBrainConfig
from pagebrain.models.gpt2 import PagedGPT2LMHeadModel
from pagebrain.modules import PagedGPT2Attention


DEFAULT_MODEL = "openai-community/gpt2"


@dataclass
class Metrics:
  max_abs_diff: float = 0.0
  sum_abs_diff: float = 0.0
  sum_squared_diff: float = 0.0
  sum_squared_reference: float = 0.0
  violation_count: int = 0
  value_count: int = 0
  allclose: bool = True

  def update(
    self,
    actual: torch.Tensor,
    reference: torch.Tensor,
    rtol: float,
    atol: float,
  ) -> None:
    actual = actual.float()
    reference = reference.float()
    diff = actual - reference
    abs_diff = diff.abs()
    close_mask = torch.isclose(actual, reference, rtol=rtol, atol=atol)

    self.max_abs_diff = max(self.max_abs_diff, abs_diff.max().item())
    self.sum_abs_diff += abs_diff.double().sum().item()
    self.sum_squared_diff += diff.double().square().sum().item()
    self.sum_squared_reference += reference.double().square().sum().item()
    self.violation_count += (~close_mask).sum().item()
    self.value_count += close_mask.numel()
    self.allclose = self.allclose and bool(close_mask.all().item())

  @property
  def mean_abs_diff(self) -> float:
    return self.sum_abs_diff / self.value_count

  @property
  def rmse(self) -> float:
    return math.sqrt(self.sum_squared_diff / self.value_count)

  @property
  def relative_l2_error(self) -> float:
    reference_l2 = math.sqrt(self.sum_squared_reference)
    return math.sqrt(self.sum_squared_diff) / max(reference_l2, 1e-30)

  @property
  def violation_rate(self) -> float:
    return self.violation_count / self.value_count

  def merge(self, other: "Metrics") -> None:
    self.max_abs_diff = max(self.max_abs_diff, other.max_abs_diff)
    self.sum_abs_diff += other.sum_abs_diff
    self.sum_squared_diff += other.sum_squared_diff
    self.sum_squared_reference += other.sum_squared_reference
    self.violation_count += other.violation_count
    self.value_count += other.value_count
    self.allclose = self.allclose and other.allclose


@dataclass
class LogitMetrics(Metrics):
  top1_match_count: int = 0
  token_position_count: int = 0

  def update(
    self,
    actual: torch.Tensor,
    reference: torch.Tensor,
    rtol: float,
    atol: float,
  ) -> None:
    super().update(actual, reference, rtol, atol)
    self.top1_match_count += (
      actual.argmax(dim=-1) == reference.argmax(dim=-1)
    ).sum().item()
    self.token_position_count += actual[..., 0].numel()

  @property
  def top1_agreement(self) -> float:
    return self.top1_match_count / self.token_position_count

  def merge(self, other: "LogitMetrics") -> None:
    super().merge(other)
    self.top1_match_count += other.top1_match_count
    self.token_position_count += other.token_position_count


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Compare PageBrain PagedAttention with Hugging Face GPT-2 attention."
  )
  parser.add_argument(
    "model_name",
    nargs="?",
    default=DEFAULT_MODEL,
    help="Hugging Face GPT-2 checkpoint name or local path.",
  )
  parser.add_argument("--batch-size", type=int, default=2)
  parser.add_argument("--prefill-len", type=int, default=32)
  parser.add_argument("--decode-len", type=int, default=1)
  parser.add_argument("--page-size", type=int, default=16)
  parser.add_argument(
    "--layers",
    default="all",
    help="Attention layer indices to compare, comma-separated or 'all'.",
  )
  parser.add_argument(
    "--device",
    default="cuda" if torch.cuda.is_available() else "cpu",
  )
  parser.add_argument(
    "--dtype",
    choices=("float32", "float16", "bfloat16"),
    default="float32",
  )
  parser.add_argument(
    "--attn-implementation",
    choices=("eager", "sdpa"),
    default="eager",
    help="Hugging Face reference attention implementation.",
  )
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--rtol", type=float, default=1e-4)
  parser.add_argument("--atol", type=float, default=1e-5)
  return parser.parse_args()


def parse_layers(value: str, num_layers: int) -> list[int]:
  if value == "all":
    return list(range(num_layers))

  try:
    layers = [int(layer.strip()) for layer in value.split(",")]
  except ValueError as error:
    raise ValueError("--layers must be 'all' or comma-separated integers") from error

  if not layers or any(layer < 0 or layer >= num_layers for layer in layers):
    raise ValueError(f"layer indices must be between 0 and {num_layers - 1}")
  return layers


def make_positions(
  batch_size: int,
  start: int,
  length: int,
  device: torch.device,
) -> torch.Tensor:
  positions = torch.empty((batch_size, 2), device=device, dtype=torch.long)
  positions[:, 0] = start
  positions[:, 1] = length
  return positions


def make_cache_manager(
  model: GPT2LMHeadModel,
  batch_size: int,
  total_len: int,
  page_size: int,
  device: torch.device,
  dtype: torch.dtype,
) -> CacheManager:
  pages_per_sequence = math.ceil(total_len / page_size)
  args = Namespace(host="", port=0, model=model.config.name_or_path, device=device)
  config = PageBrainConfig(args)
  config.num_blocks = batch_size * pages_per_sequence
  config.num_layers = model.config.n_layer
  config.num_heads = model.config.n_head
  config.d_head = model.config.n_embd // model.config.n_head
  config.page_size = page_size
  config.dtype = dtype
  config.kv_dtype = dtype
  return CacheManager(BlockManager(config), config)


def compare_layer(
  model: GPT2LMHeadModel,
  layer_idx: int,
  hidden_states: torch.Tensor,
  cache_manager: CacheManager,
  prefill_len: int,
  decode_len: int,
  rtol: float,
  atol: float,
) -> tuple[Metrics, Metrics]:
  batch_size = hidden_states.size(0)
  device = hidden_states.device
  base_attn = model.transformer.h[layer_idx].attn
  paged_attn = PagedGPT2Attention(
    base_attn=base_attn,
    layer_idx=layer_idx,
    cache_manager=cache_manager,
    num_heads=model.config.n_head,
    d_head=model.config.n_embd // model.config.n_head,
  ).eval()

  prefill_states = hidden_states[:, :prefill_len].contiguous()
  decode_states = hidden_states[:, prefill_len:].contiguous()
  seq_ids = [f"sequence-{sample_idx}" for sample_idx in range(batch_size)]
  no_cache = make_positions(batch_size, 0, 0, device)
  prefill_pos = make_positions(batch_size, 0, prefill_len, device)
  decode_pos = make_positions(batch_size, prefill_len, decode_len, device)
  prefix_cache = make_positions(batch_size, 0, prefill_len, device)

  # Running HF on the concatenated states gives the reference for both paths.
  # PagedAttention receives the same prefix first so that decode reads it from
  # PageBrain's paged KV cache.
  with torch.inference_mode():
    hf_output = base_attn(hidden_states)[0]
    paged_prefill = paged_attn(prefill_states, seq_ids, prefill_pos, no_cache)
    paged_decode = paged_attn(decode_states, seq_ids, decode_pos, prefix_cache)

  prefill_metrics = Metrics()
  prefill_metrics.update(
    paged_prefill,
    hf_output[:, :prefill_len],
    rtol,
    atol,
  )

  decode_metrics = Metrics()
  decode_metrics.update(
    paged_decode,
    hf_output[:, prefill_len:],
    rtol,
    atol,
  )
  return prefill_metrics, decode_metrics


def compare_final_logits(
  model: GPT2LMHeadModel,
  input_ids: torch.Tensor,
  cache_manager: CacheManager,
  prefill_len: int,
  decode_len: int,
  rtol: float,
  atol: float,
) -> tuple[LogitMetrics, LogitMetrics]:
  batch_size = input_ids.size(0)
  device = input_ids.device
  paged_model = PagedGPT2LMHeadModel(model, cache_manager).eval()

  prefill_ids = input_ids[:, :prefill_len].contiguous()
  decode_ids = input_ids[:, prefill_len:].contiguous()
  seq_ids = [f"logits-sequence-{sample_idx}" for sample_idx in range(batch_size)]
  no_cache = make_positions(batch_size, 0, 0, device)
  prefill_pos = make_positions(batch_size, 0, prefill_len, device)
  decode_pos = make_positions(batch_size, prefill_len, decode_len, device)
  prefix_cache = make_positions(batch_size, 0, prefill_len, device)

  with torch.inference_mode():
    hf_logits = model(input_ids, use_cache=False).logits
    paged_prefill_logits = paged_model(
      prefill_ids,
      seq_ids,
      prefill_pos,
      no_cache,
    )
    paged_decode_logits = paged_model(
      decode_ids,
      seq_ids,
      decode_pos,
      prefix_cache,
    )

  prefill_metrics = LogitMetrics()
  prefill_metrics.update(
    paged_prefill_logits,
    hf_logits[:, :prefill_len],
    rtol,
    atol,
  )

  decode_metrics = LogitMetrics()
  decode_metrics.update(
    paged_decode_logits,
    hf_logits[:, prefill_len:],
    rtol,
    atol,
  )
  return prefill_metrics, decode_metrics


def print_layer_result(phase: str, layer_idx: int, metrics: Metrics) -> None:
  print(
    f"{phase:7s} layer {layer_idx:02d}"
    f" | allclose={metrics.allclose}"
    f" | max diff={metrics.max_abs_diff:.8e}"
    f" | mean diff={metrics.mean_abs_diff:.8e}"
    f" | violations={metrics.violation_count:,}"
    f" ({metrics.violation_rate:.8%})"
  )


def print_summary(name: str, metrics: Metrics, rtol: float, atol: float) -> None:
  print()
  print(f"=== {name} comparison result ===")
  print(f"all close:          {metrics.allclose}")
  print(f"max abs diff:       {metrics.max_abs_diff:.8e}")
  print(f"mean abs diff:      {metrics.mean_abs_diff:.8e}")
  print(f"RMSE:               {metrics.rmse:.8e}")
  print(f"relative L2 error:  {metrics.relative_l2_error:.8e}")
  print(f"violation count:    {metrics.violation_count:,}")
  print(f"violation rate:     {metrics.violation_rate:.8%}")
  print(f"compared values:    {metrics.value_count:,}")
  print(f"rtol:               {rtol}")
  print(f"atol:               {atol}")


def print_logit_result(phase: str, metrics: LogitMetrics) -> None:
  print(
    f"logits {phase:7s}"
    f" | allclose={metrics.allclose}"
    f" | max diff={metrics.max_abs_diff:.8e}"
    f" | mean diff={metrics.mean_abs_diff:.8e}"
    f" | violations={metrics.violation_count:,}"
    f" ({metrics.violation_rate:.8%})"
    f" | top-1={metrics.top1_agreement:.8%}"
  )


def print_logit_summary(
  metrics: LogitMetrics,
  checkpoint: str,
  rtol: float,
  atol: float,
) -> None:
  print()
  print("=== Final logits comparison result ===")
  print(f"checkpoint:         {checkpoint}")
  print(f"all close:          {metrics.allclose}")
  print(f"max abs diff:       {metrics.max_abs_diff:.8e}")
  print(f"mean abs diff:      {metrics.mean_abs_diff:.8e}")
  print(f"RMSE:               {metrics.rmse:.8e}")
  print(f"relative L2 error:  {metrics.relative_l2_error:.8e}")
  print(f"violation count:    {metrics.violation_count:,}")
  print(f"violation rate:     {metrics.violation_rate:.8%}")
  print(f"top-1 agreement:    {metrics.top1_agreement:.8%}")
  print(f"compared logits:    {metrics.value_count:,}")
  print(f"token positions:    {metrics.token_position_count:,}")
  print(f"rtol:               {rtol}")
  print(f"atol:               {atol}")


def main() -> None:
  args = parse_args()
  if args.batch_size <= 0:
    raise ValueError("--batch-size must be positive")
  if args.prefill_len <= 0:
    raise ValueError("--prefill-len must be positive")
  if args.decode_len <= 0:
    raise ValueError("--decode-len must be positive")
  if args.page_size <= 0:
    raise ValueError("--page-size must be positive")

  device = torch.device(args.device)
  dtype = getattr(torch, args.dtype)
  torch.manual_seed(args.seed)
  if device.type == "cuda":
    torch.cuda.manual_seed_all(args.seed)

  model = GPT2LMHeadModel.from_pretrained(
    args.model_name,
    attn_implementation=args.attn_implementation,
  )
  if model.config.model_type != "gpt2":
    raise ValueError(f"expected a GPT-2 checkpoint, got {model.config.model_type!r}")
  model.to(device=device, dtype=dtype)
  model.eval()

  layers = parse_layers(args.layers, model.config.n_layer)
  total_len = args.prefill_len + args.decode_len
  cache_manager = make_cache_manager(
    model,
    args.batch_size,
    total_len,
    args.page_size,
    device,
    dtype,
  )
  input_ids = torch.randint(
    low=0,
    high=model.config.vocab_size,
    size=(args.batch_size, total_len),
    device=device,
    dtype=torch.long,
  )

  print(f"model: {args.model_name}")
  print(f"device: {device}")
  print(f"dtype: {dtype}")
  print(f"attention implementation: {args.attn_implementation}")
  print(f"input shape: ({args.batch_size}, {total_len}, {model.config.n_embd})")
  print(f"prefill/decode length: {args.prefill_len}/{args.decode_len}")
  print(f"page size: {args.page_size}")
  print(f"attention layers: {layers}")
  print("final logits layers: all")

  prefill_total = Metrics()
  decode_total = Metrics()
  for layer_idx in layers:
    hidden_states = torch.randn(
      args.batch_size,
      total_len,
      model.config.n_embd,
      device=device,
      dtype=dtype,
    )
    prefill_metrics, decode_metrics = compare_layer(
      model,
      layer_idx,
      hidden_states,
      cache_manager,
      args.prefill_len,
      args.decode_len,
      args.rtol,
      args.atol,
    )
    prefill_total.merge(prefill_metrics)
    decode_total.merge(decode_metrics)
    print_layer_result("prefill", layer_idx, prefill_metrics)
    print_layer_result("decode", layer_idx, decode_metrics)

  print_summary("Prefill", prefill_total, args.rtol, args.atol)
  print_summary("Decode", decode_total, args.rtol, args.atol)

  logit_cache_manager = make_cache_manager(
    model,
    args.batch_size,
    total_len,
    args.page_size,
    device,
    dtype,
  )
  logit_prefill, logit_decode = compare_final_logits(
    model,
    input_ids,
    logit_cache_manager,
    args.prefill_len,
    args.decode_len,
    args.rtol,
    args.atol,
  )
  logit_total = LogitMetrics()
  logit_total.merge(logit_prefill)
  logit_total.merge(logit_decode)
  print()
  print_logit_result("prefill", logit_prefill)
  print_logit_result("decode", logit_decode)
  print_logit_summary(logit_total, args.model_name, args.rtol, args.atol)


if __name__ == "__main__":
  main()
