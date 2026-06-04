"""ENTROPY-GATED SKIP v3 — skip только MLP, attention всегда работает.
Стратегия: если слой кандидат на skip → пропускаем MLP, но attention делаем всегда.
Это сохраняет KV-поток и cross-token interaction, убирая только позиционные вычисления.
"""
import torch, torch.nn.functional as F, time, json
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.gpt2.modeling_gpt2 import GPT2Block

device = 'cuda'
model_name = 'gpt2'
print(f"Loading {model_name}... ", end='', flush=True)
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    model_name, attn_implementation='eager'
).to(device).eval()
print(f"✓ {model.config.n_layer} layers")

texts = [
    "The weather is nice today and I went for a walk in the park.",
    "The transformer uses multi-head self-attention with query key value projections.",
    "After the walk I had a cup of tea and read a book relaxing afternoon.",
    "Machine learning requires large amounts of training data for good performance.",
    "I like apples and bananas for breakfast every morning before work.",
    "Deep neural networks have revolutionized artificial intelligence recently.",
    "The cat sat on the mat and watched the birds fly by the window.",
    "Quantum mechanics describes particle behavior at atomic and subatomic scale.",
    "Python is a popular language for data science and machine learning.",
    "The brain contains eighty six billion neurons connected by trillions of synapses.",
    "Today I went to the store to buy milk bread eggs and fresh vegetables.",
    "Gradient descent minimizes loss functions in neural network training.",
    "She enjoys reading history and science fiction books on weekends.",
    "The internet changed how people communicate and share information globally.",
    "Backpropagation computes gradients by the chain rule for each weight.",
]

EPSILON = 0.15

# ============================================================
# ШАГ 1: Собираем энтропию
# ============================================================
print("\n[1] Сбор энтропии per-token per-layer...")

all_token_entropy = []
for text_idx, text in enumerate(texts):
    enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=64).to(device)
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    per_layer = []
    for layer_attn in out.attentions:
        eps = 1e-9
        ent = -(layer_attn * (layer_attn + eps).log()).sum(-1)
        per_token = ent.mean(dim=1).squeeze(0)
        per_layer.append(per_token)
    all_token_entropy.append(per_layer)

n_layers = len(all_token_entropy[0])
print(f"  Собрано: {len(all_token_entropy)} текстов × {n_layers} слоёв")

# ============================================================
# ШАГ 2: Анализ стабилизации
# ============================================================
print("\n[2] Анализ...")

layer_stable_frac = []
for l in range(n_layers - 1):
    stable, total = 0, 0
    for text_ent in all_token_entropy:
        seq_len = text_ent[l].shape[0]
        for t in range(seq_len):
            if abs(text_ent[l+1][t].item() - text_ent[l][t].item()) < EPSILON:
                stable += 1
            total += 1
    frac = stable / total
    layer_stable_frac.append(frac)
    bar = '█' * int(frac * 30)
    tag = '✅ skip MLP' if frac > 0.5 else '  keep'
    print(f"  layer {l:2d}→{l+1:2d}: {frac*100:4.0f}% |{bar:<30s}| {tag}")

# Слои для skip MLP: где энтропия стабильна
skip_mlp_layers = {l + 1 for l, f in enumerate(layer_stable_frac) if f > 0.5}
print(f"\n  Skip MLP на слоях: {sorted(skip_mlp_layers)}")

# ============================================================
# ШАГ 3: ПАТЧ — skip только MLP
# ============================================================
print("\n[3] Патч GPT2Block (skip MLP)...")

orig_forward = GPT2Block.forward

def patched_forward(self, hidden_states, past_key_values=None, attention_mask=None,
                    encoder_hidden_states=None, encoder_attention_mask=None,
                    use_cache=False, **kwargs):
    """Skip MLP: attention всегда, MLP только если не в skip-списке."""
    if not hasattr(self, '_skip_mlp') or not self._skip_mlp:
        return orig_forward(self, hidden_states, past_key_values, attention_mask,
                           encoder_hidden_states, encoder_attention_mask, use_cache, **kwargs)
    
    # ATTENTION (всегда)
    residual = hidden_states
    hidden_states = self.ln_1(hidden_states)
    attn_output, _ = self.attn(hidden_states, past_key_values=past_key_values,
                               attention_mask=attention_mask, use_cache=use_cache, **kwargs)
    hidden_states = attn_output + residual
    
    # SKIP MLP: возвращаем hidden_states без MLP
    return hidden_states

GPT2Block.forward = patched_forward

blocks = [m for m in model.modules() if isinstance(m, GPT2Block)]

# ============================================================
# ШАГ 4: БЕНЧМАРК
# ============================================================
print("\n[4] Бенчмарк\n")

def compute_ppl(text):
    enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=64).to(device)
    with torch.no_grad():
        out = model(**enc, labels=enc['input_ids'])
    return torch.exp(out.loss).item()

# Baseline
for block in blocks:
    block._skip_mlp = False
t0 = time.perf_counter()
ppls_base = [compute_ppl(t) for t in texts]
time_base = time.perf_counter() - t0

# Skip MLP
for i, block in enumerate(blocks):
    block._skip_mlp = i in skip_mlp_layers
t0 = time.perf_counter()
ppls_gated = [compute_ppl(t) for t in texts]
time_gated = time.perf_counter() - t0

ppl_base = sum(ppls_base) / len(ppls_base)
ppl_gated = sum(ppls_gated) / len(ppls_gated)
delta_ppl = (ppl_gated - ppl_base) / ppl_base * 100
delta_time = (time_base - time_gated) / time_base * 100

print(f"  {'Метод':<20s} {'PPL':>8s} {'Время':>10s}")
print(f"  {'─'*20} {'─'*8} {'─'*10}")
print(f"  {'Baseline':<20s} {ppl_base:>8.1f} {time_base:>8.2f}s")
print(f"  {'Skip MLP':<20s} {ppl_gated:>8.1f} {time_gated:>8.2f}s")
print(f"\n  Δ PPL:  {delta_ppl:+.1f}% {'✅' if abs(delta_ppl) < 15 else '❌'}")
print(f"  Δ Time: {delta_time:+.0f}% {'✅' if delta_time > 0 else '❌'}")

print(f"\n  Per-text breakdown:")
good, bad = 0, 0
for i, (bp, gp) in enumerate(zip(ppls_base, ppls_gated)):
    d = (gp - bp) / bp * 100
    sym = '✅' if abs(d) < 20 else '❌'
    if abs(d) < 20: good += 1
    else: bad += 1
    print(f"  {i:2d}: base={bp:6.1f} skip={gp:6.1f} Δ={d:+6.1f}% {sym}")
print(f"\n  В норме: {good}/{len(texts)} текстов")

results = {
    'epsilon': EPSILON,
    'baseline_ppl': round(ppl_base, 1),
    'skip_mlp_ppl': round(ppl_gated, 1),
    'delta_ppl_pct': round(delta_ppl, 1),
    'baseline_time_s': round(time_base, 3),
    'gated_time_s': round(time_gated, 3),
    'delta_time_pct': round(delta_time, 1),
    'layers_skip_mlp': sorted(skip_mlp_layers),
    'texts_in_norm': f"{good}/{len(texts)}",
}

with open('test_results.json', 'w') as f:
    json.dump(results, f, indent=2)

GPT2Block.forward = orig_forward
print(f"\n  Сохранено: test_results.json")
