"""ENTROPY-GATED SKIP v4 — gating по норме residual, не по энтропии.
Гипотеза: если ‖output - input‖ мала, слой мало что меняет → можно скипнуть.
"""
import torch, torch.nn.functional as F, time, json
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.gpt2.modeling_gpt2 import GPT2Block

device = 'cuda'
print("Loading gpt2... ", end='', flush=True)
tokenizer = AutoTokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    'gpt2', attn_implementation='eager'
).to(device).eval()
blocks = [m for m in model.modules() if isinstance(m, GPT2Block)]
n_layers = len(blocks)
print(f"✓ {n_layers} layers")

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
]

orig_forward = GPT2Block.forward

# ============================================================
# Патч для сбора residual норм
# ============================================================
residual_norms = {}  # (text_idx, layer) -> float

def profiling_forward(self, hidden_states, past_key_values=None, attention_mask=None,
                      encoder_hidden_states=None, encoder_attention_mask=None,
                      use_cache=False, **kwargs):
    result = orig_forward(self, hidden_states, past_key_values, attention_mask,
                         encoder_hidden_states, encoder_attention_mask, use_cache, **kwargs)
    # Сохраняем норму изменения
    if hasattr(self, '_prof_text_idx') and hasattr(self, '_prof_layer'):
        delta_norm = (result - hidden_states).norm().item() / hidden_states.norm().item()
        residual_norms[(self._prof_text_idx, self._prof_layer)] = delta_norm
    return result

GPT2Block.forward = profiling_forward

# Профилируем
print("\n[1] Профилирование residual норм...")
for text_idx, text in enumerate(texts):
    enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=64).to(device)
    for i, block in enumerate(blocks):
        block._prof_text_idx = text_idx
        block._prof_layer = i
    with torch.no_grad():
        model(**enc)

# Анализируем
print(f"\n[2] Residual нормы per-layer (среднее по текстам):")
layer_means = []
for l in range(n_layers):
    means = [residual_norms[(t, l)] for t in range(len(texts)) if (t, l) in residual_norms]
    mn = sum(means) / len(means)
    bar = '█' * int(min(mn * 200, 30))
    layer_means.append(mn)
    # Слои с малой нормой — кандидаты
    tag = '✅ candidate' if mn < 0.02 else ''
    print(f"  layer {l:2d}: ‖Δ‖/‖x‖ = {mn:.4f} {bar:<30s} {tag}")

# Порог: нижние 25% перцентиль
threshold = sorted(layer_means)[len(layer_means)//4]
candidate_layers = {l for l, m in enumerate(layer_means) if m < threshold}
print(f"\n  Threshold: {threshold:.4f}, кандидаты: {sorted(candidate_layers)}")

# ============================================================
# Патч для skip
# ============================================================
def skip_forward(self, hidden_states, past_key_values=None, attention_mask=None,
                 encoder_hidden_states=None, encoder_attention_mask=None,
                 use_cache=False, **kwargs):
    if hasattr(self, '_do_skip') and self._do_skip:
        return hidden_states
    return orig_forward(self, hidden_states, past_key_values, attention_mask,
                        encoder_hidden_states, encoder_attention_mask, use_cache, **kwargs)

GPT2Block.forward = skip_forward

# ============================================================
# Бенчмарк
# ============================================================
print(f"\n[3] Бенчмарк")

def ppl(text):
    enc = tokenizer(text, return_tensors='pt', truncation=True, max_length=64).to(device)
    with torch.no_grad():
        out = model(**enc, labels=enc['input_ids'])
    return torch.exp(out.loss).item()

for block in blocks:
    block._do_skip = False
t0 = time.perf_counter()
ppls_base = [ppl(t) for t in texts]
time_base = time.perf_counter() - t0

for i, block in enumerate(blocks):
    block._do_skip = i in candidate_layers
t0 = time.perf_counter()
ppls_skip = [ppl(t) for t in texts]
time_skip = time.perf_counter() - t0

pb = sum(ppls_base)/len(ppls_base)
ps = sum(ppls_skip)/len(ppls_skip)
print(f"  Baseline PPL: {pb:.1f}  ({time_base:.3f}s)")
print(f"  Skip    PPL: {ps:.1f}  ({time_skip:.3f}s)")
print(f"  Δ PPL:  {(ps-pb)/pb*100:+.1f}%")
print(f"  Δ Time: {(time_base-time_skip)/time_base*100:+.0f}%")

for i in range(len(texts)):
    d = (ppls_skip[i]-ppls_base[i])/ppls_base[i]*100
    print(f"  {i}: base={ppls_base[i]:6.1f} skip={ppls_skip[i]:6.1f} Δ={d:+6.1f}% {'✅' if abs(d)<20 else '❌'}")

# Cleanup
GPT2Block.forward = orig_forward
for block in blocks:
    block._do_skip = False
