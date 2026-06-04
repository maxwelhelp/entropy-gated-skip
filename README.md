# Entropy-Gated Layer Skipping 🆕

**Идея:** большинство токенов простые и не нуждаются в полной глубине.
На каждом слое считаем энтропию attention. Если не изменилась — пропускаем слой.

```
H_l = entropy(softmax(QK^T / sqrt(d)))
if |H_l - H_{l-1}| < ε:
    x_{l+1} = x_l  # skip layer
else:
    x_{l+1} = TransformerLayer(x_l)
```

**Отличие от существующего:**
- Early Exit (мартингал #14): останавливает ВСЮ сеть
- Entropy-Gated: пропускает ОТДЕЛЬНЫЕ слои для ОТДЕЛЬНЫХ токенов
- MoE-роутеры: обучаемые → наш: training-free, энтропия-основанный

**Комбинация:** Martingale (#14) + Dynamic Sharpening (#7) → layer skipping

**План теста:**
1. Взять GPT-2 с output_attentions=True
2. На каждом слое считать per-token entropy
3. Сравнивать с предыдущим слоем
4. Измерять: % пропущенных слоёв, изменение perplexity
