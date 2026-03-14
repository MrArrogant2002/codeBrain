# CodeBrain — GPU Comparison & Selection Guide
> **As of March 2026 | All prices are real street prices, not MSRP**

---

## ⚠️ Market Context — Read This First

The GPU market in early 2026 is severely disrupted. The root cause is structural: demand for GDDR7 and GDDR6X memory from AI data centers has consumed supply that would otherwise go to consumer GPUs, driving memory costs to record highs. This affects every card in the comparison below.

Key facts for March 2026:
- The RTX 40-series is **out of production** — only used/grey-market units remain
- RTX 50-series cards are selling **45–75% above MSRP** across the board
- **Price drops are not expected before late 2026** — this is a structural shortage, not a temporary spike
- Founders Edition units at MSRP sell out in **under 10 minutes** when they appear
- Any pricing below should be treated as approximate — check trackers daily

---

## Full GPU Comparison Table

| GPU | Architecture | VRAM | Memory Type | Bandwidth | CUDA Cores | Tensor Cores | TDP | MSRP | Street Price (Mar 2026) | Used Price (Mar 2026) |
|---|---|---|---|---|---|---|---|---|---|---|
| RTX 4090 | Ada Lovelace | 24 GB | GDDR6X | 1,008 GB/s | 16,384 | 512 (4th gen) | 450W | $1,599 | ~$2,755 (new) | ~$2,200 |
| RTX 5090 | Blackwell | 32 GB | GDDR7 | 1,792 GB/s | 21,760 | 680 (5th gen) | 575W | $1,999 | ~$4,072–$4,199 | ~$3,830 |
| RTX 5080 | Blackwell | 16 GB | GDDR7 | 960 GB/s | 10,752 | 336 (5th gen) | 360W | $999 | ~$1,249–$1,499 | ~$1,250 |
| RTX 5070 Ti | Blackwell | 16 GB | GDDR7 | 896 GB/s | 8,960 | 280 (5th gen) | 300W | $749 | ~$999–$1,220 | ~$850 |
| RTX 5070 | Blackwell | 12 GB | GDDR7 | 672 GB/s | 6,144 | 192 (5th gen) | 250W | $549 | ~$595–$650 | ~$500 |
| RTX 5070 Ti SUPER* | Blackwell | 24 GB | GDDR7 | 896 GB/s | 8,960 | 280 (5th gen) | 350W | ~$749 est. | Not yet released | — |

*Leaked specs — not yet available as of March 2026

---

## CodeBrain-Specific Suitability Analysis

Each card is evaluated against the three core CodeBrain hardware demands:

1. **LLM Inference** — Running Nemotron 30B at 4-bit (~18 GB VRAM required per card)
2. **Concurrent Embedding** — Running embedding model (0.5–2 GB) simultaneously with LLM
3. **QLoRA Fine-Tuning** — Training 30B model at 4-bit across available VRAM

---

### RTX 4090 — The Original Plan

| Property | Value |
|---|---|
| VRAM | 24 GB GDDR6X |
| Memory Bandwidth | 1,008 GB/s |
| LLM Inference (30B 4-bit) | ✅ Fits in 24 GB (needs ~18 GB) |
| Concurrent Embedding | ✅ 6 GB headroom for embedding model |
| QLoRA Fine-tuning (30B) | ✅ Tight but works with gradient checkpointing |
| Dual-GPU Setup VRAM | 48 GB total |
| Production Status | ❌ Discontinued — used only |
| Street Price (×1) | ~$2,755 new / ~$2,200 used |
| Street Price (×2) | ~$4,400–$5,510 |
| Warranty | ❌ None on used units |
| PSU Required | 1200W+ for dual-card |

**CodeBrain verdict:** Originally the ideal card. Now a risky buy — out of production, warranty-free, and priced nearly as high as newer alternatives. Used units from unknown sources carry the risk of ex-mining damage. Only worth pursuing if found from a verifiable seller under $1,900/unit.

---

### RTX 5090 — Flagship Blackwell

| Property | Value |
|---|---|
| VRAM | 32 GB GDDR7 |
| Memory Bandwidth | 1,792 GB/s |
| LLM Inference (30B 4-bit) | ✅ Runs with 14 GB to spare |
| Concurrent Embedding | ✅ Ample headroom — can co-run LLM + embedding on one card |
| QLoRA Fine-tuning (30B) | ✅ Best single-card option — full 32 GB available |
| Production Status | ✅ Active — but severely constrained |
| Street Price (×1) | ~$4,072–$4,199 (new AIB) / ~$3,830 used |
| Street Price (×2) | ~$8,000–$8,400 |
| Warranty | ✅ Full manufacturer warranty |
| PSU Required | 1400W+ for dual-card |

**CodeBrain verdict:** The most capable single card for the project. 32 GB GDDR7 means Nemotron 30B runs at 4-bit with comfortable headroom, and the 1,792 GB/s bandwidth directly accelerates FAISS retrieval and embedding throughput. The problem is purely price — at $4,000+ per unit, a dual-card setup approaches $8,400, which is difficult to justify for a workstation research project. A single 5090 is the best solo-card option if budget permits.

---

### RTX 5080 — Best Value in March 2026

| Property | Value |
|---|---|
| VRAM | 16 GB GDDR7 |
| Memory Bandwidth | 960 GB/s |
| LLM Inference (30B 4-bit) | ⚠️ 16 GB is tight — 30B 4-bit needs ~18 GB. Requires careful offloading or aggressive quantization (e.g. GPTQ 3-bit) |
| Concurrent Embedding | ❌ Not on same card as 30B LLM — needs second card |
| QLoRA Fine-tuning (30B) | ⚠️ Possible with gradient checkpointing + batch size 1 |
| Dual-GPU Setup VRAM | 32 GB total |
| Production Status | ✅ Active — improving availability |
| Street Price (×1) | ~$1,249–$1,499 |
| Street Price (×2) | ~$2,498–$2,998 |
| Warranty | ✅ Full warranty |
| PSU Required | 1000W for dual-card |

**CodeBrain verdict:** The most cost-effective option right now. Two RTX 5080s give you 32 GB combined VRAM, active production, full warranty, and the best availability in the high-end tier. The 16 GB per card is a genuine constraint — Nemotron 30B at standard 4-bit quantization requires ~18 GB on a single card, which means either using a more aggressive quantization (3-bit GPTQ, which trades some quality) or splitting the model across both cards with tensor parallelism. The 960 GB/s GDDR7 bandwidth is still a strong upgrade over the 4090's GDDR6X in memory-bound workloads like FAISS and embedding generation. **Recommended for most CodeBrain builds.**

---

### RTX 5070 Ti — Mid-Range Option

| Property | Value |
|---|---|
| VRAM | 16 GB GDDR7 |
| Memory Bandwidth | 896 GB/s |
| LLM Inference (30B 4-bit) | ⚠️ Same 16 GB constraint as 5080 |
| Concurrent Embedding | ❌ Needs second card |
| QLoRA Fine-tuning (30B) | ⚠️ Very tight — batch size 1 only |
| Dual-GPU Setup VRAM | 32 GB total |
| Production Status | ✅ Active — limited supply |
| Street Price (×1) | ~$999–$1,220 |
| Street Price (×2) | ~$1,998–$2,440 |
| Warranty | ✅ Full warranty |
| PSU Required | 900W for dual-card |

**CodeBrain verdict:** Same VRAM as the 5080 but slower bandwidth (896 vs 960 GB/s) and fewer CUDA/Tensor cores. The price saving over dual 5080s is $500–$560, which is meaningful. If the 16 GB VRAM constraint is handled through model splitting or aggressive quantization, dual 5070 Ti cards are a legitimate research-grade setup for CodeBrain. The lower TDP (300W vs 360W) is an added benefit for workstation thermal management.

---

### RTX 5070 — Budget Entry Point

| Property | Value |
|---|---|
| VRAM | 12 GB GDDR7 |
| Memory Bandwidth | 672 GB/s |
| LLM Inference (30B 4-bit) | ❌ 12 GB is insufficient for 30B at any standard quantization |
| LLM Inference (7B 4-bit) | ✅ Works well |
| LLM Inference (20B 4-bit) | ❌ Still insufficient |
| Concurrent Embedding | ✅ Fine for embedding alone |
| QLoRA Fine-tuning (30B) | ❌ Not viable |
| Dual-GPU Setup VRAM | 24 GB total |
| Production Status | ✅ Best availability of any 50-series |
| Street Price (×1) | ~$595–$650 |
| Street Price (×2) | ~$1,190–$1,300 |
| Warranty | ✅ Full warranty |
| PSU Required | 750W for dual-card |

**CodeBrain verdict:** 12 GB VRAM makes it incompatible with the 30B model target at any reasonable quantization. Even with two cards (24 GB combined), Nemotron 30B at 4-bit barely fits and leaves no room for KV-cache during inference. Suitable **only** if the project scope is reduced to DeepSeek Coder 1.3B or GPT-OSS 7B variants. As a prototype or development card, the RTX 5070 is fine. For the full research pipeline with 30B models, it is insufficient.

---

### RTX 5070 Ti SUPER — Upcoming (Not Released)

| Property | Value |
|---|---|
| VRAM | **24 GB GDDR7** (leaked) |
| Memory Bandwidth | 896 GB/s (estimated) |
| LLM Inference (30B 4-bit) | ✅ Fits comfortably |
| Concurrent Embedding | ✅ 6 GB headroom |
| QLoRA Fine-tuning (30B) | ✅ Same as 4090 — tight but viable |
| Dual-GPU Setup VRAM | 48 GB total |
| Production Status | ❌ Not released yet |
| Expected MSRP | ~$749 est. |
| Expected Street Price | Unknown — likely $900–$1,100 |
| Warranty | ✅ When available |

**CodeBrain verdict:** If the leaked specs hold (24 GB GDDR7 at ~$749 MSRP), this becomes the **ideal CodeBrain card** — same VRAM as the RTX 4090 but with GDDR7 bandwidth, Blackwell Tensor cores, full warranty, and active production. Two units would give 48 GB at an estimated $1,800–$2,200 total. **Watch this closely.** Do not build until release if timeline allows — expected sometime mid-2026.

---

## Multi-GPU Configuration Comparison

The following table compares the most viable dual-GPU configurations for CodeBrain:

| Configuration | Total VRAM | Combined Bandwidth | Est. Total Cost | 30B Inference | QLoRA (30B) | Recommended? |
|---|---|---|---|---|---|---|
| 2× RTX 4090 (used) | 48 GB | 2,016 GB/s | ~$4,400–$5,510 | ✅ Yes | ✅ Yes | ⚠️ Risky (no warranty) |
| 1× RTX 5090 | 32 GB | 1,792 GB/s | ~$4,072–$4,199 | ✅ Yes | ✅ Yes | ✅ Best single-card |
| 2× RTX 5080 | 32 GB | 1,920 GB/s | ~$2,498–$2,998 | ⚠️ Split needed | ⚠️ Tight | ✅ Best value |
| 1× RTX 5090 + 1× RTX 5080 | 48 GB | 2,752 GB/s | ~$5,321–$5,698 | ✅ Yes | ✅ Yes | ✅ Best research setup |
| 2× RTX 5070 Ti | 32 GB | 1,792 GB/s | ~$1,998–$2,440 | ⚠️ Split needed | ⚠️ Very tight | ✅ Budget research |
| 2× RTX 5070 Ti SUPER* | 48 GB | 1,792 GB/s | ~$1,800–$2,200 est. | ✅ Yes | ✅ Yes | 🔥 Best if available |
| 2× RTX 5070 | 24 GB | 1,344 GB/s | ~$1,190–$1,300 | ❌ Insufficient | ❌ No | ❌ Not suitable |

*Not yet released — projected specs

---

## VRAM Requirements Recap for CodeBrain Models

| Model | BF16 Full Precision | 8-bit | 4-bit (QLoRA) | Minimum Card |
|---|---|---|---|---|
| DeepSeek Coder 1.3B | ~3 GB | ~1.5 GB | ~1 GB | Any 50-series |
| GPT-OSS 20B | ~40 GB | ~20 GB | ~12 GB | RTX 5070 (single card) |
| Nemotron Nano 30B | ~60 GB | ~30 GB | ~18 GB | RTX 5080 (split) or 5090 (single) |
| Nemotron Nano 30B (fine-tune) | N/A | N/A | ~24–30 GB | Dual 5080 or single 5090 |

---

## Power Supply Requirements

Adding a second GPU dramatically changes PSU requirements. This table covers the full system draw (GPU + Threadripper CPU at load):

| GPU Configuration | GPU TDP Total | CPU TDP | Estimated System Draw | Recommended PSU |
|---|---|---|---|---|
| 1× RTX 5070 Ti | 300W | 280W | ~700W | 1000W Gold |
| 2× RTX 5070 Ti | 600W | 280W | ~1,000W | 1200W Gold |
| 1× RTX 5080 | 360W | 280W | ~750W | 1000W Gold |
| 2× RTX 5080 | 720W | 280W | ~1,100W | 1350W Gold |
| 1× RTX 5090 | 575W | 280W | ~980W | 1200W Gold |
| 1× RTX 5090 + 1× RTX 5080 | 935W | 280W | ~1,350W | 1600W Platinum |
| 2× RTX 4090 (used) | 900W | 280W | ~1,300W | 1600W Platinum |

> Always buy 20–30% above the estimated draw to protect during transient power spikes. Cheap PSUs at high loads are the #1 cause of GPU damage in AI workstations.

---

## Ranked Recommendations for CodeBrain

### Tier 1 — Ideal (Best Performance for the Project)
**1× RTX 5090 + 1× RTX 5080** (~$5,300–$5,700 total)
- 48 GB total VRAM across two cards
- 5090 handles LLM inference + fine-tuning; 5080 handles embedding + retrieval
- Full warranty on both cards
- Best memory bandwidth configuration available

### Tier 2 — Best Value Right Now
**2× RTX 5080** (~$2,500–$3,000 total)
- 32 GB combined VRAM — workable with tensor parallelism for 30B model
- Active production, improving availability, full warranty
- GDDR7 bandwidth benefits FAISS and embedding workloads directly
- Saves ~$2,500+ vs Tier 1

### Tier 3 — Budget Research
**2× RTX 5070 Ti** (~$2,000–$2,440 total)
- 32 GB combined — same VRAM ceiling as 2× 5080
- Lower bandwidth (896 vs 960 GB/s per card) is a measurable but not critical difference for CodeBrain
- Best price-to-VRAM ratio available with active production

### Tier 4 — Wait and Watch
**2× RTX 5070 Ti SUPER** (not yet released)
- 48 GB combined VRAM at an estimated $1,800–$2,200
- If released at MSRP-adjacent pricing, this becomes the obvious winner
- Only viable if your timeline allows 3–6 months of flexibility

### Tier 5 — Only If Found Clean and Cheap
**2× RTX 4090 (used)** (under $1,900/unit from verified source)
- Technically capable — 48 GB total, proven for LLM workloads
- No warranty, out of production, GDDR6X instead of GDDR7
- Avoid unless you find verifiable units at $1,800–$1,900 each

---

## Where to Track GPU Prices and Restocks

| Tracker | URL | Best For |
|---|---|---|
| BestValueGPU | bestvaluegpu.com | Real-time Amazon/eBay price history |
| GPUDeals | gpudeals.net | Comparison across retailers |
| GPU Sniper | gpusniper.com | Restock alerts with 2-minute updates |
| TrackaLacker | trackalacker.com | Deep price history + availability alerts |
| NowInStock | nowinstock.net | Simple restock alerts |

> If you see a Founders Edition 5090 or 5080 at MSRP — buy immediately. They sell out in under 10 minutes.

---

*Document version 1.0 — CodeBrain GPU Selection Guide — March 2026*