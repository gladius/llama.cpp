// Membrane: Neural Memory Substrate for Frozen LLMs
//
// Extends attention with external memory K/V tensors.
// Memory K/V is concatenated with cache K/V at each attention layer.
// SSM layers are unaffected — they process the query naturally.

#include "membrane_attn.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstring>
#include <cmath>

// membrane_context methods

int membrane_context::find_layer(int il) const {
    for (int i = 0; i < (int)layers.size(); i++) {
        if (layers[i].layer_id == il) return i;
    }
    return -1;
}

bool membrane_context::has_layer(int il) const {
    return find_layer(il) >= 0;
}

ggml_tensor * membrane_context::get_k(int il) const {
    int idx = find_layer(il);
    return idx >= 0 ? layers[idx].k : nullptr;
}

ggml_tensor * membrane_context::get_v(int il) const {
    int idx = find_layer(il);
    return idx >= 0 ? layers[idx].v : nullptr;
}

// Initialize membrane — discover attention layers from model
membrane_context * membrane_init(const llama_model & model, bool v_trans_flag) {
    auto * mem = new membrane_context();
    mem->v_trans = v_trans_flag;

    const auto & hparams = model.hparams;

    // Discover which layers are full attention (not SSM/recurrent)
    // In Qwen3.5: layers 3, 7, 11, 15, 19, 23
    for (uint32_t il = 0; il < hparams.n_layer; il++) {
        // Check if this layer has attention weights (KV heads > 0 and is not a recurrent layer)
        // The hybrid model's filter determines which layers are attention vs recurrent
        if (model.layers[il].wk != nullptr && model.layers[il].wv != nullptr) {
            membrane_layer_kv lkv;
            lkv.layer_id = (int32_t)il;
            lkv.k = nullptr;
            lkv.v = nullptr;
            mem->layers.push_back(lkv);
        }
    }

    LLAMA_LOG_INFO("%s: found %zu attention layers for membrane\n", __func__, mem->layers.size());
    for (auto & l : mem->layers) {
        LLAMA_LOG_INFO("%s:   layer %d\n", __func__, l.layer_id);
    }

    return mem;
}

// Extract K/V from the KV cache after processing memory text
bool membrane_extract(
        llama_context * ctx,
        int32_t seq_id,
        membrane_context * mem) {

    if (!mem || !ctx) return false;

    // Clear any existing data
    membrane_clear(mem);

    const auto & model  = ctx->get_model();
    const auto & hparams = model.hparams;

    // Get the memory (hybrid for Qwen3.5)
    auto * memory = ctx->get_memory();
    if (!memory) {
        LLAMA_LOG_ERROR("%s: no memory in context\n", __func__);
        return false;
    }

    // Cast to hybrid memory to access the KV cache
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(memory);
    if (!hybrid) {
        LLAMA_LOG_ERROR("%s: memory is not hybrid (expected for Qwen3.5)\n", __func__);
        return false;
    }

    auto * kv = hybrid->get_mem_attn();
    if (!kv) {
        LLAMA_LOG_ERROR("%s: no attention memory\n", __func__);
        return false;
    }

    // Find how many tokens are in this sequence
    int32_t pos_max = kv->seq_pos_max(seq_id);
    if (pos_max < 0) {
        LLAMA_LOG_ERROR("%s: sequence %d has no data\n", __func__, seq_id);
        return false;
    }
    int32_t n_tokens = pos_max + 1;
    mem->n_tokens = n_tokens;

    LLAMA_LOG_INFO("%s: extracting %d tokens from seq %d across %zu attention layers\n",
        __func__, n_tokens, seq_id, mem->layers.size());

    // Determine K/V dimensions
    const int64_t n_embd_head_k = hparams.n_embd_head_k;
    const int64_t n_embd_head_v = hparams.n_embd_head_v;

    // Calculate total tensor memory needed
    size_t total_bytes = 0;
    for (auto & l : mem->layers) {
        int64_t n_head_kv_l = hparams.n_head_kv(l.layer_id);
        // K: [n_embd_head_k, n_head_kv, n_tokens]
        size_t k_bytes = n_embd_head_k * n_head_kv_l * n_tokens * sizeof(float);
        // V: same total elements
        size_t v_bytes = n_embd_head_v * n_head_kv_l * n_tokens * sizeof(float);
        total_bytes += k_bytes + v_bytes;
    }

    // Create ggml context for membrane tensors
    // layers * 2 (K+V) + 1 (mask_zeros)
    ggml_init_params params = {
        /*.mem_size   =*/ (mem->layers.size() * 2 + 1) * ggml_tensor_overhead() + 256,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context * ctx_mem = ggml_init(params);
    if (!ctx_mem) {
        LLAMA_LOG_ERROR("%s: failed to create ggml context\n", __func__);
        return false;
    }
    mem->ctxs.emplace_back(ctx_mem);

    // Create tensors
    for (auto & l : mem->layers) {
        int64_t n_head_kv_l = hparams.n_head_kv(l.layer_id);

        // K: always [n_embd_head_k, n_head_kv, n_tokens]
        l.k = ggml_new_tensor_3d(ctx_mem, GGML_TYPE_F32, n_embd_head_k, n_head_kv_l, n_tokens);

        if (mem->v_trans) {
            // V transposed: [n_tokens, n_head_kv, n_embd_head_v]
            l.v = ggml_new_tensor_3d(ctx_mem, GGML_TYPE_F32, n_tokens, n_head_kv_l, n_embd_head_v);
        } else {
            // V not transposed: [n_embd_head_v, n_head_kv, n_tokens]
            l.v = ggml_new_tensor_3d(ctx_mem, GGML_TYPE_F32, n_embd_head_v, n_head_kv_l, n_tokens);
        }
    }

    // Pre-allocate zeros mask for attention extension
    // Shape: [n_tokens, max_batch, 1, 1] where max_batch = 2048 (generous)
    // All zeros = "attend to all memory positions"
    int max_batch = 2048;
    mem->mask_zeros = ggml_new_tensor_4d(ctx_mem, GGML_TYPE_F32, n_tokens, max_batch, 1, 1);
    ggml_set_name(mem->mask_zeros, "membrane_mask_zeros");

    // Allocate buffer on CPU
    auto * buft = ggml_backend_cpu_buffer_type();
    auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_mem, buft);
    if (!buf) {
        LLAMA_LOG_ERROR("%s: failed to allocate buffer\n", __func__);
        return false;
    }
    mem->bufs.emplace_back(buf);

    // Zero the mask (0.0 = attend to all memory positions)
    ggml_backend_buffer_clear(buf, 0);

    // Extract K/V data from cache
    // We need to read from the cache's backend tensors
    // The KV cache stores data in its internal format (possibly f16)
    // We'll read and convert to f32

    for (auto & l : mem->layers) {
        int64_t n_head_kv_l  = hparams.n_head_kv(l.layer_id);
        int64_t n_embd_k_gqa = n_embd_head_k * n_head_kv_l;
        int64_t n_embd_v_gqa = n_embd_head_v * n_head_kv_l;

        // Read K from cache
        // Cache K layout: [n_embd_k_gqa, kv_size] where kv_size >= n_tokens
        // We need positions 0..n_tokens
        {
            // Read raw cache data
            size_t kv_size = kv->get_size();
            size_t row_bytes = ggml_row_size(GGML_TYPE_F16, n_embd_k_gqa); // cache typically stores f16
            std::vector<uint8_t> raw(row_bytes * n_tokens);

            // Get the underlying cache tensor for this layer
            // We'll use init_full() to get a context that gives us access
            auto mctx = kv->init_full();
            auto * kv_ctx = dynamic_cast<llama_kv_cache_context *>(mctx.get());
            if (!kv_ctx) {
                LLAMA_LOG_ERROR("%s: failed to get KV cache context\n", __func__);
                return false;
            }

            // Create a temporary ggml context for the view
            ggml_init_params view_params = { 2 * ggml_tensor_overhead() + 256, NULL, true };
            auto * view_ctx = ggml_init(view_params);

            ggml_tensor * cache_k = kv_ctx->get_k(view_ctx, l.layer_id);
            ggml_tensor * cache_v = kv_ctx->get_v(view_ctx, l.layer_id);

            if (!cache_k || !cache_v) {
                LLAMA_LOG_ERROR("%s: failed to get cache tensors for layer %d\n", __func__, l.layer_id);
                ggml_free(view_ctx);
                return false;
            }

            // Read K data: cache_k is [n_embd_head_k, n_head_kv, n_kv, n_stream]
            // We want the first n_tokens along dim 2
            size_t k_total = n_embd_head_k * n_head_kv_l * n_tokens;
            std::vector<float> k_f32(k_total);

            if (cache_k->type == GGML_TYPE_F16) {
                // Read f16 and convert to f32
                size_t n_kv = cache_k->ne[2];
                size_t f16_per_row = n_embd_head_k * n_head_kv_l;
                std::vector<ggml_fp16_t> k_f16(f16_per_row * n_kv);
                ggml_backend_tensor_get(cache_k->view_src ? cache_k->view_src : cache_k,
                    k_f16.data(),
                    cache_k->view_offs,
                    f16_per_row * n_tokens * sizeof(ggml_fp16_t));
                for (size_t i = 0; i < (size_t)(f16_per_row * n_tokens); i++) {
                    k_f32[i] = ggml_fp16_to_fp32(k_f16[i]);
                }
            } else {
                // Assume f32
                ggml_backend_tensor_get(cache_k->view_src ? cache_k->view_src : cache_k,
                    k_f32.data(),
                    cache_k->view_offs,
                    k_total * sizeof(float));
            }

            // Write to membrane K tensor
            ggml_backend_tensor_set(l.k, k_f32.data(), 0, k_total * sizeof(float));

            // Read V data — layout depends on v_trans
            size_t v_total = n_embd_head_v * n_head_kv_l * n_tokens;
            std::vector<float> v_f32(v_total);

            if (cache_v->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> v_f16(v_total);
                ggml_backend_tensor_get(cache_v->view_src ? cache_v->view_src : cache_v,
                    v_f16.data(),
                    cache_v->view_offs,
                    v_total * sizeof(ggml_fp16_t));
                for (size_t i = 0; i < v_total; i++) {
                    v_f32[i] = ggml_fp16_to_fp32(v_f16[i]);
                }
            } else {
                ggml_backend_tensor_get(cache_v->view_src ? cache_v->view_src : cache_v,
                    v_f32.data(),
                    cache_v->view_offs,
                    v_total * sizeof(float));
            }

            ggml_backend_tensor_set(l.v, v_f32.data(), 0, v_total * sizeof(float));

            ggml_free(view_ctx);
        }

        LLAMA_LOG_INFO("%s: layer %d: K=[%lld,%lld,%d] V=[%lld,%lld,%lld] (%zu bytes)\n",
            __func__, l.layer_id,
            (long long)l.k->ne[0], (long long)l.k->ne[1], n_tokens,
            (long long)l.v->ne[0], (long long)l.v->ne[1], (long long)l.v->ne[2],
            ggml_nbytes(l.k) + ggml_nbytes(l.v));
    }

    mem->active = true;

    size_t total_mem = 0;
    for (auto & l : mem->layers) {
        total_mem += ggml_nbytes(l.k) + ggml_nbytes(l.v);
    }
    LLAMA_LOG_INFO("%s: extracted %d tokens, total %.1f KB\n",
        __func__, n_tokens, total_mem / 1024.0);

    return true;
}

void membrane_clear(membrane_context * mem) {
    if (!mem) return;

    for (auto & l : mem->layers) {
        l.k = nullptr;
        l.v = nullptr;
    }

    mem->ctxs.clear();
    mem->bufs.clear();
    mem->n_tokens = 0;
    mem->active = false;
}

void membrane_free(membrane_context * mem) {
    if (!mem) return;
    membrane_clear(mem);
    delete mem;
}

// Merge two membrane contexts into a new one.
// K/V from both are concatenated along the token dimension at each layer.
// Both must have the same layer structure (same model).
membrane_context * membrane_merge(
        const membrane_context * a,
        const membrane_context * b) {

    if (!a || !b) return nullptr;
    if (!a->active || !b->active) return nullptr;
    if (a->layers.size() != b->layers.size()) {
        LLAMA_LOG_ERROR("%s: layer count mismatch: %zu vs %zu\n",
            __func__, a->layers.size(), b->layers.size());
        return nullptr;
    }

    auto * merged = new membrane_context();
    merged->v_trans = a->v_trans;

    int32_t n_a = a->n_tokens;
    int32_t n_b = b->n_tokens;
    merged->n_tokens = n_a + n_b;

    // Set up layer structure
    for (size_t i = 0; i < a->layers.size(); i++) {
        membrane_layer_kv lkv;
        lkv.layer_id = a->layers[i].layer_id;
        merged->layers.push_back(lkv);
    }

    // Calculate total memory needed
    size_t n_tensors = merged->layers.size() * 2 + 1; // K+V per layer + mask
    ggml_init_params params = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead() + 256,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context * ctx_mem = ggml_init(params);
    if (!ctx_mem) {
        delete merged;
        return nullptr;
    }
    merged->ctxs.emplace_back(ctx_mem);

    // Create merged tensors
    for (size_t i = 0; i < merged->layers.size(); i++) {
        ggml_tensor * ak = a->layers[i].k;
        ggml_tensor * bk = b->layers[i].k;

        // K: concat along dim 2 (token dimension)
        // Both are [n_embd_head_k, n_head_kv, n_tokens_x]
        merged->layers[i].k = ggml_new_tensor_3d(ctx_mem, GGML_TYPE_F32,
            ak->ne[0], ak->ne[1], n_a + n_b);

        ggml_tensor * av = a->layers[i].v;
        ggml_tensor * bv = b->layers[i].v;

        if (merged->v_trans) {
            // V transposed: [n_tokens, n_head_kv, n_embd_head_v]
            merged->layers[i].v = ggml_new_tensor_3d(ctx_mem, GGML_TYPE_F32,
                n_a + n_b, av->ne[1], av->ne[2]);
        } else {
            // V: [n_embd_head_v, n_head_kv, n_tokens]
            merged->layers[i].v = ggml_new_tensor_3d(ctx_mem, GGML_TYPE_F32,
                av->ne[0], av->ne[1], n_a + n_b);
        }
    }

    // Mask zeros for combined tokens
    int max_batch = 2048;
    merged->mask_zeros = ggml_new_tensor_4d(ctx_mem, GGML_TYPE_F32,
        n_a + n_b, max_batch, 1, 1);

    // Allocate buffer
    auto * buft = ggml_backend_cpu_buffer_type();
    auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_mem, buft);
    if (!buf) {
        delete merged;
        return nullptr;
    }
    merged->bufs.emplace_back(buf);

    // Zero everything (mask needs to be zeros)
    ggml_backend_buffer_clear(buf, 0);

    // Copy K/V data from both sources
    for (size_t i = 0; i < merged->layers.size(); i++) {
        ggml_tensor * ak = a->layers[i].k;
        ggml_tensor * bk = b->layers[i].k;
        ggml_tensor * mk = merged->layers[i].k;

        // K: [n_embd_head_k, n_head_kv, n_tokens]
        // Copy a's tokens, then b's tokens along dim 2
        size_t k_row_bytes = ak->ne[0] * ak->ne[1] * sizeof(float);
        size_t a_k_bytes = k_row_bytes * n_a;
        size_t b_k_bytes = k_row_bytes * n_b;

        std::vector<float> tmp_a(ak->ne[0] * ak->ne[1] * n_a);
        std::vector<float> tmp_b(bk->ne[0] * bk->ne[1] * n_b);
        ggml_backend_tensor_get(ak, tmp_a.data(), 0, a_k_bytes);
        ggml_backend_tensor_get(bk, tmp_b.data(), 0, b_k_bytes);
        ggml_backend_tensor_set(mk, tmp_a.data(), 0, a_k_bytes);
        ggml_backend_tensor_set(mk, tmp_b.data(), a_k_bytes, b_k_bytes);

        // V: same approach
        ggml_tensor * av = a->layers[i].v;
        ggml_tensor * bv = b->layers[i].v;
        ggml_tensor * mv = merged->layers[i].v;

        if (merged->v_trans) {
            // V transposed: [n_tokens, n_head_kv, n_embd_head_v]
            // Tokens are in dim 0 — need to interleave rows
            // Each "row" is one token: size = sizeof(float) * 1 (dim0 stride is sizeof(float))
            // But the layout is [n_tokens, n_head_kv, n_embd_head_v]
            // Contiguous along dim 0, so first n_a floats are a's tokens for head 0, embd 0
            // We need to copy per-head-per-embd slices
            size_t n_head = av->ne[1];
            size_t n_embd = av->ne[2];
            for (size_t e = 0; e < n_embd; e++) {
                for (size_t h = 0; h < n_head; h++) {
                    size_t a_off = (e * n_head + h) * n_a * sizeof(float);
                    size_t b_off = (e * n_head + h) * n_b * sizeof(float);
                    size_t m_off_a = (e * n_head + h) * (n_a + n_b) * sizeof(float);
                    size_t m_off_b = m_off_a + n_a * sizeof(float);

                    std::vector<float> va(n_a), vb(n_b);
                    ggml_backend_tensor_get(av, va.data(), a_off, n_a * sizeof(float));
                    ggml_backend_tensor_get(bv, vb.data(), b_off, n_b * sizeof(float));
                    ggml_backend_tensor_set(mv, va.data(), m_off_a, n_a * sizeof(float));
                    ggml_backend_tensor_set(mv, vb.data(), m_off_b, n_b * sizeof(float));
                }
            }
        } else {
            // V not transposed: [n_embd_head_v, n_head_kv, n_tokens]
            // Same as K — concat along last dimension
            size_t v_row_bytes = av->ne[0] * av->ne[1] * sizeof(float);
            size_t a_v_bytes = v_row_bytes * n_a;
            size_t b_v_bytes = v_row_bytes * n_b;

            std::vector<float> va(av->ne[0] * av->ne[1] * n_a);
            std::vector<float> vb(bv->ne[0] * bv->ne[1] * n_b);
            ggml_backend_tensor_get(av, va.data(), 0, a_v_bytes);
            ggml_backend_tensor_get(bv, vb.data(), 0, b_v_bytes);
            ggml_backend_tensor_set(mv, va.data(), 0, a_v_bytes);
            ggml_backend_tensor_set(mv, vb.data(), a_v_bytes, b_v_bytes);
        }
    }

    merged->active = true;

    LLAMA_LOG_INFO("%s: merged %d + %d = %d tokens across %zu layers\n",
        __func__, n_a, n_b, merged->n_tokens, merged->layers.size());

    return merged;
}

// Graph building: concatenate membrane K with cache K
ggml_tensor * membrane_concat_k(
        ggml_context * ctx0,
        ggml_tensor  * cache_k,
        const membrane_context * mem,
        int il) {

    if (!mem || !mem->active) return cache_k;

    ggml_tensor * mem_k = mem->get_k(il);
    if (!mem_k) return cache_k;

    // cache_k: [n_embd_head_k, n_head_kv, n_kv, n_stream]
    // mem_k:   [n_embd_head_k, n_head_kv, n_mem]  (3D)
    // Need to make mem_k 4D to match: [n_embd_head_k, n_head_kv, n_mem, 1]

    ggml_tensor * mem_k_4d = ggml_reshape_4d(ctx0, mem_k,
        mem_k->ne[0], mem_k->ne[1], mem_k->ne[2], 1);

    // Cast to match cache type (cache is typically f16, membrane stores f32)
    if (mem_k_4d->type != cache_k->type) {
        mem_k_4d = ggml_cast(ctx0, mem_k_4d, cache_k->type);
    }

    // Concat along dim 2 (the sequence/position dimension)
    // Result: [n_embd_head_k, n_head_kv, n_kv + n_mem, n_stream]
    return ggml_concat(ctx0, cache_k, mem_k_4d, 2);
}

// Graph building: concatenate membrane V with cache V
ggml_tensor * membrane_concat_v(
        ggml_context * ctx0,
        ggml_tensor  * cache_v,
        const membrane_context * mem,
        int il) {

    if (!mem || !mem->active) return cache_v;

    ggml_tensor * mem_v = mem->get_v(il);
    if (!mem_v) return cache_v;

    // Determine if V is transposed by checking the cache tensor layout
    const bool v_trans = cache_v->nb[1] > cache_v->nb[2];

    // Make mem_v 4D
    ggml_tensor * mem_v_4d = ggml_reshape_4d(ctx0, mem_v,
        mem_v->ne[0], mem_v->ne[1], mem_v->ne[2], 1);

    // Cast to match cache type
    if (mem_v_4d->type != cache_v->type) {
        mem_v_4d = ggml_cast(ctx0, mem_v_4d, cache_v->type);
    }

    if (v_trans) {
        // cache_v: [n_kv, n_head_kv, n_embd_head_v, n_stream]
        // mem_v:   [n_mem, n_head_kv, n_embd_head_v, 1]
        // Concat along dim 0
        return ggml_concat(ctx0, cache_v, mem_v_4d, 0);
    } else {
        // cache_v: [n_embd_head_v, n_head_kv, n_kv, n_stream]
        // mem_v:   [n_embd_head_v, n_head_kv, n_mem, 1]
        // Concat along dim 2
        return ggml_concat(ctx0, cache_v, mem_v_4d, 2);
    }
}

// Graph building: extend attention mask to cover memory tokens
ggml_tensor * membrane_extend_mask(
        ggml_context * ctx0,
        ggml_tensor  * cache_mask,
        const membrane_context * mem) {

    if (!mem || !mem->active || mem->n_tokens == 0 || !mem->mask_zeros) return cache_mask;

    // cache_mask: [n_kv, n_batch, 1, n_stream] (or converted type)
    // mask_zeros: [n_mem, max_batch, 1, 1] - pre-allocated all zeros
    // We need a view of mask_zeros matching [n_mem, n_batch, 1, n_stream]
    // Then concat to get [n_kv + n_mem, n_batch, 1, n_stream]

    int64_t n_mem    = mem->n_tokens;
    int64_t n_batch  = cache_mask->ne[1];
    int64_t n_stream = cache_mask->ne[3];

    // Create a view of the pre-allocated zeros with the right batch size
    ggml_tensor * mem_mask = ggml_view_4d(ctx0, mem->mask_zeros,
        n_mem, n_batch, 1, n_stream,
        mem->mask_zeros->nb[1],
        mem->mask_zeros->nb[2],
        mem->mask_zeros->nb[3],
        0);
    ggml_set_name(mem_mask, "membrane_mask_view");

    // Cast mask to match cache mask type if needed
    if (mem_mask->type != cache_mask->type) {
        mem_mask = ggml_cast(ctx0, mem_mask, cache_mask->type);
    }

    // Concat: [cache_mask; mem_mask] along dim 0
    return ggml_concat(ctx0, cache_mask, mem_mask, 0);
}

// ════════════════════════════════════════════════════
// Serialization — save/load membrane to/from byte buffer
// ════════════════════════════════════════════════════

// Binary format:
//   Header:
//     uint32_t magic = 0x4D454D42 ("MEMB")
//     uint32_t version = 1
//     int32_t  n_tokens
//     int32_t  n_layers
//     uint8_t  v_trans (0 or 1)
//   Per-layer:
//     int32_t  layer_id
//     int64_t  k_ne[3]  (K tensor dimensions)
//     int64_t  v_ne[3]  (V tensor dimensions)
//     float[]  k_data   (k_ne[0] * k_ne[1] * k_ne[2] floats)
//     float[]  v_data   (v_ne[0] * v_ne[1] * v_ne[2] floats)

static const uint32_t MEMBRANE_MAGIC   = 0x4D454D42; // "MEMB"
static const uint32_t MEMBRANE_VERSION = 1;

size_t membrane_serialize_size(const membrane_context * mem) {
    if (!mem) return 0;

    // Header: magic(4) + version(4) + n_tokens(4) + n_layers(4) + v_trans(1) = 17
    size_t total = 17;

    for (const auto & l : mem->layers) {
        // layer_id(4) + k_ne(24) + v_ne(24) = 52
        total += 52;

        // K data
        if (l.k) {
            total += ggml_nbytes(l.k);
        }
        // V data
        if (l.v) {
            total += ggml_nbytes(l.v);
        }
    }

    return total;
}

bool membrane_serialize(const membrane_context * mem, uint8_t * buf, size_t buf_size) {
    if (!mem || !buf) return false;

    size_t needed = membrane_serialize_size(mem);
    if (buf_size < needed) {
        LLAMA_LOG_ERROR("%s: buffer too small (%zu < %zu)\n", __func__, buf_size, needed);
        return false;
    }

    size_t off = 0;
    auto write = [&](const void * data, size_t n) {
        memcpy(buf + off, data, n);
        off += n;
    };

    // Header
    write(&MEMBRANE_MAGIC, 4);
    write(&MEMBRANE_VERSION, 4);
    write(&mem->n_tokens, 4);
    int32_t n_layers = (int32_t)mem->layers.size();
    write(&n_layers, 4);
    uint8_t vt = mem->v_trans ? 1 : 0;
    write(&vt, 1);

    // Per-layer
    for (const auto & l : mem->layers) {
        write(&l.layer_id, 4);

        if (l.k) {
            write(l.k->ne, 3 * sizeof(int64_t));
            // Read tensor data from backend
            size_t k_bytes = ggml_nbytes(l.k);
            ggml_backend_tensor_get(l.k, buf + off, 0, k_bytes);
            off += k_bytes;
        } else {
            int64_t zeros[3] = {0, 0, 0};
            write(zeros, 3 * sizeof(int64_t));
        }

        if (l.v) {
            write(l.v->ne, 3 * sizeof(int64_t));
            size_t v_bytes = ggml_nbytes(l.v);
            ggml_backend_tensor_get(l.v, buf + off, 0, v_bytes);
            off += v_bytes;
        } else {
            int64_t zeros[3] = {0, 0, 0};
            write(zeros, 3 * sizeof(int64_t));
        }
    }

    LLAMA_LOG_INFO("%s: serialized %d tokens, %d layers, %zu bytes\n",
        __func__, mem->n_tokens, n_layers, off);
    return true;
}

membrane_context * membrane_deserialize(const uint8_t * buf, size_t buf_size) {
    if (!buf || buf_size < 17) return nullptr;

    size_t off = 0;
    auto read = [&](void * dst, size_t n) -> bool {
        if (off + n > buf_size) return false;
        memcpy(dst, buf + off, n);
        off += n;
        return true;
    };

    // Header
    uint32_t magic, version;
    int32_t n_tokens, n_layers;
    uint8_t vt;

    if (!read(&magic, 4) || magic != MEMBRANE_MAGIC) {
        LLAMA_LOG_ERROR("%s: bad magic (expected 0x%08X)\n", __func__, MEMBRANE_MAGIC);
        return nullptr;
    }
    if (!read(&version, 4) || version != MEMBRANE_VERSION) {
        LLAMA_LOG_ERROR("%s: unsupported version %d\n", __func__, version);
        return nullptr;
    }
    if (!read(&n_tokens, 4)) return nullptr;
    if (!read(&n_layers, 4)) return nullptr;
    if (!read(&vt, 1)) return nullptr;

    auto * mem = new membrane_context();
    mem->n_tokens = n_tokens;
    mem->v_trans = (vt != 0);

    // Create ggml context for tensors
    ggml_init_params params = {
        (size_t)(n_layers * 2 + 1) * ggml_tensor_overhead() + 256,
        NULL,
        true,
    };
    ggml_context * ctx_mem = ggml_init(params);
    if (!ctx_mem) {
        delete mem;
        return nullptr;
    }
    mem->ctxs.emplace_back(ctx_mem);

    // Phase 1: Read per-layer metadata, create tensors, skip over data
    // Track data offsets so we can fill tensors after allocation
    std::vector<size_t> k_data_offsets(n_layers);
    std::vector<size_t> v_data_offsets(n_layers);

    for (int32_t i = 0; i < n_layers; i++) {
        membrane_layer_kv lkv;
        lkv.k = nullptr;
        lkv.v = nullptr;
        if (!read(&lkv.layer_id, 4)) { delete mem; return nullptr; }

        // K dimensions
        int64_t k_ne[3];
        if (!read(k_ne, 3 * sizeof(int64_t))) { delete mem; return nullptr; }
        if (k_ne[0] > 0 && k_ne[1] > 0 && k_ne[2] > 0) {
            lkv.k = ggml_new_tensor_3d(ctx_mem, GGML_TYPE_F32, k_ne[0], k_ne[1], k_ne[2]);
        }

        // K data — record offset and skip
        k_data_offsets[i] = off;
        size_t k_data_bytes = (size_t)k_ne[0] * k_ne[1] * k_ne[2] * sizeof(float);
        if (off + k_data_bytes > buf_size) { delete mem; return nullptr; }
        off += k_data_bytes;

        // V dimensions
        int64_t v_ne[3];
        if (!read(v_ne, 3 * sizeof(int64_t))) { delete mem; return nullptr; }
        if (v_ne[0] > 0 && v_ne[1] > 0 && v_ne[2] > 0) {
            lkv.v = ggml_new_tensor_3d(ctx_mem, GGML_TYPE_F32, v_ne[0], v_ne[1], v_ne[2]);
        }

        // V data — record offset and skip
        v_data_offsets[i] = off;
        size_t v_data_bytes = (size_t)v_ne[0] * v_ne[1] * v_ne[2] * sizeof(float);
        if (off + v_data_bytes > buf_size) { delete mem; return nullptr; }
        off += v_data_bytes;

        mem->layers.push_back(lkv);
    }

    size_t total_consumed = off;

    // Pre-allocate mask
    int max_batch = 2048;
    mem->mask_zeros = ggml_new_tensor_4d(ctx_mem, GGML_TYPE_F32, n_tokens, max_batch, 1, 1);
    ggml_set_name(mem->mask_zeros, "membrane_mask_zeros");

    // Allocate buffer for all tensors
    auto * buft = ggml_backend_cpu_buffer_type();
    auto * buf_alloc = ggml_backend_alloc_ctx_tensors_from_buft(ctx_mem, buft);
    if (!buf_alloc) {
        LLAMA_LOG_ERROR("%s: failed to allocate buffer\n", __func__);
        delete mem;
        return nullptr;
    }
    mem->bufs.emplace_back(buf_alloc);

    // Zero the mask
    ggml_backend_buffer_clear(buf_alloc, 0);

    // Phase 2: Fill tensor data from saved offsets
    for (int32_t i = 0; i < n_layers; i++) {
        auto & l = mem->layers[i];
        if (l.k) {
            size_t k_bytes = ggml_nbytes(l.k);
            ggml_backend_tensor_set(l.k, buf + k_data_offsets[i], 0, k_bytes);
        }
        if (l.v) {
            size_t v_bytes = ggml_nbytes(l.v);
            ggml_backend_tensor_set(l.v, buf + v_data_offsets[i], 0, v_bytes);
        }
    }

    mem->active = true;

    LLAMA_LOG_INFO("%s: deserialized %d tokens, %d layers, %zu bytes\n",
        __func__, n_tokens, n_layers, total_consumed);
    return mem;
}
