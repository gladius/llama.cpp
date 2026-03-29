#pragma once

// Membrane: Neural Memory Substrate for Frozen LLMs
//
// Extends the attention computation with external memory K/V tensors.
// Memory K/V is concatenated with cache K/V at each attention layer
// during the forward pass. SSM layers are unaffected — they process
// the query naturally without memory interference.
//
// Usage:
//   1. Process memory text through normal forward pass (populates KV cache)
//   2. Extract per-layer K/V via membrane_extract()
//   3. Clear context, set up membrane with extracted K/V
//   4. Process query — attention sees memory K/V + query K/V

#include "ggml.h"
#include "ggml-cpp.h"

#include <vector>
#include <cstdint>

struct llama_model;
struct llama_hparams;

// Per-layer K/V data for one memory
struct membrane_layer_kv {
    int32_t layer_id;          // model layer index (e.g., 3, 7, 11, 15, 19, 23)
    ggml_tensor * k = nullptr; // [n_embd_head_k, n_head_kv, n_tokens]
    ggml_tensor * v = nullptr; // layout depends on v_trans
};

// Memory context — holds external K/V for injection into attention layers
struct membrane_context {
    // Per-layer K/V tensors (one entry per attention layer)
    std::vector<membrane_layer_kv> layers;

    int32_t n_tokens = 0;      // number of memory tokens currently loaded
    bool    active   = false;   // whether to inject during attention
    bool    v_trans  = false;   // V layout matches cache v_trans

    // Pre-allocated zeros mask for attention extension
    // Shape: [n_tokens, max_batch, 1, 1] — all zeros = "attend to all memory"
    ggml_tensor * mask_zeros = nullptr;

    // ggml resource management
    std::vector<ggml_context_ptr>          ctxs;
    std::vector<ggml_backend_buffer_ptr>   bufs;

    // Attention layer lookup
    int find_layer(int il) const;
    bool has_layer(int il) const;
    ggml_tensor * get_k(int il) const;
    ggml_tensor * get_v(int il) const;
};

// Initialize membrane: discover attention layers, prepare for extraction
// Returns a new membrane_context, or nullptr on failure
membrane_context * membrane_init(const llama_model & model, bool v_trans);

// Extract K/V from the KV cache after processing memory text.
// ctx must have a populated KV cache (from a prior decode).
// seq_id: which sequence to extract from.
// mem: target membrane_context (from membrane_init).
// Returns true on success.
bool membrane_extract(
        struct llama_context * ctx,
        int32_t seq_id,
        membrane_context * mem);

// Merge two membrane contexts into a new combined one.
// K/V from both are concatenated along the token dimension.
// Both must have the same layer structure (same model).
// Returns a new membrane_context (caller must free), or nullptr on failure.
membrane_context * membrane_merge(
        const membrane_context * a,
        const membrane_context * b);

// Clear loaded memory (keeps structure, frees K/V data)
void membrane_clear(membrane_context * mem);

// Free the membrane context entirely
void membrane_free(membrane_context * mem);

// Graph building helpers — called from build_attn() in llama-graph.cpp

// Concatenate membrane K with cache K for the given layer
// Returns extended K tensor, or cache_k unchanged if no membrane
ggml_tensor * membrane_concat_k(
        ggml_context * ctx0,
        ggml_tensor  * cache_k,
        const membrane_context * mem,
        int il);

// Concatenate membrane V with cache V for the given layer
ggml_tensor * membrane_concat_v(
        ggml_context * ctx0,
        ggml_tensor  * cache_v,
        const membrane_context * mem,
        int il);

// Extend attention mask to cover memory tokens (appended as all-attend)
ggml_tensor * membrane_extend_mask(
        ggml_context * ctx0,
        ggml_tensor  * cache_mask,
        const membrane_context * mem);

// Serialization — save/load membrane to/from byte buffer

// Calculate total bytes needed for serialization
size_t membrane_serialize_size(const membrane_context * mem);

// Serialize membrane to a byte buffer.
// buf must be at least membrane_serialize_size() bytes.
// Returns true on success.
bool membrane_serialize(const membrane_context * mem, uint8_t * buf, size_t buf_size);

// Deserialize membrane from a byte buffer.
// Returns a new membrane_context (caller must free), or nullptr on failure.
membrane_context * membrane_deserialize(const uint8_t * buf, size_t buf_size);
