#ifndef BERT_MODEL_H
#define BERT_MODEL_H

#include <ap_int.h>
#include <hls_math.h>
#include <hls_stream.h>
#include <stdint.h>

typedef ap_uint<512> bus_t;
typedef hls::stream<bus_t> hidden_stream_t;

// ============================================================================
// BERT Base / packed-bus configuration
// ============================================================================
static const int NUM_LAYERS   = 12;
static const int SEQ_LEN      = 128;
static const int HIDDEN       = 768;
static const int HIDDEN_SIZE  = 768;
static const int NUM_HEADS    = 12;
static const int HEAD_DIM     = 64;
static const int HEAD_PAR     = 2;
static const int HEAD_GROUPS  = NUM_HEADS / HEAD_PAR;
static const int NUM_HEAD_GROUPS = HEAD_GROUPS;
static const int GROUP_DIM    = HEAD_PAR * HEAD_DIM;
static const int FFN_DIM      = 3072;

static const int PACK_SIZE    = 16;                 // 16 fp32 / 512-bit word
static const int PACKS        = HIDDEN / PACK_SIZE; // 48
static const int TOKEN_WORDS  = SEQ_LEN * PACKS;    // 6144
static const int TOTAL_ROWS   = NUM_HEADS * SEQ_LEN;

static const int ATTN_PROJ_TILE_K = 32;
static const int ATTN_PROJ_TILE_O = 32;
static const int ATTN_OUT_TILE    = 16;

// Attention softmax-local packing
static const int COLS         = 128;
static const int LUT_SIZE     = 256;
static const int PACK_FACTOR  = 8;
static const int COL_PACKS    = COLS / PACK_FACTOR;

static_assert(HIDDEN == HIDDEN_SIZE, "HIDDEN and HIDDEN_SIZE must match");
static_assert(HIDDEN == NUM_HEADS * HEAD_DIM, "HIDDEN must equal NUM_HEADS * HEAD_DIM");
static_assert((NUM_HEADS % HEAD_PAR) == 0, "NUM_HEADS must be divisible by HEAD_PAR");
static_assert((HIDDEN % PACK_SIZE) == 0, "HIDDEN must be divisible by PACK_SIZE");
static_assert((FFN_DIM % PACK_SIZE) == 0, "FFN_DIM must be divisible by PACK_SIZE");
static_assert((GROUP_DIM % PACK_SIZE) == 0, "GROUP_DIM must be pack-aligned");
static_assert((ATTN_PROJ_TILE_K % PACK_SIZE) == 0, "ATTN_PROJ_TILE_K must be pack-aligned");
static_assert((ATTN_PROJ_TILE_O % PACK_SIZE) == 0, "ATTN_PROJ_TILE_O must be pack-aligned");
static_assert((GROUP_DIM % ATTN_PROJ_TILE_O) == 0, "GROUP_DIM must be divisible by ATTN_PROJ_TILE_O");
static_assert((HIDDEN_SIZE % ATTN_OUT_TILE) == 0, "HIDDEN_SIZE must be divisible by ATTN_OUT_TILE");

// ============================================================================
// Per-layer packed DDR footprints
// ============================================================================
static const int EMB_NORM_PACKS       = PACKS;                   // 48
static const int ADD_NORM_PACKS       = PACKS;                   // 48

static const int ATTN_W_FLOATS        = HIDDEN * HIDDEN;           // 589,824
static const int ATTN_B_FLOATS        = HIDDEN;                    // 768
static const int ATTN_W_PACKS         = ATTN_W_FLOATS / PACK_SIZE; // 36,864
static const int ATTN_B_PACKS         = ATTN_B_FLOATS / PACK_SIZE; // 48
static const int ATTN_ALL_W_PACKS     = 4 * ATTN_W_PACKS;          // q/k/v/o
static const int ATTN_ALL_B_PACKS     = 4 * ATTN_B_PACKS;

static const int FFN_UP_W_FLOATS      = HIDDEN * FFN_DIM;           // 2,359,296
static const int FFN_UP_B_FLOATS      = FFN_DIM;                    // 3,072
static const int FFN_DN_W_FLOATS      = FFN_DIM * HIDDEN;           // 2,359,296
static const int FFN_DN_B_FLOATS      = HIDDEN;                     // 768

static const int FFN_UP_W_PACKS       = FFN_UP_W_FLOATS / PACK_SIZE; // 147,456
static const int FFN_UP_B_PACKS       = FFN_UP_B_FLOATS / PACK_SIZE; // 192
static const int FFN_DN_W_PACKS       = FFN_DN_W_FLOATS / PACK_SIZE; // 147,456
static const int FFN_DN_B_PACKS       = FFN_DN_B_FLOATS / PACK_SIZE; // 48

static const int LAYER_NORM_GAMMA_PACKS = PACKS;
static const int LAYER_NORM_BETA_PACKS  = PACKS;

// ============================================================================
// Internal helper packet used by attention softmax path
// ============================================================================
struct row_pkt_t {
    float v[PACK_FACTOR];
};

// ============================================================================
// Bit conversion helpers
// ============================================================================
static inline float uint32_to_float(uint32_t x) {
#pragma HLS INLINE
    union { uint32_t i; float f; } conv;
    conv.i = x;
    return conv.f;
}

static inline uint32_t float_to_uint32(float x) {
#pragma HLS INLINE
    union { uint32_t i; float f; } conv;
    conv.f = x;
    return conv.i;
}

static inline void unpack_bus16(const bus_t &word, float lane[PACK_SIZE]) {
#pragma HLS INLINE
#pragma HLS ARRAY_PARTITION variable=lane complete dim=1
    for (int i = 0; i < PACK_SIZE; ++i) {
#pragma HLS UNROLL
        lane[i] = uint32_to_float((uint32_t)word.range(31 + i * 32, i * 32));
    }
}

static inline bus_t pack_bus16(const float lane[PACK_SIZE]) {
#pragma HLS INLINE
#pragma HLS ARRAY_PARTITION variable=lane complete dim=1
    bus_t word = 0;
    for (int i = 0; i < PACK_SIZE; ++i) {
#pragma HLS UNROLL
        word.range(31 + i * 32, i * 32) = float_to_uint32(lane[i]);
    }
    return word;
}

// ============================================================================
// Stream routing helpers
// ============================================================================
static inline void duplicate_stream(
    hidden_stream_t &src,
    hidden_stream_t &dst_main,
    hidden_stream_t &dst_residual,
    const int n_words = TOKEN_WORDS)
{
#pragma HLS INLINE off
DUPLICATE_STREAM:
    for (int i = 0; i < n_words; ++i) {
#pragma HLS PIPELINE II=1
        bus_t word = src.read();
        dst_main.write(word);
        dst_residual.write(word);
    }
}

static inline void load_hidden_stream(
    const bus_t *src,
    hidden_stream_t &dst,
    const int n_words = TOKEN_WORDS)
{
#pragma HLS INLINE off
LOAD_HIDDEN_STREAM:
    for (int i = 0; i < n_words; ++i) {
#pragma HLS PIPELINE II=1
        dst.write(src[i]);
    }
}

static inline void store_hidden_stream(
    hidden_stream_t &src,
    bus_t *dst,
    const int n_words = TOKEN_WORDS)
{
#pragma HLS INLINE off
STORE_HIDDEN_STREAM:
    for (int i = 0; i < n_words; ++i) {
#pragma HLS PIPELINE II=1
        dst[i] = src.read();
    }
}

// ============================================================================
// Shared stream-based module interfaces
// NOTE:
//  - Data path between modules is always hidden_stream_t (512-bit packed stream)
//  - Weight pointers stay on DDR/HBM and are resolved by top.cpp per layer
//  - Attention / FFN weights are passed as packed 512-bit pointers and cast
//    locally back to float* inside each kernel wrapper, preserving math cores.
// ============================================================================
void bert_embedding_stream(
    const int   *input_ids,
    const int   *token_type_ids,
    const bus_t *token_emb,
    const bus_t *pos_emb,
    const bus_t *seg_emb,
    const bus_t *gamma_in,
    const bus_t *beta_in,
    hidden_stream_t &output_stream);

void bert_self_attention_stream(
    hidden_stream_t &input_hidden,
    const bus_t     *q_w,
    const bus_t     *q_b,
    const bus_t     *k_w,
    const bus_t     *k_b,
    const bus_t     *v_w,
    const bus_t     *v_b,
    const bus_t     *dense_w,
    const bus_t     *dense_b,
    const int       *attention_mask,
    hidden_stream_t &output_hidden);

void add_norm_stream(
    hidden_stream_t &residual_in,
    hidden_stream_t &sublayer_in,
    const bus_t     *gamma_in,
    const bus_t     *beta_in,
    hidden_stream_t &output_stream);

void bert_ffn_stream(
    hidden_stream_t &input_hidden,
    const bus_t     *up_w,
    const bus_t     *up_b,
    const bus_t     *down_w,
    const bus_t     *down_b,
    hidden_stream_t &output_hidden);

#endif // BERT_MODEL_H
