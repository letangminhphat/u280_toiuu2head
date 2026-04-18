#include "bert_model.h"
#include <cfloat>

#ifndef ATTN_MASK_PENALTY
#define ATTN_MASK_PENALTY (-10000.0f)
#endif

#ifndef ATTN_SCALE
#define ATTN_SCALE (0.125f)
#endif

static const int ATTN_ARRAY_FACTOR = 4;
static const int ATTN_OUT_PAR = 4;
static const int ATTN_HEAD_FACTOR = HEAD_PAR * ATTN_ARRAY_FACTOR;
static const int SOFTMAX_REDUCE_GROUPS = 4;

static int build_active_index_list(
    const int attention_mask[SEQ_LEN],
    int active_indices[SEQ_LEN])
{
#pragma HLS INLINE

    int active_count = 0;

BUILD_ACTIVE_LIST:
    for (int i = 0; i < SEQ_LEN; ++i) {
#pragma HLS PIPELINE II=1
        if (attention_mask[i] != 0) {
            active_indices[active_count] = i;
            ++active_count;
        }
    }

    return active_count;
}

// ============================================================================
// Stream adapters
// ============================================================================

static void load_hidden_stream_to_matrix(
    hidden_stream_t &input_stream,
    float hidden[SEQ_LEN][HIDDEN_SIZE])
{
#pragma HLS INLINE off

LOAD_HIDDEN_ROWS:
    for (int s = 0; s < SEQ_LEN; ++s) {
    LOAD_HIDDEN_PACKS:
        for (int p = 0; p < PACKS; ++p) {
#pragma HLS PIPELINE II=1
            float lane[PACK_SIZE];
#pragma HLS ARRAY_PARTITION variable=lane complete dim=1
            bus_t word = input_stream.read();
            unpack_bus16(word, lane);

        LOAD_HIDDEN_LANES:
            for (int i = 0; i < PACK_SIZE; ++i) {
#pragma HLS UNROLL
                hidden[s][p * PACK_SIZE + i] = lane[i];
            }
        }
    }
}

static void store_hidden_matrix_to_stream(
    float hidden[SEQ_LEN][HIDDEN_SIZE],
    hidden_stream_t &output_stream)
{
#pragma HLS INLINE off

STORE_HIDDEN_ROWS:
    for (int s = 0; s < SEQ_LEN; ++s) {
    STORE_HIDDEN_PACKS:
        for (int p = 0; p < PACKS; ++p) {
#pragma HLS PIPELINE II=1
            float lane[PACK_SIZE];
#pragma HLS ARRAY_PARTITION variable=lane complete dim=1

        STORE_HIDDEN_LANES:
            for (int i = 0; i < PACK_SIZE; ++i) {
#pragma HLS UNROLL
                lane[i] = hidden[s][p * PACK_SIZE + i];
            }

            output_stream.write(pack_bus16(lane));
        }
    }
}

// ============================================================================
// Packed parameter loaders
// ============================================================================

static void init_output_from_bias(
    const bus_t *dense_b,
    float output_hidden[SEQ_LEN][HIDDEN_SIZE])
{
#pragma HLS INLINE off

    bus_t dense_bias_cache[PACKS];
#pragma HLS BIND_STORAGE variable=dense_bias_cache type=RAM_S2P impl=BRAM

LOAD_DENSE_BIAS:
    for (int p = 0; p < PACKS; ++p) {
#pragma HLS PIPELINE II=1
        dense_bias_cache[p] = dense_b[p];
    }

INIT_OUT_SEQ:
    for (int s = 0; s < SEQ_LEN; ++s) {
    INIT_OUT_PACKS:
        for (int p = 0; p < PACKS; ++p) {
#pragma HLS PIPELINE II=1
            float lane[PACK_SIZE];
#pragma HLS ARRAY_PARTITION variable=lane complete dim=1
            unpack_bus16(dense_bias_cache[p], lane);

        INIT_OUT_LANES:
            for (int i = 0; i < PACK_SIZE; ++i) {
#pragma HLS UNROLL
                output_hidden[s][p * PACK_SIZE + i] = lane[i];
            }
        }
    }
}

static void load_qkv_bias_tile(
    const bus_t *q_b,
    const bus_t *k_b,
    const bus_t *v_b,
    const int out_base,
    float q_bias[ATTN_PROJ_TILE_O],
    float k_bias[ATTN_PROJ_TILE_O],
    float v_bias[ATTN_PROJ_TILE_O])
{
#pragma HLS INLINE
#pragma HLS ARRAY_PARTITION variable=q_bias complete dim=1
#pragma HLS ARRAY_PARTITION variable=k_bias complete dim=1
#pragma HLS ARRAY_PARTITION variable=v_bias complete dim=1

    static_assert((ATTN_PROJ_TILE_O % PACK_SIZE) == 0,
                  "ATTN_PROJ_TILE_O must be pack-aligned");

LOAD_QKV_BIAS_PACKS:
    for (int p = 0; p < (ATTN_PROJ_TILE_O / PACK_SIZE); ++p) {
#pragma HLS PIPELINE II=1
        float q_lane[PACK_SIZE];
        float k_lane[PACK_SIZE];
        float v_lane[PACK_SIZE];
#pragma HLS ARRAY_PARTITION variable=q_lane complete dim=1
#pragma HLS ARRAY_PARTITION variable=k_lane complete dim=1
#pragma HLS ARRAY_PARTITION variable=v_lane complete dim=1

        const int word_idx = (out_base / PACK_SIZE) + p;
        unpack_bus16(q_b[word_idx], q_lane);
        unpack_bus16(k_b[word_idx], k_lane);
        unpack_bus16(v_b[word_idx], v_lane);

    LOAD_QKV_BIAS_LANES:
        for (int i = 0; i < PACK_SIZE; ++i) {
#pragma HLS UNROLL
            const int idx = p * PACK_SIZE + i;
            q_bias[idx] = q_lane[i];
            k_bias[idx] = k_lane[i];
            v_bias[idx] = v_lane[i];
        }
    }
}

static void load_qkv_weight_tile(
    const bus_t *q_w,
    const bus_t *k_w,
    const bus_t *v_w,
    const int out_base,
    const int in_base,
    float wq_tile[ATTN_PROJ_TILE_O][ATTN_PROJ_TILE_K],
    float wk_tile[ATTN_PROJ_TILE_O][ATTN_PROJ_TILE_K],
    float wv_tile[ATTN_PROJ_TILE_O][ATTN_PROJ_TILE_K])
{
#pragma HLS INLINE

    const int TILE_PACKS = (ATTN_PROJ_TILE_K + PACK_SIZE - 1) / PACK_SIZE;
    const int in_pack_base = in_base / PACK_SIZE;

LOAD_QKV_TILE_ROWS:
    for (int oo = 0; oo < ATTN_PROJ_TILE_O; ++oo) {
    LOAD_QKV_TILE_PACKS:
        for (int pk = 0; pk < TILE_PACKS; ++pk) {
#pragma HLS PIPELINE II=1
            float q_lane[PACK_SIZE];
            float k_lane[PACK_SIZE];
            float v_lane[PACK_SIZE];
#pragma HLS ARRAY_PARTITION variable=q_lane complete dim=1
#pragma HLS ARRAY_PARTITION variable=k_lane complete dim=1
#pragma HLS ARRAY_PARTITION variable=v_lane complete dim=1

            const int word_idx = (out_base + oo) * PACKS + in_pack_base + pk;
            unpack_bus16(q_w[word_idx], q_lane);
            unpack_bus16(k_w[word_idx], k_lane);
            unpack_bus16(v_w[word_idx], v_lane);

        LOAD_QKV_TILE_LANES:
            for (int i = 0; i < PACK_SIZE; ++i) {
#pragma HLS UNROLL
                const int idx = pk * PACK_SIZE + i;
                if (idx < ATTN_PROJ_TILE_K) {
                    wq_tile[oo][idx] = q_lane[i];
                    wk_tile[oo][idx] = k_lane[i];
                    wv_tile[oo][idx] = v_lane[i];
                }
            }
        }
    }
}

static void load_output_weight_tile(
    const bus_t *dense_w,
    const int out_base,
    const int group_base,
    const int in_base,
    float wo_tile[ATTN_OUT_TILE][ATTN_PROJ_TILE_K])
{
#pragma HLS INLINE

    const int TILE_PACKS = (ATTN_PROJ_TILE_K + PACK_SIZE - 1) / PACK_SIZE;
    const int in_pack_base = (group_base + in_base) / PACK_SIZE;

LOAD_OUT_TILE_ROWS:
    for (int oo = 0; oo < ATTN_OUT_TILE; ++oo) {
    LOAD_OUT_TILE_PACKS:
        for (int pk = 0; pk < TILE_PACKS; ++pk) {
#pragma HLS PIPELINE II=1
            float lane[PACK_SIZE];
#pragma HLS ARRAY_PARTITION variable=lane complete dim=1

            const int word_idx = (out_base + oo) * PACKS + in_pack_base + pk;
            unpack_bus16(dense_w[word_idx], lane);

        LOAD_OUT_TILE_LANES:
            for (int i = 0; i < PACK_SIZE; ++i) {
#pragma HLS UNROLL
                const int idx = pk * PACK_SIZE + i;
                if (idx < ATTN_PROJ_TILE_K) {
                    wo_tile[oo][idx] = lane[i];
                }
            }
        }
    }
}

// ============================================================================
// Projection helpers
// ============================================================================

static void project_qkv_head_group(
    float input_hidden[SEQ_LEN][HIDDEN_SIZE],
    const bus_t *q_w,
    const bus_t *q_b,
    const bus_t *k_w,
    const bus_t *k_b,
    const bus_t *v_w,
    const bus_t *v_b,
    const int head_group,
    float q_group[SEQ_LEN][GROUP_DIM],
    float k_group[SEQ_LEN][GROUP_DIM],
    float v_group[SEQ_LEN][GROUP_DIM])
{
#pragma HLS INLINE off
#pragma HLS ARRAY_RESHAPE variable=input_hidden cyclic factor=ATTN_ARRAY_FACTOR dim=2
#pragma HLS ARRAY_RESHAPE variable=q_group cyclic factor=ATTN_HEAD_FACTOR dim=2
#pragma HLS ARRAY_RESHAPE variable=k_group cyclic factor=ATTN_HEAD_FACTOR dim=2
#pragma HLS ARRAY_RESHAPE variable=v_group cyclic factor=ATTN_HEAD_FACTOR dim=2

    const int group_base = head_group * GROUP_DIM;

    float wq_tile[ATTN_PROJ_TILE_O][ATTN_PROJ_TILE_K];
    float wk_tile[ATTN_PROJ_TILE_O][ATTN_PROJ_TILE_K];
    float wv_tile[ATTN_PROJ_TILE_O][ATTN_PROJ_TILE_K];
    float q_acc[SEQ_LEN][ATTN_PROJ_TILE_O];
    float k_acc[SEQ_LEN][ATTN_PROJ_TILE_O];
    float v_acc[SEQ_LEN][ATTN_PROJ_TILE_O];
    float q_bias[ATTN_PROJ_TILE_O];
    float k_bias[ATTN_PROJ_TILE_O];
    float v_bias[ATTN_PROJ_TILE_O];

#pragma HLS BIND_STORAGE variable=wq_tile type=RAM_2P impl=BRAM
#pragma HLS BIND_STORAGE variable=wk_tile type=RAM_2P impl=BRAM
#pragma HLS BIND_STORAGE variable=wv_tile type=RAM_2P impl=BRAM
#pragma HLS BIND_STORAGE variable=q_acc   type=RAM_2P impl=BRAM
#pragma HLS BIND_STORAGE variable=k_acc   type=RAM_2P impl=BRAM
#pragma HLS BIND_STORAGE variable=v_acc   type=RAM_2P impl=BRAM
#pragma HLS ARRAY_PARTITION variable=wq_tile cyclic factor=ATTN_OUT_PAR dim=1
#pragma HLS ARRAY_PARTITION variable=wq_tile cyclic factor=ATTN_ARRAY_FACTOR dim=2
#pragma HLS ARRAY_PARTITION variable=wk_tile cyclic factor=ATTN_OUT_PAR dim=1
#pragma HLS ARRAY_PARTITION variable=wk_tile cyclic factor=ATTN_ARRAY_FACTOR dim=2
#pragma HLS ARRAY_PARTITION variable=wv_tile cyclic factor=ATTN_OUT_PAR dim=1
#pragma HLS ARRAY_PARTITION variable=wv_tile cyclic factor=ATTN_ARRAY_FACTOR dim=2
#pragma HLS ARRAY_PARTITION variable=q_acc cyclic factor=ATTN_OUT_PAR dim=2
#pragma HLS ARRAY_PARTITION variable=k_acc cyclic factor=ATTN_OUT_PAR dim=2
#pragma HLS ARRAY_PARTITION variable=v_acc cyclic factor=ATTN_OUT_PAR dim=2

    static_assert((ATTN_PROJ_TILE_O % ATTN_OUT_PAR) == 0,
                  "ATTN_PROJ_TILE_O must be divisible by ATTN_OUT_PAR");
    static_assert((ATTN_PROJ_TILE_K % ATTN_ARRAY_FACTOR) == 0,
                  "ATTN_PROJ_TILE_K must be divisible by ATTN_ARRAY_FACTOR");

GROUP_OUT_TILE_LOOP:
    for (int ob = 0; ob < GROUP_DIM; ob += ATTN_PROJ_TILE_O) {
        const int out_base = group_base + ob;

        load_qkv_bias_tile(q_b, k_b, v_b, out_base, q_bias, k_bias, v_bias);

    INIT_ACC_SEQ:
        for (int s = 0; s < SEQ_LEN; ++s) {
        INIT_ACC_OUT:
            for (int oo = 0; oo < ATTN_PROJ_TILE_O; ++oo) {
#pragma HLS PIPELINE II=1
                q_acc[s][oo] = q_bias[oo];
                k_acc[s][oo] = k_bias[oo];
                v_acc[s][oo] = v_bias[oo];
            }
        }

    PROJ_K_TILE_LOOP:
        for (int kb = 0; kb < HIDDEN_SIZE; kb += ATTN_PROJ_TILE_K) {
            load_qkv_weight_tile(
                q_w, k_w, v_w,
                out_base,
                kb,
                wq_tile, wk_tile, wv_tile);

        PROJ_SEQ_LOOP:
            for (int s = 0; s < SEQ_LEN; ++s) {
            PROJ_OUT_LOOP:
                for (int oo = 0; oo < ATTN_PROJ_TILE_O; oo += ATTN_OUT_PAR) {
#pragma HLS PIPELINE II=1
                    float qsum0 = q_acc[s][oo + 0];
                    float ksum0 = k_acc[s][oo + 0];
                    float vsum0 = v_acc[s][oo + 0];
                    float qsum1 = q_acc[s][oo + 1];
                    float ksum1 = k_acc[s][oo + 1];
                    float vsum1 = v_acc[s][oo + 1];
                    float qsum2 = q_acc[s][oo + 2];
                    float ksum2 = k_acc[s][oo + 2];
                    float vsum2 = v_acc[s][oo + 2];
                    float qsum3 = q_acc[s][oo + 3];
                    float ksum3 = k_acc[s][oo + 3];
                    float vsum3 = v_acc[s][oo + 3];

                PROJ_IN_LOOP:
                    for (int ii = 0; ii < ATTN_PROJ_TILE_K; ii += ATTN_ARRAY_FACTOR) {
                        const float x0 = input_hidden[s][kb + ii + 0];
                        const float x1 = input_hidden[s][kb + ii + 1];
                        const float x2 = input_hidden[s][kb + ii + 2];
                        const float x3 = input_hidden[s][kb + ii + 3];

                        qsum0 += x0 * wq_tile[oo + 0][ii + 0] + x1 * wq_tile[oo + 0][ii + 1]
                               + x2 * wq_tile[oo + 0][ii + 2] + x3 * wq_tile[oo + 0][ii + 3];
                        ksum0 += x0 * wk_tile[oo + 0][ii + 0] + x1 * wk_tile[oo + 0][ii + 1]
                               + x2 * wk_tile[oo + 0][ii + 2] + x3 * wk_tile[oo + 0][ii + 3];
                        vsum0 += x0 * wv_tile[oo + 0][ii + 0] + x1 * wv_tile[oo + 0][ii + 1]
                               + x2 * wv_tile[oo + 0][ii + 2] + x3 * wv_tile[oo + 0][ii + 3];

                        qsum1 += x0 * wq_tile[oo + 1][ii + 0] + x1 * wq_tile[oo + 1][ii + 1]
                               + x2 * wq_tile[oo + 1][ii + 2] + x3 * wq_tile[oo + 1][ii + 3];
                        ksum1 += x0 * wk_tile[oo + 1][ii + 0] + x1 * wk_tile[oo + 1][ii + 1]
                               + x2 * wk_tile[oo + 1][ii + 2] + x3 * wk_tile[oo + 1][ii + 3];
                        vsum1 += x0 * wv_tile[oo + 1][ii + 0] + x1 * wv_tile[oo + 1][ii + 1]
                               + x2 * wv_tile[oo + 1][ii + 2] + x3 * wv_tile[oo + 1][ii + 3];

                        qsum2 += x0 * wq_tile[oo + 2][ii + 0] + x1 * wq_tile[oo + 2][ii + 1]
                               + x2 * wq_tile[oo + 2][ii + 2] + x3 * wq_tile[oo + 2][ii + 3];
                        ksum2 += x0 * wk_tile[oo + 2][ii + 0] + x1 * wk_tile[oo + 2][ii + 1]
                               + x2 * wk_tile[oo + 2][ii + 2] + x3 * wk_tile[oo + 2][ii + 3];
                        vsum2 += x0 * wv_tile[oo + 2][ii + 0] + x1 * wv_tile[oo + 2][ii + 1]
                               + x2 * wv_tile[oo + 2][ii + 2] + x3 * wv_tile[oo + 2][ii + 3];

                        qsum3 += x0 * wq_tile[oo + 3][ii + 0] + x1 * wq_tile[oo + 3][ii + 1]
                               + x2 * wq_tile[oo + 3][ii + 2] + x3 * wq_tile[oo + 3][ii + 3];
                        ksum3 += x0 * wk_tile[oo + 3][ii + 0] + x1 * wk_tile[oo + 3][ii + 1]
                               + x2 * wk_tile[oo + 3][ii + 2] + x3 * wk_tile[oo + 3][ii + 3];
                        vsum3 += x0 * wv_tile[oo + 3][ii + 0] + x1 * wv_tile[oo + 3][ii + 1]
                               + x2 * wv_tile[oo + 3][ii + 2] + x3 * wv_tile[oo + 3][ii + 3];
                    }

                    q_acc[s][oo + 0] = qsum0;
                    k_acc[s][oo + 0] = ksum0;
                    v_acc[s][oo + 0] = vsum0;
                    q_acc[s][oo + 1] = qsum1;
                    k_acc[s][oo + 1] = ksum1;
                    v_acc[s][oo + 1] = vsum1;
                    q_acc[s][oo + 2] = qsum2;
                    k_acc[s][oo + 2] = ksum2;
                    v_acc[s][oo + 2] = vsum2;
                    q_acc[s][oo + 3] = qsum3;
                    k_acc[s][oo + 3] = ksum3;
                    v_acc[s][oo + 3] = vsum3;
                }
            }
        }

    WRITE_QKV_GROUP:
        for (int s = 0; s < SEQ_LEN; ++s) {
        WRITE_QKV_OUT:
            for (int oo = 0; oo < ATTN_PROJ_TILE_O; ++oo) {
#pragma HLS PIPELINE II=1
                q_group[s][ob + oo] = q_acc[s][oo];
                k_group[s][ob + oo] = k_acc[s][oo];
                v_group[s][ob + oo] = v_acc[s][oo];
            }
        }
    }
}

// ============================================================================
// Split attention engines for one head group
// ============================================================================

static void compute_scores_head(
    float q_group[SEQ_LEN][GROUP_DIM],
    float k_group[SEQ_LEN][GROUP_DIM],
    const int active_indices[SEQ_LEN],
    const int active_count,
    const int h,
    const int q,
    float score_buf[SEQ_LEN])
{
#pragma HLS INLINE
#pragma HLS ARRAY_RESHAPE variable=q_group cyclic factor=ATTN_HEAD_FACTOR dim=2
#pragma HLS ARRAY_RESHAPE variable=k_group cyclic factor=ATTN_HEAD_FACTOR dim=2

    const int head_base = h * HEAD_DIM;
    static_assert((HEAD_DIM % ATTN_ARRAY_FACTOR) == 0, "HEAD_DIM must be divisible by ATTN_ARRAY_FACTOR");

SCORE_K_LOOP:
    for (int n = 0; n < active_count; ++n) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=128
#pragma HLS PIPELINE II=1
        const int k = active_indices[n];
        float dot0 = 0.0f;

    SCORE_D_LOOP:
    for (int d = 0; d < HEAD_DIM; d += ATTN_ARRAY_FACTOR) {
            dot0 += q_group[q][head_base + d + 0] * k_group[k][head_base + d + 0];
            dot0 += q_group[q][head_base + d + 1] * k_group[k][head_base + d + 1];
            dot0 += q_group[q][head_base + d + 2] * k_group[k][head_base + d + 2];
            dot0 += q_group[q][head_base + d + 3] * k_group[k][head_base + d + 3];
        }

        score_buf[n] = dot0 * ATTN_SCALE;
    }
}

static void softmax_scores_head(
    float score_buf[SEQ_LEN],
    const int active_count,
    float prob_buf[SEQ_LEN])
{
#pragma HLS INLINE

    // Break the online-softmax recurrence into banked reductions so the
    // pipeline is no longer constrained by a long exp/max/sum feedback path.
    float max_banks[SOFTMAX_REDUCE_GROUPS];
    float sum_banks[SOFTMAX_REDUCE_GROUPS];
#pragma HLS ARRAY_PARTITION variable=max_banks complete dim=1
#pragma HLS ARRAY_PARTITION variable=sum_banks complete dim=1

INIT_MAX_BANKS:
    for (int g = 0; g < SOFTMAX_REDUCE_GROUPS; ++g) {
#pragma HLS UNROLL
        max_banks[g] = -FLT_MAX;
    }

SOFTMAX_MAX_LOOP:
    for (int n = 0; n < active_count; ++n) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=128
#pragma HLS PIPELINE II=1
        const float score = score_buf[n];
        const int bank = n & (SOFTMAX_REDUCE_GROUPS - 1);
        max_banks[bank] = hls::fmaxf(max_banks[bank], score);
    }

    float max_score = max_banks[0];

REDUCE_MAX_BANKS:
    for (int g = 1; g < SOFTMAX_REDUCE_GROUPS; ++g) {
#pragma HLS UNROLL
        max_score = hls::fmaxf(max_score, max_banks[g]);
    }

INIT_SUM_BANKS:
    for (int g = 0; g < SOFTMAX_REDUCE_GROUPS; ++g) {
#pragma HLS UNROLL
        sum_banks[g] = 0.0f;
    }

SOFTMAX_EXP_SUM_LOOP:
    for (int n = 0; n < active_count; ++n) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=128
#pragma HLS PIPELINE II=1
        const float exp_val = hls::expf(score_buf[n] - max_score);
        const int bank = n & (SOFTMAX_REDUCE_GROUPS - 1);
        prob_buf[n] = exp_val;
        sum_banks[bank] += exp_val;
    }

    float sum = 0.0f;

REDUCE_SUM_BANKS:
    for (int g = 0; g < SOFTMAX_REDUCE_GROUPS; ++g) {
#pragma HLS UNROLL
        sum += sum_banks[g];
    }

    const float inv_sum = (sum == 0.0f) ? 0.0f : (1.0f / sum);

SOFTMAX_NORM_LOOP:
    for (int n = 0; n < active_count; ++n) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=128
#pragma HLS PIPELINE II=1
        prob_buf[n] *= inv_sum;
    }
}

static void apply_scores_to_values_head(
    float prob_buf[SEQ_LEN],
    const int active_indices[SEQ_LEN],
    const int active_count,
    float v_group[SEQ_LEN][GROUP_DIM],
    const int h,
    const int q,
    float context_group[SEQ_LEN][GROUP_DIM])
{
#pragma HLS INLINE
#pragma HLS ARRAY_RESHAPE variable=v_group cyclic factor=ATTN_HEAD_FACTOR dim=2
#pragma HLS ARRAY_RESHAPE variable=context_group cyclic factor=ATTN_HEAD_FACTOR dim=2

    const int head_base = h * HEAD_DIM;
    static_assert((HEAD_DIM % ATTN_ARRAY_FACTOR) == 0, "HEAD_DIM must be divisible by ATTN_ARRAY_FACTOR");

    float acc[HEAD_DIM];
#pragma HLS ARRAY_PARTITION variable=acc complete dim=1

INIT_CONTEXT_ACC:
    for (int d = 0; d < HEAD_DIM; ++d) {
#pragma HLS UNROLL
        acc[d] = 0.0f;
    }

CONTEXT_K_LOOP:
    for (int n = 0; n < active_count; ++n) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=128
#pragma HLS PIPELINE II=1
        const int k = active_indices[n];
        const float prob = prob_buf[n];

    CONTEXT_D_LOOP:
        for (int d = 0; d < HEAD_DIM; d += ATTN_ARRAY_FACTOR) {
#pragma HLS UNROLL
            acc[d + 0] += prob * v_group[k][head_base + d + 0];
            acc[d + 1] += prob * v_group[k][head_base + d + 1];
            acc[d + 2] += prob * v_group[k][head_base + d + 2];
            acc[d + 3] += prob * v_group[k][head_base + d + 3];
        }
    }

WRITE_CONTEXT_ACC:
    for (int d = 0; d < HEAD_DIM; ++d) {
#pragma HLS PIPELINE II=1
        context_group[q][head_base + d] = acc[d];
    }
}

static void attention_split_group(
    float q_group[SEQ_LEN][GROUP_DIM],
    float k_group[SEQ_LEN][GROUP_DIM],
    float v_group[SEQ_LEN][GROUP_DIM],
    const int active_indices[SEQ_LEN],
    const int active_count,
    float context_group[SEQ_LEN][GROUP_DIM])
{
#pragma HLS INLINE off
#pragma HLS ARRAY_RESHAPE variable=q_group cyclic factor=ATTN_HEAD_FACTOR dim=2
#pragma HLS ARRAY_RESHAPE variable=k_group cyclic factor=ATTN_HEAD_FACTOR dim=2
#pragma HLS ARRAY_RESHAPE variable=v_group cyclic factor=ATTN_HEAD_FACTOR dim=2
#pragma HLS ARRAY_RESHAPE variable=context_group cyclic factor=ATTN_HEAD_FACTOR dim=2

ATTN_HEAD_LOOP:
    for (int h = 0; h < HEAD_PAR; ++h) {
#pragma HLS UNROLL
    ATTN_QUERY_LOOP:
        for (int q = 0; q < SEQ_LEN; ++q) {
            float score_buf[SEQ_LEN];
            float prob_buf[SEQ_LEN];
#pragma HLS BIND_STORAGE variable=score_buf type=RAM_2P impl=BRAM
#pragma HLS BIND_STORAGE variable=prob_buf type=RAM_2P impl=BRAM

            compute_scores_head(
                q_group,
                k_group,
                active_indices,
                active_count,
                h,
                q,
                score_buf);

            softmax_scores_head(score_buf, active_count, prob_buf);

            apply_scores_to_values_head(
                prob_buf,
                active_indices,
                active_count,
                v_group,
                h,
                q,
                context_group);
        }
    }
}

// ============================================================================
// Output projection, accumulated per head group
// ============================================================================

static void project_output_dense_group(
    float context_group[SEQ_LEN][GROUP_DIM],
    const bus_t *dense_w,
    const int head_group,
    float output_hidden[SEQ_LEN][HIDDEN_SIZE])
{
#pragma HLS INLINE off
#pragma HLS ARRAY_RESHAPE variable=context_group cyclic factor=ATTN_ARRAY_FACTOR dim=2
#pragma HLS ARRAY_RESHAPE variable=output_hidden cyclic factor=ATTN_OUT_PAR dim=2

    const int group_base = head_group * GROUP_DIM;
    const int NUM_IB_TILES = GROUP_DIM / ATTN_PROJ_TILE_K;

    float wo_tile[ATTN_OUT_TILE][ATTN_PROJ_TILE_K];
    float out_acc[SEQ_LEN][ATTN_OUT_TILE];
#pragma HLS BIND_STORAGE variable=wo_tile type=RAM_2P impl=BRAM
#pragma HLS BIND_STORAGE variable=out_acc type=RAM_2P impl=BRAM
#pragma HLS ARRAY_PARTITION variable=wo_tile cyclic factor=ATTN_OUT_PAR dim=1
#pragma HLS ARRAY_PARTITION variable=wo_tile cyclic factor=ATTN_ARRAY_FACTOR dim=2
#pragma HLS ARRAY_PARTITION variable=out_acc cyclic factor=ATTN_OUT_PAR dim=2

    static_assert((ATTN_OUT_TILE % ATTN_OUT_PAR) == 0,
                  "ATTN_OUT_TILE must be divisible by ATTN_OUT_PAR");
    static_assert((ATTN_PROJ_TILE_K % ATTN_ARRAY_FACTOR) == 0,
                  "ATTN_PROJ_TILE_K must be divisible by ATTN_ARRAY_FACTOR");

OUT_BLOCK_LOOP:
    for (int ob = 0; ob < HIDDEN_SIZE; ob += ATTN_OUT_TILE) {
    INIT_OUT_ACC_SEQ:
        for (int s = 0; s < SEQ_LEN; ++s) {
        INIT_OUT_ACC_O:
            for (int oo = 0; oo < ATTN_OUT_TILE; ++oo) {
#pragma HLS PIPELINE II=1
                out_acc[s][oo] = output_hidden[s][ob + oo];
            }
        }

    OUT_IB_TILE_LOOP:
        for (int ib_idx = 0; ib_idx < NUM_IB_TILES; ++ib_idx) {
            const int ib = ib_idx * ATTN_PROJ_TILE_K;

            load_output_weight_tile(
                dense_w,
                ob,
                group_base,
                ib,
                wo_tile);

        OUT_SEQ_LOOP:
            for (int s = 0; s < SEQ_LEN; ++s) {
            OUT_O_LOOP:
                for (int oo = 0; oo < ATTN_OUT_TILE; oo += ATTN_OUT_PAR) {
#pragma HLS PIPELINE II=1
                    float acc0 = out_acc[s][oo + 0];
                    float acc1 = out_acc[s][oo + 1];
                    float acc2 = out_acc[s][oo + 2];
                    float acc3 = out_acc[s][oo + 3];

                OUT_K_LOOP:
                    for (int ii = 0; ii < ATTN_PROJ_TILE_K; ii += ATTN_ARRAY_FACTOR) {
                        const float x0 = context_group[s][ib + ii + 0];
                        const float x1 = context_group[s][ib + ii + 1];
                        const float x2 = context_group[s][ib + ii + 2];
                        const float x3 = context_group[s][ib + ii + 3];
                        acc0 += x0 * wo_tile[oo + 0][ii + 0] + x1 * wo_tile[oo + 0][ii + 1]
                              + x2 * wo_tile[oo + 0][ii + 2] + x3 * wo_tile[oo + 0][ii + 3];
                        acc1 += x0 * wo_tile[oo + 1][ii + 0] + x1 * wo_tile[oo + 1][ii + 1]
                              + x2 * wo_tile[oo + 1][ii + 2] + x3 * wo_tile[oo + 1][ii + 3];
                        acc2 += x0 * wo_tile[oo + 2][ii + 0] + x1 * wo_tile[oo + 2][ii + 1]
                              + x2 * wo_tile[oo + 2][ii + 2] + x3 * wo_tile[oo + 2][ii + 3];
                        acc3 += x0 * wo_tile[oo + 3][ii + 0] + x1 * wo_tile[oo + 3][ii + 1]
                              + x2 * wo_tile[oo + 3][ii + 2] + x3 * wo_tile[oo + 3][ii + 3];
                    }

                    out_acc[s][oo + 0] = acc0;
                    out_acc[s][oo + 1] = acc1;
                    out_acc[s][oo + 2] = acc2;
                    out_acc[s][oo + 3] = acc3;
                }
            }
        }

    WRITE_OUT_ACC_SEQ:
        for (int s = 0; s < SEQ_LEN; ++s) {
        WRITE_OUT_ACC_O:
            for (int oo = 0; oo < ATTN_OUT_TILE; ++oo) {
#pragma HLS PIPELINE II=1
                output_hidden[s][ob + oo] = out_acc[s][oo];
            }
        }
    }
}

// ============================================================================
// Top attention kernel
// ============================================================================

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
    hidden_stream_t &output_hidden)
{
#pragma HLS INLINE off

    static float input_hidden_buf[SEQ_LEN][HIDDEN_SIZE];
    static float output_hidden_buf[SEQ_LEN][HIDDEN_SIZE];
    static float q_group_buf[SEQ_LEN][GROUP_DIM];
    static float k_group_buf[SEQ_LEN][GROUP_DIM];
    static float v_group_buf[SEQ_LEN][GROUP_DIM];
    static float context_group_buf[SEQ_LEN][GROUP_DIM];
    int attention_mask_buf[SEQ_LEN];
    int active_indices[SEQ_LEN];

#pragma HLS BIND_STORAGE variable=input_hidden_buf   type=RAM_2P impl=URAM
#pragma HLS BIND_STORAGE variable=output_hidden_buf  type=RAM_2P impl=URAM
#pragma HLS BIND_STORAGE variable=q_group_buf        type=RAM_2P impl=URAM
#pragma HLS BIND_STORAGE variable=k_group_buf        type=RAM_2P impl=URAM
#pragma HLS BIND_STORAGE variable=v_group_buf        type=RAM_2P impl=URAM
#pragma HLS BIND_STORAGE variable=context_group_buf  type=RAM_2P impl=URAM
#pragma HLS BIND_STORAGE variable=attention_mask_buf type=RAM_S2P impl=LUTRAM
#pragma HLS BIND_STORAGE variable=active_indices     type=RAM_S2P impl=LUTRAM
#pragma HLS ARRAY_PARTITION variable=q_group_buf cyclic factor=ATTN_HEAD_FACTOR dim=2
#pragma HLS ARRAY_PARTITION variable=k_group_buf cyclic factor=ATTN_HEAD_FACTOR dim=2
#pragma HLS ARRAY_PARTITION variable=v_group_buf cyclic factor=ATTN_HEAD_FACTOR dim=2
#pragma HLS ARRAY_PARTITION variable=context_group_buf cyclic factor=ATTN_HEAD_FACTOR dim=2

    load_hidden_stream_to_matrix(input_hidden, input_hidden_buf);

LOAD_MASK:
    for (int i = 0; i < SEQ_LEN; ++i) {
#pragma HLS PIPELINE II=1
        attention_mask_buf[i] = attention_mask[i];
    }

    const int active_count = build_active_index_list(attention_mask_buf, active_indices);

    init_output_from_bias(dense_b, output_hidden_buf);

HEAD_GROUP_LOOP:
    for (int hg = 0; hg < HEAD_GROUPS; ++hg) {
        project_qkv_head_group(
            input_hidden_buf,
            q_w, q_b,
            k_w, k_b,
            v_w, v_b,
            hg,
            q_group_buf,
            k_group_buf,
            v_group_buf);

        attention_split_group(
            q_group_buf,
            k_group_buf,
            v_group_buf,
            active_indices,
            active_count,
            context_group_buf);

        project_output_dense_group(
            context_group_buf,
            dense_w,
            hg,
            output_hidden_buf);
    }

    store_hidden_matrix_to_stream(output_hidden_buf, output_hidden);
}
