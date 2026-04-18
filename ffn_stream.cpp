#include "bert_model.h"

// ====================== MACROS & CONSTANTS ======================
#define TILE_OUT_UP 32
#define TILE_OUT_DOWN 32
#define TILE_K 32
#define MAC_GROUP 16
#define K_PAR 8

static_assert((HIDDEN % TILE_K) == 0, "HIDDEN must be divisible by TILE_K");
static_assert((FFN_DIM % TILE_K) == 0, "FFN_DIM must be divisible by TILE_K");
static_assert((TILE_OUT_UP % PACK_SIZE) == 0, "TILE_OUT_UP must be pack-aligned");
static_assert((TILE_OUT_DOWN % PACK_SIZE) == 0, "TILE_OUT_DOWN must be pack-aligned");
static_assert((TILE_OUT_UP % MAC_GROUP) == 0, "TILE_OUT_UP must be divisible by MAC_GROUP");
static_assert((TILE_OUT_DOWN % MAC_GROUP) == 0, "TILE_OUT_DOWN must be divisible by MAC_GROUP");
static_assert((TILE_K % K_PAR) == 0, "TILE_K must be divisible by K_PAR");

// ====================== FAST GELU ======================
static float gelu(float x) {
#pragma HLS INLINE
    float x2 = x * x;
#pragma HLS BIND_OP variable=x2 op=fmul impl=maxdsp
    float x3 = x2 * x;
#pragma HLS BIND_OP variable=x3 op=fmul impl=maxdsp
    float t0 = 0.044715f * x3;
#pragma HLS BIND_OP variable=t0 op=fmul impl=maxdsp
    float t1 = x + t0;
#pragma HLS BIND_OP variable=t1 op=fadd impl=fulldsp
    float inner = 0.79788456f * t1;
#pragma HLS BIND_OP variable=inner op=fmul impl=maxdsp
    float tanh_v = hls::tanhf(inner);
    float one_plus = 1.0f + tanh_v;
#pragma HLS BIND_OP variable=one_plus op=fadd impl=fulldsp
    float half_x = 0.5f * x;
#pragma HLS BIND_OP variable=half_x op=fmul impl=maxdsp
    float out = half_x * one_plus;
#pragma HLS BIND_OP variable=out op=fmul impl=maxdsp
    return out;
}

static void load_input_stream(
    hidden_stream_t &input,
    float buf[SEQ_LEN][HIDDEN]) {
#pragma HLS INLINE off
LOAD_IN_SEQ:
    for (int i = 0; i < SEQ_LEN; i++) {
    LOAD_IN_PACK:
        for (int j_pack = 0; j_pack < HIDDEN / PACK_SIZE; j_pack++) {
#pragma HLS PIPELINE II=1
            bus_t pack = input.read();
        LOAD_IN_LANE:
            for (int j_in = 0; j_in < PACK_SIZE; j_in++) {
#pragma HLS UNROLL
                buf[i][j_pack * PACK_SIZE + j_in] =
                    uint32_to_float((uint32_t)pack.range(31 + j_in * 32, j_in * 32));
            }
        }
    }
}

static void store_output_stream(
    float buf[SEQ_LEN][HIDDEN],
    hidden_stream_t &output) {
#pragma HLS INLINE off
STORE_OUT_SEQ:
    for (int i = 0; i < SEQ_LEN; i++) {
    STORE_OUT_PACK:
        for (int j_pack = 0; j_pack < HIDDEN / PACK_SIZE; j_pack++) {
#pragma HLS PIPELINE II=1
            bus_t pack = 0;
        STORE_OUT_LANE:
            for (int j_in = 0; j_in < PACK_SIZE; j_in++) {
#pragma HLS UNROLL
                pack.range(31 + j_in * 32, j_in * 32) =
                    float_to_uint32(buf[i][j_pack * PACK_SIZE + j_in]);
            }
            output.write(pack);
        }
    }
}

// ====================== UP PROJECTION + GELU ======================
static void up_projection_gelu(
    float input[SEQ_LEN][HIDDEN],
    const bus_t *w,
    const bus_t *b,
    float uram_buf[SEQ_LEN][FFN_DIM])
{
#pragma HLS INLINE off

    float w_pp[2][TILE_OUT_UP][TILE_K];
#pragma HLS BIND_STORAGE variable=w_pp type=RAM_2P impl=BRAM
#pragma HLS ARRAY_PARTITION variable=w_pp complete dim=2
#pragma HLS ARRAY_PARTITION variable=w_pp cyclic factor=K_PAR dim=3

UP_J_BASE_LOOP:
    for (int j_base = 0; j_base < FFN_DIM; j_base += TILE_OUT_UP) {

        float acc[SEQ_LEN][TILE_OUT_UP];
#pragma HLS BIND_STORAGE variable=acc type=RAM_2P impl=BRAM
#pragma HLS ARRAY_PARTITION variable=acc cyclic factor=MAC_GROUP dim=2

    UP_INIT_ACC:
        for (int s = 0; s < SEQ_LEN; s++) {
        UP_INIT_PACK:
            for (int j_pack = 0; j_pack < TILE_OUT_UP / PACK_SIZE; j_pack++) {
#pragma HLS PIPELINE II=1
                bus_t pack = b[(j_base / PACK_SIZE) + j_pack];
            UP_INIT_LANE:
                for (int j_in = 0; j_in < PACK_SIZE; j_in++) {
#pragma HLS UNROLL
                    acc[s][j_pack * PACK_SIZE + j_in] =
                        uint32_to_float((uint32_t)pack.range(31 + j_in * 32, j_in * 32));
                }
            }
        }

        int ping = 0;

    UP_PRELOAD_FIRST:
        for (int tk = 0; tk < TILE_K; tk++) {
        UP_PRELOAD_PACK:
            for (int j_pack = 0; j_pack < TILE_OUT_UP / PACK_SIZE; j_pack++) {
#pragma HLS PIPELINE II=1
                bus_t pack = w[(tk * FFN_DIM + j_base) / PACK_SIZE + j_pack];
            UP_PRELOAD_LANE:
                for (int j_in = 0; j_in < PACK_SIZE; j_in++) {
#pragma HLS UNROLL
                    w_pp[ping][j_pack * PACK_SIZE + j_in][tk] =
                        uint32_to_float((uint32_t)pack.range(31 + j_in * 32, j_in * 32));
                }
            }
        }

    UP_K_BASE_LOOP:
        for (int k_base = 0; k_base < HIDDEN; k_base += TILE_K) {
            int pong = ping ^ 1;

            if (k_base + TILE_K < HIDDEN) {
            UP_PRELOAD_NEXT_K:
                for (int tk = 0; tk < TILE_K; tk++) {
                UP_PRELOAD_NEXT_PACK:
                    for (int j_pack = 0; j_pack < TILE_OUT_UP / PACK_SIZE; j_pack++) {
#pragma HLS PIPELINE II=1
                        bus_t pack = w[((k_base + TILE_K + tk) * FFN_DIM + j_base) / PACK_SIZE + j_pack];
                    UP_PRELOAD_NEXT_LANE:
                        for (int j_in = 0; j_in < PACK_SIZE; j_in++) {
#pragma HLS UNROLL
                            w_pp[pong][j_pack * PACK_SIZE + j_in][tk] =
                                uint32_to_float((uint32_t)pack.range(31 + j_in * 32, j_in * 32));
                        }
                    }
                }
            }

        UP_TK_CHUNK_LOOP:
            for (int tk = 0; tk < TILE_K; tk += K_PAR) {
            UP_S_LOOP:
                for (int s = 0; s < SEQ_LEN; ++s) {
                UP_J_LOOP:
                    for (int j = 0; j < TILE_OUT_UP; j += MAC_GROUP) {
#pragma HLS PIPELINE II=1
                        float in_vec[K_PAR];
                        float acc_vec[MAC_GROUP];
#pragma HLS ARRAY_PARTITION variable=in_vec complete dim=1
#pragma HLS ARRAY_PARTITION variable=acc_vec complete dim=1

                    LOAD_IN_VEC:
                        for (int kk = 0; kk < K_PAR; ++kk) {
#pragma HLS UNROLL
                            in_vec[kk] = input[s][k_base + tk + kk];
                        }

                    LOAD_ACC_VEC:
                        for (int jj = 0; jj < MAC_GROUP; ++jj) {
#pragma HLS UNROLL
                            acc_vec[jj] = acc[s][j + jj];
                        }

                    MAC_VEC:
                        for (int jj = 0; jj < MAC_GROUP; ++jj) {
#pragma HLS UNROLL
                            float sum = acc_vec[jj];
                        MAC_K_PAR:
                            for (int kk = 0; kk < K_PAR; ++kk) {
#pragma HLS UNROLL
                                sum += in_vec[kk] * w_pp[ping][j + jj][tk + kk];
                            }
                            acc_vec[jj] = sum;
                        }

                    STORE_ACC_VEC:
                        for (int jj = 0; jj < MAC_GROUP; ++jj) {
#pragma HLS UNROLL
                            acc[s][j + jj] = acc_vec[jj];
                        }
                    }
                }
            }
            ping = pong;
        }

    UP_WRITE_GELU:
        for (int s = 0; s < SEQ_LEN; ++s) {
        UP_WRITE_PACK:
            for (int j_pack = 0; j_pack < TILE_OUT_UP; j_pack += PACK_SIZE) {
#pragma HLS PIPELINE II=1
            UP_WRITE_LANE:
                for (int j_in = 0; j_in < PACK_SIZE; ++j_in) {
#pragma HLS UNROLL
                    uram_buf[s][j_base + j_pack + j_in] = gelu(acc[s][j_pack + j_in]);
                }
            }
        }
    }
}

// ====================== DOWN PROJECTION ======================
static void down_projection(
    float uram_buf[SEQ_LEN][FFN_DIM],
    const bus_t *w,
    const bus_t *b,
    float output[SEQ_LEN][HIDDEN])
{
#pragma HLS INLINE off

    float w_pp[2][TILE_OUT_DOWN][TILE_K];
#pragma HLS BIND_STORAGE variable=w_pp type=RAM_2P impl=BRAM
#pragma HLS ARRAY_PARTITION variable=w_pp complete dim=2
#pragma HLS ARRAY_PARTITION variable=w_pp cyclic factor=K_PAR dim=3

DOWN_J_BASE_LOOP:
    for (int j_base = 0; j_base < HIDDEN; j_base += TILE_OUT_DOWN) {

        float acc[SEQ_LEN][TILE_OUT_DOWN];
#pragma HLS BIND_STORAGE variable=acc type=RAM_2P impl=BRAM
#pragma HLS ARRAY_PARTITION variable=acc cyclic factor=MAC_GROUP dim=2

    DOWN_INIT_ACC:
        for (int s = 0; s < SEQ_LEN; s++) {
        DOWN_INIT_PACK:
            for (int j_pack = 0; j_pack < TILE_OUT_DOWN / PACK_SIZE; j_pack++) {
#pragma HLS PIPELINE II=1
                bus_t pack = b[(j_base / PACK_SIZE) + j_pack];
            DOWN_INIT_LANE:
                for (int j_in = 0; j_in < PACK_SIZE; j_in++) {
#pragma HLS UNROLL
                    acc[s][j_pack * PACK_SIZE + j_in] =
                        uint32_to_float((uint32_t)pack.range(31 + j_in * 32, j_in * 32));
                }
            }
        }

        int ping = 0;

    DOWN_PRELOAD_FIRST:
        for (int tk = 0; tk < TILE_K; tk++) {
        DOWN_PRELOAD_PACK:
            for (int j_pack = 0; j_pack < TILE_OUT_DOWN / PACK_SIZE; j_pack++) {
#pragma HLS PIPELINE II=1
                bus_t pack = w[(tk * HIDDEN + j_base) / PACK_SIZE + j_pack];
            DOWN_PRELOAD_LANE:
                for (int j_in = 0; j_in < PACK_SIZE; j_in++) {
#pragma HLS UNROLL
                    w_pp[ping][j_pack * PACK_SIZE + j_in][tk] =
                        uint32_to_float((uint32_t)pack.range(31 + j_in * 32, j_in * 32));
                }
            }
        }

    DOWN_K_BASE_LOOP:
        for (int k_base = 0; k_base < FFN_DIM; k_base += TILE_K) {
            int pong = ping ^ 1;

            if (k_base + TILE_K < FFN_DIM) {
            DOWN_PRELOAD_NEXT_K:
                for (int tk = 0; tk < TILE_K; tk++) {
                DOWN_PRELOAD_NEXT_PACK:
                    for (int j_pack = 0; j_pack < TILE_OUT_DOWN / PACK_SIZE; j_pack++) {
#pragma HLS PIPELINE II=1
                        bus_t pack = w[((k_base + TILE_K + tk) * HIDDEN + j_base) / PACK_SIZE + j_pack];
                    DOWN_PRELOAD_NEXT_LANE:
                        for (int j_in = 0; j_in < PACK_SIZE; j_in++) {
#pragma HLS UNROLL
                            w_pp[pong][j_pack * PACK_SIZE + j_in][tk] =
                                uint32_to_float((uint32_t)pack.range(31 + j_in * 32, j_in * 32));
                        }
                    }
                }
            }

        DOWN_TK_CHUNK_LOOP:
            for (int tk = 0; tk < TILE_K; tk += K_PAR) {
            DOWN_S_LOOP:
                for (int s = 0; s < SEQ_LEN; ++s) {
                DOWN_J_LOOP:
                    for (int j = 0; j < TILE_OUT_DOWN; j += MAC_GROUP) {
#pragma HLS PIPELINE II=1
                        float in_vec[K_PAR];
                        float acc_vec[MAC_GROUP];
#pragma HLS ARRAY_PARTITION variable=in_vec complete dim=1
#pragma HLS ARRAY_PARTITION variable=acc_vec complete dim=1

                    LOAD_DN_IN_VEC:
                        for (int kk = 0; kk < K_PAR; ++kk) {
#pragma HLS UNROLL
                            in_vec[kk] = uram_buf[s][k_base + tk + kk];
                        }

                    LOAD_DN_ACC_VEC:
                        for (int jj = 0; jj < MAC_GROUP; ++jj) {
#pragma HLS UNROLL
                            acc_vec[jj] = acc[s][j + jj];
                        }

                    DN_MAC_VEC:
                        for (int jj = 0; jj < MAC_GROUP; ++jj) {
#pragma HLS UNROLL
                            float sum = acc_vec[jj];
                        DN_MAC_K_PAR:
                            for (int kk = 0; kk < K_PAR; ++kk) {
#pragma HLS UNROLL
                                sum += in_vec[kk] * w_pp[ping][j + jj][tk + kk];
                            }
                            acc_vec[jj] = sum;
                        }

                    STORE_DN_ACC_VEC:
                        for (int jj = 0; jj < MAC_GROUP; ++jj) {
#pragma HLS UNROLL
                            acc[s][j + jj] = acc_vec[jj];
                        }
                    }
                }
            }
            ping = pong;
        }

    DOWN_WRITE:
        for (int s = 0; s < SEQ_LEN; s++) {
        DOWN_WRITE_PACK:
            for (int j_pack = 0; j_pack < TILE_OUT_DOWN; j_pack += PACK_SIZE) {
#pragma HLS PIPELINE II=1
            DOWN_WRITE_LANE:
                for (int j_in = 0; j_in < PACK_SIZE; j_in++) {
#pragma HLS UNROLL
                    output[s][j_base + j_pack + j_in] = acc[s][j_pack + j_in];
                }
            }
        }
    }
}

void bert_ffn_stream(
    hidden_stream_t &input_hidden,
    const bus_t     *up_w,
    const bus_t     *up_b,
    const bus_t     *down_w,
    const bus_t     *down_b,
    hidden_stream_t &output_hidden
) {
#pragma HLS INLINE off

    static float input_buf[SEQ_LEN][HIDDEN];
#pragma HLS BIND_STORAGE variable=input_buf type=RAM_2P impl=URAM latency=3
#pragma HLS ARRAY_PARTITION variable=input_buf cyclic factor=K_PAR dim=2

    static float uram_buf[SEQ_LEN][FFN_DIM];
#pragma HLS BIND_STORAGE variable=uram_buf type=RAM_2P impl=URAM latency=3
#pragma HLS ARRAY_PARTITION variable=uram_buf cyclic factor=K_PAR dim=2

    static float output_buf[SEQ_LEN][HIDDEN];
#pragma HLS BIND_STORAGE variable=output_buf type=RAM_2P impl=URAM latency=3
#pragma HLS ARRAY_PARTITION variable=output_buf cyclic factor=MAC_GROUP dim=2

    load_input_stream(input_hidden, input_buf);
    up_projection_gelu(input_buf, up_w, up_b, uram_buf);
    down_projection(uram_buf, down_w, down_b, output_buf);
    store_output_stream(output_buf, output_hidden);
}
