#include "bert_model.h"

static void run_embedding_to_buffer(
    const int   *input_ids,
    const int   *token_type_ids,
    const bus_t *token_emb,
    const bus_t *pos_emb,
    const bus_t *seg_emb,
    const bus_t *emb_gamma,
    const bus_t *emb_beta,
    bus_t       *output_buf)
{
#pragma HLS INLINE off

    hidden_stream_t emb_stream("emb_stream");
#pragma HLS STREAM variable=emb_stream depth=64

#pragma HLS DATAFLOW
    bert_embedding_stream(
        input_ids,
        token_type_ids,
        token_emb,
        pos_emb,
        seg_emb,
        emb_gamma,
        emb_beta,
        emb_stream);
    store_hidden_stream(emb_stream, output_buf, TOKEN_WORDS);
}

static void run_attention_to_buffer(
    const bus_t *input_buf,
    const bus_t *attn_q_w,
    const bus_t *attn_q_b,
    const bus_t *attn_k_w,
    const bus_t *attn_k_b,
    const bus_t *attn_v_w,
    const bus_t *attn_v_b,
    const bus_t *attn_o_w,
    const bus_t *attn_o_b,
    const int   *attention_mask,
    bus_t       *output_buf)
{
#pragma HLS INLINE off

    hidden_stream_t in_stream("attn_in_stream");
    hidden_stream_t out_stream("attn_out_stream");
#pragma HLS STREAM variable=in_stream depth=64
#pragma HLS STREAM variable=out_stream depth=64

#pragma HLS DATAFLOW
    load_hidden_stream(input_buf, in_stream, TOKEN_WORDS);
    bert_self_attention_stream(
        in_stream,
        attn_q_w,
        attn_q_b,
        attn_k_w,
        attn_k_b,
        attn_v_w,
        attn_v_b,
        attn_o_w,
        attn_o_b,
        attention_mask,
        out_stream);
    store_hidden_stream(out_stream, output_buf, TOKEN_WORDS);
}

static void run_add_norm_to_buffer(
    const bus_t *residual_buf,
    const bus_t *sublayer_buf,
    const bus_t *gamma,
    const bus_t *beta,
    bus_t       *output_buf)
{
#pragma HLS INLINE off

    hidden_stream_t residual_stream("residual_stream");
    hidden_stream_t sublayer_stream("sublayer_stream");
    hidden_stream_t output_stream("norm_out_stream");
#pragma HLS STREAM variable=residual_stream depth=64
#pragma HLS STREAM variable=sublayer_stream depth=64
#pragma HLS STREAM variable=output_stream depth=64

#pragma HLS DATAFLOW
    load_hidden_stream(residual_buf, residual_stream, TOKEN_WORDS);
    load_hidden_stream(sublayer_buf, sublayer_stream, TOKEN_WORDS);
    add_norm_stream(residual_stream, sublayer_stream, gamma, beta, output_stream);
    store_hidden_stream(output_stream, output_buf, TOKEN_WORDS);
}

static void run_ffn_to_buffer(
    const bus_t *input_buf,
    const bus_t *ffn_up_w,
    const bus_t *ffn_up_b,
    const bus_t *ffn_down_w,
    const bus_t *ffn_down_b,
    bus_t       *output_buf)
{
#pragma HLS INLINE off

    hidden_stream_t in_stream("ffn_in_stream");
    hidden_stream_t out_stream("ffn_out_stream");
#pragma HLS STREAM variable=in_stream depth=64
#pragma HLS STREAM variable=out_stream depth=64

#pragma HLS DATAFLOW
    load_hidden_stream(input_buf, in_stream, TOKEN_WORDS);
    bert_ffn_stream(in_stream, ffn_up_w, ffn_up_b, ffn_down_w, ffn_down_b, out_stream);
    store_hidden_stream(out_stream, output_buf, TOKEN_WORDS);
}

extern "C" {
void bert_base_top(
    const int   *input_ids,
    const int   *token_type_ids,
    const int   *attention_mask,

    const bus_t *token_emb,
    const bus_t *pos_emb,
    const bus_t *seg_emb,
    const bus_t *emb_gamma,
    const bus_t *emb_beta,

    const bus_t *attn_q_w_all,
    const bus_t *attn_q_b_all,
    const bus_t *attn_k_w_all,
    const bus_t *attn_k_b_all,
    const bus_t *attn_v_w_all,
    const bus_t *attn_v_b_all,
    const bus_t *attn_o_w_all,
    const bus_t *attn_o_b_all,

    const bus_t *attn_norm_gamma_all,
    const bus_t *attn_norm_beta_all,

    const bus_t *ffn_up_w_all,
    const bus_t *ffn_up_b_all,
    const bus_t *ffn_down_w_all,
    const bus_t *ffn_down_b_all,

    const bus_t *ffn_norm_gamma_all,
    const bus_t *ffn_norm_beta_all,

    bus_t *output_hidden)
{
#pragma HLS INLINE off

#pragma HLS INTERFACE m_axi port=input_ids            offset=slave bundle=gmem_io         depth=128
#pragma HLS INTERFACE m_axi port=token_type_ids       offset=slave bundle=gmem_io         depth=128
#pragma HLS INTERFACE m_axi port=attention_mask       offset=slave bundle=gmem_io         depth=128
#pragma HLS INTERFACE m_axi port=output_hidden        offset=slave bundle=gmem_io         depth=6144

#pragma HLS INTERFACE m_axi port=token_emb            offset=slave bundle=gmem_emb        depth=1465056
#pragma HLS INTERFACE m_axi port=pos_emb              offset=slave bundle=gmem_emb        depth=6144
#pragma HLS INTERFACE m_axi port=seg_emb              offset=slave bundle=gmem_emb        depth=96
#pragma HLS INTERFACE m_axi port=emb_gamma            offset=slave bundle=gmem_emb        depth=48
#pragma HLS INTERFACE m_axi port=emb_beta             offset=slave bundle=gmem_emb        depth=48

#pragma HLS INTERFACE m_axi port=attn_q_w_all         offset=slave bundle=gmem_attn_w    depth=442368
#pragma HLS INTERFACE m_axi port=attn_k_w_all         offset=slave bundle=gmem_attn_w    depth=442368
#pragma HLS INTERFACE m_axi port=attn_v_w_all         offset=slave bundle=gmem_attn_w    depth=442368
#pragma HLS INTERFACE m_axi port=attn_o_w_all         offset=slave bundle=gmem_attn_w    depth=442368

#pragma HLS INTERFACE m_axi port=attn_q_b_all         offset=slave bundle=gmem_attn_b     depth=576
#pragma HLS INTERFACE m_axi port=attn_k_b_all         offset=slave bundle=gmem_attn_b     depth=576
#pragma HLS INTERFACE m_axi port=attn_v_b_all         offset=slave bundle=gmem_attn_b     depth=576
#pragma HLS INTERFACE m_axi port=attn_o_b_all         offset=slave bundle=gmem_attn_b     depth=576

#pragma HLS INTERFACE m_axi port=attn_norm_gamma_all  offset=slave bundle=gmem_attn_norm  depth=576
#pragma HLS INTERFACE m_axi port=attn_norm_beta_all   offset=slave bundle=gmem_attn_norm  depth=576

#pragma HLS INTERFACE m_axi port=ffn_up_w_all         offset=slave bundle=gmem_ffn_w      depth=1769472
#pragma HLS INTERFACE m_axi port=ffn_down_w_all       offset=slave bundle=gmem_ffn_w      depth=1769472

#pragma HLS INTERFACE m_axi port=ffn_up_b_all         offset=slave bundle=gmem_ffn_b      depth=2304
#pragma HLS INTERFACE m_axi port=ffn_down_b_all       offset=slave bundle=gmem_ffn_b      depth=576

#pragma HLS INTERFACE m_axi port=ffn_norm_gamma_all   offset=slave bundle=gmem_ffn_norm   depth=576
#pragma HLS INTERFACE m_axi port=ffn_norm_beta_all    offset=slave bundle=gmem_ffn_norm   depth=576

#pragma HLS INTERFACE s_axilite port=input_ids
#pragma HLS INTERFACE s_axilite port=token_type_ids
#pragma HLS INTERFACE s_axilite port=attention_mask
#pragma HLS INTERFACE s_axilite port=token_emb
#pragma HLS INTERFACE s_axilite port=pos_emb
#pragma HLS INTERFACE s_axilite port=seg_emb
#pragma HLS INTERFACE s_axilite port=emb_gamma
#pragma HLS INTERFACE s_axilite port=emb_beta
#pragma HLS INTERFACE s_axilite port=attn_q_w_all
#pragma HLS INTERFACE s_axilite port=attn_q_b_all
#pragma HLS INTERFACE s_axilite port=attn_k_w_all
#pragma HLS INTERFACE s_axilite port=attn_k_b_all
#pragma HLS INTERFACE s_axilite port=attn_v_w_all
#pragma HLS INTERFACE s_axilite port=attn_v_b_all
#pragma HLS INTERFACE s_axilite port=attn_o_w_all
#pragma HLS INTERFACE s_axilite port=attn_o_b_all
#pragma HLS INTERFACE s_axilite port=attn_norm_gamma_all
#pragma HLS INTERFACE s_axilite port=attn_norm_beta_all
#pragma HLS INTERFACE s_axilite port=ffn_up_w_all
#pragma HLS INTERFACE s_axilite port=ffn_up_b_all
#pragma HLS INTERFACE s_axilite port=ffn_down_w_all
#pragma HLS INTERFACE s_axilite port=ffn_down_b_all
#pragma HLS INTERFACE s_axilite port=ffn_norm_gamma_all
#pragma HLS INTERFACE s_axilite port=ffn_norm_beta_all
#pragma HLS INTERFACE s_axilite port=output_hidden
#pragma HLS INTERFACE s_axilite port=return

    static bus_t hidden_main[TOKEN_WORDS];
    static bus_t hidden_mid[TOKEN_WORDS];
    static bus_t sublayer_buf[TOKEN_WORDS];
#pragma HLS BIND_STORAGE variable=hidden_main type=RAM_2P impl=URAM
#pragma HLS BIND_STORAGE variable=hidden_mid type=RAM_2P impl=URAM
#pragma HLS BIND_STORAGE variable=sublayer_buf type=RAM_2P impl=URAM

    run_embedding_to_buffer(
        input_ids,
        token_type_ids,
        token_emb,
        pos_emb,
        seg_emb,
        emb_gamma,
        emb_beta,
        hidden_main);

LAYER_LOOP:
    for (int layer = 0; layer < NUM_LAYERS; ++layer) {
#pragma HLS LOOP_TRIPCOUNT min=12 max=12
        const int attn_w_off   = layer * ATTN_W_PACKS;
        const int attn_b_off   = layer * ATTN_B_PACKS;
        const int attn_ln_off  = layer * PACKS;
        const int ffn_up_w_off = layer * FFN_UP_W_PACKS;
        const int ffn_up_b_off = layer * FFN_UP_B_PACKS;
        const int ffn_dn_w_off = layer * FFN_DN_W_PACKS;
        const int ffn_dn_b_off = layer * FFN_DN_B_PACKS;
        const int ffn_ln_off   = layer * PACKS;

        const bus_t *layer_attn_q_w        = attn_q_w_all + attn_w_off;
        const bus_t *layer_attn_q_b        = attn_q_b_all + attn_b_off;
        const bus_t *layer_attn_k_w        = attn_k_w_all + attn_w_off;
        const bus_t *layer_attn_k_b        = attn_k_b_all + attn_b_off;
        const bus_t *layer_attn_v_w        = attn_v_w_all + attn_w_off;
        const bus_t *layer_attn_v_b        = attn_v_b_all + attn_b_off;
        const bus_t *layer_attn_o_w        = attn_o_w_all + attn_w_off;
        const bus_t *layer_attn_o_b        = attn_o_b_all + attn_b_off;
        const bus_t *layer_attn_norm_gamma = attn_norm_gamma_all + attn_ln_off;
        const bus_t *layer_attn_norm_beta  = attn_norm_beta_all + attn_ln_off;

        const bus_t *layer_ffn_up_w        = ffn_up_w_all + ffn_up_w_off;
        const bus_t *layer_ffn_up_b        = ffn_up_b_all + ffn_up_b_off;
        const bus_t *layer_ffn_down_w      = ffn_down_w_all + ffn_dn_w_off;
        const bus_t *layer_ffn_down_b      = ffn_down_b_all + ffn_dn_b_off;
        const bus_t *layer_ffn_norm_gamma  = ffn_norm_gamma_all + ffn_ln_off;
        const bus_t *layer_ffn_norm_beta   = ffn_norm_beta_all + ffn_ln_off;

        run_attention_to_buffer(
            hidden_main,
            layer_attn_q_w,
            layer_attn_q_b,
            layer_attn_k_w,
            layer_attn_k_b,
            layer_attn_v_w,
            layer_attn_v_b,
            layer_attn_o_w,
            layer_attn_o_b,
            attention_mask,
            sublayer_buf);

        run_add_norm_to_buffer(
            hidden_main,
            sublayer_buf,
            layer_attn_norm_gamma,
            layer_attn_norm_beta,
            hidden_mid);

        run_ffn_to_buffer(
            hidden_mid,
            layer_ffn_up_w,
            layer_ffn_up_b,
            layer_ffn_down_w,
            layer_ffn_down_b,
            sublayer_buf);

        run_add_norm_to_buffer(
            hidden_mid,
            sublayer_buf,
            layer_ffn_norm_gamma,
            layer_ffn_norm_beta,
            hidden_main);
    }

WRITE_OUTPUT:
    for (int i = 0; i < TOKEN_WORDS; ++i) {
#pragma HLS PIPELINE II=1
        output_hidden[i] = hidden_main[i];
    }
}
} // extern "C"
