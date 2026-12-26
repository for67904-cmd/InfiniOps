# Gemma 4 fused operators

These CPU, NVIDIA, Mars and MetaX providers implement operations composed in
Transformers 5.20.2. All reference names in the table are in
`transformers/models/gemma4/modeling_gemma4.py`. The C++ declarations are in
`src/base/<snake_case_name>.h`. The matching executable examples are in
`tests/test_<snake_case_name>.py`.

The integration uses FP32, FP16 or BF16, called T below. Activations and
floating-point weights share T and the device. Outputs retain T. The two
attention operators also accept CPU FP64. Let N count tokens, H and G count
query and KV heads, D denote the head dimension and S the active KV length.
The notation X denotes an activation shape ending in a hidden dimension.
R is Gemma4RMSNorm with its supplied weight and epsilon. GELU uses the tanh
approximation.

| Operator | Transformers reference | Inputs and attributes, in order | Outputs and differences |
| --- | --- | --- | --- |
| GeluTanhAndMul | Gemma4TextMLP.forward, Gemma4TextExperts.forward | packed gate then up [...,2F] | out [...,F] T receives GELU(gate) × up |
| GeluTanhMul | Gemma4TextMLP.forward, Gemma4TextDecoderLayer.forward | gate and up, each X | out X T uses separate inputs |
| GemvGateUpGeluTanhMul | Gemma4TextMLP.forward | one vector [K], gate and up weights [F,K] | out [F] T fuses two bias-free projections and the activation product |
| GemvGeluTanhMul | Gemma4TextDecoderLayer.forward, per-layer input gate | one vector [K], weight [F,K], supplied up [F] | out [F] T fuses one projection and the activation product |
| FusedRmsNormAdd | Gemma4TextDecoderLayer.forward, Gemma4RMSNorm.forward | input and residual X, optional weight, epsilon | residual X T updated in place by adding R(input). Input is preserved |
| FusedAddRmsNormScale | Gemma4TextDecoderLayer.forward, Gemma4RMSNorm.forward | input and residual X, optional weight, epsilon, scale | residual X T becomes (input + residual) × scale. Input X T becomes R(new residual) |
| FusedRmsNormAddRmsNorm | Gemma4TextDecoderLayer.forward, Gemma4RMSNorm.forward | input and residual X, weights 1 and 2, epsilons 1 and 2, scale | residual X T becomes (residual + R1(input)) × scale. Out X T becomes R2(new residual) and may alias input |
| FusedQkvNormRopeCache | Gemma4TextAttention.forward, Gemma4RMSNorm.forward, apply_rotary_pos_emb | Q [N,H,D], Q weight [D], optional K [N,G,D], optional K weight [D], optional V [N,G,D], packed cos/sin [P,D], positions [N] int64, epsilon, cache offset | writable K cache and V cache [G,capacity,D] T, then Q out [N,H,D] T. Normalize Q/K/V, rotate Q and K, write the requested interval. KV sharing permits Q-only execution |
| FusedDecodeAttention | Gemma4TextAttention.forward, eager_attention_forward | Q [H,D], active K and V [G,S,D], scale | out [H,D] T for a single query. H must be divisible by G. The caller selects the window. No mask, dropout or returned weights |

Vector inputs and outputs may have leading singleton dimensions. The GEMV fast
path requires unit inner stride and launch resources sufficient for K floats.
For decode, S is in [1,4096] and the query and score scratch space must fit.
The caller runs the ordinary device operators for longer contexts.

## Numerical and mutation contracts

- Rebuild the framework and library together when enabling fusion. The marker
  `INFINI_OPS_FUSED_QKV_NORM_ROPE_CACHE_OUTPUTS_LAST` distinguishes the writable
  cache argument order above from the earlier experimental signature.
- Position indices select table rows. Cache offset selects the destination.
  For an invalid position, kernels leave the corresponding destination row
  unchanged. The caller must supply valid positions for usable outputs.
  Mismatched cache dtypes, incompatible output strides and over-capacity
  writes fail the operator support check before dispatch.
- Eager RoPE rounds each product to T before addition. The optional NVIDIA
  `RotaryEmbedding` implementation 1 applies this rule to the two halves of
  the vision head. The default implementation 0 retains its previous arithmetic.
- Normalized softmax probabilities are rounded to T after FP32 normalization.
  Scalar Mul keeps the coefficient in FP32 for both FP16 and BF16 inputs.
  CPU FP64 scalar multiplication preserves double precision.
- The table describes the operations and their ordering. Different BLAS
  reductions, devices and cache policies can produce different greedy tokens
  at small score margins. Check full token sequences with the same inputs.

## Checks

Use the build and smoke commands in CONTRIBUTING.md for CPU and NVIDIA.
Build the twelve operators listed below with Python bindings for the targeted
suite. Include both NVIDIA rotary implementations when testing vision.

```bash
python -m pytest -q -rs tests/test_{fused_add_rms_norm_scale,fused_decode_attention,fused_qkv_norm_rope_cache,fused_rms_norm_add,fused_rms_norm_add_rms_norm,gelu_tanh_and_mul,gelu_tanh_mul,gemv_gate_up_gelu_tanh_mul,gemv_gelu_tanh_mul,mul,softmax,rotary_embedding}.py --devices cpu nvidia
```

## Mars and MetaX

Both backends reuse the CUDA-style kernel templates. The provider support
checks run before submission. A successful probe does not by itself certify
capture. The registered providers declare capture safety separately.

- The activation and residual operations have fixed tensor arguments. GELU
  can overwrite the gate. Chained RMSNorm can overwrite its first input,
  while its residual must be distinct.
- The two GEMV providers are callable using the operator's DefaultConfig
  and support capture. They decline Config::Automatic() so model dispatch
  retains the vendor BLAS reduction order followed by a fused activation.
  The GEMV reduction changes BF16 logits and is not a bitwise substitute.
- FusedDecodeAttention captures a fixed active span. A growing KV length
  needs a device length input or a segmented replay cursor. QKV must write
  complete step outputs when captured, with a separate dynamic slot writer.

With a matching InfiniLM checkout and full Gemma 4 operator profile, run
`xmake build test_gemma4_fusion_graph` and invoke the binary with `mars` or
`metax`. The test uses BF16 and verifies eager execution plus three replays
with changed input data. The separate static flash test covers QKV metadata.
