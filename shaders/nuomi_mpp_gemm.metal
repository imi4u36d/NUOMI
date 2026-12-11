#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct MppGemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

kernel void cast_f32_to_f16(
    const device float* src  [[buffer(0)]],
    device half* dst         [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]])
{
    if (tid < count) {
        dst[tid] = half(src[tid]);
    }
}

kernel void cast_f16_to_f32(
    const device half* src   [[buffer(0)]],
    device float* dst        [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]])
{
    if (tid < count) {
        dst[tid] = float(src[tid]);
    }
}

// C[M, N] (float) = A[M, K] (half) * B[N, K]^T (half)
// Executed on Apple M5 GPU Neural Accelerators via Metal 4 MPP matmul2d
// Dispatch: grid = ((N + 31)/32, (M + 63)/64, 1), threadsPerThreadgroup = (128, 1, 1)
kernel void mpp_gemm_nt_f16_f32(
    device half* A_ptr             [[buffer(0)]],
    device half* B_ptr             [[buffer(1)]],
    device float* C_ptr            [[buffer(2)]],
    constant MppGemmParams& p      [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]])
{
    int M = int(p.M);
    int N = int(p.N);
    int K = int(p.K);
    int m0 = int(tgid.y) * 64;
    int n0 = int(tgid.x) * 32;
    if (m0 >= M || n0 >= N) return;

    auto A = tensor<device half,  dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
    auto B = tensor<device half,  dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(K, N));
    auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));

    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, m0);
    auto mB = B.slice(0, n0);
    auto mC = C.slice(n0, m0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    op.run(mA, mB, cT);
    cT.store(mC);
}

// Same as mpp_gemm_nt_f16_f32 with a 16-row M tile: small decode/verify
// batches (8..32 rows) were paying for a 64-row tile, four times the rows they
// hold. Dispatch: grid = ((N + 31)/32, (M + 15)/16, 1), 128 threads.
kernel void mpp_gemm_nt_f16_f32_m16(
    device half* A_ptr             [[buffer(0)]],
    device half* B_ptr             [[buffer(1)]],
    device float* C_ptr            [[buffer(2)]],
    constant MppGemmParams& p      [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]])
{
    int M = int(p.M);
    int N = int(p.N);
    int K = int(p.K);
    int m0 = int(tgid.y) * 16;
    int n0 = int(tgid.x) * 32;
    if (m0 >= M || n0 >= N) return;

    auto A = tensor<device half,  dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
    auto B = tensor<device half,  dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(K, N));
    auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));

    constexpr auto desc = matmul2d_descriptor(16, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, m0);
    auto mB = B.slice(0, n0);
    auto mC = C.slice(n0, m0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    op.run(mA, mB, cT);
    cT.store(mC);
}

// C[M, N] (float) = A[M, K] (half) * B[K, N] (half)
kernel void mpp_gemm_nn_f16_f32(
    device half* A_ptr             [[buffer(0)]],
    device half* B_ptr             [[buffer(1)]],
    device float* C_ptr            [[buffer(2)]],
    constant MppGemmParams& p      [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]])
{
    int M = int(p.M);
    int N = int(p.N);
    int K = int(p.K);
    int m0 = int(tgid.y) * 64;
    int n0 = int(tgid.x) * 32;
    if (m0 >= M || n0 >= N) return;

    auto A = tensor<device half,  dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
    auto B = tensor<device half,  dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(N, K));
    auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));

    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, m0);
    auto mB = B.slice(n0, 0);
    auto mC = C.slice(n0, m0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    op.run(mA, mB, cT);
    cT.store(mC);
}
