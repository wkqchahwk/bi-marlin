// BI-MARLIN pybind entry points. Regular-tensor glue over the vendored
// (patched) Marlin host code. The GEMM entry always runs with atomics
// disabled and a caller-fixed thread_m_blocks config.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include "core/scalar_type.hpp"
#include "marlin/marlin.cuh"

namespace marlin {
void marlin_mm(const void* A, const void* B, void* C, void* C_tmp, void* b_bias,
               void* b_s, void* g_s, void* zp, int prob_m, int prob_n,
               int prob_k, int lda, void* workspace,
               vllm::ScalarType const& a_type, vllm::ScalarType const& b_type,
               vllm::ScalarType const& c_type, vllm::ScalarType const& s_type,
               bool has_bias, bool has_zp, int num_groups, int group_size,
               int dev, cudaStream_t stream, int thread_k_init,
               int thread_n_init, int sms, bool use_atomic_add,
               bool use_fp32_reduce, bool is_zp_float, int fixed_m_blocks,
               int bi_virtual_parallel);
}  // namespace marlin

torch::Tensor bi_gptq_marlin_repack(torch::Tensor& b_q_weight, int64_t size_k,
                                    int64_t size_n, int64_t num_bits);

namespace {

torch::Tensor bi_marlin_gemm_impl(torch::Tensor& a, torch::Tensor& b_q_weight,
                                  c10::optional<torch::Tensor> b_bias,
                                  torch::Tensor& b_scales,
                                  torch::Tensor& workspace, int64_t size_m,
                                  int64_t size_n, int64_t size_k,
                                  bool use_fp32_reduce, int64_t fixed_m_blocks,
                                  c10::optional<torch::Tensor> out_opt,
                                  int64_t bi_virtual_parallel = 0) {
  const bool is_fp16 = a.dtype() == torch::kFloat16;
  const bool is_bf16 = a.dtype() == torch::kBFloat16;
  TORCH_CHECK(a.is_cuda() && (is_fp16 || is_bf16),
              "bi-marlin: activation must be CUDA float16/bfloat16");
#ifdef BI_HAS_BF16
  (void)is_bf16;
#else
  TORCH_CHECK(!is_bf16,
              "bi-marlin: BF16 support was not compiled in (needs an "
              "SM80+ build with BI_HAS_BF16)");
#endif
  TORCH_CHECK(b_scales.is_cuda() && b_scales.dtype() == a.dtype(),
              "bi-marlin: scales dtype must match activation dtype");
  TORCH_CHECK(a.is_contiguous() && a.stride(1) == 1, "a must be contiguous");
  TORCH_CHECK(a.stride(0) % 8 == 0, "a stride(0) must be divisible by 8");
  TORCH_CHECK(reinterpret_cast<uint64_t>(a.data_ptr()) % 16 == 0,
              "a must be 16B aligned");
  TORCH_CHECK(b_q_weight.is_contiguous(), "b_q_weight must be contiguous");
  TORCH_CHECK(b_scales.is_contiguous() && b_scales.dim() == 2,
              "b_scales must be contiguous 2D");
  TORCH_CHECK(b_scales.size(1) == size_n, "b_scales dim1 != size_n");
  TORCH_CHECK(fixed_m_blocks == 1 || fixed_m_blocks == 2 || fixed_m_blocks == 4 ||
                  fixed_m_blocks == 6,
              "fixed_m_blocks must be 1, 2, 4 or 6");
  // The non-fp32-reduce epilogue path deadlocks with atomics forced off
  // (measured twice: EXP9, EXP24 -- first call never returns). Fail fast
  // instead of hanging the GPU context.
  TORCH_CHECK(use_fp32_reduce,
              "bi-marlin requires use_fp32_reduce=True (fp16-reduce path "
              "deadlocks with atomics disabled)");

  const int32_t device_index = (int32_t)a.get_device();
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_index);

  torch::Tensor c;
  if (out_opt.has_value()) {
    c = *out_opt;
    TORCH_CHECK(c.is_cuda() && c.dtype() == a.dtype() &&
                    c.size(0) == size_m && c.size(1) == size_n,
                "out must be (size_m, size_n) in activation dtype");
  } else {
    c = torch::empty({size_m, size_n}, a.options());
  }
  if (size_m == 0) return c;

  torch::Tensor c_tmp;
  if (use_fp32_reduce) {
    // BI-MARLIN: partial-buffer stride is set by the FORCED config
    // (fixed_m_blocks*16 rows), not by the runtime M. Sizing by M here
    // (as upstream does for its auto config) under-allocates when a large
    // fixed_m_blocks is forced at small M.
    int max_m_block_size = (int)fixed_m_blocks * 16;
    int64_t max_c_tmp_size =
        (int64_t)sms * max_m_block_size * marlin::max_thread_n;
    c_tmp = torch::empty({max_c_tmp_size},
                         a.options().dtype(torch::kFloat32));
  } else {
    c_tmp = torch::empty({1}, a.options().dtype(torch::kFloat32));
  }

  int num_groups = (int)b_scales.size(0);
  int group_size = -1;
  if (num_groups > 1) {
    TORCH_CHECK(size_k % num_groups == 0, "size_k not divisible by num_groups");
    group_size = (int)(size_k / num_groups);
  }

  bool has_bias = b_bias.has_value();
  torch::Tensor bias_empty;
  void* bias_ptr = nullptr;
  if (has_bias) {
    TORCH_CHECK(b_bias->is_contiguous() && b_bias->size(0) == size_n,
                "bad bias");
    bias_ptr = b_bias->data_ptr();
  }

  vllm::ScalarType a_type = vllm::ScalarType::from_id(
      is_fp16 ? vllm::kFloat16.id() : vllm::kBFloat16.id());
  vllm::ScalarType b_type = vllm::ScalarType::from_id(vllm::kFE4M3fn.id());
  vllm::ScalarType c_type = a_type;
  vllm::ScalarType s_type = a_type;

  int bi_p0 = (int)bi_virtual_parallel;
  if (bi_p0 < 0) {
    // Auto = P0=1 (virtual == one row-chunk). P0>1 breaks the template's
    // slice bijection when actual_parallel < P0 (measured EXP15/EXP18:
    // wrong boundary-tile results at M>=128 for sms/n_tiles>1 shapes).
    bi_p0 = 1;
  }
  marlin::marlin_mm(
      a.data_ptr(), b_q_weight.data_ptr(), c.data_ptr(), c_tmp.data_ptr(),
      bias_ptr, b_scales.data_ptr(), nullptr, nullptr, (int)size_m,
      (int)size_n, (int)size_k, (int)a.stride(0), workspace.data_ptr(),
      a_type, b_type, c_type, s_type, has_bias, /*has_zp=*/false, num_groups,
      group_size, device_index, c10::cuda::getCurrentCUDAStream(device_index),
      /*thread_k_init=*/-1, /*thread_n_init=*/-1, sms,
      /*use_atomic_add=*/false, use_fp32_reduce, /*is_zp_float=*/false,
      (int)fixed_m_blocks, bi_p0);
  return c;
}

torch::Tensor bi_marlin_gemm(torch::Tensor& a, torch::Tensor& b_q_weight,
                             c10::optional<torch::Tensor> b_bias,
                             torch::Tensor& b_scales, torch::Tensor& workspace,
                             int64_t size_m, int64_t size_n, int64_t size_k,
                             bool use_fp32_reduce, int64_t fixed_m_blocks) {
  return bi_marlin_gemm_impl(a, b_q_weight, b_bias, b_scales, workspace,
                             size_m, size_n, size_k, use_fp32_reduce,
                             fixed_m_blocks, c10::nullopt);
}

torch::Tensor bi_marlin_gemm_out(torch::Tensor& a, torch::Tensor& b_q_weight,
                                 c10::optional<torch::Tensor> b_bias,
                                 torch::Tensor& b_scales,
                                 torch::Tensor& workspace, torch::Tensor& out,
                                 int64_t size_m, int64_t size_n, int64_t size_k,
                                 bool use_fp32_reduce, int64_t fixed_m_blocks) {
  return bi_marlin_gemm_impl(a, b_q_weight, b_bias, b_scales, workspace,
                             size_m, size_n, size_k, use_fp32_reduce,
                             fixed_m_blocks, out);
}

torch::Tensor bi_marlin_gemm_virtual(torch::Tensor& a, torch::Tensor& b_q_weight,
                                     c10::optional<torch::Tensor> b_bias,
                                     torch::Tensor& b_scales,
                                     torch::Tensor& workspace, torch::Tensor& out,
                                     int64_t size_m, int64_t size_n,
                                     int64_t size_k, int64_t fixed_m_blocks,
                                     int64_t bi_virtual_parallel,
                                     bool use_fp32_reduce) {
  return bi_marlin_gemm_impl(a, b_q_weight, b_bias, b_scales, workspace,
                             size_m, size_n, size_k, use_fp32_reduce,
                             fixed_m_blocks, out, bi_virtual_parallel);
}

torch::Tensor bi_marlin_gemm_chunked(torch::Tensor& a,
                                     torch::Tensor& b_q_weight,
                                     c10::optional<torch::Tensor> b_bias,
                                     torch::Tensor& b_scales,
                                     torch::Tensor& workspace,
                                     torch::Tensor& out, int64_t size_m,
                                     int64_t size_n, int64_t size_k,
                                     int64_t chunk_rows,
                                     int64_t fixed_m_blocks) {
  TORCH_CHECK(chunk_rows > 0, "chunk_rows must be > 0");
  for (int64_t off = 0; off < size_m; off += chunk_rows) {
    int64_t rows = std::min(chunk_rows, size_m - off);
    auto a_chunk = a.slice(0, off, off + rows);
    auto c_chunk = out.slice(0, off, off + rows);
    bi_marlin_gemm_impl(a_chunk, b_q_weight, b_bias, b_scales, workspace,
                        rows, size_n, size_k, /*use_fp32_reduce=*/true,
                        fixed_m_blocks, c_chunk);
  }
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("marlin_gemm", &bi_marlin_gemm, "BI fixed-config Marlin FP8 GEMM");
  m.def("marlin_gemm_out", &bi_marlin_gemm_out,
        "BI fixed-config Marlin FP8 GEMM into provided output");
  m.def("marlin_gemm_chunked", &bi_marlin_gemm_chunked,
        "BI fixed-config Marlin FP8 GEMM over fixed row chunks");
  m.def("marlin_gemm_virtual", &bi_marlin_gemm_virtual,
        "BI virtual-parallel single-launch Marlin FP8 GEMM");
  m.def("gptq_marlin_repack", &bi_gptq_marlin_repack, "Marlin weight repack");
}
