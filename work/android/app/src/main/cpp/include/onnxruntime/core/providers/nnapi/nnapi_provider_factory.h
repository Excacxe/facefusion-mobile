// Minimal declaration shim for the ONNX Runtime Android AAR.
//
// The 1.22.0 AAR exports the NNAPI provider entry point but does not package this
// provider-specific header. Keep the upstream ABI declaration and flags here so native
// code can use NNAPI without vendoring or rebuilding ONNX Runtime.
// Upstream: microsoft/onnxruntime, include/onnxruntime/core/providers/nnapi/
// nnapi_provider_factory.h (MIT License).
#pragma once

#include <onnxruntime_c_api.h>

enum NNAPIFlags {
  NNAPI_FLAG_USE_NONE = 0x000,
  NNAPI_FLAG_USE_FP16 = 0x001,
  NNAPI_FLAG_USE_NCHW = 0x002,
  NNAPI_FLAG_CPU_DISABLED = 0x004,
  NNAPI_FLAG_CPU_ONLY = 0x008,
  NNAPI_FLAG_LAST = NNAPI_FLAG_CPU_ONLY,
};

#ifdef __cplusplus
extern "C" {
#endif

ORT_EXPORT OrtStatus* ORT_API_CALL OrtSessionOptionsAppendExecutionProvider_Nnapi(
    OrtSessionOptions* options, uint32_t nnapi_flags);

#ifdef __cplusplus
}
#endif
