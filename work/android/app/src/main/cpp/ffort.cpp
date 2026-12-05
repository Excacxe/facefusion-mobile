#include "ffort.h"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <onnxruntime/core/providers/nnapi/nnapi_provider_factory.h>

namespace ffort {
namespace {

struct Model {
  Model(const std::string& path, bool nnapi)
      : session(environment(), path.c_str(), makeOptions(nnapi)) {
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
      throw std::runtime_error("XSeg ONNX must have one input and one output");
    Ort::AllocatorWithDefaultOptions allocator;
    auto input = session.GetInputNameAllocated(0, allocator);
    auto output = session.GetOutputNameAllocated(0, allocator);
    inputName = input.get();
    outputName = output.get();
    // GetTensorTypeAndShapeInfo() returns an UNOWNED view into its TypeInfo. Keep the
    // owners alive while reading the tensor metadata; chaining from the temporary TypeInfo
    // leaves dangling pointers and produced both the earlier "vector" exception and bogus
    // element types on device.
    auto inputType = session.GetInputTypeInfo(0);
    auto outputType = session.GetOutputTypeInfo(0);
    auto inputInfo = inputType.GetTensorTypeAndShapeInfo();
    auto outputInfo = outputType.GetTensorTypeAndShapeInfo();
    // This is the SHA-pinned FaceFusion xseg_1.onnx graph. Its contract is one float
    // NHWC [1,256,256,3] input and one float 256x256 probability plane. Its declared graph
    // dimensions are unnecessary here; avoid materializing a shape vector for symbolic
    // axes. The supplied input shape is fixed and output size is checked after inference,
    // when the runtime's output dimensions are concrete.
    if (inputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        outputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
      throw std::runtime_error("XSeg ONNX input/output must be float tensors");
  }

  static Ort::SessionOptions makeOptions(bool nnapi) {
    Ort::SessionOptions opts;
    // This optional CPU fallback is opened on top of the swapper's resident model set.
    // Even BASIC graph optimization can allocate large temporary vectors for this graph
    // on some Android builds ("std::length_error: vector"). Do no graph rewrites here;
    // inference may be slower, but avoids that startup allocation spike.
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    opts.SetIntraOpNumThreads(1);
    opts.SetInterOpNumThreads(1);
    opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    opts.DisableCpuMemArena();
    opts.DisableMemPattern();
    if (nnapi) {
      // Ask Android NNAPI to place supported ops on its GPU/NPU drivers. CPU_DISABLED
      // avoids NNAPI's reference CPU implementation; unsupported graph partitions remain
      // eligible for ORT's ordinary CPU provider. FP16 relaxation is appropriate for a
      // probability mask and generally enables more mobile accelerator kernels.
      Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_Nnapi(
          opts, NNAPI_FLAG_USE_FP16 | NNAPI_FLAG_CPU_DISABLED));
    }
    return opts;
  }

  static Ort::Env& environment() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "FaceFusion-XSeg");
    return env;
  }

  Ort::Session session;
  std::string inputName;
  std::string outputName;
  std::mutex runMutex;
};

thread_local std::string g_error;
thread_local std::string g_providerNote;
Ort::MemoryInfo& cpuMemory() {
  static Ort::MemoryInfo info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,
                                                            OrtMemTypeDefault);
  return info;
}

}  // namespace

Handle open(const std::string& modelPath) {
  g_error.clear();
  g_providerNote.clear();
  std::string nnapiError;
  try {
    g_providerNote = "NNAPI enabled (FP16; CPU disabled inside NNAPI; ORT CPU fallback allowed)";
    return new Model(modelPath, true);
  } catch (const Ort::Exception& e) {
    nnapiError = e.what();
  } catch (const std::exception& e) {
    nnapiError = e.what();
  }

  try {
    g_providerNote = "CPU (NNAPI session unavailable: " + nnapiError + ")";
    return new Model(modelPath, false);
  } catch (const Ort::Exception& e) {
    g_error = e.what();
  } catch (const std::bad_alloc&) {
    g_error = "not enough memory to open the optional XSeg ONNX CPU session";
  } catch (const std::length_error& e) {
    g_error = std::string("XSeg ONNX session could not allocate a model vector: ") + e.what();
  } catch (const std::exception& e) {
    g_error = e.what();
  }
  return nullptr;
}

void release(Handle handle) { delete static_cast<Model*>(handle); }

bool execute(Handle handle, const float* input, size_t inputCount,
             float* output, size_t outputCount) {
  g_error.clear();
  if (!handle || !input || !output || inputCount != 256u * 256u * 3u ||
      outputCount != 256u * 256u) {
    g_error = "invalid XSeg input/output buffer";
    return false;
  }
  auto* model = static_cast<Model*>(handle);
  constexpr int64_t dims[] = {1, 256, 256, 3};
  try {
    std::lock_guard<std::mutex> lock(model->runMutex);
    Ort::Value tensor = Ort::Value::CreateTensor<float>(
        cpuMemory(), const_cast<float*>(input), inputCount, dims, 4);
    const char* inputNames[] = {model->inputName.c_str()};
    const char* outputNames[] = {model->outputName.c_str()};
    auto values = model->session.Run(Ort::RunOptions{nullptr}, inputNames, &tensor, 1,
                                     outputNames, 1);
    if (values.size() != 1 || !values[0].IsTensor()) {
      g_error = "XSeg ONNX returned no tensor";
      return false;
    }
    auto info = values[0].GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        info.GetElementCount() != outputCount) {
      g_error = "XSeg ONNX output must contain 256x256 float probabilities";
      return false;
    }
    const float* data = values[0].GetTensorData<float>();
    std::copy(data, data + outputCount, output);
    return true;
  } catch (const Ort::Exception& e) {
    g_error = e.what();
  } catch (const std::exception& e) {
    g_error = e.what();
  }
  return false;
}

const char* lastError() { return g_error.c_str(); }
const char* providerNote() { return g_providerNote.c_str(); }

}  // namespace ffort
