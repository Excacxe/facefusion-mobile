#pragma once

#include <cstddef>
#include <string>

namespace ffort {

using Handle = void*;

// Optional, model-specific ONNX Runtime CPU session. QNN remains owned by ffnn.
Handle open(const std::string& modelPath);
void release(Handle handle);
bool execute(Handle handle, const float* input, size_t inputCount,
             float* output, size_t outputCount);
const char* lastError();
// The provider selected when open() succeeded, including why NNAPI fell back to CPU.
const char* providerNote();

}  // namespace ffort
