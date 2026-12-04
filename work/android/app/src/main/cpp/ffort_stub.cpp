// Headless QNN harnesses have no Android ONNX Runtime AAR. Keep ffpipe linkable there;
// the app's Android CMake target uses ffort.cpp instead.
#include "ffort.h"

namespace ffort {

Handle open(const std::string&) { return nullptr; }
void release(Handle) {}
bool execute(Handle, const float*, size_t, float*, size_t) { return false; }
const char* lastError() { return "ONNX Runtime is available only in the Android app"; }

}  // namespace ffort
