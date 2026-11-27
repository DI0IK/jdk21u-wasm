#ifndef CPU_ZERO_WASM_JIT_WASMSHADOWSTACK_HPP
#define CPU_ZERO_WASM_JIT_WASMSHADOWSTACK_HPP

#include <stdint.h>

class JavaThread;

extern "C" void wasm_safepoint_slowpath(JavaThread* thread);

class WasmShadowStack {
 public:
  static int32_t safepoint_slowpath_fn_idx();
};

#endif // CPU_ZERO_WASM_JIT_WASMSHADOWSTACK_HPP
