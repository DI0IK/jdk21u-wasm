#ifndef CPU_ZERO_WASM_JIT_WASMCFGSTRUCTURER_HPP
#define CPU_ZERO_WASM_JIT_WASMCFGSTRUCTURER_HPP

#include "wasm_jit/wasmBinaryEncoder.hpp"
#include "wasm_jit/wasmCodegen.hpp"
#include "wasm_jit/wasmIR.hpp"

class WasmCfgStructurer {
 public:
  static bool emit_cfg(const WasmMethodIR& ir, WasmCodegen& cg, WasmByteBuffer& out_code);
};

#endif // CPU_ZERO_WASM_JIT_WASMCFGSTRUCTURER_HPP
