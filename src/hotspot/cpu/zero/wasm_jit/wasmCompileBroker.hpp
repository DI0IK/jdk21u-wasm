#ifndef CPU_ZERO_WASM_JIT_WASMCOMPILEBROKER_HPP
#define CPU_ZERO_WASM_JIT_WASMCOMPILEBROKER_HPP

#include "memory/allStatic.hpp"
#include "utilities/exceptions.hpp"

class Method;

class WasmCompileBroker : public AllStatic {
 public:
  static void initialize(TRAPS);
  static void enqueue(Method* method);
};

#endif // CPU_ZERO_WASM_JIT_WASMCOMPILEBROKER_HPP
