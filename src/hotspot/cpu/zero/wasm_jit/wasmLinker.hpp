#ifndef CPU_ZERO_WASM_JIT_WASMLINKER_HPP
#define CPU_ZERO_WASM_JIT_WASMLINKER_HPP

#include <stdint.h>

extern "C" int32_t wasm_jit_link_module(const uint8_t* bytes_ptr,
                                        int32_t len,
                                        int32_t* out_indices,
                                        int32_t fn_count);

#endif // CPU_ZERO_WASM_JIT_WASMLINKER_HPP
