#ifndef CPU_ZERO_WASM_JIT_WASMIR_HPP
#define CPU_ZERO_WASM_JIT_WASMIR_HPP

#include "wasm_jit/wasmBinaryEncoder.hpp"
#include <stdint.h>

class Method;

enum WasmSlotType : uint8_t {
  SLOT_VOID   = 0,
  SLOT_INT    = 1,
  SLOT_LONG   = 2,
  SLOT_FLOAT  = 3,
  SLOT_DOUBLE = 4,
  SLOT_OOP    = 5,
  SLOT_TOP    = 6  // Second slot of a 64-bit long/double
};

inline WasmValType slot_to_wasm_type(WasmSlotType t) {
  switch (t) {
    case SLOT_LONG:   return WASM_TYPE_I64;
    case SLOT_FLOAT:  return WASM_TYPE_F32;
    case SLOT_DOUBLE: return WASM_TYPE_F64;
    case SLOT_INT:
    case SLOT_OOP:
    default:          return WASM_TYPE_I32;
  }
}

struct WasmBasicBlock {
  uint32_t      id;
  uint32_t      start_bci;
  uint32_t      end_bci; // exclusive
  uint32_t*     succs;
  uint32_t      num_succs;
  WasmSlotType* entry_stack;
  int32_t       entry_stack_height; // -1 if unvisited
  bool          is_loop_header;
};

class WasmMethodIR {
 private:
  Method*         _method;
  const uint8_t*  _code;
  uint32_t        _code_len;
  uint16_t        _max_locals;
  uint16_t        _max_stack;
  WasmBasicBlock* _blocks;
  uint32_t        _num_blocks;
  uint32_t*       _bci_to_block; // length _code_len, UINT32_MAX if not a block start
  bool*           _local_is_oop; // length _max_locals
  bool            _has_oops;

  bool discover_blocks();
  bool simulate_types();

 public:
  WasmMethodIR(Method* method);
  ~WasmMethodIR();

  WasmMethodIR(const WasmMethodIR&) = delete;
  WasmMethodIR& operator=(const WasmMethodIR&) = delete;

  bool build();

  Method* method() const { return _method; }
  const uint8_t* code() const { return _code; }
  uint32_t code_len() const { return _code_len; }
  uint16_t max_locals() const { return _max_locals; }
  uint16_t max_stack() const { return _max_stack; }
  uint32_t num_blocks() const { return _num_blocks; }
  const WasmBasicBlock& block(uint32_t idx) const { return _blocks[idx]; }
  uint32_t block_at_bci(uint32_t bci) const {
    return (bci < _code_len) ? _bci_to_block[bci] : UINT32_MAX;
  }
  bool local_is_oop(uint16_t idx) const {
    return (idx < _max_locals && _local_is_oop != nullptr) ? _local_is_oop[idx] : false;
  }
  bool has_oops() const { return _has_oops; }

  static bool is_phase2_supported_method(Method* method);
};

#endif // CPU_ZERO_WASM_JIT_WASMIR_HPP
