#ifndef CPU_ZERO_WASM_JIT_WASMIR_HPP
#define CPU_ZERO_WASM_JIT_WASMIR_HPP

#include "interpreter/bytecodes.hpp"
#include "runtime/atomic.hpp"
#include "wasm_jit/wasmBinaryEncoder.hpp"
#include <stdint.h>

inline uint8_t wasm_read_normalized_opcode(const uint8_t* code, uint32_t bci) {
  Bytecodes::Code raw = (Bytecodes::Code)Atomic::load(&code[bci]);
  if (raw < Bytecodes::number_of_java_codes) {
    return (uint8_t)raw;
  }
  switch (raw) {
    case Bytecodes::_fast_aldc:
    case Bytecodes::_fast_aldc_w:
    case Bytecodes::_return_register_finalizer:
    case Bytecodes::_invokehandle:
    case Bytecodes::_fast_linearswitch:
    case Bytecodes::_fast_binaryswitch:
    case Bytecodes::_shouldnotreachhere:
      return (uint8_t)raw;
    default:
      return (uint8_t)Bytecodes::java_code(raw);
  }
}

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

enum WasmIRFailReason : uint8_t {
  WASM_IR_OK = 0,
  WASM_IR_FAIL_UNSUPPORTED_OPCODE,
  WASM_IR_FAIL_LDC_STRING,
  WASM_IR_FAIL_LDC_CLASS,
  WASM_IR_FAIL_LDC_DYNAMIC,
  WASM_IR_FAIL_LDC_OTHER,
  WASM_IR_FAIL_UNRESOLVED_FIELD,
  WASM_IR_FAIL_UNRESOLVED_KLASS,
  WASM_IR_FAIL_UNRESOLVED_INVOKE,
  WASM_IR_FAIL_UNRESOLVED_INDY,
  WASM_IR_FAIL_INVALID_BYTECODE,
  WASM_IR_FAIL_SIMULATE_TYPES,
  WASM_IR_FAIL_OOM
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
  WasmIRFailReason _fail_reason;
  uint8_t         _fail_opcode;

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
  WasmIRFailReason fail_reason() const { return _fail_reason; }
  uint8_t fail_opcode() const { return _fail_opcode; }

  static bool is_phase2_supported_method(Method* method);
};

#endif // CPU_ZERO_WASM_JIT_WASMIR_HPP
