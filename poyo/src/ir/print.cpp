#include "ir/print.h"

#include "ir/helpers.h"

#include <cinttypes>
#include <cstdarg>
#include <cstdio>

namespace poyo::ir {
namespace {

void Appendf(std::string& s, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
void Appendf(std::string& s, const char* fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n > 0) s.append(buf, static_cast<size_t>(n) < sizeof buf ? static_cast<size_t>(n) : sizeof buf - 1);
}

const char* ReasonName(ExitReason r) {
    switch (r) {
        case ExitReason::None: return "none";
        case ExitReason::Syscall: return "syscall";
        case ExitReason::Rfi: return "rfi";
        case ExitReason::Trap: return "trap";
        case ExitReason::Invalid: return "invalid";
        case ExitReason::Breakpoint: return "breakpoint";
        case ExitReason::Idle: return "idle";
        case ExitReason::FpUnavailable: return "fp_unavailable";
    }
    return "?";
}

void Operand(std::string& s, ValueId v, bool& first) {
    s += first ? " " : ", ";
    first = false;
    if (v == kNoValue)
        s += "_";
    else
        Appendf(s, "v%u", v);
}

}  // namespace

const char* TypeName(Type t) {
    switch (t) {
        case Type::None: return "none";
        case Type::I32: return "i32";
        case Type::I64: return "i64";
        case Type::F64: return "f64";
        case Type::V128: return "v128";
    }
    return "?";
}

namespace {

std::string PrintInstImpl(const Function& f, ValueId v, const Block* holder) {
    std::string s;
    if (v >= f.insts.size()) {
        Appendf(s, "<bad v%u>", v);
        return s;
    }
    const Inst& inst = f.insts[v];
    const OpInfo& info = GetOpInfo(inst.op);
    if (inst.type != Type::None) Appendf(s, "v%u:%s = ", v, TypeName(inst.type));
    s += info.name;
    bool first = true;
    switch (inst.op) {
        case Op::ConstI32:
        case Op::ConstI64:
        case Op::ConstF64: Appendf(s, " 0x%" PRIx64, inst.imm); break;
        case Op::Phi: {
            s += " [";
            if (!holder) {
                for (const Block& b : f.blocks)
                    for (ValueId x : b.insts)
                        if (x == v) holder = &b;
            }
            for (uint32_t i = 0; i < inst.a; ++i) {
                if (i) s += ", ";
                const ValueId arg = inst.imm + i < f.phiArgs.size() ? f.phiArgs[inst.imm + i] : kNoValue;
                if (holder && i < holder->preds.size())
                    Appendf(s, "block%u: v%u", holder->preds[i], arg);
                else
                    Appendf(s, "?: v%u", arg);
            }
            s += "]";
            break;
        }
        case Op::LoadReg: Appendf(s, " %s", RegName(static_cast<Reg>(inst.imm))); break;
        case Op::StoreReg:
            Appendf(s, " %s", RegName(static_cast<Reg>(inst.imm)));
            first = false;
            Operand(s, inst.a, first);
            break;
        case Op::ShlI:
        case Op::ShrI:
        case Op::SarI:
        case Op::RotlI:
        case Op::CarrySarI:
        case Op::CrBit:
            Operand(s, inst.a, first);
            Appendf(s, ", %" PRIu64, inst.imm);
            break;
        case Op::CrSetBit:
            Operand(s, inst.a, first);
            Appendf(s, ", %" PRIu64, inst.imm);
            Operand(s, inst.b, first);
            break;
        case Op::PsqLoad:
        case Op::PsqStore: {
            ValueId ops[3];
            const uint32_t n = ValueOperands(inst, ops);
            for (uint32_t i = 0; i < n; ++i) Operand(s, ops[i], first);
            Appendf(s, ", w=%u", static_cast<unsigned>(inst.imm & 1));
            break;
        }
        case Op::PsqLoadK:
        case Op::PsqStoreK: {
            ValueId ops[3];
            const uint32_t n = ValueOperands(inst, ops);
            for (uint32_t i = 0; i < n; ++i) Operand(s, ops[i], first);
            Appendf(s, ", w=%u type=%u scale=%u", static_cast<unsigned>(inst.imm & 1),
                    static_cast<unsigned>((inst.imm >> 1) & 7), static_cast<unsigned>((inst.imm >> 4) & 0x3F));
            break;
        }
        case Op::CallHelper: {
            Appendf(s, " %s", GetHelperInfo(HelperOf(inst)).name);
            if (HelperImm(inst)) Appendf(s, " #0x%x", HelperImm(inst));
            ValueId ops[3];
            const uint32_t n = ValueOperands(inst, ops);
            first = false;
            for (uint32_t i = 0; i < n; ++i) Operand(s, ops[i], first);
            break;
        }
        case Op::Interp:
            Appendf(s, " pc=0x%08x word=0x%08x", static_cast<uint32_t>(inst.imm), static_cast<uint32_t>(inst.imm >> 32));
            break;
        case Op::Jump: Appendf(s, " block%u", static_cast<uint32_t>(inst.imm)); break;
        case Op::Branch:
            Operand(s, inst.a, first);
            Appendf(s, ", block%u, block%u", static_cast<uint32_t>(inst.imm), static_cast<uint32_t>(inst.imm >> 32));
            break;
        case Op::Exit: Appendf(s, " 0x%08x", static_cast<uint32_t>(inst.imm)); break;
        case Op::Call:
            Appendf(s, " 0x%08x ret=0x%08x cont=block%u", static_cast<uint32_t>(inst.imm),
                    static_cast<uint32_t>(inst.imm >> 32), inst.a);
            break;
        case Op::CallIndirect:
            Operand(s, inst.a, first);
            Appendf(s, " ret=0x%08x cont=block%u", static_cast<uint32_t>(inst.imm), inst.b);
            break;
        case Op::HostExit:
            Appendf(s, " %s 0x%08x", ReasonName(static_cast<ExitReason>(inst.imm & 0xFF)),
                    static_cast<uint32_t>(inst.imm >> 32));
            break;
        default: {
            ValueId ops[3];
            const uint32_t n = ValueOperands(inst, ops);
            for (uint32_t i = 0; i < n; ++i) Operand(s, ops[i], first);
            if (inst.imm) Appendf(s, " #0x%" PRIx64, inst.imm);
            break;
        }
    }
    if ((inst.flags & kFlagSideEffect) && !(info.flags & kOpSideEffect)) s += " !se";
    if ((inst.flags & kFlagBarrier) && !(info.flags & kOpBarrier)) s += " !barrier";
    if (inst.flags & kFlagFusedCmp) s += " !fused";
    if (inst.flags & kFlagFusedAddr) s += " !addr";
    if (inst.flags & kFlagNoSnan) s += " !nosnan";
    if (inst.flags & kFlagGuarded) s += " !guarded";
    return s;
}

}  // namespace

std::string PrintInst(const Function& f, ValueId v) { return PrintInstImpl(f, v, nullptr); }

std::string Print(const Function& f) {
    std::string s;
    Appendf(s, "func entry=0x%08x\n", f.entryPc);
    for (BlockId b = 0; b < f.blocks.size(); ++b) {
        const Block& block = f.blocks[b];
        Appendf(s, "block%u pc=0x%08x%s preds=[", b, block.pc, block.barrierEntry ? " barrier-entry" : "");
        for (uint32_t i = 0; i < block.preds.size(); ++i) Appendf(s, "%sblock%u", i ? ", " : "", block.preds[i]);
        s += "]\n";
        for (ValueId v : block.insts) {
            s += "  ";
            s += PrintInstImpl(f, v, &block);
            s += "\n";
        }
    }
    for (const CodeRange& r : f.code) Appendf(s, "code [0x%08x, 0x%08x)\n", r.start, r.end);
    return s;
}

}  // namespace poyo::ir
