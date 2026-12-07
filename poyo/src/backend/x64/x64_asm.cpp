// Poyo x86-64 backend: the assembler wrapper (fixups, relocations, dispatch sequences).
#include "backend/x64/x64_internal.h"

#include "mem/guest_map.h"
#include "mem/layout.h"

namespace poyo::backend::x64 {

using namespace regs;

void Asm::FixCode(uint32_t target, uint32_t immBytes) {
    const uint32_t field = Pos() - 4 - immBytes;
    fixups.push_back(Fixup{field, Pos(), false, target, inCold});
    relocs.push_back(Reloc{field, target, RelocKind::CodeArenaRel32, inCold, static_cast<uint8_t>(4 + immBytes)});
}

void Asm::FixData(uint32_t target, uint32_t immBytes) {
    const uint32_t field = Pos() - 4 - immBytes;
    fixups.push_back(Fixup{field, Pos(), true, target, inCold});
    relocs.push_back(Reloc{field, target, RelocKind::DataArenaRel32, inCold, static_cast<uint8_t>(4 + immBytes)});
}

void Asm::LeaCode(const Reg64& r, uint32_t codeOffset) {
    g.lea(r, ptr[rip]);
    FixCode(codeOffset);
}

void Asm::LeaData(const Reg64& r, uint32_t dataOffset) {
    g.lea(r, ptr[rip]);
    FixData(dataOffset);
}

void Asm::JmpCode(uint32_t codeOffset) {
    g.db(0xE9);
    g.dd(0);
    FixCode(codeOffset);
}

void Asm::JccCode(int cc, uint32_t codeOffset) {
    g.db(0x0F);
    g.db(0x80 | (cc & 15));
    g.dd(0);
    FixCode(codeOffset);
}

void Asm::CallCode(uint32_t codeOffset) {
    g.db(0xE8);
    g.dd(0);
    FixCode(codeOffset);
}

void Asm::MovAbs(const Reg64& r, const void* p) {
    g.db(0x48 | ((r.getIdx() >> 3) & 1));
    g.db(0xB8 | (r.getIdx() & 7));
    g.dq(reinterpret_cast<uint64_t>(p));
}

void Asm::CallAbs(const void* fn) {
    MovAbs(rax, fn);
    g.call(rax);
}

void Asm::TableTargetEax() {
    // ecx = eax ^ 0x80000000 (one lea instead of mov + xor); below 0x20000000 exactly for a fetchable pc, and then
    // its window offset: the canonical pc of every view, the table index (eax is word aligned: jit_abi.h NPC).
    g.lea(ecx, ptr[rax - 0x7FFFFFFF - 1]);
    g.cmp(ecx, guest::kFetchSize);
    if (fetchExitLabel)
        g.jae(*fetchExitLabel, CodeWriter::T_NEAR);
    else
        JccCode(0x3, fetchExit);  // jae
    g.mov(ecx, dword[r15 + rcx + static_cast<int32_t>(layout::kDispatchOffset)]);
    LeaCode(rdx, 0);
    g.add(rdx, rcx);
}

void Asm::DispatchEax() {
    TableTargetEax();
    g.jmp(rdx);
}

void Asm::DispatchStatic(uint32_t pc) {
    const int32_t disp = static_cast<int32_t>(static_cast<int64_t>(pc & 0x3FFFFFFCu) + layout::kDispatchOffset);
    g.mov(eax, pc);
    g.mov(ecx, dword[r15 + disp]);
    LeaCode(rdx, 0);
    g.add(rdx, rcx);
    g.jmp(rdx);
}

}  // namespace poyo::backend::x64
