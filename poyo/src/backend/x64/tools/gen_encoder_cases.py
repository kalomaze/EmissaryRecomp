#!/usr/bin/env python3
"""Generate tests/backend_x64_encoder_cases.inc by assembling Intel-syntax x86-64
instructions with GNU as + objdump so poyo_backend_x64_encoder_tests verifies
every mnemonic, register class, addressing mode, REX/VEX2/VEX3 prefix, and edge
case emitted by src/backend/x64/x64_emitter.{h,cpp}."""

import pathlib
import re
import subprocess
import tempfile

# Each entry: (C++ expression on CodeWriter `g`, Intel-syntax GNU `as` line).
CASES = [
    # --- Addressing modes (ModRM / SIB / disp0 / disp8 / disp32 / RIP / rsp / rbp / r12 / r13)
    ("g.mov(rax, qword[rbx])", "mov rax, QWORD PTR [rbx]"),
    ("g.mov(rax, qword[rsp])", "mov rax, QWORD PTR [rsp]"),
    ("g.mov(rax, qword[rbp])", "mov rax, QWORD PTR [rbp]"),
    ("g.mov(rax, qword[r12])", "mov rax, QWORD PTR [r12]"),
    ("g.mov(rax, qword[r13])", "mov rax, QWORD PTR [r13]"),
    ("g.mov(r14, qword[r15 + 0x7F])", "mov r14, QWORD PTR [r15 + 0x7F]"),
    ("g.mov(r14, qword[r15 - 0x80])", "mov r14, QWORD PTR [r15 - 0x80]"),
    ("g.mov(r14, qword[r15 + 0x80])", "mov r14, QWORD PTR [r15 + 0x80]"),
    ("g.mov(r14, qword[r15 - 0x81])", "mov r14, QWORD PTR [r15 - 0x81]"),
    ("g.mov(r9d, dword[r15 + rcx + 0x40010000])", "mov r9d, DWORD PTR [r15 + rcx + 0x40010000]"),
    ("g.mov(r9d, dword[r8 + r12 * 8 + 4])", "mov r9d, DWORD PTR [r8 + r12 * 8 + 4]"),
    ("g.mov(r9d, dword[rbp + r11 * 4])", "mov r9d, DWORD PTR [rbp + r11 * 4]"),
    ("g.mov(r9d, dword[r13 + r10 * 2 - 16])", "mov r9d, DWORD PTR [r13 + r10 * 2 - 16]"),
    ("g.mov(eax, dword[rsp + rdx * 1 + 8])", "mov eax, DWORD PTR [rsp + rdx * 1 + 8]"),
    ("g.mov(rax, qword[rip])", "mov rax, QWORD PTR [rip + 0]"),
    ("g.mov(byte[rip], 1)", "mov BYTE PTR [rip + 0], 1"),
    ("g.lea(rdi, ptr[rbx - 128])", "lea rdi, [rbx - 128]"),
    ("g.lea(r10, ptr[r11 + r12 * 8 + 0x123456])", "lea r10, [r11 + r12 * 8 + 0x123456]"),
    ("g.lea(eax, ptr[rcx + 3])", "lea eax, [rcx + 3]"),

    # --- Stack, mov, movzx, movsx, movsxd, movbe, xchg, bswap
    ("g.push(rbx)", "push rbx"),
    ("g.push(r15)", "push r15"),
    ("g.push(0x10u)", "push 0x10"),
    ("g.push(0x80001234u)", "push -0x7FFFEDCC"),
    ("g.pop(rbp)", "pop rbp"),
    ("g.pop(r12)", "pop r12"),
    ("g.mov(al, sil)", "mov al, sil"),
    ("g.mov(dil, r9b)", "mov dil, r9b"),
    ("g.mov(byte[r15 + rdx], bpl)", "mov BYTE PTR [r15 + rdx], bpl"),
    ("g.mov(word[r15 + rcx], r10w)", "mov WORD PTR [r15 + rcx], r10w"),
    ("g.mov(dword[rbx + 16], r11d)", "mov DWORD PTR [rbx + 16], r11d"),
    ("g.mov(qword[rbx + 24], r14)", "mov QWORD PTR [rbx + 24], r14"),
    ("g.mov(dil, 0xAB)", "mov dil, 0xAB"),
    ("g.mov(r8w, 0x1234)", "mov r8w, 0x1234"),
    ("g.mov(r9d, 0xDEADBEEFu)", "mov r9d, 0xDEADBEEF"),
    ("g.mov(rax, 0x12345678u)", "mov eax, 0x12345678"),
    ("g.mov(r10, 0xFFFFFFFF80000000ull)", "mov r10, -0x80000000"),
    ("g.mov(r11, 0x0123456789ABCDEFull)", "movabs r11, 0x0123456789ABCDEF"),
    ("g.mov(word[rbx + 4], 0x5678)", "mov WORD PTR [rbx + 4], 0x5678"),
    ("g.mov(dword[rip], 0x7FFFFFFFu)", "mov DWORD PTR [rip + 0], 0x7FFFFFFF"),
    ("g.mov(qword[rsp + 8], static_cast<uint64_t>(-1))", "mov QWORD PTR [rsp + 8], -1"),
    ("g.movzx(eax, al)", "movzx eax, al"),
    ("g.movzx(r8d, sil)", "movzx r8d, sil"),
    ("g.movzx(edx, byte[r15 + rdx + 0x40010000])", "movzx edx, BYTE PTR [r15 + rdx + 0x40010000]"),
    ("g.movzx(r9d, word[r15 + rcx])", "movzx r9d, WORD PTR [r15 + rcx]"),
    ("g.movsx(eax, dil)", "movsx eax, dil"),
    ("g.movsx(r10d, r11w)", "movsx r10d, r11w"),
    ("g.movsx(eax, byte[r15 + rcx])", "movsx eax, BYTE PTR [r15 + rcx]"),
    ("g.movsx(r8d, word[rbx + 16])", "movsx r8d, WORD PTR [rbx + 16]"),
    ("g.movsxd(rax, ecx)", "movsxd rax, ecx"),
    ("g.movsxd(r12, dword[rbx + 8])", "movsxd r12, DWORD PTR [rbx + 8]"),
    ("g.movbe(r8w, word[r15 + rcx])", "movbe r8w, WORD PTR [r15 + rcx]"),
    ("g.movbe(r9d, dword[r15 + rcx])", "movbe r9d, DWORD PTR [r15 + rcx]"),
    ("g.movbe(r10, qword[r15 + rcx])", "movbe r10, QWORD PTR [r15 + rcx]"),
    ("g.movbe(word[r15 + rcx], r8w)", "movbe WORD PTR [r15 + rcx], r8w"),
    ("g.movbe(dword[r15 + rcx], r9d)", "movbe DWORD PTR [r15 + rcx], r9d"),
    ("g.movbe(qword[r15 + rcx], r10)", "movbe QWORD PTR [r15 + rcx], r10"),
    ("g.xchg(rax, rcx)", "xchg rax, rcx"),
    ("g.xchg(r8, r9)", "xchg r8, r9"),
    ("g.bswap(ecx)", "bswap ecx"),
    ("g.bswap(r11d)", "bswap r11d"),
    ("g.bswap(rax)", "bswap rax"),
    ("g.bswap(r12)", "bswap r12"),

    # --- ALU, test, unary, imul, shifts, bit ops, BMI1/2
    ("g.add(eax, r8d)", "add eax, r8d"),
    ("g.add(r10, qword[rbx + 8])", "add r10, QWORD PTR [rbx + 8]"),
    ("g.add(dword[rbx + 8], ecx)", "add DWORD PTR [rbx + 8], ecx"),
    ("g.add(rsp, 40)", "add rsp, 40"),
    ("g.add(rax, 0x1000)", "add rax, 0x1000"),
    ("g.add(r9d, 0x1000)", "add r9d, 0x1000"),
    ("g.sub(dword[rip], 1)", "sub DWORD PTR [rip + 0], 1"),
    ("g.sub(rdx, qword[rbx + 16])", "sub rdx, QWORD PTR [rbx + 16]"),
    ("g.and_(eax, ~3u)", "and eax, -4"),
    ("g.and_(r11, 0x3FFFFFFFu)", "and r11, 0x3FFFFFFF"),
    ("g.or_(r8d, r9d)", "or r8d, r9d"),
    ("g.xor_(ecx, edx)", "xor ecx, edx"),
    ("g.sbb(r10d, r10d)", "sbb r10d, r10d"),
    ("g.cmp(ecx, 0x20000000u)", "cmp ecx, 0x20000000"),
    ("g.cmp(byte[r15 + rdx + 0x40010000], 0)", "cmp BYTE PTR [r15 + rdx + 0x40010000], 0"),
    ("g.cmp(rsp, qword[rbx + 128])", "cmp rsp, QWORD PTR [rbx + 128]"),
    ("g.test(eax, eax)", "test eax, eax"),
    ("g.test(r8, r9)", "test r8, r9"),
    ("g.test(al, 0x10)", "test al, 0x10"),
    ("g.test(dil, 0x04)", "test dil, 0x04"),
    ("g.test(byte[r15 + rdx], 2)", "test BYTE PTR [r15 + rdx], 2"),
    ("g.test(eax, 0x80000000u)", "test eax, 0x80000000"),
    ("g.test(r10d, 0xFFu)", "test r10d, 0xFF"),
    ("g.neg(r11d)", "neg r11d"),
    ("g.not_(r8d)", "not r8d"),
    ("g.div(ecx)", "div ecx"),
    ("g.idiv(ecx)", "idiv ecx"),
    ("g.cdq()", "cdq"),
    ("g.imul(r8d, dword[r9 + r10 * 8 + 4])", "imul r8d, DWORD PTR [r9 + r10 * 8 + 4]"),
    ("g.imul(r8, r9)", "imul r8, r9"),
    ("g.imul(r8d, r8d, 7)", "imul r8d, r8d, 7"),
    ("g.imul(r8d, r8d, 0x12345)", "imul r8d, r8d, 0x12345"),
    ("g.rol(cx, 8)", "rol cx, 8"),
    ("g.rol(r8w, 8)", "rol r8w, 8"),
    ("g.rol(r9d, 1)", "rol r9d, 1"),
    ("g.rol(r9d, 5)", "rol r9d, 5"),
    ("g.rol(r9d, cl)", "rol r9d, cl"),
    ("g.shl(rdx, 29)", "shl rdx, 29"),
    ("g.shl(r8, cl)", "shl r8, cl"),
    ("g.shr(r10d, 12)", "shr r10d, 12"),
    ("g.shr(r10d, cl)", "shr r10d, cl"),
    ("g.sar(rcx, 63)", "sar rcx, 63"),
    ("g.sar(r11, cl)", "sar r11, cl"),
    ("g.bts(r8, 63)", "bts r8, 63"),
    ("g.bsr(r8d, r9d)", "bsr r8d, r9d"),
    ("g.lzcnt(r8d, dword[rbx + 16])", "lzcnt r8d, DWORD PTR [rbx + 16]"),
    ("g.andn(r8d, r9d, r10d)", "andn r8d, r9d, r10d"),
    ("g.andn(eax, ecx, dword[rbx + 8])", "andn eax, ecx, DWORD PTR [rbx + 8]"),
    ("g.shlx(r8, r9, r10)", "shlx r8, r9, r10"),
    ("g.shrx(r8, r9, r10)", "shrx r8, r9, r10"),
    ("g.sarx(r8, r9, r10)", "sarx r8, r9, r10"),
    ("g.rorx(r8d, r9d, 7)", "rorx r8d, r9d, 7"),
    ("g.rorx(eax, dword[rbx + 16], 13)", "rorx eax, DWORD PTR [rbx + 16], 13"),

    # --- CMOVcc, SETcc, indirect call/jmp, ret
    ("g.cmovb(rax, qword[rip])", "cmovb rax, QWORD PTR [rip + 0]"),
    ("g.cmova(r8, qword[rip])", "cmova r8, QWORD PTR [rip + 0]"),
    ("g.cmovp(r9, qword[rip])", "cmovp r9, QWORD PTR [rip + 0]"),
    ("g.cmovz(r8d, r9d)", "cmovz r8d, r9d"),
    ("g.cmovnz(r10, r11)", "cmovnz r10, r11"),
    ("g.seto(al)", "seto al"),
    ("g.setb(sil)", "setb sil"),
    ("g.sete(r8b)", "sete r8b"),
    ("g.setne(dil)", "setne dil"),
    ("g.setg(r12b)", "setg r12b"),
    ("g.call(rax)", "call rax"),
    ("g.call(r10)", "call r10"),
    ("g.call(qword[rip])", "call QWORD PTR [rip + 0]"),
    ("g.jmp(rdx)", "jmp rdx"),
    ("g.ret()", "ret"),
    ("g.ret(8)", "ret 8"),

    # --- Legacy SSE2 / SSE3 / SSE4.1
    ("g.movsd(xmm0, qword[rbx + 64])", "movsd xmm0, QWORD PTR [rbx + 64]"),
    ("g.movsd(qword[rbx + 64], xmm12)", "movsd QWORD PTR [rbx + 64], xmm12"),
    ("g.movaps(xmm1, xmm9)", "movaps xmm1, xmm9"),
    ("g.movaps(xword[rsp + 16], xmm8)", "movaps XMMWORD PTR [rsp + 16], xmm8"),
    ("g.movapd(xmm10, xmm2)", "movapd xmm10, xmm2"),
    ("g.movups(xmm3, xword[rbx + 32])", "movups xmm3, XMMWORD PTR [rbx + 32]"),
    ("g.movups(xword[rbx + 32], xmm11)", "movups XMMWORD PTR [rbx + 32], xmm11"),
    ("g.movdqa(xmm4, xmm5)", "movdqa xmm4, xmm5"),
    ("g.movdqu(xmm4, xword[rbx + 16])", "movdqu xmm4, XMMWORD PTR [rbx + 16]"),
    ("g.movdqu(xword[r10 + 32], xmm11)", "movdqu XMMWORD PTR [r10 + 32], xmm11"),
    ("g.movddup(xmm6, qword[rbx + 80])", "movddup xmm6, QWORD PTR [rbx + 80]"),
    ("g.movhlps(xmm7, xmm13)", "movhlps xmm7, xmm13"),
    ("g.movhpd(xmm2, qword[rbx + 88])", "movhpd xmm2, QWORD PTR [rbx + 88]"),
    ("g.movhpd(qword[rbx + 88], xmm9)", "movhpd QWORD PTR [rbx + 88], xmm9"),
    ("g.movlpd(xmm2, qword[rbx + 80])", "movlpd xmm2, QWORD PTR [rbx + 80]"),
    ("g.movlpd(qword[rbx + 80], xmm9)", "movlpd QWORD PTR [rbx + 80], xmm9"),
    ("g.movd(xmm8, r9d)", "movd xmm8, r9d"),
    ("g.movd(r10d, xmm11)", "movd r10d, xmm11"),
    ("g.movd(dword[r15 + rcx], xmm3)", "movd DWORD PTR [r15 + rcx], xmm3"),
    ("g.movq(xmm8, r9)", "movq xmm8, r9"),
    ("g.movq(r10, xmm11)", "movq r10, xmm11"),
    ("g.movq(xmm1, xmm12)", "movq xmm1, xmm12"),
    ("g.movq(xmm1, qword[rbx + 8])", "movq xmm1, QWORD PTR [rbx + 8]"),
    ("g.movq(qword[rbx + 8], xmm1)", "movq QWORD PTR [rbx + 8], xmm1"),
    ("g.addsd(xmm0, xmm1)", "addsd xmm0, xmm1"),
    ("g.addpd(xmm8, xmm9)", "addpd xmm8, xmm9"),
    ("g.subsd(xmm2, qword[rbx + 64])", "subsd xmm2, QWORD PTR [rbx + 64]"),
    ("g.subpd(xmm3, xword[rbx + 64])", "subpd xmm3, XMMWORD PTR [rbx + 64]"),
    ("g.mulsd(xmm4, xmm5)", "mulsd xmm4, xmm5"),
    ("g.mulpd(xmm6, xmm7)", "mulpd xmm6, xmm7"),
    ("g.mulss(xmm0, xmm1)", "mulss xmm0, xmm1"),
    ("g.mulps(xmm2, xmm3)", "mulps xmm2, xmm3"),
    ("g.divsd(xmm4, xmm5)", "divsd xmm4, xmm5"),
    ("g.divpd(xmm6, xmm7)", "divpd xmm6, xmm7"),
    ("g.minsd(xmm0, xmm1)", "minsd xmm0, xmm1"),
    ("g.minss(xmm2, xmm3)", "minss xmm2, xmm3"),
    ("g.minps(xmm4, xmm5)", "minps xmm4, xmm5"),
    ("g.maxss(xmm6, xmm7)", "maxss xmm6, xmm7"),
    ("g.ucomisd(xmm8, qword[rbx + 16])", "ucomisd xmm8, QWORD PTR [rbx + 16]"),
    ("g.andpd(xmm0, xword[rip])", "andpd xmm0, XMMWORD PTR [rip + 0]"),
    ("g.orpd(xmm1, xword[rip])", "orpd xmm1, XMMWORD PTR [rip + 0]"),
    ("g.xorpd(xmm2, xword[rip])", "xorpd xmm2, XMMWORD PTR [rip + 0]"),
    ("g.xorps(xmm9, xmm9)", "xorps xmm9, xmm9"),
    ("g.pand(xmm3, xmm4)", "pand xmm3, xmm4"),
    ("g.pxor(xmm5, xmm6)", "pxor xmm5, xmm6"),
    ("g.paddq(xmm7, xword[rip])", "paddq xmm7, XMMWORD PTR [rip + 0]"),
    ("g.pcmpgtd(xmm8, xmm9)", "pcmpgtd xmm8, xmm9"),
    ("g.packssdw(xmm0, xmm1)", "packssdw xmm0, xmm1"),
    ("g.packusdw(xmm8, xmm9)", "packusdw xmm8, xmm9"),
    ("g.packsswb(xmm2, xmm3)", "packsswb xmm2, xmm3"),
    ("g.packuswb(xmm4, xmm5)", "packuswb xmm4, xmm5"),
    ("g.pshufb(xmm0, xword[rip])", "pshufb xmm0, XMMWORD PTR [rip + 0]"),
    ("g.pshufb(xmm10, xmm11)", "pshufb xmm10, xmm11"),
    ("g.unpcklpd(xmm6, xmm7)", "unpcklpd xmm6, xmm7"),
    ("g.unpckhpd(xmm8, xmm9)", "unpckhpd xmm8, xmm9"),
    ("g.shufpd(xmm0, xmm1, 2)", "shufpd xmm0, xmm1, 2"),
    ("g.shufps(xmm2, xmm3, 0x44)", "shufps xmm2, xmm3, 0x44"),
    ("g.pshufd(xmm4, xmm5, 0x1B)", "pshufd xmm4, xmm5, 0x1B"),
    ("g.pshuflw(xmm6, xmm7, 0xE4)", "pshuflw xmm6, xmm7, 0xE4"),
    ("g.cmplesd(xmm0, xmm1)", "cmplesd xmm0, xmm1"),
    ("g.cmplepd(xmm8, xmm9)", "cmplepd xmm8, xmm9"),
    ("g.cvtpd2ps(xmm0, xmm1)", "cvtpd2ps xmm0, xmm1"),
    ("g.cvtps2pd(xmm2, xmm3)", "cvtps2pd xmm2, xmm3"),
    ("g.cvtsd2ss(xmm4, xmm5)", "cvtsd2ss xmm4, xmm5"),
    ("g.cvtss2sd(xmm6, xmm7)", "cvtss2sd xmm6, xmm7"),
    ("g.cvtsi2sd(xmm8, r9d)", "cvtsi2sd xmm8, r9d"),
    ("g.cvtsi2sd(xmm8, r9)", "cvtsi2sd xmm8, r9"),
    ("g.cvtsd2si(r10d, xmm11)", "cvtsd2si r10d, xmm11"),
    ("g.cvttsd2si(eax, xmm2)", "cvttsd2si eax, xmm2"),
    ("g.cvttss2si(ecx, xmm3)", "cvttss2si ecx, xmm3"),
    ("g.cvttps2dq(xmm4, xmm5)", "cvttps2dq xmm4, xmm5"),

    # --- VEX AVX / AVX2 / FMA3 (both 2-byte C5 and 3-byte C4 VEX forms!)
    ("g.vmovsd(xmm0, xmm1, xmm2)", "vmovsd xmm0, xmm1, xmm2"),
    ("g.vmovsd(xmm9, xmm10, xmm11)", "vmovsd xmm9, xmm10, xmm11"),
    ("g.vmovdqu(xmm2, xword[rbx + 16])", "vmovdqu xmm2, XMMWORD PTR [rbx + 16]"),
    ("g.vmovdqu(xword[r11 + 48], xmm13)", "vmovdqu XMMWORD PTR [r11 + 48], xmm13"),
    ("g.vmovd(xmm3, dword[r15 + rcx])", "vmovd xmm3, DWORD PTR [r15 + rcx]"),
    ("g.vmovd(dword[r8 + 12], xmm9)", "vmovd DWORD PTR [r8 + 12], xmm9"),
    ("g.vmovq(xmm4, qword[r15 + rax])", "vmovq xmm4, QWORD PTR [r15 + rax]"),
    ("g.vmovq(qword[r9 + 24], xmm12)", "vmovq QWORD PTR [r9 + 24], xmm12"),
    ("g.vmovddup(xmm0, qword[rbx + 16])", "vmovddup xmm0, QWORD PTR [rbx + 16]"),
    ("g.vmovddup(xmm12, xmm13)", "vmovddup xmm12, xmm13"),
    ("g.vmovlpd(xmm2, xmm3, qword[rbx + 16])", "vmovlpd xmm2, xmm3, QWORD PTR [rbx + 16]"),
    ("g.vmovhpd(xmm4, xmm5, qword[rbx + 24])", "vmovhpd xmm4, xmm5, QWORD PTR [rbx + 24]"),
    ("g.vmovmskpd(eax, xmm0)", "vmovmskpd eax, xmm0"),
    ("g.vmovmskps(r8d, xmm9)", "vmovmskps r8d, xmm9"),
    ("g.vaddsd(xmm0, xmm1, xmm2)", "vaddsd xmm0, xmm1, xmm2"),
    ("g.vaddpd(xmm8, xmm9, xword[rbx + 64])", "vaddpd xmm8, xmm9, XMMWORD PTR [rbx + 64]"),
    ("g.vsubsd(xmm3, xmm4, qword[rbx + 64])", "vsubsd xmm3, xmm4, QWORD PTR [rbx + 64]"),
    ("g.vsubpd(xmm5, xmm6, xmm7)", "vsubpd xmm5, xmm6, xmm7"),
    ("g.vmulsd(xmm0, xmm1, xmm8)", "vmulsd xmm0, xmm1, xmm8"),
    ("g.vmulpd(xmm2, xmm3, xmm4)", "vmulpd xmm2, xmm3, xmm4"),
    ("g.vdivsd(xmm5, xmm6, xmm7)", "vdivsd xmm5, xmm6, xmm7"),
    ("g.vdivpd(xmm8, xmm9, xmm10)", "vdivpd xmm8, xmm9, xmm10"),
    ("g.vandpd(xmm0, xmm1, xword[rip])", "vandpd xmm0, xmm1, XMMWORD PTR [rip + 0]"),
    ("g.vorpd(xmm2, xmm3, xword[rip])", "vorpd xmm2, xmm3, XMMWORD PTR [rip + 0]"),
    ("g.vxorpd(xmm4, xmm5, xword[rip])", "vxorpd xmm4, xmm5, XMMWORD PTR [rip + 0]"),
    ("g.vpand(xmm6, xmm7, xword[rip])", "vpand xmm6, xmm7, XMMWORD PTR [rip + 0]"),
    ("g.vpor(xmm8, xmm9, xmm10)", "vpor xmm8, xmm9, xmm10"),
    ("g.vpxor(xmm11, xmm12, xmm13)", "vpxor xmm11, xmm12, xmm13"),
    ("g.vpaddq(xmm0, xmm1, xword[rip])", "vpaddq xmm0, xmm1, XMMWORD PTR [rip + 0]"),
    ("g.vpcmpeqd(xmm2, xmm3, xword[rip])", "vpcmpeqd xmm2, xmm3, XMMWORD PTR [rip + 0]"),
    ("g.vpcmpeqq(xmm4, xmm5, xword[rip])", "vpcmpeqq xmm4, xmm5, XMMWORD PTR [rip + 0]"),
    ("g.vpcmpgtq(xmm6, xmm7, xmm8)", "vpcmpgtq xmm6, xmm7, xmm8"),
    ("g.vpshufb(xmm1, xmm2, xword[rip])", "vpshufb xmm1, xmm2, XMMWORD PTR [rip + 0]"),
    ("g.vpshufb(xmm9, xmm10, xmm11)", "vpshufb xmm9, xmm10, xmm11"),
    ("g.vpackusdw(xmm8, xmm9, xmm10)", "vpackusdw xmm8, xmm9, xmm10"),
    ("g.vptest(xmm9, xmm10)", "vptest xmm9, xmm10"),
    ("g.vpsllq(xmm0, xmm1, 35)", "vpsllq xmm0, xmm1, 35"),
    ("g.vpsrlq(xmm8, xmm9, 63)", "vpsrlq xmm8, xmm9, 63"),
    ("g.vunpcklpd(xmm0, xmm1, xmm2)", "vunpcklpd xmm0, xmm1, xmm2"),
    ("g.vunpckhpd(xmm8, xmm9, xmm10)", "vunpckhpd xmm8, xmm9, xmm10"),
    ("g.vshufpd(xmm3, xmm4, xmm5, 2)", "vshufpd xmm3, xmm4, xmm5, 2"),
    ("g.vblendvpd(xmm0, xmm1, xmm2, xmm3)", "vblendvpd xmm0, xmm1, xmm2, xmm3"),
    ("g.vblendvpd(xmm8, xmm9, xword[rbx + 32], xmm14)", "vblendvpd xmm8, xmm9, XMMWORD PTR [rbx + 32], xmm14"),
    ("g.vcmplesd(xmm0, xmm1, xmm2)", "vcmplesd xmm0, xmm1, xmm2"),
    ("g.vcmplepd(xmm3, xmm4, xmm5)", "vcmplepd xmm3, xmm4, xmm5"),
    ("g.vcmpunordpd(xmm6, xmm7, xmm7)", "vcmpunordpd xmm6, xmm7, xmm7"),
    ("g.vcmpneqpd(xmm8, xmm9, xmm10)", "vcmpneqpd xmm8, xmm9, xmm10"),
    ("g.vcvtpd2ps(xmm0, xmm1)", "vcvtpd2ps xmm0, xmm1"),
    ("g.vcvtps2pd(xmm2, xmm3)", "vcvtps2pd xmm2, xmm3"),
    ("g.vcvtsd2ss(xmm4, xmm5, xmm6)", "vcvtsd2ss xmm4, xmm5, xmm6"),
    ("g.vcvtss2sd(xmm7, xmm8, xmm9)", "vcvtss2sd xmm7, xmm8, xmm9"),
    ("g.vfmadd132pd(xmm0, xmm1, xmm2)", "vfmadd132pd xmm0, xmm1, xmm2"),
    ("g.vfmadd132sd(xmm3, xmm4, xmm5)", "vfmadd132sd xmm3, xmm4, xmm5"),
    ("g.vfmadd213pd(xmm6, xmm7, xword[rbx + 64])", "vfmadd213pd xmm6, xmm7, XMMWORD PTR [rbx + 64]"),
    ("g.vfmadd213sd(xmm8, xmm9, qword[rbx + 64])", "vfmadd213sd xmm8, xmm9, QWORD PTR [rbx + 64]"),
    ("g.vfmsub132pd(xmm10, xmm11, xmm12)", "vfmsub132pd xmm10, xmm11, xmm12"),
    ("g.vfmsub132sd(xmm0, xmm1, xmm2)", "vfmsub132sd xmm0, xmm1, xmm2"),
    ("g.vfmsub213pd(xmm3, xmm4, xmm5)", "vfmsub213pd xmm3, xmm4, xmm5"),
    ("g.vfmsub213sd(xmm6, xmm7, xmm8)", "vfmsub213sd xmm6, xmm7, xmm8"),
    ("g.vfmsub231pd(xmm9, xmm10, xmm11)", "vfmsub231pd xmm9, xmm10, xmm11"),
    ("g.vfmsub231sd(xmm12, xmm13, xmm14)", "vfmsub231sd xmm12, xmm13, xmm14"),
]


def assemble_all(asm_lines):
    with tempfile.TemporaryDirectory() as td:
        s_path = pathlib.Path(td) / "cases.s"
        o_path = pathlib.Path(td) / "cases.o"
        lines = [".intel_syntax noprefix", ".text"]
        for i, insn in enumerate(asm_lines):
            lines.append(f"L_{i}:")
            lines.append(f"    {insn}")
        lines.append(f"L_{len(asm_lines)}:")
        s_path.write_text("\n".join(lines) + "\n")
        subprocess.run(["as", "--64", "-o", str(o_path), str(s_path)], check=True)
        out = subprocess.check_output(["objdump", "-d", "-M", "intel", "--no-show-raw-insn", str(o_path)], text=True)
        # Better: dump raw section + symbol offsets via objcopy + nm!
        bin_path = pathlib.Path(td) / "cases.bin"
        subprocess.run(["objcopy", "-O", "binary", "-j", ".text", str(o_path), str(bin_path)], check=True)
        raw = bin_path.read_bytes()
        nm = subprocess.check_output(["nm", "-n", str(o_path)], text=True)
        offs = {}
        for line in nm.splitlines():
            m = re.match(r"([0-9a-fA-F]+)\s+[tT]\s+L_(\d+)$", line.strip())
            if m:
                offs[int(m.group(2))] = int(m.group(1), 16)
        result = []
        for i in range(len(asm_lines)):
            result.append(raw[offs[i]:offs[i + 1]])
        return result


def main():
    encoded = assemble_all([asm for _, asm in CASES])
    out_path = pathlib.Path(__file__).resolve().parents[4] / "tests/backend_x64_encoder_cases.inc"
    lines = [
        "// Generated by src/backend/x64/tools/gen_encoder_cases.py via GNU as.",
        "// Do not edit by hand; re-run the script when adding encoder forms.",
    ]
    for (expr, asm), bs in zip(CASES, encoded):
        hex_bytes = ", ".join(f"0x{b:02X}" for b in bs)
        lines.append(f'CHECK_ENC(({expr}), "{asm}", {{{hex_bytes}}});')
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(CASES)} cases to {out_path}")


if __name__ == "__main__":
    main()
