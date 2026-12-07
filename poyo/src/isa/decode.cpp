// SPDX-License-Identifier: GPL-2.0-or-later
// Poyo: Gekko / Broadway decoder tables and the debugging disassembler. The table construction follows Dolphin's
// PPCTables.cpp (Copyright 2008 Dolphin Emulator Project, GPL-2.0-or-later): same subtables, same fill rules.
#include "isa/decode.h"

#include <array>
#include <cstdarg>
#include <cstdio>

namespace poyo::isa {
namespace {

struct Tables {
    std::array<Opcode, 64> primary{};
    std::array<Opcode, 1024> t4{};
    std::array<Opcode, 1024> t19{};
    std::array<Opcode, 1024> t31{};
    std::array<Opcode, 32> t59{};
    std::array<Opcode, 1024> t63{};
    bool collision = false;  // a static_assert below proves the table has no two entries for one encoding
};

constexpr void Put(Tables& t, std::array<Opcode, 1024>& table, uint32_t index, Opcode op) {
    if (table[index] != Opcode::Invalid) t.collision = true;
    table[index] = op;
}

// PPCTables.cpp's s_tables: subtables 4 and 63 take their 5-bit (A-form) entries for every value of the upper five
// bits, table 4 its 6-bit psq_*x entries for every value of the upper four, then the exact 10-bit entries.
constexpr Tables BuildTables() {
    Tables t{};
    for (size_t i = 0; i < kOpcodeCount; ++i) {
        const Opcode op = static_cast<Opcode>(i);
        const OpInfo& info = kOpInfo[i];
        if (op == Opcode::Invalid) continue;
        if (info.xoKind == XoKind::None) {
            if (t.primary[info.primary] != Opcode::Invalid) t.collision = true;
            t.primary[info.primary] = op;
            continue;
        }
        std::array<Opcode, 1024>* table = nullptr;
        switch (info.primary) {
            case 4: table = &t.t4; break;
            case 19: table = &t.t19; break;
            case 31: table = &t.t31; break;
            case 63: table = &t.t63; break;
            case 59: break;
            default: t.collision = true; continue;
        }
        if (info.primary == 59) {
            if (info.xoKind != XoKind::X5 || t.t59[info.xo] != Opcode::Invalid) t.collision = true;
            t.t59[info.xo & 31u] = op;
            continue;
        }
        switch (info.xoKind) {
            case XoKind::X10: Put(t, *table, info.xo, op); break;
            case XoKind::X10Oe:
                Put(t, *table, info.xo, op);
                Put(t, *table, info.xo | 0x200u, op);
                break;
            case XoKind::X5:
                for (uint32_t fill = 0; fill < 32; ++fill) Put(t, *table, (fill << 5) | info.xo, op);
                break;
            case XoKind::X6:
                for (uint32_t fill = 0; fill < 16; ++fill) Put(t, *table, (fill << 6) | info.xo, op);
                break;
            case XoKind::None: break;
        }
    }
    return t;
}

constexpr Tables kTables = BuildTables();
static_assert(!kTables.collision, "two opcodes claim one encoding");

}  // namespace

Opcode Decode(uint32_t word) noexcept {
    const uint32_t primary = Primary(word);
    switch (primary) {
        case 4: return kTables.t4[Subop10(word)];
        case 19: return kTables.t19[Subop10(word)];
        case 31: return kTables.t31[Subop10(word)];
        case 59: return kTables.t59[Subop5(word)];
        case 63: return kTables.t63[Subop10(word)];
        default: return kTables.primary[primary];
    }
}

BranchInfo AnalyzeBranch(uint32_t word, uint32_t pc) noexcept {
    BranchInfo b;
    const Opcode op = Decode(word);
    const uint32_t bo = Bo(word);
    switch (op) {
        case Opcode::B:
            b.isBranch = true;
            b.link = Lk(word);
            b.target = static_cast<uint32_t>(Li(word)) + (Aa(word) ? 0u : pc);
            break;
        case Opcode::Bc:
            b.isBranch = true;
            b.link = Lk(word);
            b.decrementsCtr = (bo & kBoDontDecrement) == 0;
            b.conditional = b.decrementsCtr || (bo & kBoDontCheckCondition) == 0;
            b.target = static_cast<uint32_t>(Bd(word)) + (Aa(word) ? 0u : pc);
            break;
        case Opcode::Bclr:
            b.isBranch = true;
            b.link = Lk(word);
            b.indirect = true;
            b.fromLr = true;
            b.decrementsCtr = (bo & kBoDontDecrement) == 0;
            b.conditional = b.decrementsCtr || (bo & kBoDontCheckCondition) == 0;
            break;
        case Opcode::Bcctr:
            // Dolphin's bcctrx neither decrements nor tests CTR, whatever BO[2] says (the form is invalid).
            b.isBranch = true;
            b.link = Lk(word);
            b.indirect = true;
            b.conditional = (bo & kBoDontCheckCondition) == 0;
            break;
        default: break;
    }
    return b;
}

// --- disassembler
namespace {

struct Out {
    char* buf;
    size_t size;
    size_t len = 0;
    void Put(const char* fmt, ...) __attribute__((format(printf, 2, 3))) {
        if (len + 1 >= size) return;
        va_list args;
        va_start(args, fmt);
        const int n = std::vsnprintf(buf + len, size - len, fmt, args);
        va_end(args);
        if (n > 0) len += static_cast<size_t>(n) < size - len ? static_cast<size_t>(n) : size - len - 1;
    }
};

const char* SprName(uint32_t n) {
    switch (n) {
        case 1: return "xer";
        case 8: return "lr";
        case 9: return "ctr";
        case 18: return "dsisr";
        case 19: return "dar";
        case 22: return "dec";
        case 25: return "sdr1";
        case 26: return "srr0";
        case 27: return "srr1";
        case 268: return "tbl";
        case 269: return "tbu";
        case 272: return "sprg0";
        case 273: return "sprg1";
        case 274: return "sprg2";
        case 275: return "sprg3";
        case 282: return "ear";
        case 284: return "tblw";
        case 285: return "tbuw";
        case 287: return "pvr";
        case 912: return "gqr0";
        case 913: return "gqr1";
        case 914: return "gqr2";
        case 915: return "gqr3";
        case 916: return "gqr4";
        case 917: return "gqr5";
        case 918: return "gqr6";
        case 919: return "gqr7";
        case 920: return "hid2";
        case 921: return "wpar";
        case 922: return "dmau";
        case 923: return "dmal";
        case 1008: return "hid0";
        case 1009: return "hid1";
        case 1011: return "hid4";
        case 1017: return "l2cr";
        default: return nullptr;
    }
}

const char* const kCondNames[4] = {"lt", "gt", "eq", "so"};
const char* const kCondNotNames[4] = {"ge", "le", "ne", "ns"};

// Simplified mnemonic for a bc / bclr / bcctr: "beq", "bdnz", ...; writes the base into `base` and returns whether
// the BI operand must still be printed (crN prefix handled by the caller).
bool BranchMnemonic(uint32_t bo, uint32_t bi, bool allowCtr, char* base, size_t n) {
    const uint32_t b = bo & 0x1Eu;  // ignore the y (hint) bit
    if (b == 0x14) {  // branch always
        std::snprintf(base, n, "b");
        return false;
    }
    if (b == 0x0C) {
        std::snprintf(base, n, "b%s", kCondNames[bi & 3]);
        return true;
    }
    if (b == 0x04) {
        std::snprintf(base, n, "b%s", kCondNotNames[bi & 3]);
        return true;
    }
    if (allowCtr && b == 0x10) {
        std::snprintf(base, n, "bdnz");
        return false;
    }
    if (allowCtr && b == 0x12) {
        std::snprintf(base, n, "bdz");
        return false;
    }
    base[0] = 0;
    return true;
}

}  // namespace

size_t Disassemble(uint32_t w, uint32_t pc, char* buf, size_t size) noexcept {
    if (size == 0) return 0;
    buf[0] = 0;
    Out o{buf, size};
    const Opcode op = Decode(w);
    const OpInfo& info = Info(op);
    if (op == Opcode::Invalid) {
        o.Put(".word 0x%08x", w);
        return o.len;
    }

    // Common simplified mnemonics first.
    if (op == Opcode::Ori && w == 0x60000000u) {
        o.Put("nop");
        return o.len;
    }
    if ((op == Opcode::Addi || op == Opcode::Addis) && Ra(w) == 0) {
        o.Put("%s r%u, %d", op == Opcode::Addi ? "li" : "lis", Rd(w), Simm(w));
        return o.len;
    }
    if (op == Opcode::Or && Rs(w) == Rb(w)) {
        o.Put("mr%s r%u, r%u", Rc(w) ? "." : "", Ra(w), Rs(w));
        return o.len;
    }
    if (op == Opcode::Mfspr || op == Opcode::Mtspr) {
        const uint32_t n = Spr(w);
        const bool from = op == Opcode::Mfspr;
        if (n == 1 || n == 8 || n == 9) {
            o.Put("%s%s r%u", from ? "mf" : "mt", SprName(n), Rd(w));
            return o.len;
        }
    }

    const char* mn = info.mnemonic;
    const char* oe = ((info.flags & kOpOe) && Oe(w)) ? "o" : "";
    const char* rc = ((info.flags & kOpRc) && Rc(w)) ? "." : "";

    switch (info.form) {
        case Form::None: o.Put("%s", mn); break;
        case Form::DASimm: o.Put("%s r%u, r%u, %d", mn, Rd(w), Ra(w), Simm(w)); break;
        case Form::ASUimm: o.Put("%s r%u, r%u, 0x%x", mn, Ra(w), Rs(w), Uimm(w)); break;
        case Form::CmpImm:
            if (op == Opcode::Cmpi)
                o.Put("cmpwi cr%u, r%u, %d", CrfD(w), Ra(w), Simm(w));
            else
                o.Put("cmplwi cr%u, r%u, 0x%x", CrfD(w), Ra(w), Uimm(w));
            break;
        case Form::Cmp:
            o.Put("%s cr%u, r%u, r%u", op == Opcode::Cmp ? "cmpw" : "cmplw", CrfD(w), Ra(w), Rb(w));
            break;
        case Form::DAB: o.Put("%s%s%s r%u, r%u, r%u", mn, oe, rc, Rd(w), Ra(w), Rb(w)); break;
        case Form::DA: o.Put("%s%s%s r%u, r%u", mn, oe, rc, Rd(w), Ra(w)); break;
        case Form::ASB: o.Put("%s%s r%u, r%u, r%u", mn, rc, Ra(w), Rs(w), Rb(w)); break;
        case Form::AS: o.Put("%s%s r%u, r%u", mn, rc, Ra(w), Rs(w)); break;
        case Form::ASSh: o.Put("%s%s r%u, r%u, %u", mn, rc, Ra(w), Rs(w), Sh(w)); break;
        case Form::Rlwinm: o.Put("%s%s r%u, r%u, %u, %u, %u", mn, rc, Ra(w), Rs(w), Sh(w), Mb(w), Me(w)); break;
        case Form::Rlwnm: o.Put("%s%s r%u, r%u, r%u, %u, %u", mn, rc, Ra(w), Rs(w), Rb(w), Mb(w), Me(w)); break;
        case Form::MemD: o.Put("%s r%u, %d(r%u)", mn, Rd(w), Simm(w), Ra(w)); break;
        case Form::MemX: o.Put("%s r%u, r%u, r%u", mn, Rd(w), Ra(w), Rb(w)); break;
        case Form::FMemD: o.Put("%s f%u, %d(r%u)", mn, Frd(w), Simm(w), Ra(w)); break;
        case Form::FMemX: o.Put("%s f%u, r%u, r%u", mn, Frd(w), Ra(w), Rb(w)); break;
        case Form::PsqD:
            o.Put("%s f%u, %d(r%u), %u, qr%u", mn, Frd(w), PsqD(w), Ra(w), PsqW(w) ? 1u : 0u, PsqI(w));
            break;
        case Form::PsqX:
            o.Put("%s f%u, r%u, r%u, %u, qr%u", mn, Frd(w), Ra(w), Rb(w), PsqWx(w) ? 1u : 0u, PsqIx(w));
            break;
        case Form::StringImm: o.Put("%s r%u, r%u, %u", mn, Rd(w), Ra(w), Nb(w)); break;
        case Form::AB: o.Put("%s r%u, r%u", mn, Ra(w), Rb(w)); break;
        case Form::BranchI: {
            const BranchInfo b = AnalyzeBranch(w, pc);
            o.Put("b%s%s 0x%08x", Lk(w) ? "l" : "", Aa(w) ? "a" : "", b.target);
            break;
        }
        case Form::BranchC:
        case Form::BranchR: {
            char base[16];
            const bool printBi = BranchMnemonic(Bo(w), Bi(w), op != Opcode::Bcctr, base, sizeof base);
            const char* suffix = op == Opcode::Bclr ? "lr" : op == Opcode::Bcctr ? "ctr" : "";
            if (base[0] == 0) {
                // No simplified form: the raw instruction.
                if (info.form == Form::BranchC)
                    o.Put("bc%s%s %u, %u, 0x%08x", Lk(w) ? "l" : "", Aa(w) ? "a" : "", Bo(w), Bi(w),
                          AnalyzeBranch(w, pc).target);
                else
                    o.Put("%s%s %u, %u", mn, Lk(w) ? "l" : "", Bo(w), Bi(w));
                break;
            }
            o.Put("%s%s%s%s", base, suffix, Lk(w) ? "l" : "", (info.form == Form::BranchC && Aa(w)) ? "a" : "");
            const bool crPrefix = printBi && (Bi(w) >> 2) != 0;
            if (info.form == Form::BranchC) {
                if (crPrefix)
                    o.Put(" cr%u, 0x%08x", Bi(w) >> 2, AnalyzeBranch(w, pc).target);
                else
                    o.Put(" 0x%08x", AnalyzeBranch(w, pc).target);
            } else if (crPrefix) {
                o.Put(" cr%u", Bi(w) >> 2);
            }
            break;
        }
        case Form::CrLogic: o.Put("%s %u, %u, %u", mn, CrbD(w), CrbA(w), CrbB(w)); break;
        case Form::CrfCrf: o.Put("%s cr%u, cr%u", mn, CrfD(w), CrfS(w)); break;
        case Form::Crf: o.Put("%s cr%u", mn, CrfD(w)); break;
        case Form::Tw: o.Put("%s %u, r%u, r%u", mn, To(w), Ra(w), Rb(w)); break;
        case Form::Twi: o.Put("%s %u, r%u, %d", mn, To(w), Ra(w), Simm(w)); break;
        case Form::Mfspr:
            if (const char* name = SprName(Spr(w)))
                o.Put("%s r%u, %s", mn, Rd(w), name);
            else
                o.Put("%s r%u, %u", mn, Rd(w), Spr(w));
            break;
        case Form::Mtspr:
            if (const char* name = SprName(Spr(w)))
                o.Put("%s %s, r%u", mn, name, Rs(w));
            else
                o.Put("%s %u, r%u", mn, Spr(w), Rs(w));
            break;
        case Form::Mftb:
            if (Tbr(w) == 269)
                o.Put("mftbu r%u", Rd(w));
            else if (Tbr(w) == 268)
                o.Put("mftb r%u", Rd(w));
            else
                o.Put("mftb r%u, %u", Rd(w), Tbr(w));
            break;
        case Form::D: o.Put("%s r%u", mn, Rd(w)); break;
        case Form::S: o.Put("%s r%u", mn, Rs(w)); break;
        case Form::Mtcrf:
            if (Crm(w) == 0xFF)
                o.Put("mtcr r%u", Rs(w));
            else
                o.Put("%s 0x%02x, r%u", mn, Crm(w), Rs(w));
            break;
        case Form::Mfsr: o.Put("%s r%u, %u", mn, Rd(w), Sr(w)); break;
        case Form::Mtsr: o.Put("%s %u, r%u", mn, Sr(w), Rs(w)); break;
        case Form::Mfsrin: o.Put("%s r%u, r%u", mn, Rd(w), Rb(w)); break;
        case Form::Mtsrin: o.Put("%s r%u, r%u", mn, Rs(w), Rb(w)); break;
        case Form::Bonly: o.Put("%s r%u", mn, Rb(w)); break;
        case Form::FDAB: o.Put("%s%s f%u, f%u, f%u", mn, rc, Frd(w), Fra(w), Frb(w)); break;
        case Form::FDAC: o.Put("%s%s f%u, f%u, f%u", mn, rc, Frd(w), Fra(w), Frc(w)); break;
        case Form::FDACB: o.Put("%s%s f%u, f%u, f%u, f%u", mn, rc, Frd(w), Fra(w), Frc(w), Frb(w)); break;
        case Form::FDB: o.Put("%s%s f%u, f%u", mn, rc, Frd(w), Frb(w)); break;
        case Form::FCmp: o.Put("%s cr%u, f%u, f%u", mn, CrfD(w), Fra(w), Frb(w)); break;
        case Form::FD: o.Put("%s%s f%u", mn, rc, Frd(w)); break;
        case Form::Mtfsf: o.Put("%s%s 0x%02x, f%u", mn, rc, Fm(w), Frb(w)); break;
        case Form::Mtfsfi: o.Put("%s%s cr%u, %u", mn, rc, CrfD(w), FpImm(w)); break;
        case Form::Mtfsb: o.Put("%s%s %u", mn, rc, CrbD(w)); break;
    }
    return o.len;
}

}  // namespace poyo::isa
