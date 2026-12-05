// Verifier: a valid function passes; each kind of malformation is reported.
#include "harness.h"
#include "ir_test_support.h"

#include "ir/builder.h"
#include "ir/passes.h"
#include "ir/print.h"
#include "ir/verify.h"

#include <string>

using namespace poyo;
using namespace poyo::ir;

namespace {

// entry: r3 = r3 + r4; branch on r3 to a diamond; merge: r5 = phi; exit.
Function Sample() {
    Builder b(0x100);
    const ValueId sum = b.Add(b.Get(GprReg(3)), b.Get(GprReg(4)));
    b.Set(GprReg(3), sum);
    const BlockId t = b.NewBlock(0x110), e = b.NewBlock(0x120), m = b.NewBlock(0x130);
    b.Branch(b.CrBit(b.CmpS(sum, b.ConstI32(0)), 0), t, e);
    b.Seal(t);
    b.Seal(e);
    b.SetInsertBlock(t);
    b.Set(GprReg(5), b.ConstI32(1));
    b.Jump(m);
    b.SetInsertBlock(e);
    b.Set(GprReg(5), b.ConstI32(2));
    b.Jump(m);
    b.Seal(m);
    b.SetInsertBlock(m);
    b.Set(GprReg(6), b.Get(GprReg(5)));
    b.Exit(0x200);
    return b.Finish();
}

bool Fails(const Function& f, const char* expect) {
    std::string err;
    if (Verify(f, &err)) {
        std::fprintf(stderr, "expected a verify failure containing '%s'\n", expect);
        return false;
    }
    if (err.find(expect) == std::string::npos) {
        std::fprintf(stderr, "verify said '%s', expected '%s'\n", err.c_str(), expect);
        return false;
    }
    return true;
}

ValueId FindOp(const Function& f, Op op) {
    for (const Block& b : f.blocks)
        for (ValueId v : b.insts)
            if (f.insts[v].op == op) return v;
    return kNoValue;
}

}  // namespace

TEST(ir_verify_accepts_valid) {
    const Function f = Sample();
    std::string err;
    CHECK_MSG(Verify(f, &err), "%s", err.c_str());
}

TEST(ir_verify_missing_terminator) {
    Function f = Sample();
    f.blocks[3].insts.pop_back();
    CHECK(Fails(f, "does not end with a terminator"));
}

TEST(ir_verify_terminator_in_middle) {
    Function f = Sample();
    auto& insts = f.blocks[3].insts;
    std::swap(insts[insts.size() - 1], insts[insts.size() - 2]);
    CHECK(Fails(f, "before the end"));
}

TEST(ir_verify_operand_type) {
    Function f = Sample();
    const ValueId add = FindOp(f, Op::Add);
    const ValueId cmp = FindOp(f, Op::CmpS);
    f.insts[add].b = cmp;  // I64 into an I32 op (and a use before its definition)
    CHECK(Fails(f, "has type i64"));
}

TEST(ir_verify_dominance) {
    Function f = Sample();
    // Use the merge block's phi in the entry block.
    const ValueId add = FindOp(f, Op::Add);
    const ValueId phi = FindOp(f, Op::Phi);
    f.insts[add].b = phi;
    CHECK(Fails(f, "does not dominate"));
}

TEST(ir_verify_use_before_def_in_block) {
    Function f = Sample();
    auto& insts = f.blocks[0].insts;
    // Move the Add after its CmpS user.
    const ValueId add = FindOp(f, Op::Add);
    const ValueId cmp = FindOp(f, Op::CmpS);
    uint32_t ia = 0, ic = 0;
    for (uint32_t i = 0; i < insts.size(); ++i) {
        if (insts[i] == add) ia = i;
        if (insts[i] == cmp) ic = i;
    }
    std::swap(insts[ia], insts[ic]);
    CHECK(Fails(f, "does not dominate"));
}

TEST(ir_verify_phi_arguments) {
    Function f = Sample();
    const ValueId phi = FindOp(f, Op::Phi);
    f.insts[phi].a = 1;
    CHECK(Fails(f, "arguments for"));
}

TEST(ir_verify_phi_after_non_phi) {
    Function f = Sample();
    auto& insts = f.blocks[3].insts;
    std::swap(insts[0], insts[insts.size() - 2]);
    CHECK(Fails(f, "Phi after"));
}

TEST(ir_verify_preds_mismatch) {
    Function f = Sample();
    f.blocks[3].preds.pop_back();
    CHECK(Fails(f, "predecessor list"));
}

TEST(ir_verify_barrier_entry_reached_by_jump) {
    Function f = Sample();
    f.blocks[1].barrierEntry = true;
    CHECK(Fails(f, "barrier-entry"));
}

TEST(ir_verify_value_across_call) {
    Builder b(0x100);
    const ValueId x = b.Add(b.Get(GprReg(3)), b.ConstI32(1));
    const BlockId cont = b.Call(0x8000, 0x104);
    b.SetInsertBlock(cont);
    b.Set(GprReg(4), b.Get(GprReg(4)));
    b.Exit(0x200);
    Function f = b.Finish();
    std::string err;
    REQUIRE(Verify(f, &err));
    // Make the continuation's StoreReg use x, computed before the call.
    for (ValueId v : f.blocks[cont].insts)
        if (f.insts[v].op == Op::StoreReg) f.insts[v].a = x;
    // Dominance holds (block0 dominates the continuation); the call rule must catch it.
    bool hasStore = false;
    for (ValueId v : f.blocks[cont].insts) hasStore |= f.insts[v].op == Op::StoreReg;
    if (!hasStore) {
        // r4 = r4 is a LoadReg stored back: filtered by the builder. Add a store by hand.
        Inst st;
        st.op = Op::StoreReg;
        st.flags = kFlagSideEffect;
        st.a = x;
        st.imm = 4;
        f.insts.push_back(st);
        auto& insts = f.blocks[cont].insts;
        insts.insert(insts.end() - 1, static_cast<ValueId>(f.insts.size() - 1));
    }
    CHECK(Fails(f, "across a call"));
}

TEST(ir_verify_missing_side_effect_flag) {
    Function f = Sample();
    for (Block& b : f.blocks)
        for (ValueId v : b.insts)
            if (f.insts[v].op == Op::StoreReg) f.insts[v].flags = 0;
    CHECK(Fails(f, "side-effect"));
}

TEST(ir_verify_result_type) {
    Function f = Sample();
    f.insts[FindOp(f, Op::Add)].type = Type::I64;
    CHECK(Fails(f, "result type"));
}

TEST(ir_verify_bad_fusion_marker) {
    Function f = Sample();
    FuseCompareBranches(f);
    std::string err;
    CHECK_MSG(Verify(f, &err), "%s", err.c_str());
    CHECK((f.insts[f.blocks[0].insts.back()].flags & kFlagFusedCmp) != 0);
    // A fused CrBit whose Branch no longer carries the fusion flag.
    f.insts[f.blocks[0].insts.back()].flags &= static_cast<uint8_t>(~kFlagFusedCmp);
    CHECK(Fails(f, "fused CrBit"));
}

TEST(ir_verify_entry_rules) {
    Function f = Sample();
    f.blocks[0].barrierEntry = false;
    CHECK(Fails(f, "block0 is not barrier-entry"));
}

TEST(ir_verify_shift_immediate) {
    Builder b(0x100);
    b.Set(GprReg(3), b.ShlI(b.Get(GprReg(3)), 4));
    b.Exit(0x200);
    Function f = b.Finish();
    f.insts[FindOp(f, Op::ShlI)].imm = 32;
    CHECK(Fails(f, "shift"));
}
