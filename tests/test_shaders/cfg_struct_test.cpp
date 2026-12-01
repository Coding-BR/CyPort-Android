// Semantic test for the structured-CFG plan (runtime/graphics/metal/air_cfg_struct.*).
//
// spirv-val only proves that the translator's output is *structurally* valid. This test checks that it
// also *means* the same thing: random reducible CFGs are planned, the plan is lowered exactly the way
// air_lower_cfg.cpp lowers it (constructs -> loops, multi-level exits -> break-id variable + dispatch
// after the merge), and the lowered graph is executed against a direct walk of the original CFG with the
// same branch decisions. The block traces must match.
//
// Build/run: python tests/test_shaders/run_cfg_struct_test.py

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "graphics/metal/air_cfg_struct.hpp"

using namespace cyport::gfx::metal::cfg;

namespace {

// ---- abstract "SPIR-V" ---------------------------------------------------------------------------
struct Ins {
    enum K { Exec, SetBrk, Br, AirCond, AirSwitch, BrkEq, Ret, Unreach } k;
    uint32_t a = 0;
    std::vector<uint32_t> lbls;
};
struct Lowered {
    std::vector<std::vector<Ins>> blocks;
    int cur = -1;
    bool term = true;
    std::string err;
    uint32_t new_label() {
        blocks.emplace_back();
        return static_cast<uint32_t>(blocks.size() - 1);
    }
    void label(uint32_t l) {
        if (!term && err.empty()) err = "label emitted into an open block";
        cur = static_cast<int>(l);
        term = false;
    }
    void emit(Ins i) {
        if (term && err.empty()) err = "instruction after a terminator";
        if (cur < 0) return;
        const bool t = i.k == Ins::Br || i.k == Ins::AirCond || i.k == Ins::AirSwitch || i.k == Ins::BrkEq ||
                       i.k == Ins::Ret || i.k == Ins::Unreach;
        blocks[cur].push_back(std::move(i));
        if (t) term = true;
    }
};

// Mirror of struct_exec / struct_br_to / struct_close_loop in air_lower_cfg.cpp.
bool lower(const std::vector<BlockTerm>& terms, const std::vector<PlanItem>& plan, Lowered& L) {
    struct SCtx {
        Op kind;
        uint32_t node = 0, hdr = 0, merge = 0, cont = 0, fall = kNoBlock;
        bool sel = false;
        std::vector<uint32_t> pending, lbls;
    };
    const uint32_t nb = static_cast<uint32_t>(terms.size());
    std::vector<SCtx> sctx;
    auto br_to = [&](uint32_t target, bool to_loop, bool flag_set) {
        if (!to_loop && sctx.size() >= 2 && sctx.back().kind == Op::IfBegin && sctx.back().sel &&
            sctx[sctx.size() - 2].node == target) {
            if (flag_set && L.err.empty()) L.err = "selection merge reached from a dispatch";
            L.emit({Ins::Br, sctx.back().merge});
            return;
        }
        SCtx* c = nullptr;
        for (auto it = sctx.rbegin(); it != sctx.rend(); ++it) {
            if (it->sel) {
                // Only the innermost non-selection construct may be left; a branch to this selection's merge
                // from deeper (a nested if / switch, a dispatch) means the plan marked it wrongly.
                if (!to_loop && it->kind == Op::BlockBegin && it->node == target && L.err.empty()) {
                    bool loop_fall = false;
                    for (auto jt = sctx.rbegin(); jt != it; ++jt) {
                        if (jt->sel) continue;
                        if (jt->kind == Op::BlockBegin || jt->kind == Op::LoopBegin) {
                            loop_fall = jt->kind == Op::LoopBegin && jt->fall == target;
                            break;
                        }
                    }
                    if (!loop_fall) L.err = "branch to a selection merge from a nested construct";
                }
                continue;
            }
            if (it->kind == Op::BlockBegin || it->kind == Op::LoopBegin) {
                c = &*it;
                break;
            }
        }
        if (!c) {
            L.err = "branch outside every construct";
            L.emit({Ins::Unreach});
            return;
        }
        const bool direct = to_loop ? (c->kind == Op::LoopBegin && c->node == target)
                                    : (c->kind == Op::BlockBegin && c->node == target);
        const bool fall_break = !to_loop && c->kind == Op::LoopBegin && c->fall == target;
        if (direct || fall_break) {
            if (flag_set) L.emit({Ins::SetBrk, 0});
            L.emit({Ins::Br, (direct && to_loop) ? c->cont : c->merge});
        } else {
            const uint32_t id = to_loop ? nb + 1 + target : target + 1;
            if (!flag_set) L.emit({Ins::SetBrk, id});
            bool have = false;
            for (uint32_t p : c->pending) have |= p == id;
            if (!have) c->pending.push_back(id);
            L.emit({Ins::Br, c->merge});
        }
    };
    for (const PlanItem& it : plan) {
        switch (it.op) {
            case Op::Code:
                L.emit({Ins::Exec, it.a});
                if (terms[it.a].kind == TermKind::Ret) L.emit({Ins::Ret});
                break;
            case Op::BlockBegin:
                if (it.sel) {
                    SCtx c;
                    c.kind = Op::BlockBegin;
                    c.node = c.fall = it.a;
                    c.sel = true;
                    c.merge = L.new_label();
                    if (L.term) L.label(L.new_label());
                    sctx.push_back(std::move(c));
                    break;
                }
                [[fallthrough]];
            case Op::LoopBegin: {
                SCtx c;
                c.kind = it.op;
                c.node = it.a;
                c.fall = it.op == Op::LoopBegin ? it.fall : it.a;
                c.hdr = L.new_label();
                c.merge = L.new_label();
                c.cont = L.new_label();
                const uint32_t body = L.new_label();
                if (!L.term) L.emit({Ins::Br, c.hdr});
                L.label(c.hdr);
                L.emit({Ins::Br, body});
                L.label(body);
                sctx.push_back(std::move(c));
                break;
            }
            case Op::BlockEnd:
            case Op::LoopEnd: {
                if (sctx.empty() || (sctx.back().kind != Op::BlockBegin && sctx.back().kind != Op::LoopBegin)) {
                    L.err = "unbalanced construct";
                    return false;
                }
                if (sctx.back().sel) {
                    if (!L.term) L.emit({Ins::Br, sctx.back().merge});
                    L.label(sctx.back().merge);
                    sctx.pop_back();
                    break;
                }
                SCtx c = std::move(sctx.back());
                if (!L.term) L.emit({Ins::Br, c.merge});
                L.label(c.cont);
                L.emit({Ins::Br, c.hdr});
                sctx.pop_back();
                L.label(c.merge);
                for (uint32_t id : c.pending) {
                    const uint32_t hit = L.new_label(), next = L.new_label();
                    L.emit({Ins::BrkEq, id, {hit, next}});
                    L.label(hit);
                    if (id > nb) br_to(id - nb - 1, true, true);
                    else br_to(id - 1, false, true);
                    L.label(next);
                }
                break;
            }
            case Op::StorePhis:
                break;
            case Op::Br:
                br_to(it.a, it.to_loop, false);
                break;
            case Op::IfBegin: {
                SCtx c;
                c.kind = Op::IfBegin;
                if (!sctx.empty() && sctx.back().sel && sctx.back().kind == Op::BlockBegin) {
                    c.sel = true;
                    c.merge = sctx.back().merge;
                } else {
                    c.merge = L.new_label();
                }
                c.lbls = {L.new_label(), L.new_label()};
                L.emit({Ins::AirCond, it.a, c.lbls});
                sctx.push_back(std::move(c));
                break;
            }
            case Op::SwitchBegin: {
                SCtx c;
                c.kind = Op::SwitchBegin;
                c.merge = L.new_label();
                for (size_t k = 0; k < it.targets.size(); ++k) c.lbls.push_back(L.new_label());
                std::vector<uint32_t> by_succ;  // label per AIR successor index
                for (uint32_t s : terms[it.a].succ) {
                    uint32_t l = c.lbls[0];
                    for (size_t k = 0; k < it.targets.size(); ++k) {
                        if (it.targets[k] == s) l = c.lbls[k];
                    }
                    by_succ.push_back(l);
                }
                L.emit({Ins::AirSwitch, it.a, by_succ});
                sctx.push_back(std::move(c));
                break;
            }
            case Op::ArmBegin:
            case Op::CaseBegin:
                if (sctx.empty() || it.a >= sctx.back().lbls.size()) {
                    L.err = "arm outside its construct";
                    return false;
                }
                L.label(sctx.back().lbls[it.a]);
                break;
            case Op::ArmEnd:
            case Op::CaseEnd:
                if (L.term) break;
                if (it.fall == kNoBlock) L.emit({Ins::Unreach});
                else br_to(it.fall, false, false);
                break;
            case Op::IfEnd:
            case Op::SwitchEnd:
                if (!L.term) L.emit({Ins::Unreach});
                if (sctx.back().sel) {
                    sctx.pop_back();
                    break;
                }
                L.label(sctx.back().merge);
                L.emit({Ins::Unreach});
                sctx.pop_back();
                break;
            case Op::Unreachable:
                if (!L.term) L.emit({Ins::Unreach});
                break;
        }
        if (!L.err.empty()) return false;
    }
    if (!sctx.empty()) {
        L.err = "constructs left open";
        return false;
    }
    if (!L.term) L.emit({Ins::Unreach});
    return L.err.empty();
}

// ---- random reducible CFGs -------------------------------------------------------------------------
std::vector<BlockTerm> random_cfg(std::mt19937& rng, uint32_t n) {
    std::vector<BlockTerm> t(n);
    auto rnd = [&](uint32_t lo, uint32_t hi) { return std::uniform_int_distribution<uint32_t>(lo, hi)(rng); };
    // Forward DAG first (targets > source), then back edges to dominators keep it reducible.
    std::vector<std::vector<uint32_t>> fwd(n);
    for (uint32_t b = 0; b + 1 < n; ++b) {
        const uint32_t r = rnd(0, 99);
        uint32_t cnt = r < 8 ? 0 : r < 45 ? 1 : r < 88 ? 2 : rnd(3, 5);
        if (b == 0 && cnt == 0) cnt = 1;
        for (uint32_t k = 0; k < cnt; ++k) {
            // Mostly short jumps (realistic nesting), sometimes long ones (early exits / shared merges).
            const uint32_t span = rnd(0, 3) == 0 ? n - 1 - b : std::min<uint32_t>(3, n - 1 - b);
            fwd[b].push_back(b + 1 + rnd(0, span - 1));
        }
    }
    // Dominators over the DAG (index order is a topological order).
    std::vector<std::vector<uint32_t>> pred(n);
    for (uint32_t b = 0; b < n; ++b)
        for (uint32_t s : fwd[b]) pred[s].push_back(b);
    std::vector<uint32_t> idom(n, kNoBlock);
    idom[0] = 0;
    for (uint32_t b = 1; b < n; ++b) {
        uint32_t d = kNoBlock;
        for (uint32_t p : pred[b]) {
            if (idom[p] == kNoBlock) continue;
            if (d == kNoBlock) {
                d = p;
                continue;
            }
            uint32_t x = p, y = d;
            while (x != y) {
                while (x > y) x = idom[x];
                while (y > x) y = idom[y];
            }
            d = x;
        }
        idom[b] = d;
    }
    for (uint32_t b = 0; b < n; ++b) {
        auto& s = fwd[b];
        if (b > 0 && idom[b] != kNoBlock && rnd(0, 99) < 22) {
            // back edge to a dominator (or itself)
            std::vector<uint32_t> doms{b};
            for (uint32_t x = b; x != 0;) {
                x = idom[x];
                if (x != 0) doms.push_back(x);
            }
            const uint32_t h = doms[rnd(0, static_cast<uint32_t>(doms.size()) - 1)];
            if (s.empty()) s.push_back(h);
            else s.insert(s.begin() + rnd(0, static_cast<uint32_t>(s.size())), h);
        }
        if (s.empty()) {
            t[b].kind = TermKind::Ret;
        } else if (s.size() == 1) {
            t[b].kind = TermKind::Br;
            t[b].succ = s;
        } else if (s.size() == 2 && rnd(0, 3) != 0) {
            t[b].kind = TermKind::CondBr;
            t[b].succ = s;
        } else {
            t[b].kind = TermKind::Switch;
            t[b].succ = s;
            if (rnd(0, 2) == 0) t[b].succ.push_back(s[rnd(0, static_cast<uint32_t>(s.size()) - 1)]);  // duplicate case
        }
    }
    return t;
}

bool air_walk(const std::vector<BlockTerm>& t, std::mt19937& rng, size_t max_len, std::vector<uint32_t>& trace,
              std::vector<uint32_t>& decisions) {
    uint32_t x = 0;
    while (trace.size() < max_len) {
        trace.push_back(x);
        const BlockTerm& bt = t[x];
        if (bt.kind == TermKind::Ret) return true;
        if (bt.kind == TermKind::None) return true;
        uint32_t k = 0;
        if (bt.kind == TermKind::CondBr && bt.succ[0] != bt.succ[1]) {
            k = std::uniform_int_distribution<uint32_t>(0, 1)(rng);
            decisions.push_back(k);
        } else if (bt.kind == TermKind::Switch) {
            k = std::uniform_int_distribution<uint32_t>(0, static_cast<uint32_t>(bt.succ.size()) - 1)(rng);
            decisions.push_back(k);
        }
        x = bt.succ[k];
    }
    return false;
}

std::string run_lowered(const Lowered& L, const std::vector<uint32_t>& decisions, size_t want_len,
                        std::vector<uint32_t>& trace) {
    uint32_t blk = 0, brk = 0;
    size_t pc = 0, di = 0, steps = 0;
    // The entry is the first label the lowering opened (block 0 of the abstract graph is never a label
    // unless the plan opens a construct first; Code(0) is emitted into it either way).
    while (trace.size() < want_len) {
        if (++steps > 1000000) return "lowered graph spins without executing blocks";
        if (blk >= L.blocks.size()) return "branch to an unknown label";
        if (pc >= L.blocks[blk].size()) return "fell off a block";
        const Ins& i = L.blocks[blk][pc];
        switch (i.k) {
            case Ins::Exec:
                trace.push_back(i.a);
                ++pc;
                break;
            case Ins::SetBrk:
                brk = i.a;
                ++pc;
                break;
            case Ins::Br:
                blk = i.a;
                pc = 0;
                break;
            case Ins::AirCond:
            case Ins::AirSwitch:
                if (di >= decisions.size()) return "ran out of decisions";
                if (decisions[di] >= i.lbls.size()) return "decision out of range";
                blk = i.lbls[decisions[di++]];
                pc = 0;
                break;
            case Ins::BrkEq:
                blk = brk == i.a ? i.lbls[0] : i.lbls[1];
                pc = 0;
                break;
            case Ins::Ret:
                return "";
            case Ins::Unreach:
                return "executed OpUnreachable";
        }
    }
    return "";
}

// Natural loop bodies of `t` (header -> member flags), from back edges u -> h where h dominates u.
// Dominance by reachability: h dominates u iff u is unreachable from the entry with h removed.
std::vector<std::vector<uint8_t>> natural_loops(const std::vector<BlockTerm>& t) {
    const uint32_t n = static_cast<uint32_t>(t.size());
    auto reach_without = [&](uint32_t cut) {
        std::vector<uint8_t> seen(n, 0);
        if (cut == 0) return seen;
        std::vector<uint32_t> stk{0};
        seen[0] = 1;
        while (!stk.empty()) {
            const uint32_t x = stk.back();
            stk.pop_back();
            for (uint32_t s : t[x].succ) {
                if (s != cut && !seen[s]) {
                    seen[s] = 1;
                    stk.push_back(s);
                }
            }
        }
        return seen;
    };
    const std::vector<uint8_t> reach = reach_without(n);  // n: cut nothing
    std::vector<std::vector<uint32_t>> pred(n);
    for (uint32_t b = 0; b < n; ++b)
        for (uint32_t s : t[b].succ) pred[s].push_back(b);
    std::vector<std::vector<uint8_t>> body(n);
    for (uint32_t h = 0; h < n; ++h) {
        if (!reach[h]) continue;
        const std::vector<uint8_t> rw = reach_without(h);
        for (uint32_t u = 0; u < n; ++u) {
            if (!reach[u]) continue;
            bool back = false;
            for (uint32_t s : t[u].succ) back |= s == h;
            if (!back || (u != h && rw[u])) continue;  // not an edge to h, or h does not dominate u
            if (body[h].empty()) body[h].assign(n, 0);
            body[h][h] = 1;
            std::vector<uint32_t> work{u};
            while (!work.empty()) {
                const uint32_t x = work.back();
                work.pop_back();
                if (body[h][x]) continue;
                body[h][x] = 1;
                for (uint32_t p : pred[x]) work.push_back(p);
            }
        }
    }
    return body;
}

// Code after a loop must not be emitted inside it: every Code(x) must lie in the body of each open loop.
std::string check_convergence(const std::vector<BlockTerm>& t, const std::vector<PlanItem>& plan) {
    const auto body = natural_loops(t);
    std::vector<uint32_t> open;
    for (const PlanItem& it : plan) {
        if (it.op == Op::LoopBegin) open.push_back(it.a);
        if (it.op == Op::LoopEnd && !open.empty()) open.pop_back();
        if (it.op != Op::Code) continue;
        for (uint32_t h : open) {
            if (h >= body.size() || body[h].empty() || !body[h][it.a]) {
                return "block " + std::to_string(it.a) + " emitted inside loop " + std::to_string(h) +
                       " that does not contain it";
            }
        }
    }
    return "";
}

}  // namespace

int main(int argc, char** argv) {
    const uint32_t iters = argc > 1 ? static_cast<uint32_t>(std::atoi(argv[1])) : 20000;
    std::mt19937 rng(12345);
    uint32_t planned = 0, irreducible = 0, failed = 0, relocated = 0, merges = 0, sel_merges = 0;
    for (uint32_t iter = 0; iter < iters && failed < 5; ++iter) {
        const uint32_t n = std::uniform_int_distribution<uint32_t>(2, iter % 10 == 0 ? 120 : 24)(rng);
        const std::vector<BlockTerm> terms = random_cfg(rng, n);
        std::vector<PlanItem> plan;
        PlanStats st;
        std::string err;
        if (!build_structured_plan(terms, plan, st, err)) {
            if (err == "irreducible control flow") {
                ++irreducible;
                continue;
            }
            std::printf("iter %u: plan failed: %s\n", iter, err.c_str());
            ++failed;
            continue;
        }
        ++planned;
        relocated += st.relocated;
        merges += st.merges;
        sel_merges += st.sel_merges;
        if (const std::string ce = check_convergence(terms, plan); !ce.empty()) {
            std::printf("iter %u: %s\n", iter, ce.c_str());
            ++failed;
            continue;
        }
        Lowered L;
        L.new_label();  // entry block
        L.cur = 0;
        L.term = false;
        if (!lower(terms, plan, L)) {
            std::printf("iter %u: lowering failed: %s\n", iter, L.err.c_str());
            ++failed;
            continue;
        }
        for (uint32_t run = 0; run < 8; ++run) {
            std::vector<uint32_t> want, got, dec;
            air_walk(terms, rng, 400, want, dec);
            const std::string e = run_lowered(L, dec, want.size(), got);
            if (!e.empty() || got != want) {
                std::printf("iter %u run %u: MISMATCH (%s)\n  cfg:", iter, run, e.c_str());
                for (uint32_t b = 0; b < n; ++b) {
                    std::printf(" %u:%d[", b, static_cast<int>(terms[b].kind));
                    for (uint32_t s : terms[b].succ) std::printf("%u,", s);
                    std::printf("]");
                }
                std::printf("\n  want:");
                for (uint32_t b : want) std::printf(" %u", b);
                std::printf("\n  got: ");
                for (uint32_t b : got) std::printf(" %u", b);
                std::printf("\n");
                ++failed;
                break;
            }
        }
    }
    std::printf("cfg_struct_test: %u planned (%u blocks moved out of loops, %u of %u merges as selection merges), "
                "%u irreducible (skipped), %u failed\n",
                planned, relocated, sel_merges, merges, irreducible, failed);
    return failed == 0 ? 0 : 1;
}
