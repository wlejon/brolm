// Incremental BVIncrementalSolver candidate action filtering and host-registered
// multi-statement JS symbolic lowering hook for brolm::VerifiedValidator.

#include "brolm/verified_validator.h"

#include <brass/verify/bv_incremental.hpp>

#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace brolm {

namespace {

std::mutex& lowering_mutex() {
    static std::mutex m;
    return m;
}

SymbolicJsLoweringFn& lowering_hook() {
    static SymbolicJsLoweringFn fn;
    return fn;
}

uint32_t choose_width(const std::vector<FieldConstraint>& fields,
                      const FieldMap& ctx_state,
                      const std::vector<FieldMap>& candidates) {
    auto fits_i32 = [](int64_t v) {
        return v >= -1073741824LL && v <= 1073741823LL;
    };
    for (const auto& f : fields) {
        if (f.bit_width > 32) return 64;
        if (f.has_min && !fits_i32(f.min_val)) return 64;
        if (f.has_max && !fits_i32(f.max_val)) return 64;
    }
    for (const auto& [k, v] : ctx_state) {
        if (!fits_i32(v)) return 64;
    }
    for (const auto& cm : candidates) {
        for (const auto& [k, v] : cm) {
            if (!fits_i32(v)) return 64;
        }
    }
    return 32;
}

}  // namespace

void set_symbolic_js_lowering(SymbolicJsLoweringFn fn) {
    std::lock_guard<std::mutex> lock(lowering_mutex());
    lowering_hook() = std::move(fn);
}

SymbolicJsLoweringFn get_symbolic_js_lowering() {
    std::lock_guard<std::mutex> lock(lowering_mutex());
    return lowering_hook();
}

bool VerifiedValidator::filter_candidates(const FieldMap& context_state,
                                          const std::vector<FieldMap>& candidates,
                                          std::vector<uint8_t>& out_valid_mask,
                                          uint32_t max_sat_conflicts) const {
    using namespace brass::verify;

    out_valid_mask.assign(candidates.size(), 0);
    if (candidates.empty()) return true;

    // Check if every candidate + context_state determines all declared fields.
    bool all_concrete = !fields_.empty();
    if (all_concrete) {
        for (const auto& cand : candidates) {
            for (const auto& fc : fields_) {
                if (cand.find(fc.name) == cand.end() &&
                    context_state.find(fc.name) == context_state.end()) {
                    all_concrete = false;
                    break;
                }
            }
            if (!all_concrete) break;
        }
    }

    if (all_concrete) {
        for (size_t i = 0; i < candidates.size(); ++i) {
            FieldMap merged = context_state;
            for (const auto& [k, v] : candidates[i]) merged[k] = v;
            out_valid_mask[i] = validate(merged).valid ? 1u : 0u;
        }
        return true;
    }

    // Existential SMT path: assert shared schema + constraints + context_state ONCE
    // on a BVIncrementalSolver, then query each candidate with lightweight assumptions.
    const uint32_t w = choose_width(fields_, context_state, candidates);
    const uint64_t wmask = width_mask(w);

    BVContext ctx;
    std::unordered_map<std::string, BVNodeId> vars;
    std::vector<FieldConstraint> active_fields = fields_;
    std::unordered_set<std::string> seen;
    for (const auto& f : active_fields) {
        seen.insert(f.name);
        vars[f.name] = ctx.make_var(f.name, w);
    }
    auto ensure_extra = [&](const std::string& name) {
        if (seen.insert(name).second) {
            active_fields.push_back(FieldConstraint::unbounded_int(name, w));
            vars[name] = ctx.make_var(name, w);
        }
    };
    for (const auto& [k, _] : context_state) ensure_extra(k);
    for (const auto& cm : candidates) {
        for (const auto& [k, _] : cm) ensure_extra(k);
    }

    BVNodeId shared_cond = ctx.make_const(1, 1);
    auto and_shared = [&](BVNodeId c) {
        if (c != UINT32_MAX) shared_cond = ctx.make_binary(BVOp::And, shared_cond, c, 1);
    };

    for (const auto& fc : active_fields) {
        const BVNodeId v = vars[fc.name];
        if (fc.type == FieldType::Bool) {
            BVNodeId is0 = ctx.make_binary(BVOp::Eq, v, ctx.make_const(0, w), 1);
            BVNodeId is1 = ctx.make_binary(BVOp::Eq, v, ctx.make_const(1, w), 1);
            and_shared(ctx.make_binary(BVOp::Or, is0, is1, 1));
        } else {
            const BVOp ge = (fc.type == FieldType::UInt) ? BVOp::Uge : BVOp::Sge;
            const BVOp le = (fc.type == FieldType::UInt) ? BVOp::Ule : BVOp::Sle;
            if (fc.has_min) {
                and_shared(ctx.make_binary(ge, v, ctx.make_const(static_cast<uint64_t>(fc.min_val) & wmask, w), 1));
            }
            if (fc.has_max) {
                and_shared(ctx.make_binary(le, v, ctx.make_const(static_cast<uint64_t>(fc.max_val) & wmask, w), 1));
            }
        }
        if (fc.alignment > 1) {
            BVNodeId rem = ctx.make_binary(
                (fc.type == FieldType::UInt) ? BVOp::URem : BVOp::SRem,
                v, ctx.make_const(fc.alignment & wmask, w), w);
            and_shared(ctx.make_binary(BVOp::Eq, rem, ctx.make_const(0, w), 1));
        }
        if (fc.nonzero_mask != 0) {
            BVNodeId m = ctx.make_binary(BVOp::And, v, ctx.make_const(fc.nonzero_mask & wmask, w), w);
            and_shared(ctx.make_binary(BVOp::Ne, m, ctx.make_const(0, w), 1));
        }
        if (fc.zero_mask != 0) {
            BVNodeId m = ctx.make_binary(BVOp::And, v, ctx.make_const(fc.zero_mask & wmask, w), w);
            and_shared(ctx.make_binary(BVOp::Eq, m, ctx.make_const(0, w), 1));
        }
    }

    for (const auto& sc : constraints_) {
        BVNodeId div_guard = UINT32_MAX;
        std::string err;
        BVNodeId c = parse_constraint_to_bv(ctx, sc.expression, vars, w, &div_guard, &err);
        if (c != UINT32_MAX && err.empty()) {
            and_shared(c);
            if (div_guard != UINT32_MAX) and_shared(div_guard);
        }
    }
    for (const auto& [builder, _] : bv_builders_) {
        if (!builder) continue;
        BVNodeId c = builder(ctx, vars);
        if (c != UINT32_MAX) {
            if (ctx.width(c) != 1) c = ctx.make_binary(BVOp::Ne, c, ctx.make_const(0, ctx.width(c)), 1);
            and_shared(c);
        }
    }

    BVIncrementalSolver inc(ctx);
    inc.assert_true(shared_cond);

    // Pin context_state fields that are never overridden by candidates as base constraints.
    std::unordered_set<std::string> cand_keys;
    for (const auto& cm : candidates) {
        for (const auto& [k, _] : cm) cand_keys.insert(k);
    }
    for (const auto& [k, val] : context_state) {
        if (cand_keys.count(k)) continue;
        auto it = vars.find(k);
        if (it != vars.end()) {
            inc.assert_true(ctx.make_binary(
                BVOp::Eq, it->second, ctx.make_const(static_cast<uint64_t>(val) & wmask, w), 1));
        }
    }

    std::vector<BVNodeId> assumptions;
    for (size_t i = 0; i < candidates.size(); ++i) {
        assumptions.clear();
        // Candidate values override context_state for any overlapping key.
        for (const auto& [k, val] : context_state) {
            if (!cand_keys.count(k)) continue;
            if (candidates[i].count(k)) continue;
            auto it = vars.find(k);
            if (it != vars.end()) {
                assumptions.push_back(ctx.make_binary(
                    BVOp::Eq, it->second, ctx.make_const(static_cast<uint64_t>(val) & wmask, w), 1));
            }
        }
        for (const auto& [k, val] : candidates[i]) {
            auto it = vars.find(k);
            if (it != vars.end()) {
                assumptions.push_back(ctx.make_binary(
                    BVOp::Eq, it->second, ctx.make_const(static_cast<uint64_t>(val) & wmask, w), 1));
            }
        }

        IncrementalSolveResult so = inc.solve(assumptions, max_sat_conflicts);
        if (so.status != SolveOutcome::Sat) {
            out_valid_mask[i] = 0;
            continue;
        }
        if (predicate_) {
            FieldMap model_map;
            for (size_t fi = 0; fi < active_fields.size() && fi < so.model.size(); ++fi) {
                const auto& fc = active_fields[fi];
                int64_t v = (fc.type == FieldType::UInt)
                    ? static_cast<int64_t>(so.model[fi] & wmask)
                    : sign_extend_bits(so.model[fi], w);
                model_map[fc.name] = v;
            }
            out_valid_mask[i] = predicate_(model_map) ? 1u : 0u;
        } else {
            out_valid_mask[i] = 1u;
        }
    }
    return true;
}

}  // namespace brolm
