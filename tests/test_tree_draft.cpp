// Unit test for DFlashDraft::build_tree_from_logits(): the 8-row block's
// greedy chain plus alternative verify candidates. Uses synthetic logits, so
// no checkpoint, Metal device or target model is needed.
//
// Contract exercised here (the target verifier consumes the same buffers):
//   row 0        = anchor, parent -1, depth 0
//   depth d      = block logits row d-1 (row 0 predicts the token after the
//                  anchor, row d-1 predicts block position d)
//   chain node d = top-1 of row d-1, parent = chain node d-1
//   alternative  = top-j of row d-1, parent = chain node d-1, always a leaf
//   ordering     = depth-major: for each depth, chain then alternatives
#include "nuomi/dflash.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace nuomi;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float(next() >> 8) / 16777216.0f);
    }
};

// GPU argmax semantics (argmax_stage1_f32): max value, ties by lowest id.
int32_t ref_argmax(const float* row, uint32_t vocab) {
    float best = -INFINITY;
    int32_t best_id = -1;
    for (uint32_t id = 0; id < vocab; ++id) {
        if (row[id] > best) {
            best = row[id];
            best_id = static_cast<int32_t>(id);
        }
    }
    return best_id;
}

int32_t ref_second(const float* row, uint32_t vocab, int32_t top1) {
    float best = -INFINITY;
    int32_t best_id = -1;
    for (uint32_t id = 0; id < vocab; ++id) {
        if (static_cast<int32_t>(id) == top1) continue;
        if (row[id] > best) {
            best = row[id];
            best_id = static_cast<int32_t>(id);
        }
    }
    return best_id;
}

// Invariants every shape must satisfy: sizes match, the anchor is row 0,
// every parent precedes its child, and depth = parent depth + 1.
void check_invariants(const DraftTree& t, const char* what) {
    CHECK(t.tokens.size() == t.parent.size());
    CHECK(t.tokens.size() == t.depth.size());
    if (t.tokens.empty()) return;
    CHECK(t.parent[0] == -1);
    CHECK(t.depth[0] == 0);
    for (size_t r = 1; r < t.tokens.size(); ++r) {
        const int32_t p = t.parent[r];
        if (!(p >= 0 && static_cast<size_t>(p) < r)) {
            std::printf("FAIL %s: row %zu parent %d does not precede it\n", what, r, p);
            ++g_failures;
            continue;
        }
        CHECK(t.depth[r] == t.depth[p] + 1);
    }
}

// Depth-major layout: the chain node at depth d is the first row carrying it.
std::vector<int32_t> chain_rows(const DraftTree& t, uint32_t depths) {
    std::vector<int32_t> chain(depths + 1u, -1);
    for (size_t r = 1; r < t.tokens.size(); ++r) {
        const int32_t d = t.depth[r];
        if (d >= 0 && static_cast<uint32_t>(d) <= depths && chain[d] < 0) {
            chain[d] = static_cast<int32_t>(r);
        }
    }
    return chain;
}

std::vector<int32_t> depth_node_counts(const DraftTree& t) {
    std::vector<int32_t> n;
    for (size_t r = 0; r < t.tokens.size(); ++r) {
        const size_t d = static_cast<size_t>(t.depth[r]);
        if (n.size() <= d) n.resize(d + 1u, 0);
        ++n[d];
    }
    return n;
}

void fill_random_logits(std::vector<float>& logits, uint32_t rows, uint32_t vocab,
                        uint32_t seed, bool plant_ties) {
    Rng rng(seed);
    logits.resize(size_t(rows) * vocab);
    for (uint32_t r = 0; r < rows; ++r) {
        float* row = logits.data() + size_t(r) * vocab;
        for (uint32_t v = 0; v < vocab; ++v) row[v] = rng.uniform(-4.0f, 4.0f);
        if (plant_ties && vocab > 9u) {
            // Two maxima: the GPU kernel and row_topk must both take the lower id.
            row[3] = row[7] = 8.0f;
            // Two values tied for second: top-2 must pick the lower remaining id.
            row[5] = row[9] = 6.0f;
        }
    }
}

void test_chain_identity(uint32_t rows, uint32_t vocab, int32_t anchor) {
    std::vector<float> logits;
    fill_random_logits(logits, rows, vocab, 0x1234u, /*plant_ties=*/true);

    const uint32_t depth_limit = 5;
    DraftTree tree = DFlashDraft::build_tree_from_logits(
        logits.data(), rows, vocab, anchor, depth_limit, /*branch=*/1);
    check_invariants(tree, "chain");

    CHECK(tree.tokens.size() == depth_limit + 1u);  // anchor + 5 chain rows
    CHECK(tree.tokens[0] == anchor);

    // The linear chain exactly: argmax of block rows 0..depth_limit-1, same
    // ordering and ids as proposals() (row 0 predicts the token after the anchor).
    std::vector<int32_t> linear(depth_limit);
    for (uint32_t d = 1; d <= depth_limit; ++d) {
        linear[d - 1u] = ref_argmax(logits.data() + size_t(d - 1u) * vocab, vocab);
        CHECK(tree.tokens[d] == linear[d - 1u]);
        CHECK(tree.parent[d] == static_cast<int32_t>(d - 1u));
        CHECK(tree.depth[d] == static_cast<int32_t>(d));
    }
    CHECK(std::memcmp(tree.tokens.data() + 1, linear.data(),
                      linear.size() * sizeof(int32_t)) == 0);

    // Same bit-identical ids at the full block depth (8 rows -> 7 proposals).
    DraftTree full = DFlashDraft::build_tree_from_logits(
        logits.data(), rows, vocab, anchor, rows - 1u, 1);
    check_invariants(full, "chain-full");
    CHECK(full.tokens.size() == rows);
    for (uint32_t d = 1; d < rows; ++d) {
        const int32_t expected = ref_argmax(logits.data() + size_t(d - 1u) * vocab, vocab);
        CHECK(full.tokens[d] == expected);
    }
}

void test_caterpillar(uint32_t rows, uint32_t vocab, int32_t anchor) {
    std::vector<float> logits;
    fill_random_logits(logits, rows, vocab, 0x5678u, /*plant_ties=*/true);

    const uint32_t depth_limit = 5;
    DraftTree tree = DFlashDraft::build_tree_from_logits(
        logits.data(), rows, vocab, anchor, depth_limit, 2);
    check_invariants(tree, "caterpillar");
    CHECK(tree.tokens.size() == 1u + 2u * depth_limit);  // 11 rows
    CHECK(tree.tokens[0] == anchor);

    for (uint32_t d = 1; d <= depth_limit; ++d) {
        const int32_t chain = static_cast<int32_t>(2u * d - 1u);
        const int32_t alt = chain + 1;
        const float* row = logits.data() + size_t(d - 1u) * vocab;
        const int32_t top1 = ref_argmax(row, vocab);
        const int32_t top2 = ref_second(row, vocab, top1);
        const int32_t parent = (d == 1u) ? 0 : static_cast<int32_t>(2u * d - 3u);

        CHECK(tree.tokens[chain] == top1);
        CHECK(tree.parent[chain] == parent);
        CHECK(tree.depth[chain] == static_cast<int32_t>(d));
        CHECK(tree.tokens[alt] == top2);
        CHECK(tree.parent[alt] == parent);  // sibling of the chain node, not a child
        CHECK(tree.depth[alt] == static_cast<int32_t>(d));
        // A top-2 alternative is a leaf: nothing may point at it.
        for (size_t r = 1; r < tree.tokens.size(); ++r) CHECK(tree.parent[r] != alt);
    }

    std::vector<int32_t> counts = depth_node_counts(tree);
    for (uint32_t d = 1; d <= depth_limit; ++d) CHECK(counts[d] == 2);

    // Branch 3 grows top-2 and top-3 alternatives at every depth.
    DraftTree wide = DFlashDraft::build_tree_from_logits(
        logits.data(), rows, vocab, anchor, depth_limit, 3);
    check_invariants(wide, "caterpillar-3");
    CHECK(wide.tokens.size() == 1u + 3u * depth_limit);
    for (uint32_t d = 1; d <= depth_limit; ++d) {
        const int32_t base = static_cast<int32_t>(3u * (d - 1u) + 1u);
        const float* row = logits.data() + size_t(d - 1u) * vocab;
        const int32_t top1 = ref_argmax(row, vocab);
        CHECK(wide.tokens[base] == top1);
        CHECK(wide.tokens[base + 1] == ref_second(row, vocab, top1));
        int32_t third = -1;
        float best = -INFINITY;
        for (uint32_t v = 0; v < vocab; ++v) {
            const int32_t id = static_cast<int32_t>(v);
            if (id == top1 || id == wide.tokens[base + 1]) continue;
            if (row[v] > best) { best = row[v]; third = id; }
        }
        CHECK(wide.tokens[base + 2] == third);
    }
}

void test_margin(uint32_t rows, uint32_t vocab, int32_t anchor) {
    // Logits with controlled top-1/top-2 margins per depth: spike token A at
    // 3.0 and B at 3.0 - margin[d]. Depth 1 has the tightest margin, depth 4
    // the widest, so margin selection is unambiguous.
    std::vector<float> logits(size_t(rows) * vocab, 0.0f);
    Rng rng(0x9e3779b9u);
    const float margin[] = {0.0f, 0.10f, 0.45f, 0.80f, 1.60f, 0.25f, 0.70f, 0.30f};
    std::vector<int32_t> a(rows), b(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        float* row = logits.data() + size_t(r) * vocab;
        for (uint32_t v = 0; v < vocab; ++v) row[v] = rng.uniform(-0.05f, 0.05f);
        a[r] = static_cast<int32_t>(1u + 3u * r);
        b[r] = static_cast<int32_t>(2u + 3u * r);
        row[a[r]] = 3.0f;
        row[b[r]] = 3.0f - margin[r];
    }

    const uint32_t depth_limit = 5;
    DraftTree margin_tree = DFlashDraft::build_tree_from_logits(
        logits.data(), rows, vocab, anchor, depth_limit, /*branch=*/3,
        BranchMode::Margin);
    check_invariants(margin_tree, "margin");
    // Chain depth_limit + 3 alternatives + anchor.
    CHECK(margin_tree.tokens.size() == 1u + depth_limit + 3u);
    CHECK(margin_tree.tokens[0] == anchor);

    // Chain ids are unchanged by the policy.
    std::vector<int32_t> chain = chain_rows(margin_tree, depth_limit);
    for (uint32_t d = 1; d <= depth_limit; ++d) {
        const float* row = logits.data() + size_t(d - 1u) * vocab;
        const int32_t top1 = ref_argmax(row, vocab);
        CHECK(top1 == a[d - 1u]);
        CHECK(chain[d] >= 0);
        CHECK(margin_tree.tokens[chain[d]] == top1);
        CHECK(margin_tree.parent[chain[d]] ==
              ((d == 1u) ? 0 : chain[d - 1u]));
    }

    // Depth coverage: chain at every depth, alternatives only at the three
    // smallest top-1/top-2 margins (depths 1, 2, 3 here; 0.10, 0.25, 0.45).
    std::vector<int32_t> counts = depth_node_counts(margin_tree);
    for (uint32_t d = 1; d <= depth_limit; ++d) {
        const bool selected = d == 1u || d == 2u || d == 3u;
        CHECK(counts[d] == (selected ? 2 : 1));
    }
    // Alternative ids are the top-2 of their depth and leaves.
    for (uint32_t d = 1; d <= depth_limit; ++d) {
        if (counts[d] != 2) continue;
        const int32_t alt = chain[d] + 1;  // depth-major: chain then its leaf
        CHECK(margin_tree.tokens[alt] == b[d - 1u]);
        CHECK(margin_tree.parent[alt] == ((d == 1u) ? 0 : chain[d - 1u]));
        CHECK(margin_tree.depth[alt] == static_cast<int32_t>(d));
        for (size_t r = 1; r < margin_tree.tokens.size(); ++r) {
            CHECK(margin_tree.parent[r] != alt);
        }
    }

    // branch caps the leaf count; a depth limit past the drafted rows clamps.
    DraftTree one = DFlashDraft::build_tree_from_logits(
        logits.data(), rows, vocab, anchor, depth_limit, 1, BranchMode::Margin);
    check_invariants(one, "margin-1");
    CHECK(one.tokens.size() == 1u + depth_limit + 1u);
    CHECK(depth_node_counts(one)[1] == 2);  // tightest margin

    DraftTree clamped = DFlashDraft::build_tree_from_logits(
        logits.data(), 3, vocab, anchor, 5, 3, BranchMode::Margin);
    check_invariants(clamped, "margin-clamped");
    CHECK(clamped.tokens.size() == 1u + 2u + 2u);  // 2 depths, 2 leaves

    DraftTree none = DFlashDraft::build_tree_from_logits(
        logits.data(), rows, vocab, anchor, 0, 2);
    check_invariants(none, "depth-0");
    CHECK(none.tokens.size() == 1u);
    CHECK(none.tokens[0] == anchor);
}

void report_simulation(uint32_t vocab) {
    // A draft-like sample: at each depth the top-1 (chain) token has
    // probability p1 under a softmax over the row, the top-2 has p2. These
    // are the simulated target's probabilities for the draft's own proposal
    // distribution, i.e. a self-consistency estimate of acceptance.
    const uint32_t rows = 8;
    const uint32_t depths = 5;
    const float margin[rows] = {0.0f, 0.30f, 1.20f, 0.65f, 2.10f, 0.15f, 1.70f, 0.50f};
    std::vector<float> logits(size_t(rows) * vocab, 0.0f);
    Rng rng(0xabcdef01u);
    for (uint32_t r = 0; r < rows; ++r) {
        float* row = logits.data() + size_t(r) * vocab;
        for (uint32_t v = 0; v < vocab; ++v) row[v] = rng.uniform(-0.02f, 0.02f);
        const int32_t a = static_cast<int32_t>((7u * r + 3u) % vocab);
        int32_t b = static_cast<int32_t>((11u * r + 5u) % vocab);
        if (b == a) b = (b + 1u) % static_cast<int32_t>(vocab);
        row[a] = 6.0f;
        row[b] = 6.0f - margin[r];
    }

    std::vector<double> p1(depths + 1u, 0.0), p2(depths + 1u, 0.0);
    for (uint32_t d = 1; d <= depths; ++d) {
        const float* row = logits.data() + size_t(d - 1u) * vocab;
        double denom = 0.0;
        for (uint32_t v = 0; v < vocab; ++v) denom += std::exp(double(row[v]));
        const int32_t i1 = ref_argmax(row, vocab);
        const int32_t i2 = ref_second(row, vocab, i1);
        p1[d] = std::exp(double(row[i1])) / denom;
        p2[d] = std::exp(double(row[i2])) / denom;
    }

    // Chain acceptance: surv[d] = P(the target takes the chain token at every
    // depth 1..d).
    std::vector<double> surv(depths + 1u, 1.0);
    for (uint32_t d = 1; d <= depths; ++d) surv[d] = surv[d - 1u] * p1[d];

    std::printf("\n== simulated acceptance (softmax of the draft's sample logits) ==\n");
    std::printf("depth  p(top-1)  p(top-2)  p(top-2|top-1 wrong)  P(chain>=d)  "
                "P(exactly d-1 chain tokens)\n");
    for (uint32_t d = 1; d <= depths; ++d) {
        const double stop = surv[d - 1u] * (1.0 - p1[d]);
        const double cond = (p1[d] < 1.0) ? p2[d] / (1.0 - p1[d]) : 0.0;
        std::printf("  %u     %.4f    %.4f         %.4f             %.4f            %.4f\n", d,
                    p1[d], p2[d], cond, surv[d], stop);
    }
    const double chain_expected = [&] {
        double e = 0.0;
        for (uint32_t d = 1; d <= depths; ++d) e += surv[d];
        return e;
    }();
    std::printf("chain: P(exactly %u accepted) = %.4f, E[accepted chain tokens] = %.4f\n",
                depths, surv[depths], chain_expected);

    // Margin tree: one leaf at each of the `branch` tightest depths. The
    // probability its leaf is the target's next token, given the chain prefix
    // reached it, is p2[d]. At most one leaf can be accepted: the path is a
    // chain prefix plus one alternative leaf.
    const int32_t anchor = 1000;
    DraftTree caterpillar = DFlashDraft::build_tree_from_logits(
        logits.data(), rows, vocab, anchor, depths, 2, BranchMode::Caterpillar);
    double cat_extra = 0.0;
    std::vector<int32_t> cat_counts = depth_node_counts(caterpillar);
    for (uint32_t d = 1; d <= depths; ++d) {
        if (cat_counts[d] == 2) cat_extra += surv[d - 1u] * p2[d];
    }
    std::printf("margin policy (one top-2 leaf per selected depth):\n");
    for (uint32_t k = 1; k <= 3; ++k) {
        DraftTree tree = DFlashDraft::build_tree_from_logits(
            logits.data(), rows, vocab, anchor, depths, k, BranchMode::Margin);
        std::vector<int32_t> counts = depth_node_counts(tree);
        double extra = 0.0;
        std::printf("  k=%u rows=%zu candidates=%zu leaves at depths:", k, tree.tokens.size(),
                    tree.tokens.size() - 1u);
        for (uint32_t d = 1; d <= depths; ++d) {
            if (counts[d] == 2) {
                std::printf(" %u", d);
                extra += surv[d - 1u] * p2[d];
            }
        }
        std::printf("  E[extra]=%.4f E[total]=%.4f\n", extra, chain_expected + extra);
    }
    std::printf("caterpillar(branch=2) rows=%zu candidates=%zu leaves at depths 1..%u  "
                "E[extra]=%.4f E[total]=%.4f\n",
                caterpillar.tokens.size(), caterpillar.tokens.size() - 1u, depths, cat_extra,
                chain_expected + cat_extra);
    std::printf("bound: one alternative leaf max (no continuation under a leaf)\n");
}

void test_edge_cases() {
    DraftTree empty = DFlashDraft::build_tree_from_logits(nullptr, 8, 32, 7, 5, 2);
    CHECK(empty.tokens.size() == 1u && empty.tokens[0] == 7);
    CHECK(empty.parent.size() == 1u && empty.parent[0] == -1);
    CHECK(empty.depth.size() == 1u && empty.depth[0] == 0);

    std::vector<float> tiny(4, 0.0f);
    DraftTree zero_rows = DFlashDraft::build_tree_from_logits(tiny.data(), 0, 32, 7, 5, 2);
    CHECK(zero_rows.tokens.size() == 1u);
    DraftTree one_row = DFlashDraft::build_tree_from_logits(tiny.data(), 1, 4, 7, 5, 3);
    CHECK(one_row.tokens.size() == 1u);

    // The object wrapper refuses to build from a draft that never ran (no
    // full logits), rather than reading an uninitialised buffer.
    DFlashDraft unloaded;
    DraftTree no_draft = unloaded.build_tree(5, 2);
    CHECK(no_draft.tokens.empty());
    CHECK(no_draft.parent.empty());
    CHECK(no_draft.depth.empty());
}

} // namespace

int main() {
    test_chain_identity(/*rows=*/8, /*vocab=*/257, /*anchor=*/12345);
    test_caterpillar(/*rows=*/8, /*vocab=*/257, /*anchor=*/12345);
    test_margin(/*rows=*/8, /*vocab=*/64, /*anchor=*/12345);
    test_edge_cases();
    report_simulation(/*vocab=*/64);

    if (g_failures == 0) {
        std::printf("\ntest_tree_draft: PASS\n");
        return 0;
    }
    std::printf("\ntest_tree_draft: FAIL (%d checks)\n", g_failures);
    return 1;
}
