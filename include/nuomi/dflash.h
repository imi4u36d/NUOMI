// Verify tree built from one block draft. Row 0 is the anchor; every other
// row is a candidate token. parent[r] is the row r attends to (its immediate
// ancestor), -1 for the anchor; depth[r] is its block depth (anchor = 0), so
// row r sits at absolute position anchor_pos + depth[r] and writes K/V at
// slot kv_start + r. Every parent precedes its child. All vectors have the
// same length (row count).
struct DraftTree {
    std::vector<int32_t> tokens;
    std::vector<int32_t> parent;
    std::vector<int32_t> depth;
};

// Where the alternative leaves go. Caterpillar puts `branch - 1` alternatives
// at every depth (top-2..top-branch of that depth's block row); Margin keeps
// the full chain and puts one top-2 leaf at each of the `branch` depths whose
// top-1/top-2 margin is smallest. Alternative nodes are always leaves: the
// block's next-depth logits are conditioned on the top-1 prefix, so giving an
// alternative a continuation would fabricate evidence.
enum class BranchMode { Caterpillar, Margin };

    // Build the verify tree from the last full-head draft's block logits.
    // Depth d (1-based) reads block row d-1: row 0 predicts the token after
    // the anchor, row d-1 predicts block position d. `depth_limit` is clamped
    // to the rows actually drafted (<= block_size - 1); `branch` is the
    // per-depth candidate count in Caterpillar mode and the number of margin
    // leaves in Margin mode. Chain ids are the same argmax as proposals().
    // Returns an empty tree if the last draft used the shortlist path (no
    // full logits were produced).
    DraftTree build_tree(uint32_t depth_limit, uint32_t branch,
                         BranchMode mode = BranchMode::Caterpillar);

    // Pure form: `logits` is [rows][vocab] F32; row d-1 supplies depth d.
    // Exposed so tree construction is testable without a Metal device.
    static DraftTree build_tree_from_logits(const float* logits, uint32_t rows,
                                            uint32_t vocab, int32_t anchor,
                                            uint32_t depth_limit, uint32_t branch,
                                            BranchMode mode = BranchMode::Caterpillar);

    // Diagnostics: the last draft's block logits [B, vocab] F32, host-visible
    // once draft()/feed_context() have returned (output-equality tests).
    const float* last_logits() const { return static_cast<const float*>(logits_->cpu_ptr); }
    // Shortlist fast path (NUOMI_DFLASH_SELECTOR_SHORTLIST=1): the per-row
    // candidate ids the codebook scorer selected for the last draft, and the
    // CPU cost of the exact-logit pass over them.
    const int32_t* shortlist_ids() const { return static_cast<const int32_t*>(selector_topi_->cpu_ptr); }
    double shortlist_cpu_ms() const { return last_shortlist_cpu_ms_; }
    // Shortlist fast path: codebook score + exact top-k re-scoring.
    void draft_shortlist(uint32_t rows, int32_t anchor,
                         const MetalBufferView& output_head, GGMLType output_type);
    std::vector<double> rope_freq_;  // theta^(-2i/D), computed once at load
    std::shared_ptr<MetalBuffer> selector_q_, selector_topv_, selector_topi_;
    std::shared_ptr<MetalBuffer> selector_partv_, selector_parti_;  // chunked top-k lists
    double last_shortlist_cpu_ms_ = 0.0;

    // Last full-head draft shape, for build_tree().
    int32_t last_anchor_ = -1;
    uint32_t last_rows_ = 0;
    bool last_logits_valid_ = false;