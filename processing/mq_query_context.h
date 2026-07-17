#ifndef PROCESSING_MQ_QUERY_CONTEXT_H
#define PROCESSING_MQ_QUERY_CONTEXT_H

#include <cstdint>
#include "utils/config.h"
#include "graph/graph.h"
#include "structures/hashed_tries.h"
#include "processing/plan.h"

// Immutable device-side per-query context for the dedicated heterogeneous
// multi-query executable.  This lets q0 join and q1 NeuGN/compact-join run
// concurrently without racing on legacy device constants such as c_plan,
// tries, C_ORDER_OFFS, and C_UTILS.
struct MQDeviceQueryContext {
    Plan plan;
    HashedTries tries;
    GraphUtils utils;
    uint32_t num_vq = 0;
    uint32_t num_eq = 0;
    uint32_t num_lq = 0;
    uint32_t num_vd = 0;
    uint32_t max_l_freq = 0;
    uint32_t order_offs[MAX_VCOUNT + 1];
};

#endif // PROCESSING_MQ_QUERY_CONTEXT_H
