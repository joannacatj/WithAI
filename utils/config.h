#ifndef UTILS_CONFIG_H
#define UTILS_CONFIG_H

#include <cstdint>


#define GRID_DIM 1024u
#define BLOCK_DIM 512u
#define WARP_SIZE 32u
#define WARP_PER_BLOCK (BLOCK_DIM/WARP_SIZE)

// Join kernels keep per-warp shared arrays whose size grows with MAX_VCOUNT
// and MAX_ECOUNT.  With MAX_VCOUNT=32/MAX_ECOUNT=64, using the original
// 16 warps per join block can exceed the default per-block shared-memory
// limit.  Keep the original BLOCK_DIM for filtering/trie kernels, but launch
// join kernels with fewer warps per block.
#define JOIN_BLOCK_DIM 128u
#define JOIN_WARP_PER_BLOCK (JOIN_BLOCK_DIM/WARP_SIZE)

#define MAX_VCOUNT 32u
#define MAX_ECOUNT 64u

using query_mask_t = uint32_t;
#define QUERY_MASK_BIT(i) (query_mask_t(1) << (i))
#define QUERY_MASK_ALL(n) ((n) >= MAX_VCOUNT ? ~query_mask_t(0) : ((query_mask_t(1) << (n)) - query_mask_t(1)))

#define MAX_CUCKOO_LOOP 64u
#define BUCKET_DIM 8u
#define CUCKOO_SCALE_PER_TABLE 2u

#define MAX_RES_MEM_SPACE 6000000000ul

#endif //UTILS_CONFIG_H
