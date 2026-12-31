# Streaming Qwen2.5 Inference on a 128 MiB RV32 System

**Abstract** The Nexys A7-100T pairs a single 75 MHz RV32IMA core with 128 MiB of DDR2. Even with 4-bit weights, the dense matrices of Qwen2.5-0.5B occupy 264.98 MiB. The original inference engine processes a prompt four tokens at a time. For a 64-token prompt, it traverses the decoder weights 16 times, rereading nonresident weights from microSD on every pass.

OnePass streams the model one layer at a time. During prefill, it reads each weight tile once and applies it to every prompt position. Within each layer, resident weights share memory with cached keys and values. Once the last layer finishes, the engine reuses part of the activation workspace to retain rows of the vocabulary matrix. The projection kernel interleaves activations from four positions by quantization group and reuses them across adjacent output rows.

In the single-row, four-way kernel, interleaving reduces the number of virtual pages touched by the five loads in each inner-loop iteration from five to at most three. With logical matrix reads held constant, this change reduced time to first token by 46.98% and 46.96% in two on-board comparisons. The final dual-row kernel touches at most four pages per group, within the capacity of the four-entry data TLB. For a request with 64 input and 2 output tokens, OnePass reduced device bytes read by 85.67%, end-to-end latency by 44.34%, and peak resident set size by 31.82% relative to the original memory-mapped baseline.

## Hardware and measured limits

### From microSD to the processor

The Artix-7 FPGA on the Nexys A7-100T hosts a single VexRiscv core running at 75 MHz. The core implements RV32IMA and uses software floating point. The processor and the microSD controller share 128 MiB of DDR2. When the engine reads the model file, the LiteSDCard DMA engine writes the weights to DDR2 over a 32-bit Wishbone bus. The processor accesses them through LiteDRAM. Its 8 KiB L1 data cache (L1D) is two-way set associative with 64 B lines. There is no L2 cache.

![VexRiscv, the shared memory controller, SD pins and DDR2 address fields](en/hardware.svg)

*Figure 1. Memory interconnect and DDR2 address mapping on the Nexys A7. WB denotes Wishbone. SD data lines D0–D3 connect to pins C2, E1, F1, and D2, respectively. The address at the bottom is relative to the DDR2 base. Bit B selects a byte within a 16-bit word.*

Linux 6.12 uses Sv32 address translation and reports 120,328 KiB of managed memory. The engine limits explicit allocations to 80 MiB to leave room for the kernel, the file cache, and other processes. Resident file-backed pages also count toward the process resident set and are tracked separately.

The MT47H64M16 DDR2 device has eight banks of 8,192 rows each. Each row holds 1,024 16-bit words, or 2 KiB. LiteDRAM selects the bank with physical byte address bits 13 through 11. A 4 KiB Linux page preserves the low 12 address bits, so the application controls bit 11 through the page offset. In Figure 1, the physical frame fixes the upper two bank bits at 01. The two halves of the page then map to banks B2 and B3. Aligning a pair of adjacent key-value records to 2 KiB keeps the pair in a single DDR2 row. Bank placement across pages still depends on the physical frames that Linux assigns.

### Cache capacity and translation locality

![Pointer chasing and a matched page-count microbenchmark](en/locality.svg)

*Figure 2. Left, mean latency per dependent load in a random pointer chase, with a base-2 logarithmic horizontal axis. Right, a four-way integer dot product with a fixed instruction stream and cache-line footprint. Only the number of virtual pages varies. Independent runs in forward and reverse order agree to two decimal places.*

The pointer chase links the first word of each cache line into a random cycle. After eight warm-up laps, the benchmark times 200,000 dependent loads. Expanding the working set from 8 KiB to 10 KiB takes it just beyond L1D capacity and raises latency from 128.24 ns to 318.48 ns per load. At 64 KiB, latency reaches 784.96 ns. A separate 32 MiB sequential copy achieves 40.47 MiB/s. The result measures software copy throughput, including the CPU cost of the copy instructions.

The VexRiscv data translation lookaside buffer (DTLB) holds four entries. The dot-product benchmark in Figure 2 fixes the assembly instructions, input data, page offsets, and nine L1 cache lines. Each run processes 65,536 quantization groups with 160 loads per group. Execution takes about 0.75 s with either three or four virtual pages. At five pages it takes 2.55 s, about 3.39 times the four-page result even when the order of measurement is reversed. This discontinuity coincides with the DTLB capacity. The experiment did not directly count translation misses on the board.

### The SD data path

The controller derives the SD clock from the 75 MHz system clock. The driver can request up to 25 MHz, but the generated circuit uses an integer number of system cycles per half period. In this configuration the clock toggles every two cycles, giving a continuous frequency of 18.75 MHz. Reads and writes share four bidirectional data lines. The resulting payload ceiling in either direction is 9,375,000 B/s, or about 8.94 MiB/s. Commands, CRCs, device responses, and clock pauses consume part of the transfer time.

![Read and write queues with occupancy during a simulated memory stall](en/pressure.svg)

*Figure 3. SD queues under delayed memory acknowledgments. Queue capacities at the top count payload bits only. The cycle-accurate simulation below starts at the first DMA write request to memory. The shaded interval spans 3,470 system cycles with the SD clock stopped.*

The RTL simulation transfers 128 consecutive sectors. With ideal memory responses, the data phase sustains 8.719 MiB/s for reads and 8.645 MiB/s for writes. The read path accepts data continuously when the first DMA write acknowledgment is delayed by 4,722 system cycles. At 4,723 cycles the SD clock pauses for the first time. Figure 3 extends the delay to 8,192 cycles. The 512 B DMA queue fills first. The controller stops the clock only after the 64-entry receive queue also runs out of space.

These thresholds apply to the simulated response sequence. Neither the sequence of memory acknowledgments on the board nor the flash mapping inside the card is known. The gap between file throughput and the payload ceiling therefore cannot be assigned to any one queue.

## The model and the inference pipeline

The `a7-qwen` engine takes pretokenized IDs, implements the forward pass in C, and uses RV32 assembly for integer dot products. Qwen2.5-0.5B has a hidden dimension of 896 and a feed-forward dimension of 4,864. The compact Q4 format stores 64 weights per group in 32 B of data and 4 B of quantization metadata. This gives the matrices in Table 1 just two row sizes. A narrow row contains 14 groups (504 B) and a wide row contains 76 groups (2,736 B). The engine quantizes input activations to INT8 by group before each projection.

| Matrices per layer | Shape (out × in) | Count | Total bytes |
| --- | ---: | ---: | ---: |
| Q, O | 896 × 896 | 2 | 903,168 |
| K, V | 128 × 896 | 2 | 129,024 |
| Gate, Up | 4,864 × 896 | 2 | 4,902,912 |
| Down | 896 × 4,864 | 1 | 2,451,456 |

*Table 1. The seven projection matrices occupy 8,386,560 B per decoder layer and 201,277,440 B across 24 layers. The shared embedding and output matrix has shape 151,936 × 896 and occupies another 76,575,744 B.*

A request consists of prefill followed by autoregressive decoding. Prefill looks up the input embeddings in the vocabulary matrix. Each layer then applies normalization, Q/K/V projections, rotary position embeddings, causal attention, and an output projection. A SwiGLU feed-forward network and residual connections produce the input to the next layer. Each layer has 14 query heads and two key-value (KV) heads, all of dimension 64. The engine saves the keys and values at each position for decoding.

After layer 24, the engine takes the dot product of the last hidden vector with every vocabulary row. The token with the highest logit becomes the first output. Each subsequent step takes the most recent output token as input and runs all 24 layers and the vocabulary projection again, attending to the cached history. Generating G tokens therefore requires one prefill and G − 1 decode steps.

![Loop order in batch-major and layer-major prefill](en/passes.svg)

*Figure 4. Two traversal orders for a 64-token prompt. Columns represent decoder layers and rows represent prompt positions. On the left, each batch of four positions traverses all 24 layers. On the right, each weight tile serves every prompt position before the engine advances to the next tile. Both schedules project onto the vocabulary once to produce the first token.*

The original baseline (B0) follows the order on the left. It maps the model file read-only, leaves page management to Linux, and runs a complete forward pass for each batch of four positions. A 64-token prompt takes 16 passes over the layer weights. B6 shares a memory pool between weights and KV and increases the batch width to eight, but still needs eight passes. Each pass touches about 192 MiB of layer weights, more than the board’s entire physical memory. Because all prompt tokens are available at the start of prefill, OnePass can process them as one batch and finish every projection that uses a tile before releasing it.

### Experimental design

Time to first token (TTFT) runs from process initialization to the first output. Decode time covers only the subsequent steps. End-to-end latency includes weight verification, rereads, and recovery. The unit of observation on the board is an independent process. A request qualifies only if the process exits normally, the output passes verification, and the log matches the copy on the SD card. Layer timings locate costs within a process.

Logical matrix reads count the useful matrix bytes the application requests from the file. For B0, the count covers the mapped ranges actually accessed. Device bytes read come from the change in the system-wide block device sector counter and reflect page caching, readahead, alignment, and recovery. Peak resident set size (RSS) includes resident anonymous and file-backed pages. All relative changes use unrounded measurements.

| Experiment | Workload | Comparison or observation | Results |
| --- | --- | --- | --- |
| Numerics | 2 / 16 | RV32, ARM64, math library replay | Table 2a |
| Memory hierarchy | Dependent loads, four-way dot product | Working set, 3–5 pages | Figures 1–2 |
| microSD | RTL, 32 MiB vocabulary window | Queues, I/O, split rows, requests | Figure 3, Figures 6–7 |
| Prefill A–E | 64 / 2 | B6, scalar, layouts, L1 blocking | Figures 8–9, Tables 3–4 |
| Projection D, I | 64 inputs × 96 rows | Row widths, blocking, reuse | Figures 10–11, Tables 4–5 |
| Attention F | 64 / 2 | 2 KiB pairs and slot offsets | Figure 12, Table 6 |
| Weights and KV | Up to 1,024 positions | Placement, selection, precision | Tables 6a–6b |
| Workspace reuse | 524,800 length pairs, 241 / 3 | Bound, long prompts, B and E | Figure 13, Tables 7–8, Table 8a |
| Decode G, H | 2 / 4 | I/O, packed products, row errors | Tables 9–9a |
| B0–B6 | 2–64 inputs | Policies, recovery, 15 variants | Tables 10–11, Table 10a |
| FlexInfer | 2 / 16, short traces | 3 model variants, 5 memory settings | Tables 12–12a |
| End to end | 64 / 2 | B6 vs. E, B0 vs. full OnePass | Figures 14–15, Tables 13–14 |

*Table 2. Experiment index. Length pairs give input / output tokens. B0–B6 denote memory policies in the original engine. A–I identify experiments and implementations. B1 is the synchronous single-buffer policy, whereas B₁ is the first Token-Major run. A projection kernel or I/O strategy had to improve performance in both test orders to qualify for use.*

### Numerical verification

At each step, three checks compare board output with an independent RV32 simulation. They cover the output ID, the IDs and scores of the top five tokens, and a checksum over all logits. Given the same two input tokens, synchronous B1 and B6 with weights retained on the first pass matched the reference on all three checks for 16 consecutive steps.

| Host build | ID | Top five | Checksum | Steps with checksum differences |
| --- | ---: | ---: | ---: | ---: |
| Mac · ARM64 | 0 | 4 | 4 | 13, 14, 15, 16 |
| Linux · ARM64 GCC | 0 | 1 | 5 | 4, 9, 14, 15, 16 |
| Linux · ARM64 Clang | 0 | 1 | 5 | 4, 9, 14, 15, 16 |

*Table 2a. Steps at which each host build differs from the RV32 reference. The top-five check compares IDs and scores rounded to four decimal places. The checksum covers the bit patterns of all 151,936 FP32 logits. Output steps are numbered from 1.*

All three ARM64 builds generated the same token sequence, yet each differed from RV32 on the full-logit checksum at four or five steps. Replaying 2,037,872 math library calls along the RV32 execution path exposed differences of one unit in the last place for 12,593 calls to `expf` on macOS and two calls to `sinf` on Linux. Substituting the RV32 return values call by call restored both the top-five results and the full checksums on both platforms for all 16 steps. The board comparisons therefore use a reference from the same architecture. Board latency excludes simulation and host execution time.

## The OnePass architecture

![Streaming inference on a single RV32 core](en/system.svg)

*Figure 5. OnePass on a single core. ① The reader prefetches tiles in layer order, alternating between two buffers for nonresident weights and writing weights selected for reuse directly to their final addresses on the first pass. ② The compute thread verifies each row, rereading it or recovering it from a backup file if necessary. ③ Prefill and decoding follow the same path through 24 layers. ④ A weight prefix and the KV history share each layer’s memory region. The vocabulary projection reuses activation space after the final layer.*

At the start of a request, `a7-qwen-onepass` uses the prompt length to assign address ranges to the activation workspace and each layer. It emits tile descriptors in matrix access order. Prefill proceeds layer by layer, applying each tile to all prompt positions. To reuse weights during decoding, the engine keeps a contiguous prefix of each layer’s weights at the low end of its region. The KV history grows downward from the high end. At the start of each decode step, the engine updates the residency boundary from the number of cached positions and reads only the missing weights.

Asynchronous double buffering overlaps storage access for the next tile with computation on the current tile. The reader fills a free buffer, or read slot, and notifies the compute thread. The compute thread verifies the tile row by row and recovers any damaged rows before starting the projection. The reader can reuse that slot only after the projection finishes.

Both threads run on one physical core. The CPU can execute dot products while the device transfers data, but file system processing, copying, and verification still compete with the projection for CPU time. Reducing the CPU cost of the read path can therefore shorten inference even when the compute thread spends little time explicitly waiting for I/O.

For a 64-token prompt, the prefill workspace occupies 2,237,696 B. The first pass reads all 277,853,184 B of matrices, writes 1.5 MiB of FP32 KV, and retains 65,524,032 B of weights. The next decode step reads just 212,329,152 B. For a two-token response, both B6 and OnePass retain weights during the first pass. Combining eight prefill batches into one reduces logical matrix reads for the entire request from 1,371.714 MiB to 467.474 MiB, a reduction of 65.92%.

## Weight storage, double buffering, and row verification

### Sector boundaries and matrix rows

The dot-product kernel consumes whole rows. The block device transfers 512 B sectors. Starting from a sector boundary, 504 B rows realign every 64 rows and 2,736 B rows every 32. With whole-row tiling, 398 of the 627 prefill tiles for a 64-token prompt start inside a sector. Even rounding each tile outward to sector boundaries independently adds only 203,776 B, or 0.073% of the total matrix size.

The compact model file occupies 1,062 exFAT clusters of 256 KiB each, split across two contiguous extents of 810 and 252 clusters. The record does not preserve their order, so the request analysis considers both. The block device allows up to 64 KiB and 32 scatter-gather segments per request. Linux uses a 128 KiB readahead window, and the driver reserves a separate 128 KiB DMA-coherent buffer for transfers with multiple segments. In DDR2, two 512 KiB read slots coordinate prefetch and computation in the application. The on-chip queues in Figure 3 absorb short-lived rate differences between hardware interfaces.

![Measured file throughput and CPU time for three read paths](en/media.svg)

*Figure 6. Read performance over the same 66,560 vocabulary rows (31.992 MiB). The Whole rows policy transfers complete matrix rows. Aligned places tile boundaries on both row and sector boundaries. Direct uses direct I/O over the same aligned ranges. Each strategy ran once in each order. Four rows failed verification in the reverse Whole rows run, marked with a cross and excluded from valid throughput results.*

The comparison in Figure 6 excludes row verification and model computation. Aligned buffered I/O and direct I/O each issue 65 file reads over identical byte ranges. Buffered I/O takes 8.60–8.67 s of elapsed time and 3.16–3.18 s of CPU time. Direct I/O takes 6.37–6.46 s of elapsed time and about 1.38 s of CPU time. It moves the same useful data with less than half the CPU time.

### Reassembling rows across buffers

![A split weight row and the lower bound on device requests](en/datapath.svg)

*Figure 7. Left, a matrix starting on a sector boundary and a row split at the first 512 KiB slot boundary. Fragment widths are schematic. Right, a lower bound on device requests for the first decode step with two input and four output tokens. Each file read splits independently into device requests of at most 64 KiB.*

A 512 KiB slot holds 1,040 narrow rows and the first 128 B of the next row. The reader copies those 128 B to a reserved area at the front of the next slot, where the next read supplies the remaining 376 B. The file offset advances in whole sectors, the kernel consumes whole rows, and each carried fragment is copied once. If verification fails, the engine rereads the unaligned row through a regular file descriptor and, if necessary, recovers it from a backup model.

An offline fault-injection test introduced single-byte errors on either side of the split in four rows. Both buffered and direct I/O with row reassembly detected all four damaged rows and matched the reference output after recovery. With the backup removed, the program reported an error and exited before emitting a token. The timed board runs used the unmodified model.

Doubling each slot from 512 KiB to 1 MiB costs 1 MiB across the two slots and reduces file reads per decode step from 435 to 242. Under the same splitting rules, the 64 KiB cap on each device request leaves the lower bound unchanged at 3,258 data requests per step.

Conversely, consider shrinking each slot by one sector while keeping both the 147 file calls for the vocabulary projection and the minimum number of device requests. Even with arbitrary read lengths, the maximum coverage falls short by 70 sectors when the 252-cluster extent comes first and by 17 when the 810-cluster extent comes first. For this file layout, request cap, and splitting policy, 512 KiB is the smallest whole-sector slot that meets both constraints.

## Prefill batching and activation layout

### Weight reuse and activation stride

For a 64-token prompt, each row of layer weights participates in 64 dot products. A scalar kernel unpacks the row independently for every position. A single-row, four-way kernel handles four positions together and unpacks the same row only 16 times.

The Token-Major layout stores the activations for each position contiguously. It reserves enough space at each position for the longest projection, Down, which has 76 quantization groups of 140 B each. Even in shorter projections, the same group at adjacent positions starts 10,640 B apart.

![Token-major and group-major access to the same four inputs](en/lanes.svg)

*Figure 8. The Down projection has 4,864 input dimensions. Top, fetching group g1 requires visiting four separate regions in Token-Major order. Bottom, interleaving t0–t3 during quantization places all four records in 560 contiguous bytes. Both layouts perform the same four-way integer arithmetic.*

Each inner-loop iteration loads one weight byte followed by four activation words. In Token-Major order, the four activations lie on distinct virtual pages. Together with the weight page, five translations cycle through a four-entry DTLB. With replacement in refill order, each steady-state miss evicts the translation needed by the very next load.

The quantizer emits activations in `[quartet][group][lane]` order for the Group-Interleaved kernel. Each quartet contains four prompt positions, and the group index selects a quantization block. This layout requires no transpose buffer. Four consecutive records span 560 B and touch at most two 4 KiB pages even if the first record starts near a page boundary. A 36 B weight group can itself straddle a page boundary, but a single iteration loads only one weight byte. The five loads in that iteration therefore touch at most three virtual pages.

### Predicting time to first token from the page-count benchmark

Figure 2 measures the difference between five and four pages with the instruction stream and cache-line footprint held constant. Scaling that difference by the number of quantization groups in prefill gives a prediction for the latency gap between layouts. Each layer has 11,776 narrow rows of 14 groups and 896 wide rows of 76 groups. For 64 positions across 24 layers, the number of four-way groups and its ratio to the microbenchmark workload are

~~~text
24 × (11,776 × 14 + 896 × 76) × (64 / 4) = 89,456,640
89,456,640 / 65,536 = 1,365
~~~

Before the interleaved kernel ran on the board, multiplying the forward and reverse microbenchmark differences by 1,365 predicted TTFT savings of 2,451.32 s and 2,453.26 s. This extrapolation covers only the four-way dot products during prefill. The vocabulary projection and subsequent decode steps use the single-input path.

![TTFT and per-layer time for matched A7 requests](en/board.svg)

*Figure 9. Time to first token and per-layer times for a 64-token prompt. A is B6 with eight positions per batch and weights retained on the first pass. B, C, and E each use one batch with the Token-Major, Scalar, and Group-Interleaved kernels, respectively. Solid and hatched bars distinguish the first run from the repeat. The right panel shows the first run, summing all eight batches per layer for A.*

| Implementation | TTFT (s) | 24 layers (s) | Tile wait (s) | Total (s) | Device reads (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A₁ · B6 First-Fill | 3,616.72 | 3,585.99 | 1.395 | 3,728.14 | 1,371.54 |
| A₂ · B6 First-Fill | 3,636.51 | 3,605.59 | 2.093 | 3,748.91 | 1,371.56 |
| B₁ · Token-Major | 5,750.23 | 5,722.26 | 0.208 | 5,864.91 | 475.07 |
| B₂ · Token-Major | 5,722.98 | 5,694.94 | 0.149 | 5,836.34 | 475.07 |
| C · Scalar | 3,344.00 | 3,316.02 | 0.284 | 3,456.32 | 475.07 |
| E₁ · Group-Interleaved | 3,048.73 | 3,019.02 | 0.188 | 3,161.31 | 475.07 |
| E₂ · Group-Interleaved | 3,035.20 | 3,007.34 | 0.433 | 3,148.52 | 475.07 |
| D · L1-Blocked | 5,234.28 | 5,206.12 | 0.143 | 5,347.77 | 475.07 |

*Table 3. Independent runs with 64 input and 2 output tokens. Subscripts identify runs of the same implementation. The 24-layer time excludes the vocabulary projection. Tile wait measures the time the compute thread spends acquiring weights during prefill, including recovery. Device reads cover the full request. D is the L1-Blocked control in Section 6.*

In the first comparison, replacing the eight B6 batches with a single batch and the Token-Major four-way kernel cut device reads from 1,371.54 MiB to 475.07 MiB. Yet TTFT rose from 3,616.72 s to 5,750.23 s. The compute thread spent just 0.208 s waiting for weight tiles during prefill.

The two four-way implementations each read 490,182,336 logical matrix bytes per request. Device reads differed by at most 5 KiB in either comparison, too little to account for the performance gap. Relative to the single-batch Scalar kernel in the first comparison, Token-Major increased TTFT by 71.96% and Group-Interleaved reduced it by 8.83%. **The benefit of sharing weight unpacking across positions depends on the locality of the activation loads.**

Switching the single-row, four-way kernel from Token-Major to Group-Interleaved reduced TTFT by **46.98% and 46.96%**, saving 2,701.50 s and 2,687.78 s. In the first comparison, the difference in matrix computation time was 2,701.56 s, almost exactly the TTFT difference. Both timings include SwiGLU operations fused with the projections. Figure 9 shows the effect across all 24 layers.

The predictions fell short of the measured savings by 250.18 s and 234.52 s. The page-count model predicted 90.74% and 91.27% of the observed savings. Interleaving also changes data cache locality and address-generation instructions, so these percentages cannot establish how much of the latency gap was caused by DTLB misses.

Token-Major ran before B6 in the first comparison. Both ran again from the start in reverse order after a reboot. Both Group-Interleaved runs took place before the reboot. An interrupted run that completed only one batch was excluded. On remount, exFAT reported an unclean unmount. The digests of seven sets of logs, both executables used for the repeat, and the row verification table matched the archive. Page cache state may have differed across boots.

## RV32 projection kernels

### Registers and stack traffic

Sharing weight unpacking across four inputs reduces redundant work but increases the number of live intermediate values. For one 4,864-element weight row and four inputs, combining four independent dot products in a straightforward unrolled C loop reduces the dynamic instruction count from 89,671 to 58,069. Stores relative to the stack pointer, however, rise from 705 to 3,508. Spilling and restoring intermediate values erodes part of the benefit of the shorter instruction stream.

![Dynamic instruction counts and stack stores in five RV32 kernels](en/kernel.svg)

*Figure 10. Five RV32 kernels computing dot products for the same weight row and four inputs. Simulator counts extend from function entry to return, including software floating-point calls and excluding activation quantization and file reads. All bars start at zero.*

The RV32 assembly kernel keeps four within-group partial sums and four accumulators in registers. At each group boundary, it applies bias correction and scaling in the original order. This reduces the same computation to 47,069 instructions and 92 stack stores. Both single-row, four-way kernels use this register allocation. They differ primarily in how they lay out and address the activations.

### Blocking by cache set

Even with all accumulators in registers, a four-way dot product on one narrow row touches `4 × 14 × 140 + 14 × 36 = 8,344 B`, more than the 8 KiB L1D can hold. If a kernel completes an entire row before starting the next, it may evict the earliest activations before reusing them. The L1-Blocked kernel retains Token-Major order but divides each dot product into short sequences of quantization groups. Adjacent output rows can then reuse the same activations sooner.

The cache set indices determine the block length. Each way spans 4,096 B. Relative to the first activation address, the four starts modulo 4,096 are 0, 2,448, 800, and 3,248 B, with a minimum separation of 800 B. Five groups occupy 700 B per position. Six occupy 840 B and cause adjacent ranges to overlap. Applying the same set constraint to weights allows eight narrow rows or three wide rows at a time. Within a block, activations and weights each occupy at most one way per set. Stack accesses and table lookups can still cause evictions.

| Kernel D | Order | Dim. 896 (s) | Dim. 4,864 (s) | Weighted reduction |
| --- | --- | ---: | ---: | ---: |
| Whole rows | Forward | 1.0578 | 5.9817 | 0.00% |
| Whole rows | Reverse | 1.0575 | 5.9659 | 0.00% |
| Row count only | Forward | 1.0488 | 5.9883 | 0.56% |
| Row count only | Reverse | 1.0486 | 5.9679 | 0.58% |
| 5 groups per block | Forward | 0.9819 | 5.4840 | 7.52% |
| 5 groups per block | Reverse | 0.9816 | 5.3484 | 8.14% |

*Table 4. Each run uses 64 inputs and 96 weight rows. The two timings are weighted by the 11,776 narrow and 896 wide rows per layer, then compared with whole rows in the same test order. Blocking passed the selection criterion in both orders. Table 3 reports one complete request.*

Changing only the number of output rows processed in rotation reduced weighted time by just 0.56% and 0.58%. Limiting each block to five groups increased the reductions to 7.52% and 8.14%. Weighting the time differences by the number of rows of each width per layer and multiplying by `24 / 96` predicts savings of 335–362 s across the 24 prefill layers. The vocabulary projection operates on a single position and falls outside this estimate.

Relative to the two Token-Major runs, L1 blocking saved 489–516 s across the 24 layers, exceeding the microbenchmark predictions by 127–181 s. Blocking shortened the reuse interval between adjacent output rows but left the 10,640 B stride between inputs intact. With identical device sector counts, TTFT was still about 2,186 s longer than in the first Group-Interleaved run. Subsequent kernels therefore use interleaving. The experiments did not evaluate interleaving and L1 blocking together.

### Reusing activations across output rows

Interleaving brings the four activation records close together in memory. The Dual-Row kernel (I) takes the next step by reusing them in registers. It computes two output rows for four input positions at once, so a single activation load feeds products with both rows. The kernel also reduces weight loads by packing operands so that one 32-bit RV32 multiply computes the sum of two quantized products.

A little-endian 32-bit word holds eight 4-bit weights. Weights j and j + 4 are 16 bits apart. For `j = 0, 1, 2, 3`, the kernel extracts a pair of weights with a mask and uses activations packed in reverse order during quantization. The high half of the 32-bit product contains exactly the two desired cross terms.

~~~text
W = (word >> (4 × j)) & 0x000F000F
X = (x[j] << 16) | x[j+4]
(W × X) [31:16] = w[j] × x[j] + w[j+4] × x[j+4]
~~~

After shifting, the activations range from 0 to 254. For eight accumulated pairs, the low half is bounded by 30,480 and cannot carry into the high half. The high half is bounded by 60,960 and still fits in 16 bits. The kernel then corrects the bias according to the original quantization rule. This scheme reads the existing Q4 file directly and preserves the byte layout used for row verification.

![Q4 packed-word multiplication with two weight rows and four inputs](en/twin.svg)

*Figure 11. Four-way dot products on two rows with packed 32-bit multiplication. The example on the left uses j = 0 with low bits on the left. The right panel shows register reuse across two weight rows and four inputs. Each s denotes a partial sum. One RV32 core computes all eight outputs.*

The page constraint in Section 5 limits how many rows the kernel can process together. Within one group, the four activation records span `3 × 140 + 128 = 548 B` of address space accessed by the integer loop. The weights for the same group in two wide rows span `2,736 + 32 = 2,768 B`. Each range touches at most two pages, or four in total. With three wide rows, the weight span would reach 5,504 B. At some starting offsets the weights alone would touch three pages. Including activations could then exceed DTLB capacity.

For the same eight outputs, the packed dual-row kernel cuts integer inner-loop loads from 320 to 144, a 55% reduction, while keeping the multiply count at 256. Including function entry, return, and scaling, dynamic instructions fall from 18,652 to 14,812 for dimension 896 and from 93,677 to 73,221 for dimension 4,864. Table 5 measures the combined effect of packing and cross-row reuse on the board.

| Input width | Order | Single row (s) | Dual row (s) | Time saved |
| --- | --- | ---: | ---: | ---: |
| 896 | Forward | 0.4285 | 0.3236 | 24.48% |
| 896 | Reverse | 0.4282 | 0.3252 | 24.05% |
| 4,864 | Forward | 2.5150 | 1.7587 | 30.07% |
| 4,864 | Reverse | 2.5247 | 1.7694 | 29.92% |

*Table 5. On-board timings of the Group-Interleaved single-row kernel (E) and the Dual-Row kernel (I). Each test checks 6,144 outputs bit for bit against a scalar reference. The single-row kernel runs first in forward order and second in reverse order. Timing excludes input construction, quantization, and verification. Dual-Row introduces both packed multiplication and reuse across rows.*

When a tile contains an odd number of rows, the kernel computes its last row twice and discards the extra result. For 64 inputs, the 24 layers contain 282,624 narrow rows and 21,504 wide rows, with 48 and 96 extra tail rows, respectively. Including this overhead, the dual-row kernel reduces weighted projection time by 26.10% and 25.76% in the two test orders. The projected savings over the interleaved single-row kernel are 470–476 s.

The full OnePass implementation took 2,461.43 s to prefill the 24 layers. It saved 546–558 s relative to the two interleaved single-row runs, exceeding the predictions by 76–81 s. Both comparisons use the same full-system run. Quantization order, alignment, and code layout also changed, so Table 5 provides the more direct estimate of the kernel’s contribution.

## Grouped-query attention and per-layer KV storage

In Qwen2.5-0.5B, seven query heads share each KV head. Each position in each layer stores two keys and two values of 64 FP32 elements each, for a total of `2 × 2 × 64 × 4 = 1,024 B`. Across 24 layers, each position takes 24 KiB and a history of 1,024 positions takes 24 MiB. Scanning separately for each query head accesses the same KV vectors seven times, for 168 MiB of logical vector accesses. Cache reuse determines how much of that traffic reaches DDR2.

OnePass computes the address of a cached record directly from its layer and position. The current batch’s keys and values remain in the activation workspace while queries attend to the positions visible under the causal mask. After the last matrix operation in the layer, the engine writes the new KV records downward from the top of that layer’s memory region. The layer has already consumed the weights it needs for this step, so the records can safely overwrite the last few resident weight rows.

![Layer-local KV addressing and the 2 KiB row-aligned attention variant](en/kv.svg)

*Figure 12. The 2 KiB aligned layout in experiment F. The upper boundary of layer 24 is aligned to 4 KiB. The history grows from right to left. Each record contains K0, K1, V0, and V1 at 256 B each. Seven query heads share each KV head.*

Two consecutive positions fill one 2 KiB DDR2 row. The paired layout (F) groups adjacent records and shifts the boundaries between layers in units of one 504 B weight row to align every pair to 2 KiB. For a given alignment offset, the row count q satisfies `504q ≡ offset (mod 2,048)`. Dividing by the common factor of 8 leaves 63, whose inverse modulo 256 is 191. Each boundary is shared, so every row gained by one layer comes out of its neighbor. Logical matrix reads remain unchanged for every supported input and output length, and Linux retains its 4 KiB base pages.

The paired variant also staggers the starting page offsets of the two read slots by 2 KiB. Seven query heads traverse each pair together while preserving the floating-point reduction order within each head. A pair spanning the history and the current workspace requires two address calculations. An unpaired final position is visited once. The traversal needs another 52 KiB for attention scores. Table 6 measures these changes together.

| KV layout | TTFT (s) | Decode (s) | Total (s) | Device reads (MiB) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| E₁ · Per position | 3,048.734 | 112.501 | 3,161.312 | 475.068 | 71.00 |
| E₂ · Per position | 3,035.197 | 113.245 | 3,148.516 | 475.072 | 71.04 |
| F · 2 KiB pairs | 3,045.672 | 113.024 | 3,158.771 | 477.377 | 71.63 |

*Table 6. Both E and F retain every position and generate two tokens from a 64-token prompt. Decode time covers the one step after the first token. Device reads and peak RSS cover the entire request. E ran twice in separate processes. F ran once after a separate power-on.*

All three requests read 490,182,336 logical matrix bytes. The paired layout finished 2.54 s ahead of the first per-position run and 10.26 s behind the repeat. Its TTFT and single-step decode time also fell between the two per-position measurements. Initialization accounted for most of the additional 2.31 MiB of device reads relative to the first run. Four rows passed verification after rereads during decoding. At this length the measurements cannot distinguish the layouts or isolate the effect of bank placement on the DDR2 row hit rate. The final implementation keeps the per-position layout.

### Placing weights across layers and selecting KV positions

At 64 positions, the entire KV history occupies just 1.5 MiB, while the next step still reads over 202 MiB of matrices. Even reallocating all KV storage to resident weights would reduce matrix reads per step by less than 0.75%.

A host experiment held the 64 MiB B6 pool, tile sizes, and eviction count fixed. Among layers with an eligible tile of the required size, the allocator favored the layer with the fewest resident bytes. At 1,024 positions, the coefficient of variation in matrix reads across layers fell from 6.88% to 2.47%. A sweep of 256 capacity points in increments of four positions reduced both the maximum per-layer read volume and the variation across layers at every point. Total bytes read never changed, and 129 points required one to four additional discontiguous read ranges.

At 1,024 positions, KV history occupies 37.5% of the shared pool. A host-side indexing experiment used approximate keys to select candidates at positions 1,017 through 1,024, then reranked them with the original keys and retained 64 positions per query head. The per-head policy selects candidate rows independently. The shared policy groups four consecutive positions into a block, sums approximate attention probabilities over each block across all 14 query heads, and selects a common set of blocks.

| Prompt | Candidates | Blocks touched | Top-64 recall | Mass | Prefix match |
| --- | --- | ---: | ---: | ---: | ---: |
| Ledger | Per head, 256 | 95.05% | 100.00% | 92.65% | 8/8 |
| Ledger | Per head, 128 | 78.36% | 99.98% | 92.65% | 8/8 |
| Ledger | Shared, 256 | 25.05% | 81.71% | 91.92% | 8/8 |
| Observation log | Per head, 256 | 94.17% | 100.00% | 87.88% | 2/8 |
| Observation log | Per head, 128 | 78.63% | 99.90% | 87.87% | 2/8 |
| Observation log | Shared, 256 | 25.05% | 79.07% | 86.82% | 2/8 |

*Table 6a. Host-side KV indexing. Each prompt yields 2,688 queries across 24 layers, 14 query heads, and eight decode steps. Block coverage counts the union of candidate blocks. Recall and probability mass use the full-attention trace. The matching prefix counts consecutive matching steps from the start of a separate free-running generation.*

For the observation log, selecting 256 candidates independently per head still covered 94.17% of all blocks across the heads. Sharing the selection reduced coverage to 25.05% but also reduced top-64 recall from 100% to 79.07%. Per-head selection retained more high-scoring positions, yet their dispersion across heads brought the aggregate footprint close to a full scan. Block coverage describes the candidate set alone. It does not directly measure DDR2 or SD traffic.

Even at perfect recall, the top 64 positions accounted for only 87.88% of attention probability mass in the observation log. Selecting the exact top 64 with full-precision keys still changed the third output of the continuation. Truncating the tail alone was enough to alter generation. A different traversal that retained all positions and grouped queries by KV head produced bit-identical outputs for all 10,752 head evaluations across 32 host decode steps.

### Key and value precision at a fixed capacity

Lowering KV storage precision frees memory for weights while retaining every position. After full-precision prefill, the host experiment stored keys or values from selected layers in BF16 and expanded them to FP32 on read. A total of 144 single-layer interventions covered precision reduction and shared block selection. For the observation log, converting only layer 9 to BF16 preserved the reference top token at 7/8 steps with the history fixed. Converting layers 8 through 10 together preserved it at 8/8 steps. The effects of single-layer changes do not simply add up.

Treating keys and values in 24 layers as 48 independent choices, the experiment ranked each choice by the full-vocabulary KL divergence caused by changing it alone on two long prompts. Four held-out prompts then tested the combinations. Each prompt contained 1,016 tokens followed by eight decode steps.

| KV precision | KV (MiB) | Matrix reads (MiB) | Mean KL | Top-1 matches | Sequences |
| --- | ---: | ---: | ---: | ---: | ---: |
| All FP32 | 24 | 225.23 | 0.000000 | 32/32 | 4/4 |
| Keys only | 18 | 219.24 | 0.002772 | 32/32 | 4/4 |
| Values only | 18 | 219.24 | 0.002555 | 31/32 | 3/4 |
| First 12 layers | 18 | 219.24 | 0.002585 | 31/32 | 3/4 |
| Last 12 layers | 18 | 219.24 | 0.002378 | 31/32 | 3/4 |
| 24 lowest KL | 18 | 219.24 | 0.002001 | 32/32 | 4/4 |
| 24 highest KL | 18 | 219.24 | 0.002275 | 31/32 | 3/4 |
| All BF16 | 12 | 213.06 | 0.002631 | 32/32 | 4/4 |

*Table 6b. Host comparisons of KV precision in B6. Selected components use BF16 and the rest use FP32. KV capacity and logical matrix reads per step are evaluated at position 1,024. Mean KL uses natural logarithms and measures divergence from the FP32 reference distribution to the test distribution. Top-1 agreement uses a fixed history. A sequence matches only if all eight freely generated steps agree.*

All six 18 MiB configurations saved 6,283,584 matrix bytes per step, yet their outputs differed. The low-KL combination had the lowest mean divergence on the four held-out prompts but diverged at step five on the observation log used for ranking. Compressing keys alone preserved the top token at all 48 free-running steps across the six prompts. Storing all KV in BF16 also preserved the top token at all 32 held-out steps, but it changed the full-logit checksum at every step. The board implementation retains all KV in FP32 to meet the step-by-step verification criterion.

## Vocabulary projection and workspace reuse

Within each decoder layer, temporary attention vectors and the feed-forward Gate output use the same memory at different times. As soon as the Up projection finishes a row, the engine multiplies the result by the corresponding activated Gate element. This eliminates a second 4,864-element vector. Together these changes reduce the workspace per input position from 68,756 B to 34,964 B.

Of the 80 MiB explicit allocation budget, OnePass reserves 8 MiB for read slots, verification tables, and other fixed costs. Of the remaining 72 MiB, weights and KV can share at most 64 MiB. The other 8 MiB can accommodate 239 positions. Starting at position 240, the batch workspace displaces resident weights. By the end of layer 24, every layer has committed its KV history and the vocabulary projection needs only the last position’s 896-element hidden vector. The engine copies that vector into the single-step decode workspace and reallocates the released space to the vocabulary matrix.

![Reusing a prompt workspace for output projection tiles](en/handoff.svg)

*Figure 13. Memory layout during prefill and vocabulary projection for 512 input tokens. Lengths are proportional to capacity. Green denotes cached KV. After prefill, part of the activation workspace can hold 19 complete vocabulary tiles of 524,160 B each.*

The planner rounds the amount by which the workspace for P positions exceeds 8 MiB up to whole vocabulary tiles. At 512 positions, that gives 19 tiles totaling 9,959,040 B. A prefetched vocabulary tile first arrives in a read slot. The engine writes it to resident storage only after the last layer finishes, the workspace changes hands, and the tile passes verification. The plan depends only on prompt length.

### A lower bound on logical matrix reads

Let `M = 277,853,184 B` be the size of all dense matrices. With an empty application cache, prefill must read at least M bytes. With n positions of history, full FP32 KV occupies 24,576n bytes. Even if every remaining byte of the 64 MiB pool holds weights needed in the next step, decoding must read at least `M − 64 MiB + 24,576n` bytes per step. Summing over the G − 1 decode steps with history lengths from P through P + G − 2 and adding M for prefill gives the request bound in Table 7. The bound assumes that each step uses every dense matrix. It excludes embedding lookups, metadata, retries, and system readahead.

| Input / output | B6 First-Fill | Best static partition | Workspace reuse | Lower bound |
| --- | ---: | ---: | ---: | ---: |
| 2 / 16 | 3,286.826 | 3,282.867 | 3,282.994 | 3,282.867 |
| 64 / 2 | 1,371.714 | 467.463 | 467.474 | 467.463 |
| 241 / 3 | 4,617.033 | 678.343 | 678.265 | 678.265 |
| 512 / 17 | 12,144.738 | 3,818.614 | 3,675.556 | 3,675.497 |
| 1,023 / 2 | 18,317.252 | 516.053 | 489.950 | 489.939 |

*Table 7. Logical matrix reads per request in MiB. B6 retains weights during the first pass. The B6 and workspace reuse columns come from application counters on Linux. With the output length known in advance, the static partition jointly optimizes batch width and page-granular residency. The bound follows from pool capacity and full KV storage.*

A static partition can also prefill 64 positions in one batch. Most of the OnePass gain over B6 at this length comes from batching. Retaining whole weight rows actually costs OnePass an extra 11,968 B relative to the best static partition. At 512 inputs and 17 outputs, the optimal static width falls to 256. A wider batch would eliminate one traversal of the layer weights at the cost of less space for resident weights throughout the next 16 decode steps. Reusing the workspace across phases preserves both single-batch prefill and decoding capacity, saving 143.06 MiB per request.

Across all 524,800 positive integer pairs satisfying `P + G − 1 ≤ 1,024`, OnePass reads at most 0.00433% more than the lower bound. This result applies only to useful matrix bytes. It excludes the cost of copying vocabulary tiles in memory and places no bound on block device traffic or execution time.

### Retaining vocabulary rows for a 241-token prompt

The workspace for 241 positions occupies 8,426,324 B, exceeding 8 MiB by 37,716 B. Exactly one 524,160 B vocabulary tile becomes resident after prefill. For three output tokens, the actual boundaries between weight rows and KV predict 711,212,544 matrix bytes across three forward passes, just 512 B above the capacity bound. Table 8 holds the prompt, residency plan, and single-input kernel fixed. Only the layout and access pattern of the four-way prefill activations change.

| Prefill | TTFT (s) | Step 1 (s) | Step 2 (s) | Total (s) | Matrix reads (MiB) | Device reads (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B · Token-Major | 25,054.23 | 143.43 | 144.63 | 25,342.44 | 678.265 | 682.90 |
| E · Group-Interleaved | 14,986.46 | 145.57 | 146.66 | 15,278.83 | 678.265 | 682.90 |

*Table 8. One independent run per implementation with 241 input and 3 output tokens. TTFT includes initialization and the vocabulary projection. Matrix reads use application counters. Device reads use the system-wide sector count delta.*

Both processes generated `5193 264 882` and matched on the full-logit checksum at all three steps. The two decode steps reused 61,185,600 B and 61,161,408 B of resident weights, as planned with one vocabulary tile. Measured matrix reads matched the prediction. Retaining that tile also reduces the room available for layer weights, leaving a net saving of 81,408 B per request relative to the best static partition.

Both layouts read 1,398,582 device sectors, with identical sector counts in every phase and a peak RSS of 76.50 MiB. Interleaving shortened TTFT by 10,067.763 s, or **40.18%**. The two decode steps together took 4.156 s longer, leaving an end-to-end reduction of **39.71%**. As with 64 positions, the savings came from prefill, where the four-way kernel runs.

### Predicting prefill time as the prompt grows

A 241-token prompt contains 60 groups of four and one scalar tail position. Multiplying the page-count predictions for 64 positions by `60 / 16` gives expected TTFT savings of 9,192–9,200 s across the two calibrations, 868–875 s below the observed savings. This estimate of the difference uses only the page-count microbenchmark, without fitting to short-request latencies.

The difference between layouts comes mainly from the projections. Predicting the absolute time of either layout also requires accounting for causal attention, which both share. A prompt of P positions induces `P(P + 1)/2` pairs of queries and visible positions, growing faster than the number of four-way groups. B6 processes 64 positions in eight batches of eight. Excluding the first batch, which fills resident weights, and the last, which includes the vocabulary projection, leaves six batches with identical projection workloads but different amounts of visible history.

For each batch, subtracting matrix computation and explicit tile wait from the time across all 24 layers gives a residual that can be regressed against the number of visible pairs. The two B6 runs yielded slopes of 0.1786 s and 0.1728 s per pair. These slopes include attention and any other costs that increase with context length.

| Calibration | Variant | Actual (s) | Linear (s) | Linear error | Adjusted (s) | Adjusted error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | B | 25,026.45 | 21,510.30 | −14.05% | 25,319.48 | +1.17% |
| 1 | E | 14,955.92 | 11,373.13 | −23.96% | 15,182.31 | +1.51% |
| 2 | B | 25,026.45 | 21,407.82 | −14.46% | 25,093.31 | +0.27% |
| 2 | E | 14,955.92 | 11,329.32 | −24.25% | 15,014.82 | +0.39% |

*Table 8a. Time to prefill 24 layers for 241 positions, excluding the vocabulary projection. Both calibrations use 64 inputs and the same long-request observations. Relative error is the prediction minus the observation, divided by the observation. The absolute-time model was fixed after run B started and before its first four-layer timing became available.*

The linear estimate scales the short-request time by the number of four-way groups and estimates the tail using the scalar kernel’s mean time per position. For 241 positions, causal attention requires the equivalent of `241 × (241 − 64) / 2 = 21,328.5` additional pairs beyond the work implicit in that estimate. Adding this difference times the fitted slope reduces the absolute percentage errors of the four predictions from 14.05%–24.25% to 0.27%–1.51%. Within a calibration, the correction adds the same time to both layouts and cancels in the difference. It improves only the absolute-time predictions.

## Decoding and I/O overlap

Once prefill produces the first token, each decode step introduces only one new position. The projection kernel can no longer share weight unpacking across four inputs. The engine accesses resident weights in place and prefetches the remaining tiles. In the first Group-Interleaved run in Table 3, generating the second token took 112.501 s. The reader spent a cumulative 71.448 s of wall time in I/O, while the compute thread spent just 3.278 s acquiring weight tiles. The intervals overlap, so adding them would double-count elapsed time.

The single-input projection can still use the packed 32-bit multiplication in Figure 11. Each decode step traverses 7,718,144 quantization groups. Assuming the integer path for every group, loading compressed weights 32 bits at a time instead of byte by byte cuts load instructions from 246,980,608 to 61,745,152 with no change in the bytes covered. In the RV32 trace, four independent single-input dot products of dimension 4,864 fall from 89,671 to 58,686 instructions. Faster computation also gives the reader less time to prefetch the next tile.

Table 9 separates changes to the read path from changes to the dot product. Experiment G holds the compute kernel fixed and compares whole-row buffered reads, sector-aligned buffered reads with row reassembly, and direct I/O over the same aligned ranges. Experiment H holds direct I/O fixed and changes only the single-input kernel. Each process takes two input tokens and generates four. Decode time sums the three steps after the first token. The second round reverses the test order. Every run matches the reference output IDs, top-five results, and full-logit checksums.

| I/O or kernel | Run | TTFT (s) | Decode (s) | Reader CPU (s) | Tile wait (s) | Requests | Retries | Fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G · Whole rows | 1 | 161.99 | 307.22 | 59.31 | 8.14 | 10,780 | 0 | 0 |
| G · Aligned | 1 | 160.70 | 309.09 | 61.09 | 7.01 | 10,207 | 0 | 0 |
| G · Direct I/O | 1 | 160.81 | 264.37 | 26.96 | 4.28 | 9,781 | 4 | 0 |
| G · Direct I/O | 2 | 161.24 | 266.26 | 26.69 | 3.97 | 9,778 | 1 | 0 |
| G · Aligned | 2 | 160.47 | 307.97 | 61.27 | 7.13 | 10,209 | 1 | 0 |
| G · Whole rows | 2 | 161.50 | 315.50 | 59.70 | 8.17 | 10,781 | 1 | 0 |
| H · Bytewise | 1 | 161.59 | 261.21 | 26.50 | 4.29 | 9,781 | 4 | 0 |
| H · Packed 32-bit | 1 | 136.64 | 225.94 | 26.87 | 7.89 | 9,830 | 52 | 0 |
| H · Packed 32-bit | 2 | 137.97 | 220.51 | 27.03 | 5.35 | 9,785 | 8 | 0 |
| H · Bytewise | 2 | 161.32 | 266.93 | 26.86 | 4.57 | 9,785 | 7 | 0 |

*Table 9. Runs appear in execution order within each experiment. Except for TTFT, times, requests, and retries cover three decode steps. Reader CPU counts only time the read thread spent on the processor. Tile wait includes recovery while the compute thread acquires weights. Requests come from the block device counter. Fallbacks count switches from direct to buffered I/O on the main path.*

### CPU cost over identical byte ranges

Relative to whole-row reads, sector alignment and row reassembly reduced device requests for buffered I/O by 573 and 572 over three steps. Decode time rose by 1.86 s in the first round and fell by 7.53 s in the second. Fewer device requests alone did not produce a consistent latency improvement.

With row reassembly, buffered and direct I/O both issued 1,305 file reads covering 632,503,296 B. Extrapolating the CPU cost per byte from the fixed window in Figure 6 predicted that direct I/O would save 33.48 s and 33.98 s of reader CPU time. Measured savings were 34.13 s and 34.59 s, exceeding the predictions by just 0.65 s and 0.61 s. The fixed window thus predicts the reader’s CPU cost closely over a full decode.

In the same comparison, direct I/O shortened the three decode steps by 44.72 s and 41.71 s. Explicit waits for tiles fell by only 2.73 s and 3.16 s. On a single core, the compute thread cannot execute dot products while the reader processes file data. Explicit wait time captures stalls when a tile is late. It misses the delay to computation while the reader occupies the CPU.

Direct I/O issued 3,259 to 3,261 device reads per step, one to three above the bound in Figure 7. The three retry-free steps out of six each exceeded the bound by one request and eight sectors. Relative to the original whole-row reads, direct I/O reduced decode latency by **13.95% and 15.61%**. Neither run fell back to buffered I/O on the main path. Separate rereads through the regular file descriptor recovered four rows in the first run and one in the second. Decode time includes these recoveries.

### Single-input dot products and tile readiness

Experiment H compares bytewise unpacking and packed 32-bit dot products with direct I/O. Both kernels requested the same file bytes in the same number of calls and reached a peak RSS of 69.57 MiB. Packing cut matrix computation over three steps by 38.94 s and 46.92 s. Time spent acquiring tiles rose by 3.60 s and 0.78 s. The net savings in decode time were 35.28 s and 46.42 s, or **13.50% and 17.39%**.

The increase in wait time is consistent with a shorter interval for overlapping I/O with computation, but the timer also includes recovery. In the first packed run the three steps required rereading 13, 10, and 29 rows, respectively. The measurements cannot attribute all of the additional wait to a shorter prefetch window.

### Row verification failures by read slot

Six processes across the two experiments used direct I/O. File offsets of nonresident weights determine the transfer order at each step. The two slots alternate, starting with slot 0. For a split row, the transfer containing its final byte identifies the slot that delivered the row. This assignment was cross-checked against the slot number in the log. Each row access counts once, so recovery reads do not inflate the denominator.

| Variant | Input / output | Slot 0 | Slot 1 | First Up tile, latter half |
| --- | --- | ---: | ---: | ---: |
| G · Direct I/O 1 | 2 / 4 | 4 / 530,817 | 0 / 438,423 | 2 / 37,368 |
| G · Direct I/O 2 | 2 / 4 | 1 / 530,817 | 0 / 438,423 | 1 / 37,368 |
| H · Bytewise 1 | 2 / 4 | 4 / 530,817 | 0 / 438,423 | 4 / 37,368 |
| H · Packed 32-bit 1 | 2 / 4 | 52 / 530,817 | 0 / 438,423 | 52 / 37,368 |
| H · Packed 32-bit 2 | 2 / 4 | 8 / 530,817 | 0 / 438,423 | 8 / 37,368 |
| H · Bytewise 2 | 2 / 4 | 7 / 530,817 | 0 / 438,423 | 7 / 37,368 |
| Full OnePass | 64 / 2 | 0 / 176,939 | 0 / 149,117 | 0 / 12,456 |

*Table 9a. Each cell reports verification failures / rows delivered. The second half of the first Up tile covers rows starting at offsets from 256 KiB up to 512 KiB in slot 0. The first six runs identified this region. The last row uses the same region, fixed before an independent run.*

Across 18 decode steps, slots 0 and 1 delivered 3,184,902 and 2,630,538 rows, respectively. All 76 verification failures occurred in slot 0. Of these, 74 fell in the second half of the first Up tile, a region accounting for only 3.86% of delivered rows. The other two were in Down. None of the affected rows crossed a slot boundary.

For these requests, each layer required exactly 12 file reads. The third read always delivered the first Up tile. Matrix type, transfer order, and slot number were therefore correlated, making their effects difficult to separate. In two additional B6 requests with conventional buffered I/O, the two slots saw 15 and 12 failures, respectively.

With the region fixed in advance, the independent OnePass decode step in Table 14 delivered 326,056 rows, including 12,456 in that region. The step triggered no rereads and therefore supplied no new failures with which to test the earlier concentration.

## Memory policies for short requests

With just two input tokens, the original engine can also complete prefill in one batch. Every policy traverses the model the same number of times, so TTFT reflects primarily how weights are loaded and how much initialization costs. Table 10 uses the same A7, compact Q4 weights, and input IDs for three independent runs per policy. Each run generates three tokens.

B0 maps the weight file read-only. B1 reads synchronously into one slot. B2 adds a second slot and an asynchronous prefetch thread. B3 through B6 preload some weights before prefill, and TTFT includes that cost. B3 retains a file prefix, B4 distributes resident weights across layers, and B5 also reorders the weight file. B6 lets the growing KV history progressively occupy space previously used by weights.

| Memory policy | TTFT (s) | Decode (s/token) | Total (s) | Peak RSS (MiB) | Device reads (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 · mmap | 196.96 | 153.08 | 501.98 | 84.85 | 799.17 |
| B1 · Sync, one slot | 186.66 | 151.26 | 489.56 | **5.34** | 795.30 |
| B2 · Async, two slots | **155.29** | 111.79 | 379.01 | 5.75 | 794.90 |
| B3 · File prefix | 168.11 | 102.67 | 373.60 | 69.50 | 668.61 |
| B4 · Per-layer weights | 166.94 | **101.59** | **369.83** | 69.38 | 673.36 |
| B5 · Reordered file | 167.92 | 101.86 | 371.42 | 69.45 | **668.09** |
| B6 · Shared KV pool | 168.94 | 102.08 | 373.26 | 69.36 | 673.35 |

*Table 10. B0–B6 for two input and three output tokens. Decode time per process averages the two steps after the first output. Each column reports the median across three processes. Peak RSS includes resident mapped file pages.*

Replacing the synchronous single slot (B1) with asynchronous double buffering (B2) barely changed device reads, from 795.30 MiB to 794.90 MiB, yet reduced decode time from 151.26 s to 111.79 s per token. Prefetching overlaps the device transfer with computation on the current tile. B2 achieved the lowest TTFT in the table at 155.29 s, down 21.16% from 196.96 s for B0.

Preloading shifts work ahead of the first output. Per-layer residency (B4) added 11.65 s to TTFT relative to B2 but saved 10.20 s per subsequent step, giving the shortest total time for three outputs. Reordering the file (B5) further reduced device reads but took 1.59 s longer than B4. For this short request, the choice depends on the metric. B2 minimized TTFT, B4 minimized end-to-end latency, and B5 minimized device reads.

### Where row verification fails within a tile

The synchronous and asynchronous readers each accessed 4,104,576 matrix rows, triggering recovery on 250 and four accesses, respectively. Table 10a groups rows by the offset of their first byte within the tile and measures failure rates separately for prefill and decoding.

| Policy | Phase | Rows read | Failures | In head | Head / million | Rest / million |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B0 | Prefill | 1,368,192 | 39 | 0 | 0.00 | 29.59 |
| B0 | Decode | 2,736,384 | 90 | 8 | 80.04 | 31.10 |
| B1 | Prefill | 1,368,192 | 9 | 0 | 0.00 | 6.83 |
| B1 | Decode | 2,736,384 | 241 | 209 | 2,090.96 | 12.14 |
| B2 | Prefill | 1,368,192 | 0 | 0 | 0.00 | 0.00 |
| B2 | Decode | 2,736,384 | 4 | 3 | 30.01 | 0.38 |

*Table 10a. A forward pass accesses 456,064 rows. The head region is the first 16 KiB of a tile, selected after the initial observations. The last two columns report failures per million accesses within each region. Recovery reads do not count as new accesses.*

During synchronous decoding, the first 16 KiB of each tile accounted for only 99,954 accesses, or 3.65% of the total, yet contained 209 of the 241 failures. The asynchronous reader had just three failures in that region. The switch changed both the number of buffers and the thread schedule, so these runs cannot isolate the effect of either change on the failure count.

### Batch width, resident capacity, and generation length

The original engine can also write selected weights directly into resident storage on the first pass through the model, eliminating the separate preload phase. Table 11 examines when weights are loaded, the width of the input batch, the capacity available for resident weights, and the length of generation.

| Input / output | Policy | Runs | TTFT (s) | Decode (s/token) | Total (s) | Device reads (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 / 3 | B3 First-Fill | 3 | 155.36 | 101.26 | 358.02 | 668.58 |
| 2 / 3 | B3 chunked preload | 3 | 166.11 | 101.97 | 369.54 | 668.58 |
| 8 / 2 | B3 width 4 | 3 | 475.60 | 102.42 | 577.43 | 596.14 |
| 8 / 2 | B3 width 8 | 3 | 462.03 | 102.89 | 564.88 | 468.81 |
| 8 / 2 | B6 preload | 3 | 473.94 | 101.67 | 575.69 | 601.02 |
| 8 / 2 | B6 First-Fill | 3 | 464.52 | 102.55 | 567.45 | 600.92 |
| 16 / 2 | B4 fixed | 3 | 878.13 | 106.70 | 985.30 | 649.62 |
| 16 / 2 | B6 capped | 3 | 878.97 | 106.85 | 985.85 | 649.63 |
| 16 / 2 | B6 shared | 3 | 878.14 | 103.42 | 981.72 | 601.47 |
| 64 / 2 | B4 fixed | 3 | 3,683.11 | 116.17 | 3,799.35 | 1,556.55 |
| 64 / 2 | B6 shared | 3 | 3,640.28 | 112.13 | 3,752.49 | 1,371.69 |
| 2 / 16 | B2 two slots | 4 | 153.38 | 112.24 | 1,838.72 | 4,213.59 |
| 2 / 16 | B3 preload | 4 | 167.56 | 102.30 | 1,703.16 | 3,266.22 |
| 2 / 16 | B4 First-Fill | 4 | 156.94 | 102.60 | 1,696.90 | 3,270.73 |
| 2 / 16 | B6 First-Fill | 4 | 154.85 | 102.16 | 1,688.24 | 3,272.33 |

*Table 11. Column medians for 15 additional configurations across 49 board runs. At 16 and 64 inputs, fixed B4 reserves 40 MiB for weights and 24 MiB for KV. Capped B6 limits weights to 40 MiB. Shared B6 lets weights use space that KV has yet to occupy. Both 64-input configurations preload weights before prefill and are separate from A in Table 3.*

With prefix residency (B3), two inputs, and three outputs, chunked preload and first-pass placement both read about 668.58 MiB from the device. First-pass placement shortened TTFT from 166.11 s to 155.36 s. With eight inputs, increasing the width from 4 to 8 eliminated a pass over the layer weights and cut device reads from 596.14 MiB to 468.81 MiB. The first change affects when the engine loads weights. The second eliminates repeated reads.

At 16 inputs, device reads differed by less than 0.01 MiB between B6 and B4 when both could retain only 40 MiB of weights. Letting weights use unoccupied KV space brought reads down to 601.47 MiB. At 64 inputs, B6 read 184.86 MiB less than B4 and reduced total time from 3,799.35 s to 3,752.49 s. The extra capacity reduced rereads between batches, but prefill still made eight passes over the layer weights.

For two inputs and 16 outputs, asynchronous double buffering (B2) produced the first token earliest in all four rounds. By the third output, all three policies that retained weights had overtaken B2 in every round. Median latency for 16 outputs was 1,688.24 s for B6 with first-pass placement and 1,838.72 s for B2. As generation continued, reuse across steps offset the initial cost of retaining weights.

Tables 10 and 11 cover 70 complete requests. A total of 1,098 rows triggered 1,100 rereads, and two rows required recovery from the backup file. Every request passed output verification. The system’s out-of-memory kill counter did not increase.

## External comparison with FlexInfer

[FlexInfer](https://github.com/MarmotTech/FlexInfer/tree/20084147b094aaf4f948303162934c862fcfc605) manages weight residency at tensor granularity. OnePass divides each tensor into tiles of rows. In the Qwen2.5-0.5B Q4_0 file used by FlexInfer, the vocabulary matrix uses Q8_0. A single aligned copy occupies about 138 MiB, exceeding the physical memory of the A7. The FlexInfer reproduction therefore ran in an ARM64 Linux container on a Mac. Performance comparisons are confined to the three I/O strategies within that environment.

The container had two CPUs available. All configurations used one compute thread, and prefetching added one reader. A cgroup limited memory and disabled swap. Six rounds per memory setting covered every ordering of the three strategies. Each run started a fresh process and generated 16 tokens from two input tokens. The reported value is the median across six rounds of the mean decode time for the last 15 tokens. The analysis retains all 90 timings, even the slow first runs.

| Model | Memory limit (MiB) | mmap | Sync | Prefetch |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-360M Q4_0 | 192 | 154.65 | 64.26 | **40.25** |
| SmolLM2-360M Q4_0 | 512 | **31.52** | 62.85 | 42.27 |
| SmolLM2-135M F16 | 224 | 164.37 | **50.01** | 53.51 |
| SmolLM2-135M F16 | 512 | **16.06** | 51.10 | 53.56 |
| Qwen2.5-0.5B Q4_0 (adapted) | 512 | **40.00** | 60.61 | 43.56 |

*Table 12. FlexInfer decode time in ms/token. The first four rows use upstream code. The final row uses a Qwen compatibility patch. Before each run, the Linux guest had zero resident pages for the model file. The host disk cache was left intact. All strategies produced byte-identical output for each model.*

The SmolLM2-360M model file occupies 219.02 MiB. Under a 192 MiB limit, it cannot remain fully resident, and prefetching delivers about 3.84 times the decode throughput of `mmap`. Raising the limit to 512 MiB reduces median process block reads for `mmap` from 3,700.06 MiB to 219.02 MiB, equivalent to one pass over the model. Prefetching keeps the same residency plan and reads 2,608.83 MiB at either limit. With the higher limit, `mmap` takes 31.52 ms/token, faster than prefetching at 42.27 ms/token.

For SmolLM2-135M F16 under a 224 MiB limit, both explicit read strategies also outperformed `mmap`. Yet prefetching was slower than synchronous reads in all six rounds. Explicit residency can reduce the cost of repeatedly paging in file data. The additional benefit of a prefetch thread depends on how much I/O overlaps computation.

### Read paths and scope of the reproduction

For the low-memory 360M configuration, the upstream benchmark used synthetic inputs and its built-in warm-up, with three measurements per case. In the order `mmap`, synchronous reads, and prefetching, mean throughput for a 16-token prefill was 30.50, 35.98, and 35.19 tokens/s. For 16 generation steps the corresponding rates were 6.56, 15.88, and 21.54 tokens/s. The generation ranking agrees with Table 12, while synchronous reads led during prefill.

| Model | Sync calls | Prefetch calls | Sync MiB | Prefetch MiB | Lock request (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-360M | 599 | 607 | 576.18 | 585.09 | 109.38 |
| SmolLM2-135M | 543 | 551 | 671.44 | 682.83 | 130.28 |
| Qwen (adapted) | 531 | 541 | 693.83 | 703.21 | 355.79 |

*Table 12a. System call traces from nine separate short requests excluded from Table 12. The columns give pread calls and bytes read from the model file for synchronous reads and prefetching. Both requested the same amount of locked memory with mlock. None of the three mmap runs issued pread on the model file.*

Both streaming paths use direct I/O. The synchronous path issues `pread` from one thread. With prefetching, two threads issue it, including the main thread that initializes resident weights. The `mmap` path relies on demand paging, so `pread` counts cannot estimate its block reads.

The Qwen graph has 846 nodes, below the upstream threshold of 900 that triggers release, waiting for prefetch, and synchronous filling. The compatibility patch lowers all three thresholds to 800. The internal planner uses 0.652 GiB while the actual cgroup limit remains 512 MiB. The last row of Table 12 applies only to this configuration.

## End-to-end results on the same workload

### Batched prefill and single-pass interleaved prefill

Both comparisons use the same 64 input tokens on the same Nexys A7 and generate two tokens. Each run starts a separate process. Before each run, the kernel receives a hint to drop the relevant file pages. The system-wide page cache is left intact. Timing includes initialization, weight verification, rereads, recovery, and the decode step after the first token. It excludes log transfer and archival. Every implementation produced `13 1634` and matched the independent RV32 reference on both the top-five results and full-logit checksums at both steps.

![Matched A7 request with B6 first-fill as reference](en/endpoint.svg)

*Figure 14. B6 with first-pass weight placement is the reference. Each dark bar represents the B6 value for that metric. Green bars show the single-pass interleaved implementation E as a fraction of B6. The figure uses the first runs A₁ and E₁.*

| Metric | B6 First-Fill | E · Interleaved | Change |
| --- | ---: | ---: | ---: |
| TTFT (s) | 3,616.720 | 3,048.734 | −15.70% |
| End-to-end latency (s) | 3,728.137 | 3,161.312 | −15.20% |
| One decode step (s) | 111.342 | 112.501 | +1.04% |
| Logical matrix reads (MiB) | 1,371.714 | 467.474 | −65.92% |
| Device reads (MiB) | 1,371.537 | 475.068 | −65.36% |
| Peak RSS (MiB) | 70.01 | 71.00 | +1.41% |

*Table 13. B6 processes eight positions per batch. E processes all 64 in one batch with the interleaved four-way kernel. Each change is relative to B6 for the same request.*

Compared with B6 at eight positions per batch, single-pass interleaved prefill reduced logical matrix reads by 65.92% and shortened TTFT by about 568 s in the first run. The following decode step took 1.159 s longer, leaving a 15.20% reduction in end-to-end latency. For requests of this length, the implied throughput increased by 17.93% and requests per MiB of device reads increased by 188.70%.

In the repeat, single-pass interleaved prefill reduced end-to-end latency by 16.02% relative to B6 while the decode step took 0.921 s longer. In both comparisons the savings came from prefill, the only phase that uses the interleaved four-way kernel. The two B6 runs reread 9 and 18 rows, respectively. Neither needed the backup file.

### Memory-mapped B0 and the full OnePass engine

B0 processes four prompt positions per batch and maps weights read-only. The full OnePass engine reads whole rows during prefill and uses the interleaved dual-row, four-way kernel. Single-input projections use packed 32-bit dot products, and decoding uses direct I/O. L1 blocking and the 2 KiB paired layout served only as separate controls. Both engines use an 80 MiB explicit allocation budget and retain FP32 KV, row verification, and backup recovery.

B0 traverses the layer weights 16 times before the first token and once more for decoding. Including two vocabulary projections gives `17 × 201,277,440 + 2 × 76,575,744 = 3,574,867,968 B` of logical matrix accesses. OnePass reads all matrices once during prefill and reuses 65,524,032 B during decoding, for a total of 490,182,336 B. Both calculations agree with the application counters.

![Measured time and device reads by prefill batch and decode step](en/integrated.svg)

*Figure 15. Elapsed time and device reads for B0 and OnePass by phase. White lines separate prefill batches. The first segment includes initialization and timing overhead before the first token. Green covers the subsequent decode step and request teardown.*

| Metric | B0 · mmap | Full OnePass | Change vs. B0 |
| --- | ---: | ---: | ---: |
| TTFT (s) | 4,457.231 | 2,487.880 | −44.18% |
| End-to-end latency (s) | 4,622.685 | 2,573.161 | −44.34% |
| One decode step (s) | 165.381 | 85.201 | −48.48% |
| Logical matrix reads (MiB) | 3,409.260 | 467.474 | −86.29% |
| Device reads (MiB) | 3,313.779 | 474.928 | −85.67% |
| Peak RSS (MiB) | 104.32 | 71.13 | −31.82% |
| Throughput (requests/h) | 0.779 | 1.399 | +79.65% |
| Read efficiency (requests/GiB) | 0.309 | 2.156 | +597.74% |

*Table 14. One independent run per engine with 64 input and 2 output tokens. Changes are relative to B0. Throughput for requests of this length is 3,600 divided by request time in seconds. Read efficiency is 1,024 divided by device bytes read in MiB.*

End-to-end latency fell by **44.34%**, from 4,622.685 s for B0 to 2,573.161 s for OnePass. The period before the first token accounted for 96.09% of the time saved. The decode step took 48.48% less time. Relative to the two B6 runs in Table 3, the same OnePass run reduced total latency by 30.98% and 31.36%.

Estimated explicit allocations grew from 30.82 MiB to 73.47 MiB, yet peak RSS fell by 31.82%. Resident file-backed pages in B0 reached 97.89 MiB. OnePass held weights and KV in anonymous pages, with anonymous residency peaking at 71.00 MiB. The sampled maxima of individual components need not coincide with the process high-water mark.

During B0, the system recorded 1,200 additional major page faults and 779,253 file page refaults (`workingset_refault_file`). B0 reread 190 rows during prefill and six during decoding without using the backup file. Neither counter increased during OnePass, which required no rereads or fallback from direct I/O. These system-wide counters include activity from other processes.

OnePass read **85.67% fewer device bytes** than B0. For requests of this length, that translates to **6.98 times as many requests per GiB read**. The implied request rate rose by **79.65%**. These estimates use one request per engine. The runs do not measure sustained throughput or board power and cannot establish statistical significance.

On this single core, weight transfers, address translation, and matrix computation jointly determine inference latency. Combining prefill batches eliminates repeated weight traversals, but spreading activation loads across too many pages can erase the savings. During decoding, the reader can deliver the next tile on time and still delay computation on the current tile by occupying the core. OnePass pairs layer-wise traversal with group-interleaved activations, reuses the prefill workspace for vocabulary weights, and reduces reader CPU time with direct I/O during decoding. Together these changes reduce both device traffic and end-to-end latency.

<p class="note" role="note"><b>Note</b>Serial queries during some board runs may have affected file page residency and inference time. The available data cannot isolate the size of this effect.</p>
