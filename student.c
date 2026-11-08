/* DECISION BOARD — only decisions used by this implementation.
 * Balanced contiguous ownership; at most one active rank per 512 points,
 * with inputs through 1024 points handled by rank 0.
 * The replicated input is the first working buffer and supplies the first halo.
 * One allocation holds the second buffer, aligned cache tiles and gather metadata.
 * Halo exchanges still cover 256 steps; cache chunks stay at 128 on M4 and 64
 * on Leonardo. Smaller partitions retain their previous communication schedule.
 * Both supported chunk sizes and ITER are even: the guarded averaging path
 * always fuses two steps, retaining both contributions to cumulative error.
 * For valid N, dx squared is normal, so dt/(dx*dx) is exactly one half.
 * Large/nonfinite inputs retain the original one-step stencil and binary64.
 * Odd reflection beyond each fixed endpoint keeps the fused stencil uniform.
 * Only final tile ownership contributes error; all overlap is redundant work.
 * Four SIMD accumulators and rolling ARM loads retain the fast inner loop.
 * Nonblocking receives precede sends; interior tiles overlap the exchange,
 * with an MPI progress check after every eight tiles until completion.
 * Rank 0 receives the final array and error. Setup failures are agreed globally.
 * student.mk contains only build settings, including CPU/cache tuning constants.
 */
#include "utils_1d.h"
#include <float.h>
#include <limits.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
enum { CACHE = HEAT_CACHE, TILE = HEAT_TILE, BYTES = HEAT_VECTOR_BYTES, BATCH = 256, LANES = BYTES / 8 };
typedef double Vec __attribute__((vector_size(BYTES)));
typedef uint64_t Bits __attribute__((vector_size(BYTES), aligned(1), may_alias));
static long min(long a, long b) { return a < b ? a : b; }
static long max(long a, long b) { return a > b ? a : b; }
static Vec load(const double *p) { return (Vec)*(const Bits *)p; }
static Vec absolute(Vec v) { return (Vec)((Bits)v & (~(Bits){0} >> 1)); }

static double point(const double *a, long j, int pair) {
    return pair ? 0.25 * a[j - 2] + 0.5 * a[j] + 0.25 * a[j + 2] : a[j] + 0.5 * (a[j - 1] - 2 * a[j] + a[j + 1]);
}

static double update_owned(const double *restrict a, double *restrict b, long lo, long hi, int pair) {
    Vec sums[4] = {0};
    long j = lo;
#if defined(__aarch64__)
    Vec center = load(a + j), scaled = 0.5 * center, left = 0.5 * load(a + j - 2) + scaled;
#endif
    for (; j + 4 * LANES <= hi; j += 4 * LANES) {
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            long i = j + k * LANES;
            Vec middle = load(a + i);
            Vec value = middle + 0.5 * (load(a + i - 1) - 2 * middle + load(a + i + 1));
            if (pair) {
#if defined(__aarch64__)
                Vec right = load(a + i + 2), half = 0.5 * right, next = scaled + half;
                Vec mean = __builtin_shufflevector(left, next, 1, 2);
                value = 0.5 * left + 0.5 * next;
                middle = center;
                center = right;
                scaled = half;
                left = next;
                sums[k] += absolute(mean - middle) + absolute(value - mean);
#else
                Vec neighbors = load(a + i - 1) + load(a + i + 1);
                value = 0.25 * (load(a + i - 2) + load(a + i + 2)) + 0.5 * middle;
                sums[k] += absolute(_mm512_fmsub_pd(neighbors, _mm512_set1_pd(0.5), middle)) + absolute(_mm512_fnmadd_pd(neighbors, _mm512_set1_pd(0.5), value));
#endif
            } else sums[k] += absolute(value - middle);
            memcpy(b + i, &value, sizeof(value));
        }
    }
    Vec sum = sums[0] + sums[1] + sums[2] + sums[3];
    double error = 0;
    for (int k = 0; k < LANES; ++k) error += sum[k];
    for (; j < hi; ++j) {
        b[j] = point(a, j, pair);
        double mean = pair ? 0.5 * a[j - 1] + 0.5 * a[j + 1] : b[j];
        error += fabs(mean - a[j]) + (pair ? fabs(b[j] - mean) : 0);
    }
    return error;
}

static double advance_tiles(double *input, double *output, double *scratch, double *scratch2, long lo, long hi, long count, int steps, int left, int right, int average, MPI_Request *pending, int *mpi_error) {
    double error = 0;
    for (long first = lo, tile = 0; first < hi; ++tile) {
        long width = min(TILE, hi - first), origin = first - steps;
        long lower = max(first - steps, left ? first - steps : -1) - origin;
        long upper = min(first + width + steps, right ? first + width + steps : count + 1) - origin;
        double *a = scratch, *b = scratch2;
        memcpy(a + lower, input + (origin + lower), (size_t)(upper - lower) * sizeof(double));
        b[lower] = a[lower];
        b[upper - 1] = a[upper - 1];
        long start = min(max(first, 0), first + width) - origin, stop = max(min(first + width, count), first) - origin;
        for (int time = 1 + average; time <= steps; time += 1 + average) {
            long begin = max(first - origin - steps + time, lower + !left);
            long end = min(first + width - origin + steps - time, upper - !right);
            if (average && !left && begin == lower + 1) a[lower - 1] = 2 * a[lower] - a[lower + 1];
            if (average && !right && end == upper - 1) a[upper] = 2 * a[upper - 1] - a[upper - 2];
            for (int j = begin; j < start; ++j) b[j] = point(a, j, average);
            error += update_owned(a, b, start, stop, average);
            for (int j = stop; j < end; ++j) b[j] = point(a, j, average);
            double *swap = a;
            a = b;
            b = swap;
        }
        memcpy(output + first, a + first - origin, (size_t)width * sizeof(double));
        first += width;
        if (pending && tile % 8 == 7) {
            int complete = 0;
            *mpi_error |= MPI_Testall(4, pending, &complete, MPI_STATUSES_IGNORE);
            if (complete) pending = NULL;
        }
    }
    return error;
}

int heat_eqn_solver_1d(double *input, double *err, size_t n) {
    int rank, ranks, status = -1, mpi_error = 0;
    if (MPI_Comm_rank(MPI_COMM_WORLD, &rank) || MPI_Comm_size(MPI_COMM_WORLD, &ranks)) return -1;
    long active = n <= 1024 ? 1 : min(ranks, max(1, n / 512)), base = n > INT_MAX ? 0 : n / active, extra = n % active;
    long count = rank < active ? base + (rank < extra) : 0, offset = rank < active ? rank * base + min(rank, extra) : 0;
    int left = rank > 0, right = rank + 1 < active, batch = min(BATCH, base);
    if (active == 1 || base < 2048) batch = min(batch, CACHE);
    if (active == 1 && count < 2048) batch = ITER;
    long depth = batch == ITER ? ITER : CACHE, length = count + 2 * BATCH + 8, stride = TILE + 2 * depth + 8;
    int bad = !input || !err || !n || n > INT_MAX;
    double *memory = bad ? NULL : malloc(((size_t)length + 2 * stride + ranks + 16) * sizeof(double));
    double setup[2] = {bad || !memory, 0}, agreed[2];
    for (long j = offset; memory && j < offset + count + 2; ++j)
        setup[1] = fmax(setup[1], isfinite(input[j]) ? fabs(input[j]) : INFINITY);
    if (MPI_Allreduce(setup, agreed, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD) != MPI_SUCCESS || agreed[0]) goto cleanup;
    double *current = input + offset + 1, *next = memory + BATCH, *scratch = (double *)(((uintptr_t)(memory + length) + 63) & ~(uintptr_t)63);
    double *scratch2 = scratch + stride, dx = 1.0 / (n + 1), error = rank == 0 ? *err : 0;
    int *counts = (int *)(scratch2 + stride), *offsets = counts + ranks;
    int average = isfinite(agreed[1]) && 8 * DBL_EPSILON * ITER * agreed[1] <= 1e-10;
    next[-1] = current[-1];
    next[count] = current[count];
    for (int time = 0; count && time < ITER;) {
        int steps = min(batch - time % batch, ITER - time), chunk = min(depth, steps), remaining = steps - chunk;
        MPI_Request pending[4] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL};
        int waiting = time && time % batch == 0 && active > 1, overlap = waiting && count >= 2048 && count > 2 * chunk;
        for (int k = 0; waiting && k < 4; ++k) {
            int side = k % 2, peer = side ? (right ? rank + 1 : MPI_PROC_NULL) : (left ? rank - 1 : MPI_PROC_NULL);
            if (k < 2) mpi_error |= MPI_Irecv(current + (side ? count : (left ? -steps : 0)), steps, MPI_DOUBLE, peer, 1 - side, MPI_COMM_WORLD, pending + k);
            else mpi_error |= MPI_Isend(current + (side ? count - steps : 0), steps, MPI_DOUBLE, peer, side, MPI_COMM_WORLD, pending + k);
        }
        long lo = -(left ? remaining : 0), hi = count + (right ? remaining : 0);
        long cuts[6] = {chunk, count - chunk, lo, chunk, overlap ? count - chunk : lo, hi};
        if (waiting && !overlap) mpi_error |= MPI_Waitall(4, pending, MPI_STATUSES_IGNORE);
        for (int part = overlap ? 0 : 2; part < 3; ++part) {
            error += dx * advance_tiles(current, next, scratch, scratch2, cuts[2 * part], cuts[2 * part + 1], count, chunk, left, right, average, overlap && part == 0 ? pending : NULL, &mpi_error);
            if (overlap && part == 0) mpi_error |= MPI_Waitall(4, pending, MPI_STATUSES_IGNORE);
        }
        double *swap = current;
        current = next;
        next = swap; 
        time += chunk;
    }
    for (int p = 0; p < ranks; ++p) counts[p] = p < active ? base + (p < extra) : 0;
    for (int p = 0; p < ranks; ++p) offsets[p] = p < active ? 1 + p * base + min(p, extra) : 0;
    status = mpi_error | MPI_Reduce(&error, err, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    status |= MPI_Gatherv(rank == 0 && current == input + 1 ? MPI_IN_PLACE : current, count, MPI_DOUBLE, input, counts, offsets, MPI_DOUBLE, 0, MPI_COMM_WORLD);
cleanup:
    free(memory);
    return status == MPI_SUCCESS ? 0 : -1;
}
