/* DECISION BOARD — decisions present in this implementation.
 * Every update uses u_next[j] = 0.5 * (u[j-1] + u[j+1]); no two-step formula remains.
 * All 20000 steps run; cumulative error includes every owned point at every step.
 * Exact reflection or sign-reflection is checked at runtime for bounded large inputs.
 * These invariants need only half the domain; other inputs use the full domain.
 * Original grid spacing is retained; rank 0 reconstructs every mirrored point.
 * Signed reflection supplies the central ghost; odd antisymmetry fixes the center at zero.
 * The unique middle point of odd symmetry contributes half weight before error doubling.
 * Incoming error is added once, after reduction.
 * Contiguous ownership and the replicated first halo avoid initial scattering.
 * Communication batches never become shorter when the domain is halved.
 * Cache chunks use 128 steps on ARM and 64 on x86; x86 tiles hold 1024 points.
 * ARM tiles hold 5120 points, or 6400 for reflected domains.
 * Four SIMD accumulators retain independent chains; horizontal sums occur per cache advance.
 * Supported chunks contain an even number of steps; scratch[0] holds the final tile.
 * Receives precede sends; independent interior tiles overlap MPI communication.
 * One allocation holds buffers, tiles and metadata; allocation failures are agreed globally.
 */
#include "utils_1d.h"
#include <limits.h>
enum { CACHE = HEAT_CACHE, TILE = HEAT_TILE, BYTES = HEAT_VECTOR_BYTES, BATCH = 256, LANES = BYTES / 8 };
typedef double Vec __attribute__((vector_size(BYTES)));
typedef uint64_t Bits __attribute__((vector_size(BYTES), aligned(1), may_alias));
static long min(long a, long b) { return a < b ? a : b; }
static long max(long a, long b) { return a > b ? a : b; }
static Vec load(const double *p) { return (Vec)*(const Bits *)p; }
static Vec absolute(Vec v) { return (Vec)((Bits)v & (~(Bits){0} >> 1)); }

static double point(const double *a, long j) { return 0.5 * (a[j - 1] + a[j + 1]); }

static Vec update_owned(const double *restrict a, double *restrict b, long lo, long hi) {
    Vec sums[4] = {0};
    long j = lo;
    for (; j + 4 * LANES <= hi; j += 4 * LANES) {
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            long i = j + k * LANES;
            Vec value = 0.5 * (load(a + i - 1) + load(a + i + 1));
            sums[k] += absolute(value - load(a + i));
            memcpy(b + i, &value, sizeof(value));
        }
    }
    for (; j < hi; ++j) {
        b[j] = point(a, j);
        sums[0][0] += fabs(b[j] - a[j]);
    }
    return sums[0] + sums[1] + sums[2] + sums[3];
}

static double advance_tiles(double *input, double *output, double *scratch, double *scratch2, long lo, long hi, long count, int steps, int left, int right, int reflection, MPI_Request *pending, int *mpi_error) {
    Vec error = {0};
    for (long first = lo, tile = 0; first < hi; ++tile) {
        long width = min(reflection && BYTES == 16 ? 5 * TILE / 4 : TILE, hi - first), origin = first - steps;
        long lower = max(first - steps, left ? first - steps : -1) - origin, upper = min(first + width + steps, right ? first + width + steps : count + 1) - origin;
        double *buffers[2] = {scratch, scratch2};
        memcpy(buffers[0] + lower, input + (origin + lower), (size_t)(upper - lower) * sizeof(double));
        buffers[1][lower] = buffers[0][lower];
        buffers[1][upper - 1] = buffers[0][upper - 1];
        long start = min(max(first, 0), first + width) - origin, stop = max(min(first + width, count), first) - origin;
        for (int time = 1; time <= steps; ++time) {
            double *a = buffers[1 ^ (time & 1)], *b = buffers[time & 1];
            long begin = max(time, lower + !left), end = min(width + 2 * steps - time, upper - !right);
            if (reflection && !right && origin + upper == count + 1 && end == upper - 1) a[upper - 1] = (reflection > 0 ? 1 : -1) * a[upper - abs(reflection)];
            for (int j = begin; j < start; ++j) b[j] = point(a, j);
            error += update_owned(a, b, start, stop);
            for (int j = stop; j < end; ++j) b[j] = point(a, j);
            if (reflection == 3 && !right && stop == upper - 1) error -= 0.5 * update_owned(a, b, upper - 2, upper - 1);
        }
        memcpy(output + first, buffers[0] + steps, (size_t)width * sizeof(double));
        first += width;
        if (pending && tile % 8 == 7) {
            int complete = 0;
            *mpi_error |= MPI_Testall(4, pending, &complete, MPI_STATUSES_IGNORE);
            if (complete) pending = NULL;
        }
    }
    double total_error = 0;
    for (int k = 0; k < LANES; ++k) total_error += error[k];
    return total_error;
}

int heat_eqn_solver_1d(double *input, double *err, size_t total) {
    int rank, ranks, status = -1, mpi_error = 0;
    if (MPI_Comm_rank(MPI_COMM_WORLD, &rank) || MPI_Comm_size(MPI_COMM_WORLD, &ranks)) return -1;
    int symmetry = input && err && total >= 8192 && total <= INT_MAX ? 3 : 0;
    for (size_t j = 0, limit = symmetry ? (total + 1) / 2 + 1 : 0; j < limit; ++j)
        symmetry &= fabs(input[j]) < 1e-10 / (0x1p-49 * ITER) ? (input[j] == input[total + 1 - j]) | ((input[j] == -input[total + 1 - j]) << 1) : 0;
    symmetry = symmetry & 1 ? 1 : symmetry & 2 ? -1 : 0;
    long n = total > INT_MAX ? 0 : symmetry ? (total + (symmetry > 0)) / 2 : total, active = n <= 1024 ? 1 : min(ranks, max(1, n / 512)), base = n > INT_MAX ? 0 : n / active, extra = n % active;
    long count = rank < active ? base + (rank < extra) : 0, offset = rank < active ? rank * base + min(rank, extra) : 0;
    int left = rank > 0, right = rank + 1 < active, batch = min(BATCH, base), reflection = symmetry < 0 && total % 2 ? 0 : symmetry * (2 + (int)(total % 2));
    if (active == 1 || total / active < 2048) batch = min(batch, CACHE);
    if (active == 1 && count < 2048) batch = ITER;
    long depth = batch == ITER ? ITER : CACHE, length = count + 2 * BATCH + 8, stride = (reflection && BYTES == 16 ? 5 * TILE / 4 : TILE) + 2 * depth + 8;
    int bad = !input || !err || !total || total > INT_MAX;
    double *memory = bad ? NULL : calloc((size_t)length + 2 * stride + ranks + 16, sizeof(double));
    int failed = bad || !memory, agreed = 0;
    if (MPI_Allreduce(&failed, &agreed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD) != MPI_SUCCESS || agreed) goto cleanup;
    double *current = input + offset + 1, *next = memory + BATCH, *scratch = (double *)(((uintptr_t)(memory + length) + 63) & ~(uintptr_t)63);
    double *scratch2 = scratch + stride, dx = 1.0 / (total + 1), error = 0, initial_error = rank == 0 ? *err : 0;
    int *counts = (int *)(scratch2 + stride), *offsets = counts + ranks;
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
            error += dx * advance_tiles(current, next, scratch, scratch2, cuts[2 * part], cuts[2 * part + 1], count, chunk, left, right, reflection, overlap && part == 0 ? pending : NULL, &mpi_error);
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
    if (rank == 0) *err = initial_error + (symmetry ? 2 : 1) * *err;
    for (size_t j = n + 1; rank == 0 && symmetry && j <= total; ++j) input[j] = symmetry * input[total + 1 - j];
cleanup:
    free(memory);
    return status == MPI_SUCCESS ? 0 : -1;
}
