#include "utils_1d.h"
#include <limits.h>

#ifndef HEAT_MIN_POINTS_PER_RANK
#define HEAT_MIN_POINTS_PER_RANK 512
#endif
#if HEAT_MIN_POINTS_PER_RANK < 1
#error "HEAT_MIN_POINTS_PER_RANK must be positive"
#endif

#ifndef HEAT_SERIAL_POINTS
#define HEAT_SERIAL_POINTS 1024
#endif
#if HEAT_SERIAL_POINTS < 0
#error "HEAT_SERIAL_POINTS must be nonnegative"
#endif

/* A batch may use no more halo points than the smallest owned block. */
#ifndef HEAT_HALO_STEPS
#define HEAT_HALO_STEPS 64
#endif
#if HEAT_HALO_STEPS < 1
#error "HEAT_HALO_STEPS must be positive"
#endif

/* Independent lanes allow ordinary portable C to expose SIMD arithmetic. */
static double update_owned(const double *restrict old, double *restrict next,
                           size_t begin, size_t end, double coefficient)
{
    enum { ERROR_LANES = 16 };
    double sums[ERROR_LANES] = {0};
    size_t j = begin;
    for (; j + ERROR_LANES <= end; j += ERROR_LANES) {
        for (size_t lane = 0; lane < ERROR_LANES; ++lane) {
            size_t k = j + lane;
            next[k] = old[k] + coefficient * (old[k-1] - 2.0*old[k] + old[k+1]);
            sums[lane] += fabs(next[k] - old[k]);
        }
    }
    for (; j < end; ++j) {
        next[j] = old[j] + coefficient * (old[j-1] - 2.0*old[j] + old[j+1]);
        sums[0] += fabs(next[j] - old[j]);
    }
    double error = 0;
    for (size_t lane = 0; lane < ERROR_LANES; ++lane) error += sums[lane];
    return error;
}

/*
 * DECISION BOARD -- only decisions retained in this implementation.
 *
 * 1. Work granularity: use one active rank up to HEAT_SERIAL_POINTS (1024)
 *    and otherwise at most num_pts/HEAT_MIN_POINTS_PER_RANK (512) ranks.
 *    Clamp this budget to the launched rank count and at least one rank.
 *    This avoids exchanging tiny partitions thousands of times when the whole
 *    input is inexpensive to compute locally. Larger domains use the available
 *    ranks. Both thresholds are compile-time tuning parameters, not shortcuts:
 *    every point and all ITER steps are still computed. Setting thresholds to
 *    0 and 1 respectively restores one partition per available point/rank.
 *
 * 2. Ownership/locality: split the interior into contiguous blocks differing
 *    by at most one point. Stream each block in spatial order with a fused
 *    temperature/error pass. Empty ranks join setup and final collectives with
 *    zero contributions, without accessing a stencil or allocating buffers.
 *
 * 3. Initialization: every rank already has the full input. Copy only the owned
 *    block and its first halos, avoiding an initial scatter and halo exchange.
 *    Thereafter use two local buffers, swapping pointers instead of copying
 *    every time step. Additional storage is O(num_pts/active + 2*K) per active
 *    rank; only rank 0 allocates O(ranks) gather metadata. The protected driver
 *    retains its original full arrays. No extra scratch arrays are necessary.
 *
 * 4. Time blocking: exchange K temperatures per side, then perform K ordinary
 *    explicit steps on a shrinking valid halo. One layer is consumed per step,
 *    so the entire owned interval remains valid for the full batch. Recomputed
 *    halo points supply dependencies only and NEVER contribute to the error.
 *    The final batch uses its actual remaining length, including odd lengths.
 *
 * 5. Halo size: K=min(HEAT_HALO_STEPS, smallest owned block, ITER), with default
 *    HEAT_HALO_STEPS=64. All dependencies therefore come from adjacent ranks.
 *    A single active rank uses one boundary value per side and sends no halos.
 *    CPPFLAGS can tune the width for other machines without editing this code.
 *
 * 6. Communication: two directional MPI_Sendrecv calls refresh the opposite
 *    halos at a batch boundary. Distinct tags separate directions; MPI_PROC_NULL
 *    handles the physical ends. No collectives occur inside the time loop and
 *    no asynchronous MPI progress is assumed. One final reduction sums errors;
 *    one MPI_Gatherv reconstructs the interior in rank 0's original array.
 *
 * 7. Numerical method: preserve center + coefficient*(left-2*center+right),
 *    computing coefficient=dt/(dx*dx) once. Keep both physical input endpoints
 *    fixed in BOTH buffers, matching the starter (its zero auxiliary endpoints
 *    are never copied back). No algebraic stencil substitution or early exit.
 *
 * 8. Kernel: restrict-qualified nonoverlapping buffers and 16 independent error
 *    sums expose SIMD arithmetic without a long single-accumulator dependency.
 *    The scalar remainder handles every partition length. Sum only owned
 *    |new-old|, multiply by dx per step, then add the final reduced error to
 *    rank 0's incoming *err. Grouped addition and permitted FMA contraction can
 *    alter rounding; validation compares against a separately compiled strict
 *    reference. No global fast-math assumptions are needed.
 *
 * 9. Failures: reject null arguments, zero points, and counts exceeding INT_MAX
 *    for portable int-count MPI_Gatherv. Check allocation arithmetic/results;
 *    MPI_Allreduce agrees on setup failures before any halo communication.
 *    Free buffers and root metadata on every return path and check MPI status.
 *    The existing MPI runtime fatal-error policy remains in effect.
 *
 * 10. Build: -O3, -ffp-contract=fast and link-time optimization (-flto) let the
 *     compiler inline/schedule across translation units and use supported FMA.
 *     HEAT_LTO=0 disables LTO if required by a toolchain. No native-CPU flags,
 *     additional libraries, OpenMP runtime, extra threads or architecture-
 *     specific vector intrinsics are required by the default build.
 */

/* Solve all ITER explicit steps; final temperatures and cumulative error are
 * returned on rank 0. MPI initialization/finalization belong to the driver. */
int heat_eqn_solver_1d(double *heat_array, double *err, size_t num_pts)
{
    int rank, ranks;
    if (MPI_Comm_rank(MPI_COMM_WORLD, &rank) != MPI_SUCCESS ||
        MPI_Comm_size(MPI_COMM_WORLD, &ranks) != MPI_SUCCESS)
        return -1;

    int bad = !heat_array || !err || num_pts == 0 || num_pts > INT_MAX;
    size_t useful = num_pts <= HEAT_SERIAL_POINTS ? 1 :
                    num_pts / HEAT_MIN_POINTS_PER_RANK;
    if (useful == 0) useful = 1;
    size_t active = useful < (size_t)ranks ? useful : (size_t)ranks;
    size_t base = active ? num_pts / active : 0;
    size_t extra = active ? num_pts % active : 0;
    size_t r = (size_t)rank;
    size_t count = r < active ? base + (r < extra) : 0;
    size_t start = r < active ? r * base + (r < extra ? r : extra) : 0;
    size_t width = base < HEAT_HALO_STEPS ? base : HEAT_HALO_STEPS;
    if (width > ITER) width = ITER;
    if (active == 1) width = 1;
    double *a = NULL, *b = NULL;
    int *counts = NULL, *displs = NULL;
    if (!bad && count) {
        if (width > SIZE_MAX / (2 * sizeof(double)) ||
            count > SIZE_MAX / sizeof(double) - 2 * width) bad = 1;
        else {
            a = malloc((count + 2 * width) * sizeof(*a));
            b = malloc((count + 2 * width) * sizeof(*b));
            bad = !a || !b;
        }
    }
    if (!bad && rank == 0) {
        if ((size_t)ranks > SIZE_MAX / (2 * sizeof(int))) bad = 1;
        else {
            counts = malloc(2 * (size_t)ranks * sizeof(*counts));
            bad = !counts;
            if (counts) displs = counts + ranks;
        }
    }
    int any_bad;
    if (MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD) != MPI_SUCCESS || any_bad) {
        free(a); free(b); free(counts);
        return -1;
    }
    if (rank == 0) {
        for (int p = 0; p < ranks; ++p) {
            size_t pr = (size_t)p;
            counts[p] = pr < active ? (int)(base + (pr < extra)) : 0;
            displs[p] = pr < active ? (int)(1 + pr * base +
                                           (pr < extra ? pr : extra)) : 0;
        }
    }
    double local_error = 0.0;
    int status = 0;
    if (count) {
        memcpy(a + width, heat_array + start + 1, count * sizeof(*a));
        int left = rank ? rank - 1 : MPI_PROC_NULL;
        int right = r + 1 < active ? rank + 1 : MPI_PROC_NULL;
        if (left != MPI_PROC_NULL)
            memcpy(a, heat_array + start + 1 - width, width * sizeof(*a));
        else a[width - 1] = b[width - 1] = heat_array[0];
        if (right != MPI_PROC_NULL)
            memcpy(a + width + count, heat_array + start + count + 1,
                   width * sizeof(*a));
        else a[width + count] = b[width + count] = heat_array[num_pts + 1];
        double dx = 1.0 / (num_pts + 1);
        double dt = 0.5 * dx * dx;
        double coefficient = dt / (dx * dx);
        /* Owned indices are [width, width + count); halos lie on either side. */
        for (size_t t = 0; t < ITER;) {
            size_t steps = ITER - t < width ? ITER - t : width;
            if (t && active > 1) {
                if (MPI_Sendrecv(a + width, (int)steps, MPI_DOUBLE, left, 0,
                                 a + width + count, (int)steps, MPI_DOUBLE,
                                 right, 0, MPI_COMM_WORLD,
                                 MPI_STATUS_IGNORE) != MPI_SUCCESS ||
                    MPI_Sendrecv(a + width + count - steps, (int)steps,
                                 MPI_DOUBLE, right, 1, a + width - steps,
                                 (int)steps, MPI_DOUBLE, left, 1,
                                 MPI_COMM_WORLD, MPI_STATUS_IGNORE) != MPI_SUCCESS) {
                    status = -1; break;
                }
            }
            for (size_t s = 0; s < steps; ++s) {
                /* A one-point stencil consumes one halo layer per step. */
                size_t overlap = steps - s - 1;
                if (left != MPI_PROC_NULL) {
                    for (size_t j = width - overlap; j < width; ++j)
                        b[j] = a[j] + coefficient *
                            (a[j-1] - 2.0*a[j] + a[j+1]);
                }
                local_error += dx * update_owned(a, b, width,
                                                 width + count, coefficient);
                if (right != MPI_PROC_NULL) {
                    for (size_t j = width + count;
                         j < width + count + overlap; ++j)
                        b[j] = a[j] + coefficient *
                            (a[j-1] - 2.0*a[j] + a[j+1]);
                }
                double *tmp = a; a = b; b = tmp;
            }
            t += steps;
        }
    }
    if (status == 0) {
        double total_error;
        if (MPI_Reduce(&local_error, &total_error, 1, MPI_DOUBLE, MPI_SUM, 0,
                       MPI_COMM_WORLD) != MPI_SUCCESS ||
            MPI_Gatherv(a ? a + width : NULL, (int)count, MPI_DOUBLE, heat_array,
                        counts, displs, MPI_DOUBLE, 0,
                        MPI_COMM_WORLD) != MPI_SUCCESS)
            status = -1;
        else if (rank == 0) *err += total_error;
    }
    free(a); free(b); free(counts);
    return status;
}
