#include "utils_1d.h"
#include <limits.h>
#include <float.h>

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
static double update_original(const double *restrict old, double *restrict next,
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


#ifndef HEAT_TILE_POINTS
#define HEAT_TILE_POINTS 1024
#endif
#ifndef HEAT_CACHE_MIN_POINTS
#define HEAT_CACHE_MIN_POINTS 4096
#endif
#ifndef HEAT_USE_AVERAGE
#define HEAT_USE_AVERAGE 1
#endif
#if HEAT_TILE_POINTS < 1 || HEAT_CACHE_MIN_POINTS < 1
#error "Cache tile size and threshold must be positive"
#endif


#if defined(__GNUC__) && !defined(HEAT_SCALAR_KERNEL)
typedef double heat_vec __attribute__((vector_size(16)));
typedef uint64_t heat_mask __attribute__((vector_size(16)));

static heat_vec heat_load(const double *p)
{
    heat_vec v;memcpy(&v,p,sizeof(v));return v;
}

static heat_vec heat_abs(heat_vec v)
{
    heat_mask bits,mask={UINT64_MAX>>1,UINT64_MAX>>1};
    memcpy(&bits,&v,sizeof(bits));bits&=mask;
    memcpy(&v,&bits,sizeof(v));return v;
}

/* Each neighboring vector is loaded once and carried to the next update.
 * A shuffle obtains the center values without a third overlapping load. */
static double update_mean(const double *restrict old,double *restrict next,
                          size_t begin,size_t end)
{
    enum{ACCUMS=4,STRIDE=2*ACCUMS};
    heat_vec sums[ACCUMS]={0};
    size_t j=begin;
    if(j+STRIDE<=end){
        heat_vec left=heat_load(old+j-1),left_half=0.5*left;
        for(;j+STRIDE<=end;j+=STRIDE){
            for(size_t lane=0;lane<ACCUMS;++lane){
                size_t k=j+2*lane;
                heat_vec right=heat_load(old+k+1);
#if defined(__clang__) || __GNUC__ >= 12
                heat_vec center=__builtin_shufflevector(left,right,1,2);
#else
                heat_vec center=heat_load(old+k);
#endif
                heat_vec right_half=0.5*right;
                heat_vec value=left_half+right_half;
                memcpy(next+k,&value,sizeof(value));
                sums[lane]+=heat_abs(value-center);
                left=right;left_half=right_half;
            }
        }
    }
    heat_vec total=sums[0]+sums[1]+sums[2]+sums[3];
    double parts[2];memcpy(parts,&total,sizeof(parts));
    double error=parts[0]+parts[1];
    for(;j<end;++j){
        next[j]=0.5*old[j-1]+0.5*old[j+1];
        error+=fabs(next[j]-old[j]);
    }
    return error;
}
#else
static double update_mean(const double *restrict old,double *restrict next,
                          size_t begin,size_t end)
{
    double sums[8]={0};size_t j=begin;
    for(;j+8<=end;j+=8)
        for(size_t lane=0;lane<8;++lane){
            size_t k=j+lane;next[k]=0.5*old[k-1]+0.5*old[k+1];
            sums[lane]+=fabs(next[k]-old[k]);
        }
    double error=0;
    for(;j<end;++j){next[j]=0.5*old[j-1]+0.5*old[j+1];error+=fabs(next[j]-old[j]);}
    for(size_t lane=0;lane<8;++lane)error+=sums[lane];
    return error;
}
#endif

/* Outline the point kernel to avoid register spills in the MPI/control loop. */
#if defined(__GNUC__)
__attribute__((noinline))
#endif
static double update_owned(const double *restrict old,double *restrict next,
                           size_t begin,size_t end,double coefficient,int mean)
{
    return mean?update_mean(old,next,begin,end):
                update_original(old,next,begin,end,coefficient);
}

static void update_halo(const double *restrict old,double *restrict next,
                        size_t begin,size_t end,double coefficient,int mean)
{
    if(mean){
        for(size_t j=begin;j<end;++j)next[j]=0.5*old[j-1]+0.5*old[j+1];
    }else{
        for(size_t j=begin;j<end;++j)
            next[j]=old[j]+coefficient*(old[j-1]-2.0*old[j]+old[j+1]);
    }
}

/* Advance a spatial interval through a complete communication batch. Each tile
 * includes a shrinking dependency cone; only its target interior adds error. */
static double advance_range(const double *restrict input,double *restrict output,
                            double *scratch0,double *scratch1,
                            size_t count,size_t width,size_t steps,
                            int physical_left,int physical_right,
                            size_t target_begin,size_t target_end,
                            double coefficient,double dx,int mean)
{
    double error=0;
    for(size_t first=target_begin;first<target_end;){
        size_t points=target_end-first<HEAT_TILE_POINTS?
                      target_end-first:HEAT_TILE_POINTS;
        size_t last=first+points,origin=first-steps;
        size_t lower=origin,upper=last+steps;
        int fixed_left=physical_left && lower<width;
        int fixed_right=physical_right && upper>width+count;
        if(fixed_left)lower=width-1;
        if(fixed_right)upper=width+count+1;
        double *old=scratch0,*next=scratch1;
        memcpy(old+lower-origin,input+lower,(upper-lower)*sizeof(*old));
        size_t left_index=fixed_left?width-1-origin:0;
        size_t right_index=fixed_right?width+count-origin:0;
        if(fixed_left)next[left_index]=old[left_index];
        if(fixed_right)next[right_index]=old[right_index];
        for(size_t s=0;s<steps;++s){
            size_t lo=s+1,hi=points+2*steps-s-1;
            if(fixed_left && lo<=left_index)lo=left_index+1;
            if(fixed_right && hi>right_index)hi=right_index;
            update_halo(old,next,lo,steps,coefficient,mean);
            error+=dx*update_owned(old,next,steps,steps+points,coefficient,mean);
            update_halo(old,next,steps+points,hi,coefficient,mean);
            double *tmp=old;old=next;next=tmp;
        }
        memcpy(output+first,old+steps,points*sizeof(*output));
        first=last;
    }
    return error;
}

/*
 * DECISION BOARD -- only choices retained in the code below.
 *
 * 1. Partition all interior points into balanced, contiguous rank intervals.
 *    Small problems retain the serial/minimum-granularity policy; launched
 *    empty ranks participate in setup and final collectives with zero counts.
 *    Every point and every one of the ITER time steps is computed.
 *
 * 2. The driver replicates the initial array. Copy each owned interval and its
 *    initial halo directly, without scatter or a first halo exchange. Keep the
 *    two physical endpoint values fixed in both main buffers and in both tile
 *    buffers. Only interior values are returned by the final MPI_Gatherv.
 *
 * 3. Exchange K=min(HEAT_HALO_STEPS,smallest partition,ITER) temperatures per
 *    neighboring side. A shrinking halo supplies K explicit updates. Only
 *    owned target points contribute |new-old|*dx to the cumulative error;
 *    redundant dependency computations never contribute to that sum.
 *
 * 4. Large partitions advance spatial tiles through the whole K-step batch.
 *    Two 64-byte-aligned scratch buffers retain the tile and shrinking halos.
 *    With defaults, 2*(1024+2*64)*8 = 18,432 bytes fit in a 32-KiB L1D, instead
 *    of streaming an approximately 783-KiB pair of local arrays per time step
 *    in the 200,000-point/four-rank case. HEAT_TILE_POINTS tunes this tradeoff.
 *    The immutable batch input supplies every tile; target outputs are disjoint.
 *
 * 5. In the cached path, post both receives and both sends before computing
 *    the K-point-inset interior, which reads no receive buffer and writes no
 *    send buffer. Wait for all four requests, then compute the two boundary
 *    strips. This is correct without asynchronous MPI progress; actual overlap
 *    depends on the MPI transport. Small partitions retain MPI_Sendrecv.
 *
 * 6. For coefficient=1/2 the same explicit scheme is the average of the two
 *    neighbors. Use this equivalent formula when 8*eps*ITER*max_abs(input)
 *    is at most 1e-10, a conservative absolute temperature-rounding budget.
 *    Otherwise use the original center+coefficient*Laplacian expression.
 *    HEAT_USE_AVERAGE=0 selects original expression ordering for every input.
 *    All paths use binary64; error is evaluated from every actual new-old.
 *
 * 7. The mean kernel carries neighboring 128-bit vectors and their
 *    half-scaled values between iterations. A lane shuffle obtains centers,
 *    removing overlapping center loads. Four vector error sums expose work
 *    independently of the addition latency. memcpy loads/stores avoid alignment
 *    and aliasing assumptions; clearing the sign bit implements binary64 fabs.
 *    The scalar tail covers every length. GCC/Clang vector extensions have a
 *    plain-C fallback, selectable with HEAT_SCALAR_KERNEL. No extra threads.
 *
 * 8. Outline the owned-point kernel to limit register pressure in MPI/control
 *    code. Do not copy full arrays after each step: swap tile pointers, then
 *    copy only the completed target tile. Swap main buffers once per batch.
 *    Cache scratch is allocated once per active rank and reused in every batch.
 *
 * 9. Setup uses one two-value MPI_Allreduce for allocation/argument failure
 *    agreement and the global input magnitude. Final output uses one error
 *    reduction and one variable-count gather. Rank 0 adds to its incoming *err.
 *    Grouped sums and FMA/equivalent-stencil rounding can differ from serial
 *    arithmetic; tests use a separately compiled strict sequential reference.
 *
 * 10. Reject null arguments, zero N, and counts exceeding INT_MAX. Guard main
 *     and scratch allocation arithmetic, agree on setup failures before any
 *     point-to-point communication, and free all allocations on every exit.
 *     Check MPI results while retaining its configured fatal-error policy.
 *
 * 11. student.mk enables -O3, FMA contraction and optional LTO. On x86 the
 *     default target follows the build CPU; HEAT_ARCH=znver1 explicitly tunes
 *     for the documented Sapienza DI EPYC 7301 node if that node is selected.
 *     No global fast-math, OpenMP runtime, additional library, timer alteration,
 *     extra process or protected-file modification is required.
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
    if (active == 1 && count < HEAT_CACHE_MIN_POINTS) width = 1;
    double *a = NULL, *b = NULL;
    double *scratch = NULL, *scratch0 = NULL, *scratch1 = NULL;
    int *counts = NULL, *displs = NULL;
    if (!bad && count) {
        if (width > SIZE_MAX / (2 * sizeof(double)) ||
            count > SIZE_MAX / sizeof(double) - 2 * width) bad = 1;
        else {
            a = malloc((count + 2 * width) * sizeof(*a));
            b = malloc((count + 2 * width) * sizeof(*b));
            bad = !a || !b;
        }
        if(!bad && count>=HEAT_CACHE_MIN_POINTS && width>1){
            size_t tile=HEAT_TILE_POINTS;
            size_t limit=(SIZE_MAX/sizeof(double)-21)/2;
            if(tile>limit || width>(limit-tile)/2)bad=1;
            else{
                size_t stride=(tile+2*width+7)&~(size_t)7;
                scratch=malloc((2*stride+7)*sizeof(*scratch));
                if(!scratch)bad=1;
                else{
                    scratch0=(double*)(((uintptr_t)scratch+63)&~(uintptr_t)63);
                    scratch1=scratch0+stride;
                }
            }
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
    double setup[2]={(double)bad,0.0},agreed[2];
    if(!bad){
        for(size_t j=0;j<count;++j){
            double v=fabs(heat_array[start+1+j]);
            if(!isfinite(v)){setup[1]=INFINITY;break;}
            if(v>setup[1])setup[1]=v;
        }
        if(rank==0){
            double l=fabs(heat_array[0]),h=fabs(heat_array[num_pts+1]);
            if(!isfinite(l)||!isfinite(h))setup[1]=INFINITY;
            else{if(l>setup[1])setup[1]=l;if(h>setup[1])setup[1]=h;}
        }
    }
    if (MPI_Allreduce(setup,agreed,2,MPI_DOUBLE,MPI_MAX,
                      MPI_COMM_WORLD) != MPI_SUCCESS || agreed[0]!=0.0) {
        free(a); free(b); free(scratch); free(counts);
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
        int mean=HEAT_USE_AVERAGE && coefficient==0.5 &&
                 isfinite(agreed[1]) &&
                 8.0*DBL_EPSILON*(double)ITER*agreed[1]<=1e-10;
        /* Owned indices are [width, width + count); halos lie on either side. */
        for (size_t t = 0; t < ITER;) {
            size_t steps = ITER - t < width ? ITER - t : width;
            if(scratch){
                MPI_Request req[4]={MPI_REQUEST_NULL,MPI_REQUEST_NULL,
                                    MPI_REQUEST_NULL,MPI_REQUEST_NULL};
                int exchange=t && active>1;
                if(exchange){
                    if(MPI_Irecv(a+width-steps,(int)steps,MPI_DOUBLE,left,1,
                                  MPI_COMM_WORLD,&req[0])!=MPI_SUCCESS ||
                       MPI_Irecv(a+width+count,(int)steps,MPI_DOUBLE,right,0,
                                  MPI_COMM_WORLD,&req[1])!=MPI_SUCCESS ||
                       MPI_Isend(a+width,(int)steps,MPI_DOUBLE,left,0,
                                  MPI_COMM_WORLD,&req[2])!=MPI_SUCCESS ||
                       MPI_Isend(a+width+count-steps,(int)steps,MPI_DOUBLE,
                                  right,1,MPI_COMM_WORLD,&req[3])!=MPI_SUCCESS){
                        MPI_Waitall(4,req,MPI_STATUSES_IGNORE);
                        status=-1;break;
                    }
                }
                int split=exchange && count>2*steps;
                if(split)
                    local_error+=advance_range(a,b,scratch0,scratch1,count,
                        width,steps,left==MPI_PROC_NULL,right==MPI_PROC_NULL,
                        width+steps,width+count-steps,coefficient,dx,mean);
                if(exchange && MPI_Waitall(4,req,MPI_STATUSES_IGNORE)!=MPI_SUCCESS){
                    status=-1;break;
                }
                if(split){
                    local_error+=advance_range(a,b,scratch0,scratch1,count,
                        width,steps,left==MPI_PROC_NULL,right==MPI_PROC_NULL,
                        width,width+steps,coefficient,dx,mean);
                    local_error+=advance_range(a,b,scratch0,scratch1,count,
                        width,steps,left==MPI_PROC_NULL,right==MPI_PROC_NULL,
                        width+count-steps,width+count,coefficient,dx,mean);
                }else{
                    local_error+=advance_range(a,b,scratch0,scratch1,count,
                        width,steps,left==MPI_PROC_NULL,right==MPI_PROC_NULL,
                        width,width+count,coefficient,dx,mean);
                }
                double *tmp=a;a=b;b=tmp;
                t+=steps;continue;
            }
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
                    update_halo(a, b, width - overlap, width, coefficient, mean);
                }
                local_error += dx * update_owned(a, b, width,
                                                 width + count, coefficient, mean);
                if (right != MPI_PROC_NULL) {
                    update_halo(a, b, width + count,
                                width + count + overlap, coefficient, mean);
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
    free(a); free(b); free(scratch); free(counts);
    return status;
}
