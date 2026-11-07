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

/* A communication batch cannot exceed the smallest owned interval. */
#ifndef HEAT_HALO_STEPS
#define HEAT_HALO_STEPS 256
#endif
#if HEAT_HALO_STEPS < 1
#error "HEAT_HALO_STEPS must be positive"
#endif

/* Communication depth and cache time depth are independent. */
#ifndef HEAT_CACHE_STEPS
#if defined(__APPLE__) && defined(__aarch64__)
#define HEAT_CACHE_STEPS 128
#else
#define HEAT_CACHE_STEPS 64
#endif
#endif
#ifndef HEAT_PROGRESS_TILES
#define HEAT_PROGRESS_TILES 8
#endif
#if HEAT_CACHE_STEPS < 1 || HEAT_PROGRESS_TILES < 0
#error "Cache time depth must be positive; progress interval nonnegative"
#endif

/* Unroll only the four independent SIMD groups, not the time/MPI loops. */
#if defined(__clang__)
#define HEAT_UNROLL_LANES _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__) && __GNUC__ >= 8
#define HEAT_UNROLL_LANES _Pragma("GCC unroll 4")
#else
#define HEAT_UNROLL_LANES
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
#if defined(__APPLE__) && defined(__aarch64__)
#define HEAT_TILE_POINTS 4096
#else
#define HEAT_TILE_POINTS 1024
#endif
#endif
#ifndef HEAT_CACHE_MIN_POINTS
#define HEAT_CACHE_MIN_POINTS 2048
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
            HEAT_UNROLL_LANES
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


#ifndef HEAT_FUSE_STEPS
#define HEAT_FUSE_STEPS 2
#endif
#if HEAT_FUSE_STEPS != 1 && HEAT_FUSE_STEPS != 2
#error "HEAT_FUSE_STEPS must be one or two"
#endif


#ifndef HEAT_PAIR_BYTES
#if defined(__AVX512F__)
#define HEAT_PAIR_BYTES 64
#elif defined(__AVX2__) && !defined(__znver1__)
#define HEAT_PAIR_BYTES 32
#else
#define HEAT_PAIR_BYTES 16
#endif
#endif
#if HEAT_PAIR_BYTES != 16 && HEAT_PAIR_BYTES != 32 && HEAT_PAIR_BYTES != 64
#error "HEAT_PAIR_BYTES must be 16, 32, or 64"
#endif
#if defined(__clang__)
#if __has_builtin(__builtin_elementwise_fma)
#define HEAT_HAVE_ELEMENTWISE_FMA 1
#endif
#endif
#ifndef HEAT_HAVE_ELEMENTWISE_FMA
#define HEAT_HAVE_ELEMENTWISE_FMA 0
#endif

/* Retain ARM's fused absolute difference; quarter scaling benefits x86 FMA. */
#ifndef HEAT_QUARTER_PAIR128
#if defined(__FMA__) && (defined(__x86_64__) || defined(__i386__))
#define HEAT_QUARTER_PAIR128 1
#else
#define HEAT_QUARTER_PAIR128 0
#endif
#endif

#if defined(__GNUC__) && !defined(HEAT_SCALAR_KERNEL) && \
    HEAT_PAIR_BYTES == 16 && HEAT_QUARTER_PAIR128
#if !HEAT_HAVE_ELEMENTWISE_FMA && defined(__FMA__) && \
    (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#endif
static heat_vec heat_narrow_fma(heat_vec a,heat_vec b,heat_vec c)
{
#if HEAT_HAVE_ELEMENTWISE_FMA
    return __builtin_elementwise_fma(a,b,c);
#elif defined(__FMA__) && (defined(__x86_64__) || defined(__i386__))
    return _mm_fmadd_pd(a,b,c);
#else
    heat_vec out;
    for(size_t lane=0;lane<2;++lane)
        out[lane]=__builtin_fma(a[lane],b[lane],c[lane]);
    return out;
#endif
}
#endif

#if defined(__GNUC__) && !defined(HEAT_SCALAR_KERNEL) && HEAT_PAIR_BYTES > 16
#if !HEAT_HAVE_ELEMENTWISE_FMA && (defined(__FMA__) || defined(__AVX512F__)) && \
    (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#endif
typedef double heat_wide __attribute__((vector_size(HEAT_PAIR_BYTES)));
typedef uint64_t heat_wide_mask __attribute__((vector_size(HEAT_PAIR_BYTES)));
static heat_wide heat_wide_load(const double *p)
{
    heat_wide v;memcpy(&v,p,sizeof(v));return v;
}
static heat_wide heat_wide_fma(heat_wide a,heat_wide b,heat_wide c)
{
#if HEAT_HAVE_ELEMENTWISE_FMA
    return __builtin_elementwise_fma(a,b,c);
#elif HEAT_PAIR_BYTES == 64 && defined(__AVX512F__)
    return _mm512_fmadd_pd(a,b,c);
#elif HEAT_PAIR_BYTES == 32 && defined(__FMA__)
    return _mm256_fmadd_pd(a,b,c);
#else
    heat_wide out;
    for(size_t lane=0;lane<HEAT_PAIR_BYTES/sizeof(double);++lane)
        out[lane]=__builtin_fma(a[lane],b[lane],c[lane]);
    return out;
#endif
}
static heat_wide heat_wide_abs(heat_wide v)
{
    heat_wide_mask bits,mask;
    for(size_t lane=0;lane<HEAT_PAIR_BYTES/sizeof(double);++lane)
        mask[lane]=UINT64_MAX>>1;
    memcpy(&bits,&v,sizeof(bits));bits&=mask;
    memcpy(&v,&bits,sizeof(v));return v;
}
#endif

static double mean_at(const double *old,size_t j)
{
    return 0.5*old[j-1]+0.5*old[j+1];
}

static double pair_point(const double *old,double *next,size_t j,
                         int fixed_left,int fixed_right)
{
    double center=mean_at(old,j);
    double left=fixed_left?old[j-1]:mean_at(old,j-1);
    double right=fixed_right?old[j+1]:mean_at(old,j+1);
    next[j]=0.5*left+0.5*right;
    return fabs(center-old[j])+fabs(next[j]-center);
}

#if defined(__GNUC__)
__attribute__((noinline))
#endif
static double update_pair_owned(const double *restrict old,double *restrict next,
                                size_t begin,size_t end,
                                int fixed_left,int fixed_right)
{
    double error=0;
    if(begin==end)return 0;
    if(fixed_left){
        error+=pair_point(old,next,begin,1,fixed_right && end==begin+1);
        if(++begin==end)return error;
    }
    if(fixed_right){
        --end;error+=pair_point(old,next,end,0,1);
    }
    size_t j=begin;
#if defined(__GNUC__) && !defined(HEAT_SCALAR_KERNEL) && HEAT_PAIR_BYTES > 16
    enum{LANES=HEAT_PAIR_BYTES/sizeof(double),ACCUMS=4,STRIDE=LANES*ACCUMS};
    heat_wide sums[ACCUMS]={0};
#if HEAT_PAIR_BYTES == 32
    heat_wide previous_p={0};
    if(j+STRIDE<=end)previous_p=heat_wide_load(old+j-2);
#endif
    for(;j+STRIDE<=end;j+=STRIDE){
        HEAT_UNROLL_LANES
        for(size_t lane=0;lane<ACCUMS;++lane){
            size_t k=j+LANES*lane;
#if HEAT_PAIR_BYTES == 32
            heat_wide p=previous_p;
#else
            heat_wide p=heat_wide_load(old+k-2);
#endif
            heat_wide x=heat_wide_load(old+k);
            heat_wide n=heat_wide_load(old+k+2);
#if HEAT_PAIR_BYTES == 32
            previous_p=n;
#endif
            heat_wide l=heat_wide_load(old+k-1),r=heat_wide_load(old+k+1);
            heat_wide neighbor_sum=l+r;
            heat_wide value=0.25*(p+n)+0.5*x;
            memcpy(next+k,&value,sizeof(value));
            heat_wide half={0},negative_half={0};
            for(size_t z=0;z<LANES;++z){half[z]=0.5;negative_half[z]=-0.5;}
            sums[lane]+=heat_wide_abs(heat_wide_fma(neighbor_sum,half,-x))+
                        heat_wide_abs(heat_wide_fma(neighbor_sum,negative_half,value));
        }
    }
    heat_wide total=sums[0]+sums[1]+sums[2]+sums[3];
    double parts[LANES];memcpy(parts,&total,sizeof(parts));
    for(size_t lane=0;lane<LANES;++lane)error+=parts[lane];
#elif defined(__GNUC__) && !defined(HEAT_SCALAR_KERNEL) && HEAT_QUARTER_PAIR128
    enum{ACCUMS=4,STRIDE=2*ACCUMS};
    heat_vec sums[ACCUMS]={0};
    if(j+STRIDE<=end){
        heat_vec x=heat_load(old+j),xq=0.25*x;
        heat_vec previous=heat_load(old+j-2),left=0.25*previous+xq;
        for(;j+STRIDE<=end;j+=STRIDE){
            HEAT_UNROLL_LANES
            for(size_t lane=0;lane<ACCUMS;++lane){
                size_t k=j+2*lane;
                heat_vec y=heat_load(old+k+2),yq=0.25*y;
                heat_vec right=xq+yq;
#if defined(__clang__) || __GNUC__ >= 12
                heat_vec center_half=__builtin_shufflevector(left,right,1,2);
#else
                double c[2]={0.5*mean_at(old,k),0.5*mean_at(old,k+1)};
                heat_vec center_half;memcpy(&center_half,c,sizeof(c));
#endif
                heat_vec value=left+right;
                memcpy(next+k,&value,sizeof(value));
                heat_vec two={2.0,2.0},negative_two={-2.0,-2.0};
                sums[lane]+=heat_abs(heat_narrow_fma(center_half,two,-x))+
                            heat_abs(heat_narrow_fma(center_half,negative_two,value));
                x=y;xq=yq;left=right;
            }
        }
    }
    heat_vec total=sums[0]+sums[1]+sums[2]+sums[3];
    double parts[2];memcpy(parts,&total,sizeof(parts));
    error+=parts[0]+parts[1];
#elif defined(__GNUC__) && !defined(HEAT_SCALAR_KERNEL)
    enum{ACCUMS=4,STRIDE=2*ACCUMS};
    heat_vec sums[ACCUMS]={0};
    if(j+STRIDE<=end){
        heat_vec x=heat_load(old+j),xh=0.5*x;
        heat_vec previous=heat_load(old+j-2);
        heat_vec left=0.5*previous+xh,lh=0.5*left;
        for(;j+STRIDE<=end;j+=STRIDE){
            HEAT_UNROLL_LANES
            for(size_t lane=0;lane<ACCUMS;++lane){
                size_t k=j+2*lane;
                heat_vec y=heat_load(old+k+2),yh=0.5*y;
                heat_vec right=xh+yh;
#if defined(__clang__) || __GNUC__ >= 12
                heat_vec center=__builtin_shufflevector(left,right,1,2);
#else
                double c[2]={mean_at(old,k),mean_at(old,k+1)};
                heat_vec center;memcpy(&center,c,sizeof(center));
#endif
                heat_vec rh=0.5*right,value=lh+rh;
                memcpy(next+k,&value,sizeof(value));
                sums[lane]+=heat_abs(center-x)+heat_abs(value-center);
                x=y;xh=yh;left=right;lh=rh;
            }
        }
    }
    heat_vec total=sums[0]+sums[1]+sums[2]+sums[3];
    double parts[2];memcpy(parts,&total,sizeof(parts));
    error+=parts[0]+parts[1];
#endif
    for(;j<end;++j)error+=pair_point(old,next,j,0,0);
    return error;
}

static void update_pair_halo(const double *restrict old,double *restrict next,
                             size_t begin,size_t end,int fixed_left,int fixed_right)
{
    if(begin==end)return;
    if(fixed_left){
        pair_point(old,next,begin,1,fixed_right && end==begin+1);
        if(++begin==end)return;
    }
    if(fixed_right){--end;pair_point(old,next,end,0,1);}
    for(size_t j=begin;j<end;++j){
        double left=0.5*old[j-2]+0.5*old[j];
        double right=0.5*old[j]+0.5*old[j+2];
        next[j]=0.5*left+0.5*right;
    }
}

/* Advance a target interval through one cache time chunk. Target points may
 * include redundant outer halos; only owned targets contribute to error. */
static double advance_range(const double *restrict input,double *restrict output,
                            double *scratch0,double *scratch1,
                            size_t count,size_t width,size_t steps,
                            int physical_left,int physical_right,
                            size_t target_begin,size_t target_end,
                            double coefficient,double dx,int mean,
                            MPI_Request *pending,int *status)
{
    double error=0;
#if HEAT_PROGRESS_TILES > 0
    size_t progress_tiles=0;
#else
    (void)pending;(void)status;
#endif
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
        /* Redundant targets outside the owned interval provide the next
         * cache batch's dependencies; they must not contribute to error. */
        size_t owned_begin=first<width?width:first;
        if(owned_begin>last)owned_begin=last;
        size_t owned_end=last>width+count?width+count:last;
        if(owned_end<first)owned_end=first;
        size_t error_begin=owned_begin-origin,error_end=owned_end-origin;
        for(size_t s=0;s<steps;){
            if(HEAT_FUSE_STEPS==2 && mean && s+1<steps){
                size_t lo=s+2,hi=points+2*steps-s-2;
                if(fixed_left && lo<=left_index)lo=left_index+1;
                if(fixed_right && hi>right_index)hi=right_index;
                update_pair_halo(old,next,lo,error_begin,
                    fixed_left && lo==left_index+1,
                    fixed_right && error_begin==right_index);
                error+=dx*update_pair_owned(old,next,error_begin,error_end,
                    fixed_left && error_begin==left_index+1,
                    fixed_right && error_end==right_index);
                update_pair_halo(old,next,error_end,hi,
                    fixed_left && error_end==left_index+1,
                    fixed_right && hi==right_index);
                double *tmp=old;old=next;next=tmp;
                s+=2;continue;
            }
            size_t lo=s+1,hi=points+2*steps-s-1;
            if(fixed_left && lo<=left_index)lo=left_index+1;
            if(fixed_right && hi>right_index)hi=right_index;
            update_halo(old,next,lo,error_begin,coefficient,mean);
            if(error_begin<error_end)
                error+=dx*update_owned(old,next,error_begin,error_end,
                                      coefficient,mean);
            update_halo(old,next,error_end,hi,coefficient,mean);
            double *tmp=old;old=next;next=tmp;
            ++s;
        }
        memcpy(output+first,old+steps,points*sizeof(*output));
        first=last;
#if HEAT_PROGRESS_TILES > 0
        if(pending && ++progress_tiles==HEAT_PROGRESS_TILES){
            int complete=0;
            if(MPI_Testall(4,pending,&complete,MPI_STATUSES_IGNORE)!=MPI_SUCCESS){
                *status=-1;break;
            }
            if(complete)pending=NULL;
            progress_tiles=0;
        }
#endif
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
 * 3. Separate communication depth B from cache depth C. Large partitions
 *    exchange B=min(HEAT_HALO_STEPS,smallest partition,ITER) halo values per
 *    neighbor; default B=256. Advance in C=min(HEAT_CACHE_STEPS,B) time chunks,
 *    default C=64 (128 on Apple ARM). Intermediate chunks update the outer halo,
 *    which shrinks to zero at the end of B steps. Only the truly owned points
 *    add |new-old|*dx to error; redundant target and tile halos never add it.
 *    With 20,000 steps, the replicated first halo removes the first exchange:
 *    defaults require 78 exchange rounds for 200,000 points/four ranks.
 *    Small partitions and the serial path cap B at C to avoid wasted work.
 *    Enable cache tiling and pair fusion from 2,048 owned points: paired
 *    fixture measurements improve both 10,000-point cases with four ranks.
 *
 * 4. Spatial tiles use two 64-byte-aligned scratch buffers whose size depends
 *    on C, not B. The x86 default uses 2*(1024+2*64)*8 = 18,432 bytes, fitting
 *    a 32-KiB L1D. Apple ARM uses 4096-point tiles and 128-step cache chunks
 *    (69,632 bytes of scratch): paired measurements favor fewer copies and
 *    less redundant work there. Explicit settings override either default.
 *    The approximately 789-KiB pair
 *    of main arrays is streamed once per cache chunk instead of each step.
 *    Each chunk reads an immutable main input and writes disjoint targets.
 *
 * 5. Post both receives and sends for the B-point halo. Compute the first
 *    C-step chunk's inset owned interior while requests are pending: it reads
 *    no receive buffer and writes no send buffer. MPI_Testall every eight
 *    interior tiles permits progress on transports without background progress;
 *    stop polling once all requests complete. HEAT_PROGRESS_TILES tunes or
 *    disables polling; there is no busy wait or additional thread. Complete
 *    MPI_Waitall before computing extended boundary strips and swapping buffers.
 *    Later cache chunks need no MPI. Small partitions retain MPI_Sendrecv.
 *
 * 6. For coefficient=1/2 the same explicit scheme is the average of the two
 *    neighbors. Use this equivalent formula when 8*eps*ITER*max_abs(input)
 *    is at most 1e-10, a conservative absolute temperature-rounding budget.
 *    Otherwise use the original center+coefficient*Laplacian expression.
 *    HEAT_USE_AVERAGE=0 selects original expression ordering for every input.
 *    All paths use binary64; error is evaluated from every actual new-old.
 *
 * 7. Fuse two mean-stencil steps in the cached path. The intermediate b[j]
 *    and final c[j] contribute |b[j]-a[j]|+|c[j]-b[j]|; only c[j] is stored.
 *    Compiler target features select 512-bit vectors with AVX-512, 256-bit
 *    vectors with AVX2, or the 128-bit rolling kernel otherwise (also on Zen 1).
 *    The wide kernel uses b[j]=(a[j-1]+a[j+1])/2 and
 *    c[j]=(a[j-2]+a[j+2])/4+a[j]/2: the composition of two explicit steps.
 *    It evaluates both error differences with vector FMA from the shared
 *    neighbor sum, avoiding a separate multiplication and subtraction chain.
 *    Scaling by one half is exact for normal values; the magnitude guard
 *    prevents overflow and tests also cover subnormal rounding differences.
 *    Use available elementwise FMA, native x86 intrinsics, or a lane-wise
 *    builtin fallback on other compiler targets. For 256-bit vectors the prior
 *    right-neighbor vector is reused as the next left-neighbor vector.
 *    The four independent SIMD groups are explicitly unrolled on Clang/GCC.
 *    The 128-bit x86/FMA kernel carries quarter-scaled neighbors: adjacent
 *    sums give c directly, while a shuffle gives b/2. Two FMAs reconstruct
 *    both error differences, eliminating one scaling operation per vector.
 *    ARM retains the half-scaled kernel to exploit fused absolute difference.
 *    HEAT_QUARTER_PAIR128 overrides this target-specific choice.
 *    HEAT_PAIR_BYTES overrides width; HEAT_FUSE_STEPS=1 disables fusion.
 *    Fixed endpoints apply in owned AND redundant halo substeps. Odd tails
 *    use one step. memcpy avoids alignment/aliasing assumptions; sign-bit
 *    clearing implements binary64 fabs. HEAT_SCALAR_KERNEL selects plain C.
 *    All owned points and all prescribed time steps are still evaluated.
 *
 * 8. Outline the owned-point kernel to limit register pressure in MPI/control
 *    code. Do not copy full arrays after each step: swap tile pointers, then
 *    copy only the completed target tile. Swap main buffers per cache chunk.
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
 *     extra process or protected-file modification is required. Build-only
 *     metadata reports compiler/target features without changing solver timing.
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
    if ((active == 1 || base < HEAT_CACHE_MIN_POINTS) && width > HEAT_CACHE_STEPS)
        width = HEAT_CACHE_STEPS;
    if (active == 1 && count < HEAT_CACHE_MIN_POINTS) width = 1;
    size_t cache_steps=width<HEAT_CACHE_STEPS?width:HEAT_CACHE_STEPS;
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
            if(tile>limit || cache_steps>(limit-tile)/2)bad=1;
            else{
                size_t stride=(tile+2*cache_steps+7)&~(size_t)7;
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
                size_t done=0;
                while(done<steps){
                    size_t chunk=steps-done<cache_steps?steps-done:cache_steps;
                    size_t remaining=steps-done-chunk;
                    size_t first=left==MPI_PROC_NULL?width:width-remaining;
                    size_t last=right==MPI_PROC_NULL?width+count:
                                width+count+remaining;
                    int split=exchange && done==0 && count>2*chunk;
                    if(split)
                        local_error+=advance_range(a,b,scratch0,scratch1,count,
                            width,chunk,left==MPI_PROC_NULL,right==MPI_PROC_NULL,
                            width+chunk,width+count-chunk,coefficient,dx,mean,
                            req,&status);
                    if(exchange && done==0){
                        if(MPI_Waitall(4,req,MPI_STATUSES_IGNORE)!=MPI_SUCCESS)
                            status=-1;
                        if(status)break;
                    }
                    if(split){
                        local_error+=advance_range(a,b,scratch0,scratch1,count,
                            width,chunk,left==MPI_PROC_NULL,right==MPI_PROC_NULL,
                            first,width+chunk,coefficient,dx,mean,NULL,&status);
                        local_error+=advance_range(a,b,scratch0,scratch1,count,
                            width,chunk,left==MPI_PROC_NULL,right==MPI_PROC_NULL,
                            width+count-chunk,last,coefficient,dx,mean,NULL,&status);
                    }else{
                        local_error+=advance_range(a,b,scratch0,scratch1,count,
                            width,chunk,left==MPI_PROC_NULL,right==MPI_PROC_NULL,
                            first,last,coefficient,dx,mean,NULL,&status);
                    }
                    double *tmp=a;a=b;b=tmp;
                    done+=chunk;
                }
                if(status)break;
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
