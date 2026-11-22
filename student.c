#include "utils_1d.h"
#include <limits.h>

/* Dimensioni scelte in student.mk; gli intervalli sono espressi in punti o passi. */
enum {
    CACHE_STEPS = HEAT_CACHE,
    TILE_POINTS = HEAT_TILE,
    VECTOR_BYTES = HEAT_VECTOR_BYTES,
    EXCHANGE_INTERVAL = 256,
    VECTOR_LANES = VECTOR_BYTES / 8
};

/* Ogni vettore contiene 2 double su ARM o 8 double con AVX-512. */
typedef double TemperatureVector __attribute__((vector_size(VECTOR_BYTES)));

/* Accesso agli stessi bit, anche da indirizzi non allineati, senza vincoli di aliasing. */
typedef uint64_t VectorBits
    __attribute__((vector_size(VECTOR_BYTES), aligned(1), may_alias));

static long min_long(long a, long b) {
    return a < b ? a : b;
}

static long max_long(long a, long b) {
    return a > b ? a : b;
}

static TemperatureVector load_vector(const double *p) {
    return (TemperatureVector) *(const VectorBits *)p;
}

/* Il valore assoluto si ottiene azzerando il bit di segno di ogni double. */
static TemperatureVector absolute_vector(TemperatureVector v) {
    return (TemperatureVector)((VectorBits)v & (~(VectorBits){0} >> 1));
}

/* Formula a un solo passo, usata anche per i punti fuori dai gruppi SIMD completi. */
static double update_point(const double *previous, long point_index) {
    return 0.5 * (previous[point_index - 1] + previous[point_index + 1]);
}

/* Aggiorna [range_begin, range_end) e somma |nuovo - precedente| per corsia SIMD. */
static TemperatureVector update_owned_points(const double *restrict previous,
    double *restrict updated,
    long range_begin,
    long range_end) {
    /* Quattro accumulatori separati riducono le dipendenze tra istruzioni. */
    TemperatureVector sums[4] = {0};
    long point_index = range_begin;
    for (; point_index + 4 * VECTOR_LANES <= range_end;
        point_index += 4 * VECTOR_LANES) {
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            long i = point_index + k * VECTOR_LANES;
            TemperatureVector value =
                0.5 * (load_vector(previous + i - 1) + load_vector(previous + i + 1));
            sums[k] += absolute_vector(value - load_vector(previous + i));
            memcpy(updated + i, &value, sizeof(value));
        }
    }

    /* Coda scalare: restano meno di quattro vettori completi. */
    for (; point_index < range_end; ++point_index) {
        updated[point_index] = update_point(previous, point_index);
        sums[0][0] += fabs(updated[point_index] - previous[point_index]);
    }
    return sums[0] + sums[1] + sums[2] + sums[3];
}

/* Ogni tile avanza di "steps" passi usando due buffer alternati.
 * I punti di halo forniscono le dipendenze temporali, ma non contribuiscono all'errore.
 */
static double advance_tiles(double *input,
    double *output,
    double *tile_buffer_0,
    double *tile_buffer_1,
    long range_begin,
    long range_end,
    long local_count,
    int steps,
    int has_left_neighbor,
    int has_right_neighbor,
    int reflection_mode,
    MPI_Request *requests,
    int *mpi_status) {
    TemperatureVector local_error = {0};
    for (long tile_first = range_begin, tile_index = 0; tile_first < range_end;
        ++tile_index) {
        /* tile_origin traduce gli indici locali del processo negli indici del tile. */
        long tile_width = min_long(
            reflection_mode && VECTOR_BYTES == 16 ? 5 * TILE_POINTS / 4 : TILE_POINTS,
            range_end - tile_first);
        long tile_origin = tile_first - steps;
        long tile_begin =
            max_long(tile_first - steps, has_left_neighbor ? tile_first - steps : -1) -
            tile_origin;
        long tile_end = min_long(tile_first + tile_width + steps,
                            has_right_neighbor ? tile_first + tile_width + steps
                                               : local_count + 1) -
            tile_origin;
        double *buffers[2] = {tile_buffer_0, tile_buffer_1};

        /* Copia il tile e gli halo disponibili; conserva gli estremi nei due buffer. */
        memcpy(buffers[0] + tile_begin, input + (tile_origin + tile_begin),
            (size_t)(tile_end - tile_begin) * sizeof(double));
        buffers[1][tile_begin] = buffers[0][tile_begin];
        buffers[1][tile_end - 1] = buffers[0][tile_end - 1];

        /* Solo questa intersezione appartiene al processo e contribuisce all'errore. */
        long owned_begin =
            min_long(max_long(tile_first, 0), tile_first + tile_width) - tile_origin;
        long owned_end =
            max_long(min_long(tile_first + tile_width, local_count), tile_first) -
            tile_origin;
        for (int elapsed_steps = 1; elapsed_steps <= steps; ++elapsed_steps) {
            double *previous = buffers[1 ^ (elapsed_steps & 1)];
            double *updated = buffers[elapsed_steps & 1];

            /* L'intervallo valido si restringe mentre si consumano i dati di halo. */
            long valid_begin = max_long(elapsed_steps, tile_begin + !has_left_neighbor);
            long valid_end = min_long(
                tile_width + 2 * steps - elapsed_steps, tile_end - !has_right_neighbor);

            /* Ricostruisci il vicino speculare solo al vero bordo del dominio ridotto. */
            if (reflection_mode && !has_right_neighbor &&
                tile_origin + tile_end == local_count + 1 &&
                valid_end == tile_end - 1) {
                previous[tile_end - 1] = (reflection_mode > 0 ? 1 : -1) *
                    previous[tile_end - abs(reflection_mode)];
            }
            for (int point_index = valid_begin; point_index < owned_begin;
                ++point_index) {
                updated[point_index] = update_point(previous, point_index);
            }
            local_error +=
                update_owned_points(previous, updated, owned_begin, owned_end);
            for (int point_index = owned_end; point_index < valid_end; ++point_index) {
                updated[point_index] = update_point(previous, point_index);
            }

            /* Centro unico di una simmetria dispari: peso 1/2 prima del raddoppio finale. */
            if (reflection_mode == 3 && !has_right_neighbor &&
                owned_end == tile_end - 1) {
                local_error -= 0.5 *
                    update_owned_points(previous, updated, tile_end - 2, tile_end - 1);
            }
        }

        /* I chunk previsti contengono un numero pari di passi: il risultato è in buffers[0]. */
        memcpy(output + tile_first, buffers[0] + steps,
            (size_t)tile_width * sizeof(double));
        tile_first += tile_width;

        /* Favorisci l'avanzamento MPI mentre vengono calcolati i tile indipendenti. */
        if (requests && tile_index % 8 == 7) {
            int complete = 0;
            *mpi_status |= MPI_Testall(4, requests, &complete, MPI_STATUSES_IGNORE);
            if (complete) {
                requests = NULL;
            }
        }
    }

    /* Riduzione orizzontale delle corsie SIMD, una volta per chiamata. */
    double scalar_error = 0;
    for (int k = 0; k < VECTOR_LANES; ++k) {
        scalar_error += local_error[k];
    }
    return scalar_error;
}

int heat_eqn_solver_1d(double *input, double *error_output, size_t total_points) {
    int rank;
    int process_count;
    int status = -1;
    int mpi_status = 0;
    if (MPI_Comm_rank(MPI_COMM_WORLD, &rank) ||
        MPI_Comm_size(MPI_COMM_WORLD, &process_count)) {
        return -1;
    }

    /* Bit 0: simmetria; bit 1: antisimmetria. Confronti esatti, estremi inclusi.
     * Il controllo si attiva solo per input sufficientemente grandi e di ampiezza limitata.
     */
    int symmetry =
        input && error_output && total_points >= 8192 && total_points <= INT_MAX
            ? 3
            : 0;
    for (size_t point_index = 0, limit = symmetry ? (total_points + 1) / 2 + 1 : 0;
        point_index < limit; ++point_index) {
        symmetry &= fabs(input[point_index]) < 1e-10 / (0x1p-49 * ITER)
            ? (input[point_index] == input[total_points + 1 - point_index]) |
                ((input[point_index] == -input[total_points + 1 - point_index]) << 1)
            : 0;
    }

    /* Codifica finale: +1 simmetria, -1 antisimmetria, 0 dominio completo. */
    symmetry = symmetry & 1 ? 1 : symmetry & 2 ? -1 : 0;

    /* Ripartizione contigua e bilanciata; gli eventuali processi inattivi hanno zero punti. */
    long computed_points =
        total_points > INT_MAX
            ? 0
            : symmetry
                ? (total_points + (symmetry > 0)) / 2
                : total_points;
    long active_processes = computed_points <= 1024
        ? 1
        : min_long(process_count, max_long(1, computed_points / 512));
    long base_points =
        computed_points > INT_MAX ? 0 : computed_points / active_processes;
    long extra_points = computed_points % active_processes;
    long local_count =
        rank < active_processes ? base_points + (rank < extra_points) : 0;
    long local_offset =
        rank < active_processes ? rank * base_points + min_long(rank, extra_points) : 0;

    /* reflection_mode: +2/-2 centro pari; +3 centro dispari simmetrico;
     * 0 nessuna riflessione, oppure centro dispari antisimmetrico fisso a zero.
     */
    int has_left_neighbor = rank > 0;
    int has_right_neighbor = rank + 1 < active_processes;
    int exchange_interval = min_long(EXCHANGE_INTERVAL, base_points);
    int reflection_mode =
        symmetry < 0 && total_points % 2 ? 0 : symmetry * (2 + (int)(total_points % 2));

    /* Mantieni la frequenza degli scambi basata sulla dimensione del dominio originale. */
    if (active_processes == 1 || total_points / active_processes < 2048) {
        exchange_interval = min_long(exchange_interval, CACHE_STEPS);
    }
    if (active_processes == 1 && local_count < 2048) {
        exchange_interval = ITER;
    }

    /* Un'unica allocazione contiene il secondo array, due tile e i metadati di raccolta. */
    long cache_steps = exchange_interval == ITER ? ITER : CACHE_STEPS;
    long buffer_length = local_count + 2 * EXCHANGE_INTERVAL + 8;
    long scratch_stride =
        (reflection_mode && VECTOR_BYTES == 16 ? 5 * TILE_POINTS / 4 : TILE_POINTS) +
        2 * cache_steps + 8;
    int invalid_input =
        !input || !error_output || !total_points || total_points > INT_MAX;
    double *memory = invalid_input
        ? NULL
        : calloc((size_t)buffer_length + 2 * scratch_stride + process_count + 16,
              sizeof(double));

    /* Tutti i processi concordano gli errori prima di iniziare gli scambi. */
    int local_failure = invalid_input || !memory;
    int any_failure = 0;
    if (MPI_Allreduce(&local_failure, &any_failure, 1, MPI_INT, MPI_MAX,
            MPI_COMM_WORLD) != MPI_SUCCESS ||
        any_failure) {
        goto cleanup;
    }

    /* Il primo array e i primi halo sono già disponibili nella copia completa dell'input. */
    double *current_values = input + local_offset + 1;
    double *next_values = memory + EXCHANGE_INTERVAL;
    double *tile_buffer_0 =
        (double *)(((uintptr_t)(memory + buffer_length) + 63) & ~(uintptr_t)63);
    double *tile_buffer_1 = tile_buffer_0 + scratch_stride;
    double dx = 1.0 / (total_points + 1);
    double local_error = 0;
    double initial_error = rank == 0 ? *error_output : 0;
    int *gather_counts = (int *)(tile_buffer_1 + scratch_stride);
    int *gather_offsets = gather_counts + process_count;
    next_values[-1] = current_values[-1];
    next_values[local_count] = current_values[local_count];

    /* Gli scambi sono raggruppati; ogni chunk locale avanza un passo alla volta. */
    for (int elapsed_steps = 0; local_count && elapsed_steps < ITER;) {
        int steps = min_long(exchange_interval - elapsed_steps % exchange_interval,
            ITER - elapsed_steps);
        int chunk_steps = min_long(cache_steps, steps);
        int halo_steps = steps - chunk_steps;
        MPI_Request requests[4] = {
            MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL};

        /* Durante uno scambio, calcola prima l'interno che non dipende dai dati in arrivo. */
        int exchange_due = elapsed_steps && elapsed_steps % exchange_interval == 0 &&
            active_processes > 1;
        int overlap_communication =
            exchange_due && local_count >= 2048 && local_count > 2 * chunk_steps;

        /* k=0,1: ricezioni sinistra/destra; k=2,3: invii sinistra/destra. */
        for (int k = 0; exchange_due && k < 4; ++k) {
            int side = k % 2;
            int peer = side ? (has_right_neighbor ? rank + 1 : MPI_PROC_NULL)
                            : (has_left_neighbor ? rank - 1 : MPI_PROC_NULL);
            if (k < 2) {
                mpi_status |= MPI_Irecv(current_values +
                        (side ? local_count : (has_left_neighbor ? -steps : 0)),
                    steps, MPI_DOUBLE, peer, 1 - side, MPI_COMM_WORLD, requests + k);
            } else {
                mpi_status |=
                    MPI_Isend(current_values + (side ? local_count - steps : 0), steps,
                        MPI_DOUBLE, peer, side, MPI_COMM_WORLD, requests + k);
            }
        }

        /* Tre intervalli: interno, bordo sinistro, bordo destro.
         * Senza sovrapposizione si usa soltanto il terzo, esteso a tutto il lavoro.
         */
        long range_begin = -(has_left_neighbor ? halo_steps : 0);
        long range_end = local_count + (has_right_neighbor ? halo_steps : 0);
        long work_ranges[6] = {chunk_steps, local_count - chunk_steps, range_begin,
            chunk_steps,
            overlap_communication ? local_count - chunk_steps : range_begin, range_end};
        if (exchange_due && !overlap_communication) {
            mpi_status |= MPI_Waitall(4, requests, MPI_STATUSES_IGNORE);
        }
        for (int part = overlap_communication ? 0 : 2; part < 3; ++part) {
            local_error += dx *
                advance_tiles(current_values, next_values, tile_buffer_0, tile_buffer_1,
                    work_ranges[2 * part], work_ranges[2 * part + 1], local_count,
                    chunk_steps, has_left_neighbor, has_right_neighbor, reflection_mode,
                    overlap_communication && part == 0 ? requests : NULL, &mpi_status);
            if (overlap_communication && part == 0) {
                mpi_status |= MPI_Waitall(4, requests, MPI_STATUSES_IGNORE);
            }
        }

        /* Alterna gli array conservando sempre il livello temporale precedente. */
        double *swap = current_values;
        current_values = next_values;
        next_values = swap;
        elapsed_steps += chunk_steps;
    }

    /* Raccogli solo i punti posseduti; i processi inattivi partecipano con conteggio zero. */
    for (int p = 0; p < process_count; ++p) {
        gather_counts[p] = p < active_processes ? base_points + (p < extra_points) : 0;
    }
    for (int p = 0; p < process_count; ++p) {
        gather_offsets[p] =
            p < active_processes ? 1 + p * base_points + min_long(p, extra_points) : 0;
    }
    status = mpi_status |
        MPI_Reduce(
            &local_error, error_output, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    status |= MPI_Gatherv(
        rank == 0 && current_values == input + 1 ? MPI_IN_PLACE : current_values,
        local_count, MPI_DOUBLE, input, gather_counts, gather_offsets, MPI_DOUBLE, 0,
        MPI_COMM_WORLD);

    /* Ripristina l'errore iniziale e il contributo della metà speculare. */
    if (rank == 0) {
        *error_output = initial_error + (symmetry ? 2 : 1) * *error_output;
    }

    /* Solo rank 0 ricostruisce la parte restante dell'array finale. */
    for (size_t point_index = computed_points + 1;
        rank == 0 && symmetry && point_index <= total_points; ++point_index) {
        input[point_index] = symmetry * input[total_points + 1 - point_index];
    }
cleanup:
    free(memory);
    return status == MPI_SUCCESS ? 0 : -1;
}
