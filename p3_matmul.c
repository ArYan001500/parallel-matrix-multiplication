#define _GNU_SOURCE
#include <sched.h>
#include <stdint.h>
#include <stdatomic.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef USE_MPI
#include <mpi.h>
#else
#include <omp.h>
#ifdef _WIN32
#include <windows.h>
#endif

static double native_time(void)
{
#ifdef _WIN32
    LARGE_INTEGER counter, frequency;
    QueryPerformanceCounter(&counter);
    QueryPerformanceFrequency(&frequency);
    return (double)counter.QuadPart / (double)frequency.QuadPart;
#else
    return omp_get_wtime();
#endif
}
#endif

enum method { SEQ, OMP_ELEMENT, OMP_TILE, MPI_ELEMENT, MPI_TILE };

enum { BINDING_LENGTH = 256 };

static void read_binding(char binding[BINDING_LENGTH])
{
    cpu_set_t cpus;
    if (sched_getaffinity(0, sizeof(cpus), &cpus) != 0) return;

    int first_cpu = -1;
    size_t used = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &cpus)) continue;
        if (first_cpu < 0) first_cpu = cpu;
        int written = snprintf(binding + used, BINDING_LENGTH - used,
                               "%s%d", used ? "," : "", cpu);
        if (written < 0 || (size_t)written >= BINDING_LENGTH - used) return;
        used += (size_t)written;
    }
    if (first_cpu < 0) return;

    char path[96];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", first_cpu);
    FILE *siblings = fopen(path, "r");
    if (siblings) {
        if (fgets(binding + used + 1, (int)(BINDING_LENGTH - used - 1), siblings)) {
            binding[used] = '/';
            binding[strcspn(binding, "\r\n")] = '\0';
        }
        fclose(siblings);
    }
}

static int save_matrix(const char *path, int n, const int *c)
{
    _Static_assert(sizeof(int) == 4, "Matrix evidence requires 32-bit int");
    FILE *file = fopen(path, "wb");
    if (!file) return 1;
    size_t count = (size_t)n * n;
    size_t written = fwrite(c, sizeof(*c), count, file);
    int closed = fclose(file);
    return written != count || closed != 0;
}

static void initialize(int n, int *a, int *b)
{
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            a[i*n+j] = 1 + (i+j)%8;
            b[i*n+j] = 8 - (i+j)%8;
        }
}

static int dot(int n, const int *a, const int *b, int i, int j)
{
    int sum = 0;
    for (int k = 0; k < n; ++k)
        sum += a[i*n+k] * b[k*n+j];
    return sum;
}

/* Decode the recursive NW, NE, SW, SE order of 2x2 output tiles. */
static void tile_position(int task, int *row, int *col)
{
    *row = *col = 0;
    for (unsigned bit = 2; task; bit *= 2, task >>= 2) {
        if (task & 2) *row += (int)bit;
        if (task & 1) *col += (int)bit;
    }
}

static void tile_product(int n, const int *a, const int *b, int i, int j, int out[4])
{
    int c00 = 0, c01 = 0, c10 = 0, c11 = 0;
    for (int k = 0; k < n; k += 2) {
        const int *a0 = a + i*n+k, *a1 = a0+n;
        const int *b0 = b + k*n+j, *b1 = b0+n;
        c00 += a0[0]*b0[0] + a0[1]*b1[0];
        c01 += a0[0]*b0[1] + a0[1]*b1[1];
        c10 += a1[0]*b0[0] + a1[1]*b1[0];
        c11 += a1[0]*b0[1] + a1[1]*b1[1];
    }
    out[0] = c00;
    out[1] = c01;
    out[2] = c10;
    out[3] = c11;
}

static int boundary(int tasks, int workers, int rank)
{
    int remainder = tasks % workers;
    return rank * (tasks / workers) + (rank < remainder ? rank : remainder);
}

static void store_tile(int n, int *c, int i, int j, const int v[4])
{
    c[i*n+j] = v[0];
    c[i*n+j+1] = v[1];
    c[(i+1)*n+j] = v[2];
    c[(i+1)*n+j+1] = v[3];
}

static void report(const char *mode, int n, const int *c, int workers, double elapsed, double kernel, int batch)
{
    uint64_t hash = UINT64_C(14695981039346656037);
    for (int i = 0; i < n*n; ++i) {
        hash ^= (uint64_t)c[i];
        hash *= UINT64_C(1099511628211);
    }
    printf("RESULT mode=%s n=%d workers=%d seconds=%.17g kernel=%.17g batch=%d hash=%016" PRIx64 "\n",
           mode, n, workers, elapsed, kernel, batch, hash);
    int edge = n < 8 ? n : 8;
    for (int i = 0; i < edge; ++i) {
        printf("ROW");
        for (int j = 0; j < edge; ++j) printf(" %d", c[i*n+j]);
        printf("\n");
    }
}

static int read_int(const char *value, int limit)
{
    char *end;
    long n = strtol(value, &end, 10);
    return end != value && !*end && n >= 1 && n <= limit ? (int)n : 0;
}

int main(int argc, char **argv)
{
    int rank = 0, workers = 1;
#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &workers);
#endif
    int n = argc == 5 ? read_int(argv[2], 4096) : 0;
    int requested = argc == 5 ? read_int(argv[3], 4096) : 0;
    const char *name = argc == 5 ? argv[1] : "";
    int method = -1;
#ifdef USE_MPI
    if (!strcmp(name, "mpi-element")) method = MPI_ELEMENT;
    if (!strcmp(name, "mpi-tile")) method = MPI_TILE;
#else
    if (!strcmp(name, "seq")) method = SEQ;
    if (!strcmp(name, "omp-element")) method = OMP_ELEMENT;
    if (!strcmp(name, "omp-tile")) method = OMP_TILE;
#endif
    const int tiled = method == MPI_TILE || method == OMP_TILE;
    if (!n || !requested || method < 0 || (tiled && (n < 2 || (n & (n-1))))) {
        if (!rank) fprintf(stderr, "Usage: matmul MODE N WORKERS C_PATH; tile modes require N >= 2 and a power of two.\n");
#ifdef USE_MPI
        MPI_Finalize();
#endif
        return 2;
    }
    const int batch = n == 8 ? 100 : 1;
    const int cells = n*n, stride = tiled ? 4 : 1, tasks = cells/stride;
    int *a = malloc((size_t)cells * sizeof(*a));
    int *b = malloc((size_t)cells * sizeof(*b));
    int *c = !rank ? calloc((size_t)cells, sizeof(*c)) : NULL;
    int status = 0;
    if (!a || !b || (!rank && !c)) {
#ifdef USE_MPI
        MPI_Abort(MPI_COMM_WORLD, 3);
#endif
        return 3;
    }
    if (!rank) initialize(n,a,b);

#ifdef USE_MPI
    if (workers != requested) MPI_Abort(MPI_COMM_WORLD, 4);
    char host[MPI_MAX_PROCESSOR_NAME] = {0};
    int host_length;
    MPI_Get_processor_name(host, &host_length);
    char *hosts = !rank ? calloc((size_t)workers, sizeof(host)) : NULL;
    char binding[BINDING_LENGTH] = {0};
    char *bindings = !rank ? calloc((size_t)workers, sizeof(binding)) : NULL;
    read_binding(binding);
    int *counts = !rank ? malloc((size_t)workers * sizeof(*counts)) : NULL;
    int *offsets = !rank ? malloc((size_t)workers * sizeof(*offsets)) : NULL;
    int *packed = !rank && tiled ? malloc((size_t)cells * sizeof(*packed)) : c;
    int first = boundary(tasks, workers, rank), last = boundary(tasks, workers, rank+1);
    int length = (last-first)*stride;
    int *part = malloc((size_t)(length ? length : 1) * sizeof(*part));
    if (!part || (!rank && (!packed || !hosts || !bindings || !counts || !offsets))) MPI_Abort(MPI_COMM_WORLD, 3);
    MPI_Gather(host, sizeof(host), MPI_CHAR, hosts, sizeof(host), MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Gather(binding, sizeof(binding), MPI_CHAR, bindings, sizeof(binding), MPI_CHAR, 0, MPI_COMM_WORLD);
    if (!rank) {
        printf("MPI_LIBRARY ");
        char version[MPI_MAX_LIBRARY_VERSION_STRING];
        int version_length;
        MPI_Get_library_version(version, &version_length);
        for (int i = 0; i < version_length; ++i)
            putchar(version[i] == '\n' || version[i] == '\r' ? ' ' : version[i]);
        printf("\n");
        for (int r = 0; r < workers; ++r) {
            offsets[r] = stride*boundary(tasks,workers,r);
            counts[r] = stride*boundary(tasks,workers,r+1)-offsets[r];
            printf("HOST rank=%d name=%s\n",r,hosts + r*sizeof(host));
            printf("CPUSET worker=%d binding=%s\n",r,bindings + r*sizeof(binding));
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    double kernel = 0.0;
    for (int iteration = 0; iteration < batch; ++iteration) {
        MPI_Bcast(a,cells,MPI_INT,0,MPI_COMM_WORLD);
        MPI_Bcast(b,cells,MPI_INT,0,MPI_COMM_WORLD);
        double compute_start = MPI_Wtime();
        for (int task = first; task < last; ++task) {
            if (tiled) {
                int i,j;
                tile_position(task,&i,&j);
                tile_product(n,a,b,i,j,part+4*(task-first));
            } else part[task-first] = dot(n,a,b,task/n,task%n);
        }
        kernel += MPI_Wtime()-compute_start;
        MPI_Gatherv(part,length,MPI_INT,packed,counts,offsets,MPI_INT,0,MPI_COMM_WORLD);
        if (!rank && tiled)
            for (int task = 0; task < tasks; ++task) {
                int i,j;
                tile_position(task,&i,&j);
                store_tile(n,c,i,j,packed+4*task);
            }
    }
    double elapsed = MPI_Wtime()-start, max_total, max_kernel;
    MPI_Reduce(&elapsed,&max_total,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    MPI_Reduce(&kernel,&max_kernel,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    if (!rank) {
        report(name,n,c,workers,max_total/batch,max_kernel/batch,batch);
        status = save_matrix(argv[4],n,c);
        if (status) fprintf(stderr, "Failed writing matrix evidence: %s\n", argv[4]);
    }
    MPI_Bcast(&status,1,MPI_INT,0,MPI_COMM_WORLD);
    if (tiled) free(packed);
    free(hosts);
    free(bindings);
    free(offsets);
    free(counts);
    free(part);
    MPI_Finalize();
#else
    omp_set_dynamic(0);
    int active_cores = 0;
    double start = native_time();
    for (int iteration = 0; iteration < batch; ++iteration) {
        if (method == SEQ) {
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    c[i*n+j] = dot(n,a,b,i,j);
        } else {
            #pragma omp parallel num_threads(requested)
            {
                int id = omp_get_thread_num(), team = omp_get_num_threads();
                if (id == 0) workers = team;
                int first = boundary(tasks,team,id), last = boundary(tasks,team,id+1);
                for (int task = first; task < last; ++task) {
                    if (tiled) {
                        int i,j,v[4];
                        tile_position(task,&i,&j);
                        tile_product(n,a,b,i,j,v);
                        store_tile(n,c,i,j,v);
                    } else c[task] = dot(n,a,b,task/n,task%n);
                }
            }
        }
        atomic_signal_fence(memory_order_seq_cst);
    }
    double elapsed = native_time()-start;
    active_cores = omp_get_num_places();
    printf("OMP places=%d bind=%d\n",active_cores,(int)omp_get_proc_bind());
    char host[256] = {0};
    if (gethostname(host, sizeof(host) - 1) == 0) printf("LOCAL_HOST %s\n", host);
    if (method == SEQ) {
        char binding[BINDING_LENGTH] = {0};
        read_binding(binding);
        printf("CPUSET worker=0 binding=%s\n",binding);
    } else {
        #pragma omp parallel num_threads(requested)
        {
            char binding[BINDING_LENGTH] = {0};
            read_binding(binding);
            printf("CPUSET worker=%d binding=%s place=%d\n",omp_get_thread_num(),binding,omp_get_place_num());
        }
    }
    report(name,n,c,workers,elapsed/batch,elapsed/batch,batch);
    status = save_matrix(argv[4],n,c);
    if (status) fprintf(stderr, "Failed writing matrix evidence: %s\n", argv[4]);
#endif
    free(a);
    free(b);
    free(c);
    return status;
}
