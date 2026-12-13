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


/* Leaves are ordered by output quadrant and then by inner half.
   Each participant visits only its assigned half-open range of leaves. */
static void multiply(int n, int size, const int *a, const int *b, int *c,
                     int count, int begin, int end)
{
    if (size == 2) {
        c[0]   += a[0]*b[0] + a[1]*b[n];
        c[1]   += a[0]*b[1] + a[1]*b[n+1];
        c[n]   += a[n]*b[0] + a[n+1]*b[n];
        c[n+1] += a[n]*b[1] + a[n+1]*b[n+1];
        return;
    }
    int half = size / 2, span = count / 8;
    for (int child = begin/span; child*span < end; ++child) {
        int i = (child/4)*half, j = (child/2%2)*half, k = (child%2)*half;
        int offset = child*span;
        multiply(n,half,a+i*n+k,b+k*n+j,c+i*n+j,span,
                 begin > offset ? begin-offset : 0,
                 end < offset+span ? end-offset : span);
    }
}

static void assigned_product(int n, const int *a, const int *b, int *partial,
                             int worker, int team)
{
    int m = n/2, leaves = m*m*m;
    int chunk = leaves/team, extra = leaves%team;
    int first = worker*chunk + (worker < extra ? worker : extra);
    int last = first + chunk + (worker < extra);
    memset(partial,0,(size_t)n*n*sizeof(int));
    multiply(n,n,a,b,partial,leaves,first,last);
}

int main(int argc, char **argv)
{
    int n = argc == 5 ? read_int(argv[2],1024) : 0;
    int requested = argc == 5 ? read_int(argv[3],64) : 0;
    if ((n != 8 && n != 1024) || !requested) return 2;
    int cells = n*n, batch = n == 8 ? 100 : 1;
    int workers = 1, rank = 0, status = 0;
    int *a = malloc(cells*sizeof(int)), *b = malloc(cells*sizeof(int));
    int *c = malloc(cells*sizeof(int));
    double elapsed, kernel;
#ifdef USE_MPI
    MPI_Init(&argc,&argv);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&workers);
    int *partial = malloc(cells*sizeof(int));
    if (!partial || !a || !b || !c || workers != requested) MPI_Abort(MPI_COMM_WORLD,3);
    if (!rank) initialize(n,a,b);
    char host[MPI_MAX_PROCESSOR_NAME] = {0}, binding[BINDING_LENGTH] = {0};
    char hosts[64][MPI_MAX_PROCESSOR_NAME], bindings[64][BINDING_LENGTH];
    int length;
    MPI_Get_processor_name(host,&length);
    read_binding(binding);
    MPI_Gather(host,sizeof(host),MPI_CHAR,hosts,sizeof(host),MPI_CHAR,0,MPI_COMM_WORLD);
    MPI_Gather(binding,sizeof(binding),MPI_CHAR,bindings,sizeof(binding),MPI_CHAR,0,MPI_COMM_WORLD);
    if (!rank) {
        char version[MPI_MAX_LIBRARY_VERSION_STRING];
        MPI_Get_library_version(version,&length);
        printf("MPI_LIBRARY %.*s\n",length,version);
        for (int r=0; r<workers; ++r) {
            printf("HOST rank=%d name=%s\n",r,hosts[r]);
            printf("CPUSET worker=%d binding=%s\n",r,bindings[r]);
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime(), compute = 0;
    for (int rep=0; rep<batch; ++rep) {
        MPI_Bcast(a,cells,MPI_INT,0,MPI_COMM_WORLD);
        MPI_Bcast(b,cells,MPI_INT,0,MPI_COMM_WORLD);
        double t = MPI_Wtime();
        assigned_product(n,a,b,partial,rank,workers);
        compute += MPI_Wtime()-t;
        MPI_Reduce(partial,c,cells,MPI_INT,MPI_SUM,0,MPI_COMM_WORLD);
    }
    double duration = MPI_Wtime()-start;
    MPI_Reduce(&duration,&elapsed,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    MPI_Reduce(&compute,&kernel,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
#else
    int *partial = malloc((size_t)requested*cells*sizeof(int));
    if (!partial || !a || !b || !c) return 3;
    initialize(n,a,b);
    omp_set_dynamic(0);
    char bindings[64][BINDING_LENGTH] = {{0}};
    double start = native_time();
    for (int rep=0; rep<batch; ++rep) {
        #pragma omp parallel num_threads(requested)
        {
            int id = omp_get_thread_num(), team = omp_get_num_threads();
            if (id == 0) workers = team;
            assigned_product(n,a,b,partial+id*cells,id,team);
            #pragma omp barrier
            #pragma omp for schedule(static)
            for (int idx=0; idx<cells; ++idx) {
                int sum = 0;
                for (int w=0; w<team; ++w) sum += partial[w*cells+idx];
                c[idx] = sum;
            }
        }
    }
    elapsed = kernel = native_time()-start;
    char host[256] = {0};
    gethostname(host,sizeof(host)-1);
    printf("LOCAL_HOST %s\nOMP places=%d bind=%d\n",host,omp_get_num_places(),(int)omp_get_proc_bind());
    #pragma omp parallel num_threads(requested)
    {
        read_binding(bindings[omp_get_thread_num()]);
    }
    for (int w=0; w<workers; ++w) printf("CPUSET worker=%d binding=%s\n",w,bindings[w]);
#endif
    if (!rank) {
        report(argv[1],n,c,workers,elapsed/batch,kernel/batch,batch);
        status = save_matrix(argv[4],n,c);
    }
    free(partial);
    free(a);
    free(b);
    free(c);
#ifdef USE_MPI
    MPI_Bcast(&status,1,MPI_INT,0,MPI_COMM_WORLD);
    MPI_Finalize();
#endif
    return status;
}
