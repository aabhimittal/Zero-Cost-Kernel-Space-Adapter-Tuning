// SPDX-License-Identifier: GPL-2.0
/*
 * bench_tlb.c - measure the TLB cost of 4 KiB pages vs 2 MiB huge pages.
 *
 * The project claims HugePages help because they cut TLB misses. This benchmark
 * tests that claim rather than repeating it.
 *
 * METHOD
 * ------
 * Dependent pointer chasing across a randomly permuted cycle of pages. Each
 * access lands on a different page than the last, and its address depends on the
 * value just loaded, so:
 *   - the hardware prefetcher cannot help (the next address is unknown until the
 *     current load retires), and
 *   - every access is a fresh page translation.
 * That isolates address-translation cost, which is exactly what huge pages change.
 *
 * WHY THE WORKING SET IS LARGE
 * ----------------------------
 * A typical x86-64 core has ~1500-2000 L2 dTLB entries. With 4 KiB pages that
 * covers only ~6-8 MiB; with 2 MiB pages the same entries cover several GiB. So
 * a working set of a few hundred MiB thrashes the TLB with small pages while
 * fitting comfortably with huge pages -- the regime that memory-bound CPU
 * training actually runs in.
 *
 * Build:  make -C userspace bench_tlb
 * Run  :  ./bench_tlb [size_mib] [passes]
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <errno.h>

#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE 14
#endif
#ifndef MADV_NOHUGEPAGE
#define MADV_NOHUGEPAGE 15
#endif

#define PAGE_4K   4096UL
#define HUGE_2M   (2UL * 1024 * 1024)

static double now_sec(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec / 1e9;
}

/* xorshift64* - deterministic, so both runs see the same access pattern. */
static uint64_t rng_state = 0x2545F4914F6CDD1DULL;

static uint64_t xorshift(void)
{
	rng_state ^= rng_state >> 12;
	rng_state ^= rng_state << 25;
	rng_state ^= rng_state >> 27;
	return rng_state * 0x2545F4914F6CDD1DULL;
}

/*
 * Build one Hamiltonian cycle over the page indices (Sattolo's algorithm), then
 * write, at the start of each page, the byte offset of the next page in the
 * cycle. Chasing that chain visits every page exactly once per pass in an order
 * the prefetcher cannot predict.
 */
static void build_chain(char *buf, size_t n_pages)
{
	size_t *perm = malloc(n_pages * sizeof(*perm));
	size_t i;

	if (!perm) {
		fprintf(stderr, "oom building permutation\n");
		exit(1);
	}
	for (i = 0; i < n_pages; i++)
		perm[i] = i;
	for (i = n_pages - 1; i > 0; i--) {		/* Sattolo -> single cycle */
		size_t j = xorshift() % i;
		size_t t = perm[i];

		perm[i] = perm[j];
		perm[j] = t;
	}
	for (i = 0; i < n_pages; i++) {
		size_t cur = perm[i];
		size_t nxt = perm[(i + 1) % n_pages];

		*(volatile size_t *)(buf + cur * PAGE_4K) = nxt * PAGE_4K;
	}
	free(perm);
}

static long minor_faults(void)
{
	struct rusage ru;

	getrusage(RUSAGE_SELF, &ru);
	return ru.ru_minflt;
}

/*
 * Report how many KiB of a mapping the kernel actually backed with transparent
 * huge pages, by locating the mapping in /proc/self/smaps and reading its
 * AnonHugePages field.
 *
 * This matters: MADV_HUGEPAGE is only a *hint*. Under memory pressure, with THP
 * disabled, or inside some VMs and containers, the kernel may quietly decline to
 * promote the range -- and then a "huge pages vs 4 KiB" comparison is really
 * "4 KiB vs 4 KiB" and any speedup reported is noise. Measuring promotion makes
 * the benchmark self-validating instead of wishful.
 */
static void smaps_probe(const void *addr, long *anon_huge_kb, long *kernel_page_kb)
{
	unsigned long want = (unsigned long)addr;
	char line[512];
	FILE *f = fopen("/proc/self/smaps", "r");
	int in_range = 0;

	*anon_huge_kb = -1;
	*kernel_page_kb = -1;
	if (!f)
		return;
	while (fgets(line, sizeof(line), f)) {
		unsigned long start, end;

		if (line[0] != ' ' && sscanf(line, "%lx-%lx", &start, &end) == 2) {
			if (in_range)
				break;			/* left our mapping */
			in_range = (want >= start && want < end);
			continue;
		}
		if (!in_range)
			continue;
		if (!strncmp(line, "AnonHugePages:", 14))
			sscanf(line + 14, "%ld", anon_huge_kb);
		else if (!strncmp(line, "KernelPageSize:", 15))
			sscanf(line + 15, "%ld", kernel_page_kb);
	}
	fclose(f);
}

/*
 * Returns KiB of the mapping demonstrably backed by 2 MiB pages.
 *
 * Two different mechanisms can deliver huge pages and they show up differently:
 *   - Transparent Huge Pages (MADV_HUGEPAGE)  -> AnonHugePages counts the range,
 *     while KernelPageSize stays 4 kB.
 *   - Explicit HugeTLB (MAP_HUGETLB, backed by vm.nr_hugepages) -> KernelPageSize
 *     reports 2048 kB for the whole mapping.
 * Checking both is what lets this benchmark tell "the kernel really gave me huge
 * pages" apart from "my hint was silently ignored".
 */
static long huge_backed_kb(const void *addr, size_t bytes)
{
	long anon_kb, page_kb;

	smaps_probe(addr, &anon_kb, &page_kb);
	if (page_kb >= 2048)
		return (long)(bytes / 1024);	/* hugetlb: whole mapping */
	return anon_kb;
}

enum page_mode {
	MODE_4K = 0,		/* MADV_NOHUGEPAGE: forced 4 KiB baseline      */
	MODE_THP,		/* MADV_HUGEPAGE: transparent huge pages       */
	MODE_HUGETLB,		/* MAP_HUGETLB: explicit vm.nr_hugepages pool  */
};

/* Returns ns per dependent access, or -1 if the mapping could not be made. */
static double run_case(const char *label, size_t bytes, size_t passes,
		       enum page_mode mode, long *huge_kb_out)
{
	size_t n_pages = bytes / PAGE_4K;
	size_t total = n_pages * passes;
	double t0, t1;
	long f0, f1;
	size_t off = 0, k;
	char *buf;

	int flags = MAP_PRIVATE | MAP_ANONYMOUS;

	if (mode == MODE_HUGETLB)
		flags |= MAP_HUGETLB;

	buf = mmap(NULL, bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
	if (buf == MAP_FAILED) {
		/*
		 * Only MAP_HUGETLB can legitimately fail here (empty or too
		 * small vm.nr_hugepages pool). Report and let the caller skip
		 * this case rather than aborting the whole benchmark.
		 */
		if (mode == MODE_HUGETLB) {
			printf("  %-22s unavailable (%s) -- need a larger\n"
			       "                         vm.nr_hugepages pool\n",
			       label, strerror(errno));
			if (huge_kb_out)
				*huge_kb_out = -1;
			return -1.0;
		}
		perror("mmap");
		exit(1);
	}

	/*
	 * MADV_HUGEPAGE asks the kernel to back this range with 2 MiB pages;
	 * MADV_NOHUGEPAGE forces the 4 KiB baseline even when THP is set to
	 * "always" system-wide, so the comparison stays honest. HugeTLB
	 * mappings are already 2 MiB by construction and need no advice.
	 */
	if (mode != MODE_HUGETLB &&
	    madvise(buf, bytes, mode == MODE_THP ? MADV_HUGEPAGE : MADV_NOHUGEPAGE) != 0)
		perror("  (madvise)");

	memset(buf, 0, bytes);		/* fault everything in up front */
	build_chain(buf, n_pages);

	long huge_kb = huge_backed_kb(buf, bytes);

	if (huge_kb_out)
		*huge_kb_out = huge_kb;

	/* Warm pass, not timed: settles page tables and caches. */
	for (k = 0; k < n_pages; k++)
		off = *(volatile size_t *)(buf + off);

	f0 = minor_faults();
	t0 = now_sec();
	for (k = 0; k < total; k++)
		off = *(volatile size_t *)(buf + off);
	t1 = now_sec();
	f1 = minor_faults();

	/* Consume `off` so the compiler cannot elide the chain. */
	if (off == (size_t)-1)
		fprintf(stderr, "unreachable %zu\n", off);

	double ns = (t1 - t0) * 1e9 / (double)total;

	printf("  %-22s %8.2f ns/access   %6.2f s   faults=%-8ld THP-backed=%ld/%zu KiB\n",
	       label, ns, t1 - t0, f1 - f0, huge_kb, bytes / 1024);
	munmap(buf, bytes);
	return ns;
}

static void report_thp_state(void)
{
	FILE *f = fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
	char line[256];

	if (f) {
		if (fgets(line, sizeof(line), f))
			printf("  THP policy         : %s", line);
		fclose(f);
	}
	f = fopen("/proc/meminfo", "r");
	if (f) {
		while (fgets(line, sizeof(line), f)) {
			if (!strncmp(line, "AnonHugePages:", 14) ||
			    !strncmp(line, "HugePages_Total:", 16) ||
			    !strncmp(line, "Hugepagesize:", 13))
				printf("  %s", line);
		}
		fclose(f);
	}
}

int main(int argc, char **argv)
{
	size_t mib = argc > 1 ? strtoul(argv[1], NULL, 10) : 256;
	size_t passes = argc > 2 ? strtoul(argv[2], NULL, 10) : 3;
	size_t bytes = mib * 1024 * 1024;

	bytes = (bytes / HUGE_2M) * HUGE_2M;	/* keep it huge-page aligned */
	if (bytes < HUGE_2M)
		bytes = HUGE_2M;

	printf("TLB benchmark: %zu MiB working set, %zu passes, dependent page chase\n",
	       bytes / (1024 * 1024), passes);
	report_thp_state();
	printf("\n");

	long kb_4k = -1, kb_thp = -1, kb_htlb = -1;

	rng_state = 0x2545F4914F6CDD1DULL;
	double t_4k = run_case("4 KiB pages", bytes, passes, MODE_4K, &kb_4k);

	rng_state = 0x2545F4914F6CDD1DULL;	/* identical access order */
	double t_thp = run_case("2 MiB THP", bytes, passes, MODE_THP, &kb_thp);

	rng_state = 0x2545F4914F6CDD1DULL;
	double t_htlb = run_case("2 MiB HugeTLB", bytes, passes, MODE_HUGETLB,
				 &kb_htlb);

	printf("\n");

	/*
	 * Only report a speedup for a mode the kernel actually honoured. Without
	 * this gate the benchmark would present measurement noise as a finding --
	 * which is precisely what happens on hosts where THP is silently off.
	 */
	int any = 0;

	if (t_thp > 0 && kb_thp > 0) {
		printf("  THP     : %.2fx vs 4 KiB  (%ld/%zu KiB promoted)\n",
		       t_4k / t_thp, kb_thp, bytes / 1024);
		any = 1;
	} else {
		printf("  THP     : INCONCLUSIVE -- kernel did not promote the range\n"
		       "            (AnonHugePages=%ld KiB). Both runs used 4 KiB pages.\n",
		       kb_thp);
	}

	if (t_htlb > 0 && kb_htlb > 0) {
		printf("  HugeTLB : %.2fx vs 4 KiB  (%ld KiB at 2 MiB page size)\n",
		       t_4k / t_htlb, kb_htlb);
		any = 1;
	} else if (t_htlb > 0) {
		printf("  HugeTLB : mapping succeeded but page size was not 2 MiB\n");
	}

	if (!any) {
		printf("\n  No huge-page mode was available on this host, so no TLB\n"
		       "  claim can be made from this run. On a real host:\n"
		       "      sudo scripts/setup_hugepages.sh 1024\n"
		       "  then re-run. Inside VMs/containers THP is often disabled.\n");
	} else {
		printf("\n  Numbers above are measured on this machine, not asserted.\n"
		       "  A dependent page chase is the worst case for the TLB; real\n"
		       "  training sees a smaller but same-signed effect.\n");
	}
	return 0;
}
