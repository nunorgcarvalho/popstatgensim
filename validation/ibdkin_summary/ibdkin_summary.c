/* Aggregate an IBDkin .kinship file (read from stdin, decompressed) into per-participant
 * closest-relative shares and relationship-class counts. Prints aggregates only (JSON).
 *
 * Usage: pigz -dc X.kinship.gz | ibdkin_summary IND_FILE [GENOME_CM]
 *   IND_FILE   one participant id per line (the denominator; ids as in the kinship file)
 *   GENOME_CM  haploid map length used to turn kinship into cM (default 3562)
 *
 * Kinship-equivalent total IBD of a pair = 4 * kinship * GENOME_CM
 * (= (IBD1 + 2 IBD2) x map length, the summed haplotype-segment length).
 * Classes use KING's bounds 2^-(k+0.5) for degree k (MZ >= 2^-1.5).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define HBITS 21
#define HSIZE (1u << HBITS)
#define NCLASS 8  /* 0 MZ, 1..6 degree, 7 below 6th */
static char **keys; static int32_t *vals;

static uint64_t fnv(const char *s, size_t n) { uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; } return h; }
static int32_t lookup(const char *s, size_t n, int insert, int32_t v) {
  uint64_t h = fnv(s, n) & (HSIZE - 1);
  while (keys[h]) { if (strlen(keys[h]) == n && !memcmp(keys[h], s, n)) return vals[h]; h = (h + 1) & (HSIZE - 1); }
  if (!insert) return -1;
  keys[h] = strndup(s, n); vals[h] = v; return v;
}
static int cls(double k) {
  static const double b[7] = {0.35355339, 0.17677670, 0.08838835, 0.04419417, 0.02209709, 0.01104854, 0.00552427};
  for (int c = 0; c < 7; c++) if (k >= b[c]) return c;
  return 7;
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s IND_FILE [GENOME_CM]\n", argv[0]); return 2; }
  double L = argc > 2 ? atof(argv[2]) : 3562.0;
  keys = calloc(HSIZE, sizeof(char *)); vals = calloc(HSIZE, sizeof(int32_t));
  FILE *fi = fopen(argv[1], "r"); if (!fi) { perror("ind"); return 2; }
  char line[4096]; int32_t n = 0;
  while (fgets(line, sizeof line, fi)) { size_t m = strcspn(line, "\r\n\t "); if (!m) continue;
    if (lookup(line, m, 0, 0) < 0) lookup(line, m, 1, n++); }
  fclose(fi);
  double *best = calloc(n, sizeof(double));
  int32_t (*cnt)[NCLASS] = calloc(n, sizeof *cnt);
  uint64_t pairs = 0, skipped = 0, pc[NCLASS] = {0}, deg_col[6] = {0}; /* IBDkin degree 0,1,2,3,>3,other */
  while (fgets(line, sizeof line, stdin)) {
    char *f[8]; int nf = 0; char *p = line; f[nf++] = p;
    while (*p && nf < 8) { if (*p == '\t') { *p = 0; f[nf++] = p + 1; } p++; }
    if (nf < 8) continue;
    if (!strcmp(f[0], "ID1")) continue;
    int32_t a = lookup(f[0], strlen(f[0]), 0, 0), b = lookup(f[1], strlen(f[1]), 0, 0);
    if (a < 0 || b < 0) { skipped++; continue; }
    double k = atof(f[6]); pairs++;
    double t = 4.0 * k * L;
    if (t > best[a]) best[a] = t;
    if (t > best[b]) best[b] = t;
    int c = cls(k); pc[c]++; cnt[a][c]++; cnt[b][c]++;
    char *d = f[7]; d[strcspn(d, "\r\n")] = 0;
    if (!strcmp(d, ">3")) deg_col[4]++; else if (d[0] >= '0' && d[0] <= '3' && !d[1]) deg_col[d[0] - '0']++; else deg_col[5]++;
  }
  static const double T[] = {20, 40, 56.6, 100, 150, 226.5, 300, 400, 630, 1000, 1700, 3000};
  int nt = sizeof T / sizeof T[0];
  printf("{\n \"n\": %d,\n \"genome_cm\": %.1f,\n \"pairs\": %llu,\n \"pairs_skipped_not_in_ind\": %llu,\n", n, L,
         (unsigned long long)pairs, (unsigned long long)skipped);
  printf(" \"closest_share\": {");
  for (int i = 0; i < nt; i++) { long c = 0; for (int32_t j = 0; j < n; j++) c += best[j] >= T[i];
    printf("%s\"%g\": %.5f", i ? ", " : "", T[i], (double)c / n); }
  printf("},\n");
  static const char *nm[NCLASS] = {"MZ", "deg1", "deg2", "deg3", "deg4", "deg5", "deg6", "below6"};
  printf(" \"pairs_by_class\": {");
  for (int c = 0; c < NCLASS; c++) printf("%s\"%s\": %llu", c ? ", " : "", nm[c], (unsigned long long)pc[c]);
  printf("},\n \"ibdkin_degree_column\": {\"0\": %llu, \"1\": %llu, \"2\": %llu, \"3\": %llu, \">3\": %llu, \"other\": %llu},\n",
         (unsigned long long)deg_col[0], (unsigned long long)deg_col[1], (unsigned long long)deg_col[2],
         (unsigned long long)deg_col[3], (unsigned long long)deg_col[4], (unsigned long long)deg_col[5]);
  printf(" \"per_participant\": {");
  for (int c = 0; c < NCLASS; c++) { long any = 0; double tot = 0; int mx = 0;
    for (int32_t j = 0; j < n; j++) { any += cnt[j][c] > 0; tot += cnt[j][c]; if (cnt[j][c] > mx) mx = cnt[j][c]; }
    printf("%s\"%s\": {\"share_with_any\": %.5f, \"mean\": %.4f}", c ? ", " : "", nm[c], (double)any / n, tot / n); }
  printf("},\n");
  /* class of each participant's closest relative (by its kinship-equivalent total) */
  long cc[NCLASS + 1] = {0};
  for (int32_t j = 0; j < n; j++) { if (best[j] <= 0) { cc[NCLASS]++; continue; } cc[cls(best[j] / (4.0 * L))]++; }
  printf(" \"closest_class_share\": {");
  for (int c = 0; c < NCLASS; c++) printf("%s\"%s\": %.5f", c ? ", " : "", nm[c], (double)cc[c] / n);
  printf(", \"none\": %.5f}\n}\n", (double)cc[NCLASS] / n);
  return 0;
}
