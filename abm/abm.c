/* GrammarABM: minimal spatial agent-based model implementing the cell-behaviour-grammar rules relevant to
 * cytotoxic attack (Johnson et al., Cell 2025, SI): effector attack with exponential duration, additive damage
 * with exponential repair, Hill-threshold apoptosis, speed arrest on contact, optional cytokine-licensed attack rates.
 * NOT PhysiCell: tumour cells are immobile and mechanics-free; periodic square box. Units: min, micrometre.
 * Build: gcc -O2 -shared -fPIC -o libabm.so abm.c -lm        */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t s[2]; } rng_t;
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(rng_t *r) {            /* xoroshiro128+ */
  const uint64_t s0 = r->s[0]; uint64_t s1 = r->s[1]; const uint64_t res = s0 + s1;
  s1 ^= s0; r->s[0] = rotl(s0, 24) ^ s1 ^ (s1 << 16); r->s[1] = rotl(s1, 37); return res; }
static inline double unif(rng_t *r) { return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }
static uint64_t splitmix(uint64_t *x) { uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }

/* parameter vector indices */
enum { P_L, P_DT, P_TEND, P_RC, P_S, P_TAUP, P_RHO, P_TATT, P_RAD, P_A0, P_AM, P_DH, P_H, P_R, P_K, P_RD,
       P_KP, P_C0, P_SM, P_ARR, P_INH, P_U0, P_U1, P_TSTOP, P_NP };
/* int params */
enum { I_NCLS, I_MODE, I_REC, I_SEED, I_NREC, I_NTUM0, I_NTUM1 };
/* stats vector */
enum { S_STARTS, S_TUMTIME, S_DEATHS, S_CONTACTS, S_ARRESTED, S_PMEAN, S_DIVS, S_ATTACKING, S_STEPS, S_EFFTIME, S_NS };

static inline double hazard(double D, const double *P) {
  double x = pow(D / P[P_DH], P[P_H]); return P[P_A0] + (P[P_AM] - P[P_A0]) * x / (1.0 + x); }

int run_abm(const double *P, const int *I, const double *cd, const int *cn,
            double *out_t, double *out_T, double *stats, double *hist, double *out_c) {
  const double L = P[P_L], dt = P[P_DT], Rc = P[P_RC];
  const int nsteps = (int)(P[P_TEND] / dt + 0.5), ncls = I[I_NCLS], mode = I[I_MODE], rec = I[I_REC];
  const double K = P[P_K];
  const int Tcap = (int)(1.6 * K) + 200;
  uint64_t seed = (uint64_t)I[I_SEED] * 7919ULL + 12345ULL; rng_t R; R.s[0] = splitmix(&seed); R.s[1] = splitmix(&seed);
  int nE = 0; for (int c = 0; c < ncls; c++) nE += cn[c];
  double *tx = malloc(Tcap * sizeof(double)), *ty = malloc(Tcap * sizeof(double)), *tD = malloc(Tcap * sizeof(double));
  int *tn = malloc(Tcap * sizeof(int)), *tty = malloc(Tcap * sizeof(int)), *nxt = malloc(Tcap * sizeof(int));
  double *ex = malloc(nE * sizeof(double)), *ey = malloc(nE * sizeof(double)), *evx = malloc(nE * sizeof(double)), *evy = malloc(nE * sizeof(double));
  int *ecl = malloc(nE * sizeof(int)), *etg = malloc(nE * sizeof(int));
  int ncell = (int)floor(L / Rc); if (ncell < 3) ncell = 3; double cs = L / ncell;
  int *head = malloc(ncell * ncell * sizeof(int));
  int *tcnt = calloc(Tcap, sizeof(int)); int *dead = malloc(Tcap * sizeof(int)); double *dnx = malloc(Tcap * sizeof(double)), *dny = malloc(Tcap * sizeof(double)); int *dpar = malloc(Tcap * sizeof(int));
  int nT = 0;
  for (int j = 0; j < 2; j++) for (int i = 0; i < I[I_NTUM0 + j]; i++) { tx[nT] = unif(&R) * L; ty[nT] = unif(&R) * L; tD[nT] = 0; tn[nT] = 0; tty[nT] = j; nT++; }
  { int e = 0; for (int c = 0; c < ncls; c++) for (int k = 0; k < cn[c]; k++, e++) {
      ex[e] = unif(&R) * L; ey[e] = unif(&R) * L; double an = 2 * M_PI * unif(&R); evx[e] = cos(an); evy[e] = sin(an); ecl[e] = c; etg[e] = -1; } }
  memset(stats, 0, S_NS * sizeof(double)); memset(hist, 0, 64 * sizeof(double));
  const double pend = 1.0 - exp(-dt / P[P_TATT]), pturn = 1.0 - exp(-dt / P[P_TAUP]);
  const double edec = exp(-P[P_RHO] * dt), arr2 = P[P_ARR] * P[P_ARR];
  int nrec = 0;
  for (int st = 0; st < nsteps; st++) {
    if (st % rec == 0 && nrec < I[I_NREC]) {
      int c0 = 0, c1 = 0; for (int i = 0; i < nT; i++) { if (tty[i] == 0) c0++; else c1++; }
      out_t[nrec] = st * dt; out_T[2 * nrec] = c0; out_T[2 * nrec + 1] = c1;
      out_c[3 * nrec] = stats[S_DEATHS]; out_c[3 * nrec + 1] = stats[S_DIVS]; out_c[3 * nrec + 2] = stats[S_ARRESTED]; nrec++; }
    if (nT == 0) { /* extinct: fill the rest */
      while (nrec < I[I_NREC]) { out_t[nrec] = (nrec) * rec * dt; out_T[2*nrec] = 0; out_T[2*nrec+1] = 0; out_c[3*nrec] = stats[S_DEATHS]; out_c[3*nrec+1] = stats[S_DIVS]; out_c[3*nrec+2] = stats[S_ARRESTED]; nrec++; } break; }
    /* grid */
    for (int g = 0; g < ncell * ncell; g++) head[g] = -1;
    for (int i = 0; i < nT; i++) { int gx = (int)(tx[i] / cs) % ncell, gy = (int)(ty[i] / cs) % ncell; int g = gy * ncell + gx; nxt[i] = head[g]; head[g] = i; }
    memset(tcnt, 0, nT * sizeof(int));
    /* cytokine pool */
    double Ppool = 0;
    if (mode == 1) { double SS = P[P_SM], SU = 0;
      for (int e = 0; e < nE; e++) SS += cd[6 * ecl[e] + 5];
      for (int i = 0; i < nT; i++) SU += (tty[i] == 0 ? P[P_U0] : P[P_U1]);
      Ppool = SS / (SS + SU + P[P_C0]); }
    stats[S_PMEAN] += Ppool;
    /* effectors */
    for (int e = 0; e < nE; e++) {
      if (etg[e] >= 0 && unif(&R) < pend) { tn[etg[e]]--; etg[e] = -1; }
      int gx = (int)(ex[e] / cs) % ncell, gy = (int)(ey[e] / cs) % ncell, c = 0;
      for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) {
        int g = ((gy + dy + ncell) % ncell) * ncell + ((gx + dx + ncell) % ncell);
        for (int i = head[g]; i >= 0; i = nxt[i]) {
          double ddx = fabs(tx[i] - ex[e]), ddy = fabs(ty[i] - ey[e]); if (ddx > L / 2) ddx = L - ddx; if (ddy > L / 2) ddy = L - ddy;
          if (ddx * ddx + ddy * ddy < Rc * Rc) {
            c++; tcnt[i]++;
            if (etg[e] < 0) {
              const double *cc = cd + 6 * ecl[e]; double ab = cc[tty[i]], am = cc[2 + tty[i]], lic = cc[4], a;
              if (mode == 1 && lic > 0.5) { double H = Ppool * Ppool / (Ppool * Ppool + P[P_KP] * P[P_KP]); a = ab + (am - ab) * H; } else a = ab;
              if (unif(&R) < 1.0 - exp(-a * dt)) { etg[e] = i; tn[i]++; stats[S_STARTS] += 1; }
            } } } }
      stats[S_CONTACTS] += c; if (c > 0) stats[S_ARRESTED] += 1; if (etg[e] >= 0) stats[S_ATTACKING] += 1;
      if (unif(&R) < pturn) { double an = 2 * M_PI * unif(&R); evx[e] = cos(an); evy[e] = sin(an); }
      double f = arr2 / (arr2 + (double)c * c), sp = P[P_S] * f * dt;
      ex[e] += evx[e] * sp; ey[e] += evy[e] * sp; ex[e] -= L * floor(ex[e] / L); ey[e] -= L * floor(ey[e] / L);
    }
    stats[S_EFFTIME] += nE;
    /* tumour: damage, death, division */
    int nd = 0, nn = 0; double Tpop = nT;
    for (int i = 0; i < nT; i++) {
      { int hc = tcnt[i] > 31 ? 31 : tcnt[i]; hist[hc] += 1; int ha = tn[i] > 31 ? 31 : tn[i]; hist[32 + ha] += 1; }
      tD[i] = tD[i] * edec + (P[P_RAD] * tn[i] / P[P_RHO]) * (1.0 - edec);
      if (unif(&R) < 1.0 - exp(-hazard(tD[i], P) * dt)) { dead[nd++] = i; continue; }
      if (Tpop < K && unif(&R) < 1.0 - exp(-P[P_R] * (1.0 - Tpop / K) * dt)) {
        double an = 2 * M_PI * unif(&R), rr = P[P_RD] * sqrt(unif(&R));
        dnx[nn] = tx[i] + rr * cos(an); dny[nn] = ty[i] + rr * sin(an); dpar[nn] = i; nn++; }
    }
    stats[S_TUMTIME] += nT * dt; stats[S_DEATHS] += nd; stats[S_DIVS] += nn;
    /* daughters first (parents' indices still valid) */
    int base = nT; double inh = P[P_INH];
    for (int k = 0; k < nn && base < Tcap; k++, base++) {
      tx[base] = dnx[k] - L * floor(dnx[k] / L); ty[base] = dny[k] - L * floor(dny[k] / L);
      tD[base] = inh > 0.5 ? tD[dpar[k]] : 0.0; tn[base] = 0; tty[base] = tty[dpar[k]]; }
    if (inh < 0.5) for (int k = 0; k < nn; k++) tD[dpar[k]] = 0.0;      /* reset model: both daughters at rest */
    nT = base;
    /* deaths: descending order, swap with last */
    for (int k = nd - 1; k >= 0; k--) {
      int i = dead[k], last = nT - 1;
      for (int e = 0; e < nE; e++) if (etg[e] == i) etg[e] = -1;
      if (i != last) {
        for (int e = 0; e < nE; e++) if (etg[e] == last) etg[e] = i;
        tx[i] = tx[last]; ty[i] = ty[last]; tD[i] = tD[last]; tn[i] = tn[last]; tty[i] = tty[last]; }
      nT--; }
    /* tn consistency for the moved/killed targets is maintained through etg bookkeeping above */
    stats[S_STEPS] += 1;
    if (P[P_TSTOP] > 0 && nT >= (int)P[P_TSTOP]) break;     /* optional early stop: irreversible escape (default off) */
  }
  while (nrec < I[I_NREC]) { int c0 = 0, c1 = 0; for (int i = 0; i < nT; i++) { if (tty[i] == 0) c0++; else c1++; }
    out_t[nrec] = nrec * rec * dt; out_T[2 * nrec] = c0; out_T[2 * nrec + 1] = c1; out_c[3*nrec] = stats[S_DEATHS]; out_c[3*nrec+1] = stats[S_DIVS]; out_c[3*nrec+2] = stats[S_ARRESTED]; nrec++; }
  free(tx); free(ty); free(tD); free(tn); free(tty); free(nxt); free(ex); free(ey); free(evx); free(evy); free(ecl); free(etg);
  free(head); free(tcnt); free(dead); free(dnx); free(dny); free(dpar);
  return nT;
}
