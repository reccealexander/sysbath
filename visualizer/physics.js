/* Golden-rule model of the single-ancilla system-bath protocol (arXiv:2508.05703).
 *
 * Same formulas as sysbath/toy.py, generalised to a system with levels E[0..n-1]
 * where every pair of levels is coupled with |A_ij|^2 = 1.
 *
 * Per round, with bath frequency w and ancilla starting in |a>, a jump i -> j
 * (dE = E[j] - E[i]) happens with probability
 *   a = 0 (ancilla absorbs w):  K(w + dE)
 *   a = 1 (ancilla emits w):    K(w - dE)
 * where K(d) = alpha^2 * 2 sqrt(2 pi) * sigma * exp(-2 sigma^2 d^2)
 * is the squared Fourier transform of the Gaussian pulse.
 *
 * Loaded as a classic <script> in the browser (window.Physics) and via
 * require() in node for the cross-check against the Python code.
 */
(function (root) {
  "use strict";
  const PREF = 2 * Math.sqrt(2 * Math.PI);

  function K(delta, alpha, sigma) {
    return alpha * alpha * PREF * sigma * Math.exp(-2 * sigma * sigma * delta * delta);
  }

  /** Probability the ancilla starts in |1>, for rho_E ∝ exp(beta w Z / 2). */
  function p1(omega, beta) {
    return Number.isFinite(beta) ? 1 / (1 + Math.exp(beta * omega)) : 0;
  }

  /** Quadrature for g(w): midpoint rule on uniform [0, omegaMax], or a single fixed w. */
  function omegaGrid(cfg) {
    if (cfg.mode === "fixed") return { w: [cfg.omega], wt: [1] };
    const n = cfg.nOmega || Math.max(200, Math.ceil(20 * cfg.sigma * cfg.omegaMax));
    const w = new Float64Array(n), wt = new Float64Array(n).fill(1 / n);
    for (let k = 0; k < n; k++) w[k] = ((k + 0.5) * cfg.omegaMax) / n;
    return { w, wt };
  }

  /** R[i][j]: probability per round of jumping i -> j, averaged over w and the ancilla state. */
  function rateMatrix(E, cfg) {
    const n = E.length, { w, wt } = omegaGrid(cfg);
    const R = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const dE = E[j] - E[i];
        let s = 0;
        for (let k = 0; k < w.length; k++) {
          const q1 = p1(w[k], cfg.beta);
          s += wt[k] * ((1 - q1) * K(w[k] + dE, cfg.alpha, cfg.sigma) + q1 * K(w[k] - dE, cfg.alpha, cfg.sigma));
        }
        R[i][j] = s;
      }
    return R;
  }

  /** Row-stochastic transition matrix for one round (populations only). */
  function transitionMatrix(R) {
    const n = R.length;
    return R.map((row, i) => {
      const P = Float64Array.from(row);
      P[i] = 1 - row.reduce((a, b) => a + b, 0);
      return P;
    });
  }

  function matmul(A, B) {
    const n = A.length, C = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++)
      for (let k = 0; k < n; k++) {
        const a = A[i][k];
        if (a !== 0) for (let j = 0; j < n; j++) C[i][j] += a * B[k][j];
      }
    return C;
  }

  function step(p, P) {
    const n = p.length, q = new Float64Array(n);
    for (let i = 0; i < n; i++) if (p[i] !== 0) for (let j = 0; j < n; j++) q[j] += p[i] * P[i][j];
    return q;
  }

  /** Fixed point of the chain: rows of P^(2^40) all converge to it. */
  function stationary(P) {
    let A = P;
    for (let k = 0; k < 40; k++) {
      A = matmul(A, A);
      for (const row of A) { const s = row.reduce((a, b) => a + b, 0); for (let j = 0; j < row.length; j++) row[j] /= s; }
    }
    const pi = Float64Array.from(A[0]);
    const s = pi.reduce((a, b) => a + b, 0);
    return pi.map((x) => x / s);
  }

  /** |second eigenvalue| of P via Gelfand's formula on M = P - 1 pi^T, with log-scaled squaring. */
  function secondEigenvalue(P, pi) {
    const n = P.length;
    let M = P.map((row) => row.map((x, j) => x - pi[j]));
    let logScale = 0;
    const KMAX = 40;
    for (let k = 0; k < KMAX; k++) {
      M = matmul(M, M);
      logScale *= 2;
      let norm = 0;
      for (const row of M) for (const x of row) norm = Math.max(norm, Math.abs(x));
      if (norm === 0 || !Number.isFinite(norm)) return 0;
      for (const row of M) for (let j = 0; j < n; j++) row[j] /= norm;
      logScale += Math.log(norm);
    }
    return Math.exp(logScale / 2 ** KMAX);
  }

  function gibbs(E, beta) {
    const emin = Math.min(...E);
    const wts = E.map((e) => (Number.isFinite(beta) ? Math.exp(-beta * (e - emin)) : e === emin ? 1 : 0));
    const s = wts.reduce((a, b) => a + b, 0);
    return wts.map((x) => x / s);
  }

  function tvDistance(p, q) {
    let s = 0;
    for (let i = 0; i < p.length; i++) s += Math.abs(p[i] - q[i]);
    return 0.5 * s;
  }

  /** Everything the visualizer needs for one setting. */
  function analyze(E, cfg) {
    const R = rateMatrix(E, cfg);
    const P = transitionMatrix(R);
    const pi = stationary(P);
    const lam2 = secondEigenvalue(P, pi);
    const target = gibbs(E, cfg.beta);
    return { R, P, pi, gap: 1 - lam2, target, fixedPointError: tvDistance(pi, target) };
  }

  /** Predicted distribution vs round, starting with everything in the top level. */
  function relaxationCurve(E, P, target, nRounds, nPoints) {
    const n = E.length;
    let p = new Float64Array(n);
    p[E.indexOf(Math.max(...E))] = 1;
    const stride = Math.max(1, Math.floor(nRounds / nPoints));
    const rounds = [0], dist = [tvDistance(p, target)];
    for (let r = 1; r <= nRounds; r++) {
      p = step(p, P);
      if (r % stride === 0) { rounds.push(r); dist.push(tvDistance(p, target)); }
    }
    return { rounds, dist };
  }

  /** Rounds until the chain is within eps of its own fixed point, from the top level. */
  function roundsToSettle(E, P, pi, eps, cap) {
    let p = new Float64Array(E.length);
    p[E.indexOf(Math.max(...E))] = 1;
    for (let r = 1; r <= cap; r++) {
      p = step(p, P);
      if (tvDistance(p, pi) < eps) return r;
    }
    return Infinity;
  }

  const api = { K, p1, omegaGrid, rateMatrix, transitionMatrix, stationary, secondEigenvalue,
    gibbs, tvDistance, analyze, relaxationCurve, roundsToSettle, step };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Physics = api;
})(typeof window !== "undefined" ? window : globalThis);
