# Nonconvex stochastic gradient sampling at second order accuracy via noise correction

[![arXiv](https://img.shields.io/badge/arXiv-2612.02923-b31b1b.svg)](https://arxiv.org/abs/2612.02923)
[![Paper: CC BY 4.0](https://img.shields.io/badge/Paper-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](Codes/LICENSE)
[![Julia 1.13.4](https://img.shields.io/badge/Julia-1.13.4-9558B2.svg)](https://julialang.org)
[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB.svg)](https://www.python.org)

The manuscript and the source code for the numerical experiments of the paper *Nonconvex Stochastic Gradient Sampling
at Second Order Accuracy via Noise Correction* by Xuda Ye, Yuliang Wang, Guang Lin and Cindy Xiangrui Kong.

## The integrator

The overdamped Langevin dynamics

$$
\mathrm{d}X_t = -\nabla U(X_t)\,\mathrm{d}t + \sqrt{2}\,\mathrm{d}B_t
$$

has the invariant distribution $\pi(x) \propto e^{-U(x)}$. With a batch $\boldsymbol{\xi}_k = (\xi_k^{(1)}, \dots, \xi_k^{(P)})$
of $P \ge 2$ independent stochastic gradients, let $\hat g_P(x;\boldsymbol{\xi}_k)$ be the batch gradient and let

$$
\hat{\mathcal C}_P(x;\boldsymbol{\xi}_k) := \frac{1}{P(P - 1)} \sum_{p=1}^P \bigl(g(x;\xi_k^{(p)}) - \hat g_P(x;\boldsymbol{\xi}_k)\bigr)^{\otimes 2}
$$

be the unbiased batch estimate of the batch-gradient covariance $\mathcal C(x)/P$. Given a scalar noise corrector
$\mathcal S_h : [0,\infty) \to \mathbb R$ acting on the eigenvalues of $\hat{\mathcal C}_P$, the noise-corrected
stochastic gradient Leimkuhler–Matthews (NC-SGLM) integrator multiplies the injected Gaussian noise of SGLM by the
noise factor $\mathcal S_h(\hat{\mathcal C}_P(Y_k;\boldsymbol{\xi}_k))$:

$$
Z_k = Y_k + \sqrt{\frac{h}{2}}\,\chi_k , \qquad
Y_{k+1} = Y_k - h\,\hat g_P(Z_k;\boldsymbol{\xi}_k) + \sqrt{2h}\,\mathcal S_h\bigl(\hat{\mathcal C}_P(Y_k;\boldsymbol{\xi}_k)\bigr)\chi_k ,
$$

where $(\chi_k)_{k \ge 0}$ are independent $\mathcal N(0, I_d)$ vectors and $(Z_k)_{k \ge 0}$ are the samples. Three
bounded noise correctors satisfy the polynomial bound of the paper:

$$
\mathcal S_h^{\mathrm{RC}}(\lambda) = \Bigl(1 - \frac{h\lambda}{2}\Bigr)_+^{1/2} , \qquad
\mathcal S_h^{\mathrm{SC}}(\lambda) = \Bigl(1 - \frac{h\lambda}{4}\Bigr)_+ , \qquad
\mathcal S_h^{\mathrm{IC}}(\lambda) = \Bigl(1 + \frac{h\lambda}{4}\Bigr)^{-1} ,
$$

alongside the linear covariance correction $\mathcal S_h^{\mathrm{CC}}(\lambda) = 1 - \frac{h\lambda}{4}$.

## Main results

- For nonconvex potentials that are strongly convex outside a ball, every noise corrector satisfying the polynomial
  bound, every batch size $P \ge 2$, and smooth test functions $f$, the mean square error (MSE) of the time average of
  $N$ samples of NC-SGLM is bounded by $C\bigl(\frac{1}{Nh} + h^4\bigr)$, where $C$ is independent of $N$, $h$, $P$,
  and the noise corrector. Reaching an MSE of $\varepsilon^2$ therefore requires $N = \mathcal O(\varepsilon^{-5/2})$
  steps, compared to $\mathcal O(\varepsilon^{-3})$ for SGLD.
- The weak error of NC-SGLM against the overdamped Langevin dynamics is bounded uniformly in time, and its numerical
  bias satisfies $|\pi_h(f) - \pi(f) - h^2 \mathsf K^{\mathrm{LM}}(f)| \le C(h^2/P + h^3)$.
- Under Gaussian gradient noise and an additional polynomial bound on $\mathcal S_h^2$, the $h^2$ bias coefficient
  splits explicitly as $\mathsf K^{\mathrm{LM}}(f) + \mathsf K^{\mathrm{SG}}(f)/P$, separating the full-gradient LM
  discretization term from the noise-correction term.
- Across 1D double-well verification, a 4D Gaussian mixture, 5D Bayesian logistic regression (UCI Banknote), and a
  4,096-dimensional Bayesian image deblurring problem, noise correction reduces the bias and error of SGLM.

## Earlier work

The analysis builds on the SGLM integrator and modified discrete Poisson equation of *Stochastic Gradient
Leimkuhler–Matthews Integrator with Second Order Discretization Error* (X. Ye, Y. Wang, G. Lin and C. X. Kong),
whose manuscript and code are in the repository [Poisson-SGLM](https://github.com/xuda-ye-math/Poisson-SGLM), and
*Mean Square Error Analysis of Stochastic Runge–Kutta Integrators* (X. Ye), in
[Poisson-Overdamped](https://github.com/xuda-ye-math/Poisson-Overdamped).

## The paper

`Paper/` holds the manuscript:

- `main.pdf`, the compiled manuscript;
- `main.tex`, which includes `deblurring.tex` (Section 5.4) and `appendix.tex` (the proofs) by `\input`;
- `references.bib` and `main.bbl`, the bibliography compiled by BibTeX with the style `plainnat`;
- `figures/`, the figures of Section 5: `bias_uniform.pdf` and `bias_nonuniform.pdf` are written by
  `Codes/verify_coefficient/plot_bias.py`, `bias_mixture_g.pdf` by `Codes/gaussian_mixture/plot_bias.py`,
  `bias_banknote.pdf` by `Codes/banknote/plot_bias.py`, and `deblurring_illustration.pdf` and
  `deblurring_accuracy.pdf` by `Codes/deblurring/scripts/05_plot.py`.

## Repository layout

```text
Paper/                         The manuscript: main.pdf, its LaTeX source, bibliography and figures
Codes/
├── LICENSE                    MIT license
├── noise_factor.jl            Shared Julia implementations of the RC, SC, IC and CC noise factors
├── noise_factor_test.jl       Unit tests for noise_factor.jl
├── verify_coefficient/        Section 5.1  Verifying the h^2 bias coefficients in a 1D double-well distribution
├── gaussian_mixture/          Section 5.2  Comparing the bias in a 4D Gaussian mixture distribution
├── banknote/                  Section 5.3  Comparing the noise correctors in 5D Bayesian logistic regression
└── deblurring/                Section 5.4  Comparing CC-SGLM and CC-SGLD in Bayesian image deblurring (d = 4096)
```

Each folder has its own `README.md` with the experimental setting, the commands in the order they are run, and the
files they write:

- Sections 5.1 to 5.3 compute in Julia (`Project.toml` and `Manifest.toml` where packages are needed) and use Python
  with NumPy and Matplotlib for the summary tables and figures.
- Section 5.4 is a Python package using NumPy/SciPy for the four stochastic-gradient samplers and JAX/NumPyro for the
  NUTS reference; `Codes/deblurring/environment.yml` creates its conda environment.

The large saved numerical outputs (simulation chains, NUTS draw archives, and four-method deblurring summaries) are not
included in the repository; the scripts of each folder regenerate them.
