"""All settings of the Bayesian experiment, with the reasons for each choice.

Every number that ends up in the report is defined here, so Section 3 can cite
this file and the report and the code cannot drift apart.
"""

from dataclasses import dataclass, field, asdict
from math import gamma as gamma_fn, pi


@dataclass(frozen=True)
class PriorConfig:
    """Prior scales shared by the data generator and both posteriors.

    gamma : Laplace scale (cm^-3). Under the nonnegative weighted Laplace prior
        c_i ~ Exp(mean gamma / w_i), so gamma is the expected concentration of
        the most stable state (w_i = 1). Same value as the deterministic study.
    sigma : noise standard deviation (cm^-1), known (Assumption 2.3).
    beta : inverse-gamma shape of the hierarchical prior. beta = 1 is the
        course default (lecture notes, Section 3.3): the marginal prior of c_i
        is a half Student-t with 2 beta = 2 degrees of freedom, heavy-tailed
        and sparsity promoting.
    vartheta : chosen per state ("matched") so that the hierarchical prior has
        the same prior mean as the Laplace prior, E[c_i] = gamma / w_i. With
        c | theta ~ HN(0, theta) and theta ~ InvGamma(beta, vartheta),
        E[c_i] = sqrt(2 vartheta_i / pi) Gamma(beta - 1/2) / Gamma(beta), hence
            vartheta_i = (pi / 2) (gamma / w_i)^2 (Gamma(beta) / Gamma(beta - 1/2))^2,
        which is (gamma / w_i)^2 / 2 for beta = 1. Both priors then encode the
        same formation-energy physics on average and differ only in shape:
        exponential tails (Laplace) versus t_2 tails (hierarchical).
    """

    gamma: float = 1e18
    sigma: float = 0.1
    beta: float = 1.0

    def vartheta(self, weights):
        if self.beta <= 0.5:
            raise ValueError("beta must exceed 1/2 for a finite prior mean")
        factor = (pi / 2) * (gamma_fn(self.beta) / gamma_fn(self.beta - 0.5)) ** 2
        return factor * (self.gamma / weights) ** 2


@dataclass(frozen=True)
class IASConfig:
    """Iterative alternating scheme (lecture notes, Algorithm 3.14).

    Started at the hyper-prior mode theta_i = vartheta_i / (beta + 1) as in the
    notes ("nothing is present" start). Stops when the relative decrease of
    the objective J falls below tol, or after max_iter alternations.
    """

    tol: float = 1e-9
    max_iter: int = 500
    qp_tol: float = 1e-10      # projected-gradient tolerance of the x-step


@dataclass(frozen=True)
class NutsConfig:
    """CmdStan NUTS settings and why.

    chains = 4: the minimum the notes recommend for R-hat (Section 4.6); the
        chains run in parallel and start from dispersed points around the MAP.
    iter_warmup = 1000: Stan's default. Warm-up adapts the step size and a
        diagonal mass matrix; 1000 iterations are enough for a diagonal metric
        after column scaling has removed the bulk of the scale differences.
    iter_sampling = 1000 per chain (4000 draws): enough for ESS > 400 on every
        reported quantity if the autocorrelation time is below 10. If the
        diagnostics fail, rerun with more iterations (--iter-sampling).
    adapt_delta = 0.9 (Laplace) / 0.95 (hierarchical): target acceptance rate
        during adaptation (default 0.8). Larger values give smaller steps, which
        avoid divergences near the boundary c = 0 (after Stan's log transform
        this is a long tail) and in the remains of the funnel. The cost is
        roughly 20-50 % more gradients per draw.
    max_treedepth = 12 (default 10): states whose spectra have cosine
        similarity > 0.999 create long, narrow ridges in the posterior, along
        which NUTS needs long trajectories. Depth 12 allows 4096 leapfrog steps;
        the fraction of saturated trees is reported.
    metric = "diag_e": a dense metric has n^2 = 2.4e6 entries for n = 1534 and
        would need far more warm-up draws than n to estimate.
    init_spread: chains start at MAP * exp(init_spread * N(0, 1)) per
        component (dispersed starts, Section 4.6); components at zero start at
        their prior mean instead.
    sig_figs: CSV precision; 10 digits keep tiny concentrations and avoid
        ties in the rank-based diagnostics.
    save_warmup: keep warm-up draws so that the cost (leapfrog steps =
        gradient evaluations) can be counted for warm-up and sampling.
    """

    chains: int = 4
    iter_warmup: int = 1000
    iter_sampling: int = 1000
    adapt_delta: float = 0.9
    max_treedepth: int = 12
    metric: str = "diag_e"
    init_spread: float = 0.5
    sig_figs: int = 10
    save_warmup: bool = True
    seed: int = 20261202
    show_progress: bool = False

    def for_prior(self, prior):
        """Return a copy with the prior-specific adapt_delta."""
        delta = 0.95 if prior.startswith("hierarchical") else self.adapt_delta
        return NutsConfig(**{**asdict(self), "adapt_delta": max(delta, self.adapt_delta)})


@dataclass(frozen=True)
class DiagnosticThresholds:
    """Pass criteria from the notes (Section 4.6, [118])."""

    rhat: float = 1.01
    ess: float = 400.0


@dataclass(frozen=True)
class SummaryConfig:
    """How posterior samples are turned into reported numbers.

    present_share : a state is present in a draw if it carries at least this
        share of the total absorption, ||a_i|| c_i >= share * sum_j ||a_j|| c_j,
        the same rule as Table 1. Since ||a_i|| c_i = x_i (the column-scaled
        coefficient), this is a one-line test per draw.
    present_prob : a state is reported as present if P(present | S) >= this.
    level : credible level of the main intervals (equal-tailed).
    floor : concentrations below this (cm^-3) are drawn at the floor in
        logarithmic plots, as in the deterministic figures.
    """

    present_share: float = 1e-3
    present_prob: float = 0.5
    level: float = 0.95
    floor: float = 1e10
    cluster_cos: float = 0.999


@dataclass(frozen=True)
class CoverageConfig:
    """Coverage / simulation-based calibration (notes, Section 4.6).

    reps = 100: binomial Monte Carlo error sqrt(0.95 * 0.05 / 100) = 2.2 % at
        the 95 % level.
    max_logw = 20: coverage is run on the states with log w_i < 20 only. The
        others have prior mean below gamma e^-20 = 2e9 cm^-3, far below the
        detection floor, so they carry no information about the sampler; the
        reduction makes 100 full NUTS runs affordable. With the shipped data
        this keeps 41 of 1534 states. Set None to use all states.
    iter_warmup / iter_sampling = 500 / 500 per chain: 2000 draws, enough for
        the rank statistic on L = 99 thinned draws if ESS > 100.
    levels : nominal levels of the calibration curve.
    n_ranks = 99 : draws used for the rank statistic (thinned evenly).
    """

    reps: int = 100
    max_logw: float | None = 20.0
    iter_warmup: int = 500
    iter_sampling: int = 500
    levels: tuple = (0.5, 0.8, 0.9, 0.95)
    n_ranks: int = 99
    seed: int = 7


@dataclass
class ExperimentConfig:
    prior: PriorConfig = field(default_factory=PriorConfig)
    ias: IASConfig = field(default_factory=IASConfig)
    nuts: NutsConfig = field(default_factory=NutsConfig)
    thresholds: DiagnosticThresholds = field(default_factory=DiagnosticThresholds)
    summary: SummaryConfig = field(default_factory=SummaryConfig)
    coverage: CoverageConfig = field(default_factory=CoverageConfig)

    def as_dict(self):
        return asdict(self)
