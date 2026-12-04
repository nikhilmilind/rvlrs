r'''Standardized rare-variant logistic regression summary statistics.

Provides a single class, `ScoreSumStats`, that holds standardized score test summary 
statistics produced by various burden testing software.

The summary statistics are assumed to come from a score test at the null, which is what
tools like `regenie` report by default for speed. Firth-corrected genes are mapped back
to estimates of their score summary statistics.

Two importers are provided. `from_regenie_output` reads `regenie` output, selects a mask
from the `ALLELE1` column, and detects Firth correction from the discrepancy between the
reported `CHISQ` and the Wald statistic. `from_backman_output` reads the GWAS-catalog
format of Backman *et al.*, where no `CHISQ` column is available and Firth correction has
to be inferred from p-values alone, which is coarse enough to miss some markers.

The parameters the likelihood is evaluated at live here as well. `fit_contingency_counts`
recovers the contingency count `A` of every marker and the mean covariate value
`eta_bar_hat` of its carriers, which is everything the zeroth-order APLL needs. The
global parameters, the prevalence `omega_hat` and the covariate value variance
`sigma2_eta_hat`, are only needed for the EB APLL. Once the contingency counts are set,
`fit_global_params` estimates them by the method of moments. If the contingency counts
are suspect, `score.ScoreGMM` estimates them by a Gaussian mixture instead, which does not
use them. They can also be assigned directly if they are already known.

!!! warning "Order of Summary Statistics"

    Markers are re-sorted by effect size on construction.

Examples:
    Read `regenie` output for one mask, discard the raw statistics, and keep only the
    corrected statistics:

    ```py
    _, sum_stats = ScoreSumStats.from_regenie_output(
        'data/pheno1.regenie.gz', mask='M1.0.01', firth=True
    )

    sum_stats.fit_contingency_counts()
    sum_stats.fit_global_params()
    ```

    Or build the object directly, from whatever the statistics were stored as:

    ```py
    sum_stats = ScoreSumStats(marker, chrom, beta_hat, se_hat, R, n=468_988)
    ```
'''

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import pandas as pd
import scipy as sp

AUTOSOMES: tuple[str, ...] = tuple(str(c) for c in range(1, 23))
r'''The chromosome codes that the package treats as autosomal.'''

X_CHROMOSOME: str = 'X'
r'''The chromosome code that the package uses for the sex chromosome.'''

CHROMOSOMES: tuple[str, ...] = AUTOSOMES + (X_CHROMOSOME,)
r'''Every chromosome code the package recognizes.'''

UNSUPPORTED_CHROMOSOME: str = ''
r'''The code `_normalize_chrom` returns for a chromosome the package does not support.'''

_NO_GLOBAL_PARAM_MARKERS = (
    'No marker is left to fit the global parameters on. Raise inf_R, or check that the '
    'markers are not all on the X chromosome.'
)


def _normalize_chrom(chrom):

    r'''Standardizes chromosome codes to the representation the package uses.

    Chromosomes are represented as strings throughout the package, `'1'` through `'22'`
    for the autosomes and `'X'` for the sex chromosome. Input files code them in many
    ways, so integers, floats, `chr`-prefixed strings, and either of `23` or `X` for the
    sex chromosome are all accepted and mapped onto that representation.

    Only the autosomes and the X chromosome are recognized, since those are the only
    chromosomes the likelihood is defined for. Anything else comes back as
    `UNSUPPORTED_CHROMOSOME`, which is what `ScoreSumStats` drops on.

    Args:
        chrom (array_like): The chromosome of each marker, in any of the accepted codings.

    Returns:
        chrom (numpy.ndarray): The standardized chromosome codes, as strings, with
            `UNSUPPORTED_CHROMOSOME` wherever the code is not one the package supports.

    Examples:
        ```py
        _normalize_chrom([1, 23, 'chrX', 'X', '7', 'Y'])
        # array(['1', 'X', 'X', 'X', '7', ''], dtype='<U2')
        ```
    '''

    raw = np.asarray(chrom).reshape(-1)
    standardized = np.empty(raw.shape, dtype='<U2')

    for i, value in enumerate(raw):

        token = str(value).strip()

        if token.lower().startswith('chr'):
            token = token[3:]

        # Numeric codings arrive as 23 or as 23.0, depending on the column dtype.
        try:
            if float(token).is_integer():
                token = str(int(float(token)))
        except ValueError:
            pass

        if token == '23' or token.upper() == X_CHROMOSOME:
            token = X_CHROMOSOME

        standardized[i] = token if token in CHROMOSOMES else UNSUPPORTED_CHROMOSOME

    return standardized


class ScoreSumStats:

    r'''Representation of logistic regression summary statistics.

    A standardized representation of score-based logistic regression summary statistics.

    Attributes:
        marker (numpy.array): Set of marker IDs.
        chrom (numpy.array): Chromosome of each marker as a string, `'1'` to `'22'` and
            `'X'`. Markers on any other chromosome are dropped on construction, so `m` can
            be smaller than the number of markers passed in.
        beta_hat (jax.numpy.array): Set of score effect sizes.
        se_hat (jax.numpy.array): Set of score standard errors.
        S (jax.numpy.array): Score at the null for each marker, `beta_hat / se_hat**2`.
        V (jax.numpy.array): Fisher information at the null for each marker,
            `1 / se_hat**2`.
        R (jax.numpy.array): Set of minor allele counts.
        n (int): Number of individuals.
        m (int): Total number of markers.
        omega_hat (jax.numpy.array): The estimated prevalence $\hat{\omega}$, shared
            across every marker. Set by `fit_global_params` or `score.ScoreGMM.fit`, or
            assigned directly if it is already known. `None` until then.
        sigma2_eta_hat (jax.numpy.array): The estimated covariate value variance
            $\hat{\sigma}^2_\eta$, which induces dispersion around each contingency count,
            shared across every marker. Set by `fit_global_params` or `score.ScoreGMM.fit`,
            or assigned directly if it is already known. `None` until then.
        A (jax.numpy.array): The number of LoF-carrying cases for each marker, of
            length `m`. Set on construction if the importer reported it, and by
            `fit_contingency_counts` otherwise. `None` until then.
        eta_bar_hat (jax.numpy.array): The estimated mean of the covariate values
            $\bar{\eta}$ of the carriers of each marker, of length `m`. Set by
            `fit_contingency_counts`, or on construction. `None` until then.
        df (pandas.DataFrame): A data frame containing all summary statistics.
    '''

    def __init__(self, marker, chrom, beta_hat, se_hat, R, n, A=None, eta_bar_hat=None, firth=None, verbose=True):

        r'''Initializes summary statistics used for estimating the APLL.

        Summary statistics from logistic regression are stored in a uniform format
        in this object. The order of the markers will change. Please use the markers
        to merge information back with other marker-specific information.

        Markers on a chromosome the likelihood is not defined for are dropped here. Only 
        the autosomes and the X chromosome are retained. The number of dropped markers are 
        reported.

        Args:
            marker (numpy.array): Marker identifiers.
            chrom (numpy.array): The chromosome of each marker. Integers, floats,
                `chr`-prefixed strings, and either of `23` or `X` for the sex chromosome are
                all accepted.
            beta_hat (numpy.array): Score test effect size estimates.
            se_hat (numpy.array): Score test standard errore estimates.
            R (numpy.array): The MAC for each marker.
            n (int): The number of individuals in the study.
            A (numpy.array): The number of LoF-carrying cases for each marker.
            eta_bar_hat (numpy.array): The mean covariate value of the carriers of each
                marker. Leave this out unless the local parameters are already known, in
                which case `fit_contingency_counts` will keep the values passed here.
            firth (numpy.array): Boolean mask indicating whether Firth correction was applied.
            verbose (bool): Report the markers dropped for being on an unsupported
                chromosome.

        Raises:
            ValueError: If no marker is left once the unsupported chromosomes are dropped.

        Examples:
            To create a simple object:

            ```py
            marker = np.array(['SNP01', 'SNP02'])
            beta_hat = np.array([0.5, -0.8])
            se_hat = np.array([1.5, 1.3])
            R = np.array([5, 9])
            chrom = np.array(['1', 23])
            sum_stats = ScoreSumStats(marker, chrom, beta_hat, se_hat, R, n=10_000)
            ```

            Chromosomes are standardized on the way in, so any of the usual codings work:

            ```py
            sum_stats.chrom
            # array(['1', 'X'], dtype='<U2')
            ```
        '''

        marker = np.asarray(marker)
        beta_hat = np.asarray(beta_hat)
        se_hat = np.asarray(se_hat)
        R = np.asarray(R)
        A = None if A is None else np.asarray(A)
        eta_bar_hat = None if eta_bar_hat is None else np.asarray(eta_bar_hat)
        firth = None if firth is None else np.asarray(firth)

        raw_chrom = np.asarray(chrom).reshape(-1)
        chrom = _normalize_chrom(raw_chrom)
        supported = chrom != UNSUPPORTED_CHROMOSOME

        if not supported.any():
            raise ValueError(
                'No marker is on a chromosome the likelihood is defined for. Only the '
                'autosomes (1-22) and the X chromosome (X or 23) are supported, so this is '
                'usually the wrong column rather than the wrong markers.'
            )

        if not supported.all():

            if verbose:

                dropped, counts = np.unique(raw_chrom[~supported].astype(str), return_counts=True)
                breakdown = ', '.join(f'{c}: {k}' for c, k in zip(dropped, counts))
                print(
                    f'{(~supported).sum()} of {len(supported)} markers are on a chromosome the '
                    f'likelihood is not defined for ({breakdown}) and have been dropped. Only the '
                    'autosomes (1-22) and the X chromosome (X or 23) are supported.'
                )

            marker, beta_hat, se_hat, R, chrom = (
                x[supported] for x in (marker, beta_hat, se_hat, R, chrom)
            )
            A = None if A is None else A[supported]
            eta_bar_hat = None if eta_bar_hat is None else eta_bar_hat[supported]
            firth = None if firth is None else firth[supported]

        sort_key = np.array(beta_hat.copy())
        sort_idx = np.argsort(sort_key)

        self.marker = np.array(marker.copy()[sort_idx])
        self.chrom = chrom[sort_idx]
        self.beta_hat = jnp.array(beta_hat.copy()[sort_idx])
        self.se_hat = jnp.array(se_hat.copy()[sort_idx])
        self.R = jnp.array(R.copy()[sort_idx])
        self.A = None if A is None else jnp.array(A.copy()[sort_idx])
        self.eta_bar_hat = None if eta_bar_hat is None else jnp.array(eta_bar_hat.copy()[sort_idx])
        self.firth = None if firth is None else np.array(firth.copy()[sort_idx])
        self.V = 1.0 / self.se_hat**2
        self.S = self.beta_hat * self.V
        self.n = n
        self.m = len(self.marker)

        self.omega_hat = None
        self.sigma2_eta_hat = None

    def __repr__(self):

        r'''A summary of the summary statistics.'''

        return (
            f'{type(self).__name__}(m={self.m}, n={self.n}, '
            f'R=[{self.R.min().item()}, {self.R.max().item()}], '
            f'n_chrom={len(np.unique(self.chrom))}, '
            f'A={self.A is not None}, firth={self.firth is not None})'
        )

    def fit_contingency_counts(self, batch_size=100, force=False, verbose=True):

        r'''Infers the contingency counts and the mean covariate value of every marker.

        Estimates $A$ and $\bar{\eta}$ for each marker, which are used for the zeroth-order 
        APLL.

        We use the approximation for $S$ to estimate $\bar{\eta}$ as

        \[
            \hat{\bar{\eta}}_A = \mathrm{logit} \left( \frac{A - S}{R} \right) \,.
        \]

        These estimates depend on $A$. To estimate $A$ itself, we use an approximation
        to the Fisher information,

        \[
            V_A \approx R \sigma \left( \hat{\bar{\eta}}_A \right)
            \left[ 1 - \sigma \left( \hat{\bar{\eta}}_A \right) \right] \,.
        \]

        We then take $\hat{A}$ to be the value of $A$ that minimizes the difference
        between the Fisher information and the observed Fisher information (via the
        standard error), among the values whose approximate Fisher information is at
        least the observed Fisher information. The approximation is the largest Fisher
        information that carriers with $A - S$ expected cases can have, which is reached
        when every covariate value is equal, so the true $A$ always satisfies this bound.
        If no value of $A$ satisfies the bound, the closest value is taken regardless.

        The Fisher information first increases and then decreases in $A$, so it does not
        identify $A$ on its own. We resolve the ambiguity by choosing the side of the
        peak that the smallest correction falls on. This implicitly assumes a low prevalence.

        If `A` is already set, from an importer that reported the case allele counts or
        from the constructor, it is used as is and only $\bar{\eta}$ is computed. A
        supplied `eta_bar_hat` is kept as well. Use `force` to estimate both anyway. This 
        overwrites whatever `A` and `eta_bar_hat` already hold.

        This sets the `A` and `eta_bar_hat` attributes.

        Args:
            batch_size (int): Batch size of markers when fitting values.
            force (bool): Estimate $A$ rather than using the reported counts.
            verbose (bool): Output messages.
        '''

        R = self.R
        S = self.S
        V = self.V

        # If true A values are provided, use them directly and skip estimation
        if self.A is not None and not force:

            if verbose:
                print('Using the reported contingency counts; skipping the estimation of A.')

            # The mean covariate value follows from A, unless it was supplied alongside it
            if self.eta_bar_hat is None:

                self.eta_bar_hat = jsp.special.logit((self.A - S) / R)

            return

        steps_per_epoch = (self.m + batch_size - 1) // batch_size
        num_samples = steps_per_epoch * batch_size
        samples_to_add = num_samples - self.m
        indices = jnp.pad(jnp.arange(self.m), (0, samples_to_add), mode='wrap').reshape(steps_per_epoch, batch_size)

        max_R_level = R.max().item()

        @jax.jit
        def marker_A_eta_bar(R, S, V):

            # All possible MAC values that will support the PMF
            R_values = jnp.arange(0, max_R_level + 1)

            # Expected deviations and approximate Fisher information for those deviations
            eta_bar = jsp.special.logit((R_values - S) / R)

            fisher_info = R
            fisher_info *= jsp.special.expit(eta_bar)
            fisher_info *= (1 - jsp.special.expit(eta_bar))

            fisher_info_abs_diff = jnp.abs(V - fisher_info)

            # Identify the component with the least deviation
            eta_bar_min_k = jnp.nanargmin(eta_bar)

            # The Fisher information increases and then decreases
            # Identify if the component is before or after the Fisher information peaks
            se_mid_point_idx = jnp.where(eta_bar < 0, R_values, -1).max()

            # The true A cannot have less approximate Fisher information than observed
            feasible = fisher_info >= V

            # Select the component that matches the observed data on one side of the peak,
            # preferring components that are feasible
            def branch_k(on_branch):

                branch_diff = jnp.where(on_branch, fisher_info_abs_diff, np.nan)

                return jnp.where(
                    (on_branch & feasible).any(),
                    jnp.nanargmin(jnp.where(feasible, branch_diff, np.nan)),
                    jnp.nanargmin(branch_diff)
                )

            k = jnp.where(
                eta_bar_min_k <= se_mid_point_idx,
                branch_k(R_values <= se_mid_point_idx),
                branch_k(R_values > se_mid_point_idx)
            )

            return k, eta_bar[k]

        marker_A_eta_bar_batch = jax.vmap(marker_A_eta_bar)

        @jax.jit
        def process_batch(_, batch_indices):

            return None, marker_A_eta_bar_batch(R[batch_indices], S[batch_indices], V[batch_indices])

        _, (A, eta_bar_hat) = jax.lax.scan(process_batch, None, indices)

        self.A = A.flatten()[:self.m]
        self.eta_bar_hat = eta_bar_hat.flatten()[:self.m]

    def _global_param_mask(self, inf_R, verbose=True):

        r'''Selects the markers the global parameters are estimated from.

        Markers whose MAC exceeds `inf_R` are left out, and so are markers on the X
        chromosome, for which the model of the score is misspecified. Both
        `fit_global_params` and `score.ScoreGMM` estimate from this selection.

        Args:
            inf_R (int): The maximum MAC of a selected marker.
            verbose (bool): Report how many markers are left out for being on the X
                chromosome.

        Returns:
            mask (jax.Array): A boolean mask over the markers, `True` for the selected ones.
                It may select no marker, which the callers check.
        '''

        mask = self.R <= inf_R

        on_x = jnp.array(self.chrom == X_CHROMOSOME)
        n_on_x = (on_x & mask).sum().item()

        if n_on_x > 0 and verbose:
            print(
                f'{n_on_x} markers are on the X chromosome, for which the model is '
                'misspecified, and are excluded from the global parameter inference.'
            )

        mask &= ~on_x

        return mask

    def fit_global_params(self, inf_R=200, verbose=True):

        r'''Estimates the prevalence and the covariate value variance by the method of moments.

        Run `fit_contingency_counts` first. With the contingency count $A_j$ of every
        marker known, its score $S_j$ is modeled as

        \[
            S_j \sim \mathcal{N} \left( A_j - \omega R_j ,
            \sigma^2_\eta R_j \omega^2 (1 - \omega)^2 \right) \,,
        \]

        and the two global parameters are estimated in closed form by matching its first
        two moments,

        \[
            \hat{\omega} = \frac{1}{m} \sum_{j=1}^m \frac{A_j - S_j}{R_j} \,, \qquad
            \hat{\sigma}^2_\eta = \frac{1}{m} \sum_{j=1}^m
            \frac{\left( S_j - A_j + \hat{\omega} R_i \right)^2}
            {R_j \hat{\omega}^2 (1 - \hat{\omega})^2} \,.
        \]

        The sums run over the markers with at most `inf_R` carriers that are not on the X
        chromosome.

        If you suspect the estimates of
        $A$ are poor, fit `score.ScoreGMM` instead, which treats $A$ as unobserved.

        The estimates are written to `omega_hat` and `sigma2_eta_hat`, but only if they are
        valid. Check the return value before continuing to `score.ScoreEB`.

        Args:
            inf_R (int): The maximum MAC of a marker used for the estimates.
            verbose (bool): Report how many markers are left out for being on the X
                chromosome.

        Returns:
            valid (jax.Array): A scalar bool array that is true when $\hat{\omega}$ lies strictly between zero and one and
                $\hat{\sigma}^2_\eta$ is positive and finite.

        Raises:
            RuntimeError: If the contingency counts are not set.
            ValueError: If no marker is left to estimate from.
        '''

        if self.A is None:
            raise RuntimeError(
                'Run fit_contingency_counts() before fit_global_params(), or use score.ScoreGMM, '
                'which does not need the contingency counts.'
            )

        mask = self._global_param_mask(inf_R, verbose=verbose)

        if not mask.any():
            raise ValueError(_NO_GLOBAL_PARAM_MARKERS)

        A, S, R = self.A[mask], self.S[mask], self.R[mask]

        W = (A - S) / R
        omega_hat = jnp.mean(W)
        sigma2_eta_hat = jnp.mean(R * (W - omega_hat)**2 / (omega_hat**2 * (1 - omega_hat)**2))

        valid = (0 < omega_hat) & (omega_hat < 1)
        valid &= jnp.isfinite(sigma2_eta_hat) & (sigma2_eta_hat > 0)

        if valid:
            self.omega_hat = omega_hat
            self.sigma2_eta_hat = sigma2_eta_hat

        return valid

    def sample(self, key, m_sample):

        '''Randomly subsample the summary statistics.

        The global parameters are copied as they are, and the contingency counts and the 
        mean covariate values are subset alongside the statistics they were fit from,
        so the sample needs no refitting.

        Args:
            key (jax.random.PRNGKey): Key to sample random markers.
            m_sample (int): The number of markers to sample.

        Returns:
            sum_stats (ScoreSumStats): The summary statistics for the sampled markers.
        '''

        indices = jax.random.choice(key, jnp.arange(self.m), shape=(m_sample,), replace=False)

        sum_stats = ScoreSumStats(
            self.marker[indices],
            self.chrom[indices],
            self.beta_hat[indices],
            self.se_hat[indices],
            self.R[indices],
            self.n,
            A=(None if self.A is None else self.A[indices]),
            eta_bar_hat=(None if self.eta_bar_hat is None else self.eta_bar_hat[indices]),
            verbose=False
        )

        sum_stats.omega_hat = self.omega_hat
        sum_stats.sigma2_eta_hat = self.sigma2_eta_hat

        return sum_stats

    @property
    def df(self) -> pd.DataFrame:

        r'''The summary statistics as a table, one row per marker.'''

        df = pd.DataFrame({
            'marker': self.marker,
            'chrom': self.chrom,
            'beta_hat': self.beta_hat,
            'se_hat': self.se_hat,
            'S': self.S,
            'V': self.V,
            'R': self.R,
            'z': self.beta_hat / self.se_hat
        })
        
        if self.A is not None:
            df['A'] = self.A
        if self.eta_bar_hat is not None:
            df['eta_bar_hat'] = self.eta_bar_hat
        if self.firth is not None:
            df['firth'] = self.firth

        return df

    @staticmethod
    def revert_firth(marker, chrom, beta_hat, se_hat, R, n, A=None, possibly_firth=None, verbose=True):
        
        r'''Reverts Firth-corrected summary statistics to estimates from a score test.

        `regenie`[^regenie] uses Firth's penalized likelihood when the score test is significant (when the p-value
        is less than `--pThresh`). For Firth-corrected genes, the reported $\hat{\beta}$ is the MLE of
        the penalized likelihood, and the standard error $\hat{s}$ is derived from the Fisher information 
        of the *unpenalized* likelihood at the reported $\hat{\beta}$. We only correct estimates that are
        Firth-corrected, reported via `possibly_firth`.

        Our approach is to estimate $p_0$, which is the probability of having the disease given there is
        no genetic effect, averaging over covariate effects. If we know $p_0$, we can approximate the 
        score $S$ and Fisher information $V$ for the gene at $\beta = 0$ with
        
        \[
            S = A - R \hat{p}_0 \,, \quad V = R \hat{p}_0 (1 - \hat{p}_0) \,.
        \]

        **Case 1**
        
        If $A$ is known, we use a pseudocount approximation, which is exact for a simple $2\times 2$
        contingency table[^firth]. Specifically, in this simple model, the Firth effect size estimate 
        is formed by adding a pseudocount of $\frac{1}{2}$ to $A$ and 1 to $R$. Therefore, the estimated 
        probability of having the disease given that you carry the rare variant under the penalized
        log-likelihood is

        \[
            \hat{p}_b = \frac{A + \frac{1}{2}}{R + 1} = \sigma ( 
            \mathrm{logit} ( \hat{p}_0 ) + \hat{\beta}_{\mathrm{Firth}} ) \,.
        \]

        Using this relation, an estimate for the null probability is

        \[
            \hat{p}_0 = \sigma ( \mathrm{logit} ( \hat{p}_b ) - \hat{\beta}_{\mathrm{Firth}} ) \,.
        \]

        **Case 2**

        If $A$ is unknown, we first estimate $A$ using the reported standard error, which is based
        on the Fisher information of the unpenalized log-likelihood evaluated at 
        $\hat{\beta}_{\mathrm{Firth}}$,

        \[
            \hat{s}^2 = \frac{1}{V} \approx \frac{1}{R \hat{p}_b (1 - \hat{p}_b)} \,.
        \]

        Using this relation, an estimate for the effect probability is

        \[
            \tilde{p}_b^{(1)} = \frac{1}{2} - \sqrt{\max \left\{ \frac{1}{4} - \frac{1}{R \hat{s}^2}, 0 \right\} } \,, \quad
            \tilde{p}_b^{(2)} = \frac{1}{2} + \sqrt{\max \left\{ \frac{1}{4} - \frac{1}{R \hat{s}^2}, 0 \right\} } \,.
        \]

        We clip the disciminant so that the square root is always defined. We use this initial estimate
        of the effect probability to get an estimate of $A$,

        \[
            \hat{A}^{(1)} = \max \left\{ \min \left\{ \left\lfloor \tilde{p}_b^{(1)}(R + 1) \right\rfloor , R \right\}, 0 \right\} \,, \quad
            \hat{A}^{(2)} = \max \left\{ \min \left\{ \left\lfloor \tilde{p}_b^{(2)}(R + 1) \right\rfloor , R \right\}, 0 \right\} \,.
        \]

        We use the same pseudocount approximation as before. We round the estimate for $A$ and clip it
        between 0 and $R$. From here, we use the estimated $A$ values to get $\hat{p}_b$ as before.
        We default to using the smaller value of $A$, unless the sign implied by the score does not
        match the sign of the reported $\hat{\beta}_{\mathrm{Firth}}$, in which case we use the larger
        value of $A$.

        [^regenie]:
            Mbatchou J. Computationally efficient whole-genome regression for quantitative and binary traits.
            *Nature Genetics*. 53(7):1097-1103, 2021.
            <https://doi.org/10.1038/s41588-021-00870-7>

        [^firth]:
            Firth D. Bias Reduction of Maximum Likelihood Estimates.
            *Biometrika*. 80(1):27-38, 1993.
            <https://doi.org/10.2307/2336755>

        Args:
            marker (numpy.ndarray): The marker identifiers.
            chrom (numpy.ndarray): The chromosome of each marker. Markers on a chromosome
                the likelihood is not defined for are dropped.
            beta_hat (numpy.ndarray): The reported effect size for each marker.
            se_hat (numpy.ndarray): The reported standard error for each marker.
            R (numpy.ndarray): The minor allele count for each marker.
            n (int): The number of individuals in the study.
            A (numpy.ndarray): The case-allele count for each marker, if known.
            possibly_firth (numpy.ndarray): Boolean flags for the Firth-corrected markers.
                `None` if no marker is Firth-corrected.
            verbose (bool): Print a summary of how many markers are reverted, and of how
                many were dropped for being on an unsupported chromosome.

        Returns:
            raw_sum_stats (ScoreSumStats): The summary statistics as reported.
            corrected_sum_stats (ScoreSumStats): The summary statistics with the Firth
                correction reverted. Identical to `raw_sum_stats` when no marker is
                Firth-corrected.
        '''

        raw_sum_stats = ScoreSumStats(marker, chrom, beta_hat, se_hat, R, n, A=A, firth=possibly_firth, verbose=verbose)

        if possibly_firth is None or not possibly_firth.any():
            if verbose:
                print('No genes are Firth-corrected; raw and corrected outputs are identical.')
            return raw_sum_stats, raw_sum_stats

        if verbose:
            print(f'{possibly_firth.sum()} out of {len(possibly_firth)} genes are Firth-corrected, reverting...')

        if A is not None:

            if verbose:
                print('True A is known: computing score and Fisher information at null directly.')

            p_b = (A + 0.5) / (R + 1)
            p_null = sp.special.expit(sp.special.logit(p_b) - beta_hat)
            V_null = R * p_null * (1.0 - p_null)
            S_null = A - R * p_null

        else:

            disc = np.maximum(0.25 - 1.0 / (R * se_hat ** 2), 0.0)
            p_small = 0.5 - np.sqrt(disc)
            p_large = 0.5 + np.sqrt(disc)

            A_small = np.clip(np.round((R + 1) * p_small - 0.5).astype(int), 0, R)
            A_large = np.clip(np.round((R + 1) * p_large - 0.5).astype(int), 0, R)

            p_b_small = (A_small + 0.5) / (R + 1)
            p_b_large = (A_large + 0.5) / (R + 1)

            p_null_small = sp.special.expit(sp.special.logit(p_b_small) - beta_hat)
            p_null_large = sp.special.expit(sp.special.logit(p_b_large) - beta_hat)

            small_sign_ok = (np.sign(A_small - R * p_null_small) == np.sign(beta_hat)) | np.isclose(beta_hat, 0)
            large_sign_ok = (np.sign(A_large - R * p_null_large) == np.sign(beta_hat)) | np.isclose(beta_hat, 0)

            fi_small = R * p_null_small * (1.0 - p_null_small)
            fi_large = R * p_null_large * (1.0 - p_null_large)

            use_large = large_sign_ok & ~small_sign_ok
            A_reverted = np.where(use_large, A_large, A_small)
            p_null = np.where(use_large, p_null_large, p_null_small)
            V_null = np.where(use_large, fi_large, fi_small)
            S_null = A_reverted - R * p_null

        beta_hat_corrected = np.where(possibly_firth, S_null / V_null, beta_hat)
        se_hat_corrected = np.where(possibly_firth, 1.0 / np.sqrt(V_null), se_hat)

        corrected_sum_stats = ScoreSumStats(
            marker, chrom, beta_hat_corrected, se_hat_corrected, R, n,
            A=A, firth=possibly_firth, verbose=False
        )

        return raw_sum_stats, corrected_sum_stats

    @staticmethod
    def from_regenie_output(sum_stat_file, mask=None, sep=' ', firth=False, firth_p_thresh=0.05, ignore_chisq=False, verbose=True):

        r'''Imports summary statistics from `regenie` output.

        Creates a summary statistics object from `regenie` logistic regression output
        (with or without Firth correction).

        `regenie`[^regenie] is run with masks, which are encoded as alleles in the output.
        `mask` should represent the allele to be selected in the `ALLELE1` column.

        If `regenie` was run with the `--af-cc` flag, we can infer the number of cases
        with the rare variant directly using the `A1FREQ_CASES` and `N_CASES` columns.
        Otherwise, `A` is set to `None`.

        If the `CHISQ` column is available (which it is by default), we can use it to 
        identify Firth-corrected genes. The $\chi^2$ statistic is based on a likelihood
        ratio test from the penalized log-likelihood for Firth-corrected genes, while 
        it is based on the Wald statistic for regular genes. If less than 100 genes are
        detected with Firth correction, we assume that it is numerical noise and assume
        that Firth correction was not performed.

        If the `CHISQ` column is not available or ignored via `ignore_chisq`, we use 
        the p-value as a coarse filter. Genes with a p-value less than the threshold
        used for `--pThresh` when running `regenie` are certainly Firth-corrected, but we
        will miss some genes with this procedure.

        [^regenie]:
            Mbatchou J *et al.* Computationally efficient whole-genome regression for quantitative and binary traits.
            *Nature Genetics*. 53(7):1097-1103, 2021.
            <https://doi.org/10.1038/s41588-021-00870-7>

        Args:
            sum_stat_file (str): Path to the summary statistics file, ending in `.regenie.gz`.
            mask (str): The allele to choose from the summary statistics.
            sep (str): Column separator for the summary statistics file.
            firth (bool): Whether to expect and revert Firth correction.
            firth_p_thresh (float): P-value threshold (`--pThresh` flag when running `regenie`) for Firth detection when `CHISQ` is unavailable.
            ignore_chisq (bool): Skip `CHISQ`-based Firth detection even if `CHISQ` column is present.
            verbose (bool): Print a summary of the Firth detection and reversion.

        Returns:
            raw_sum_stats (ScoreSumStats): The summary statistics as reported.
            corrected_sum_stats (ScoreSumStats): The summary statistics with the Firth
                correction reverted. Identical to `raw_sum_stats` when no marker is
                Firth-corrected.
        '''

        rg_sum_stats = pd.read_table(sum_stat_file, engine='pyarrow', sep=sep)

        if mask is not None:
            rg_sum_stats = rg_sum_stats[rg_sum_stats.ALLELE1 == mask]

        marker = rg_sum_stats.ID.values
        chrom = rg_sum_stats.CHROM.values
        R  = np.round(2 * rg_sum_stats.N * rg_sum_stats.A1FREQ).astype(int).values

        if 'A1FREQ_CASES' in rg_sum_stats.columns and 'N_CASES' in rg_sum_stats.columns:
            A = np.round(2 * rg_sum_stats.A1FREQ_CASES * rg_sum_stats.N_CASES).astype(int).values
        else:
            A = None
        
        beta_hat = rg_sum_stats.BETA.values
        se_hat = rg_sum_stats.SE.values
        n = rg_sum_stats.N.max()

        if 'CHISQ' in rg_sum_stats.columns and not ignore_chisq:

            expected_chisq = (beta_hat / se_hat)**2
            chisq_diff = np.abs(rg_sum_stats.CHISQ.values - expected_chisq)
            possibly_firth = ~np.isclose(chisq_diff, 0.0, atol=1E-4)

            if not firth and possibly_firth.sum() <= 100:
                possibly_firth = None

        elif firth and 'LOG10P' in rg_sum_stats.columns:

            if verbose:
                print(
                    'CHISQ column not found. Falling back to p-value-based Firth detection. '
                    'Note that this coarse approach may miss a small number of Firth-corrected genes.'
                )

            possibly_firth = (rg_sum_stats.LOG10P.values > -np.log10(firth_p_thresh))

        else:

            possibly_firth = None

        return ScoreSumStats.revert_firth(marker, chrom, beta_hat, se_hat, R, n, A=A, possibly_firth=possibly_firth, verbose=verbose)

    @staticmethod
    def from_backman_output(sum_stat_file, n, mask=None, sep='\t', p_thresh=0.05, verbose=True):

        r'''Imports summary statistics from Backman *et al.* or the GWAS catalog format.

        Backman *et al.*[^backman] applied Firth correction when running binary trait burden tests, 
        but the `CHISQ` column is not provided. Here, we use p-values to detect Firth-corrected 
        genes, but note that this coarse approach may miss a small number of Firth-corrected genes.

        Backman *et al.* report odds ratios, but the standard error provided is for the log odds ratio.

        [^backman]:
            Backman JD *et al.* Exome sequencing and analysis of 454,787 UK Biobank participants.
            *Nature*. 599:628–634, 2021.
            <https://doi.org/10.1038/s41586-021-04103-z>

        Args:
            sum_stat_file (str): Path to the summary statistics file.
            n (int): Number of individuals in the study (not present in file).
            mask (str): Filter to a specific value of the `effect_allele` column.
            sep (str): Column separator.
            p_thresh (float): `--pThresh` flag used when running `regenie`.
            verbose (bool): Output messages.

        Returns:
            raw_sum_stats (ScoreSumStats): The summary statistics as reported.
            corrected_sum_stats (ScoreSumStats): The summary statistics with the Firth
                correction reverted.
        '''

        gc_sum_stats = pd.read_table(sum_stat_file, engine='pyarrow', sep=sep)

        if mask is not None:
            gc_sum_stats = gc_sum_stats[gc_sum_stats['effect_allele'] == mask]

        marker = gc_sum_stats['Name'].values
        chrom = gc_sum_stats['chromosome'].values
        beta_hat = np.log(gc_sum_stats['odds_ratio'].values)
        se_hat = gc_sum_stats['standard_error'].values
        R = np.round(2 * n * gc_sum_stats['effect_allele_frequency'].values).astype(int)
        if verbose:
            print(
                'CHISQ column not found. Falling back to p-value-based Firth detection. '
                'Note that this coarse approach may miss a small number of Firth-corrected genes.'
            )

        possibly_firth = (gc_sum_stats['p_value'].values < p_thresh)

        return ScoreSumStats.revert_firth(marker, chrom, beta_hat, se_hat, R, n, A=None, possibly_firth=possibly_firth, verbose=verbose)
