r'''What fitting a prior did, iteration by iteration.

Provides one record per family of optimizer. `SGDDiagnostics` comes back from the priors
fit by stochastic gradient descent, and `SimplexDiagnostics` from the adaptive shrinkage
priors, which fit weights on the simplex instead. Each reports the quantities that its own
optimizer can fail in.

Asking for either costs nothing but the memory to hold it, and neither affects a fit. The 
[vignette on diagnosing a prior fit](../usage/inference_diagnostics.md) works through what 
the fields look like when a fit goes wrong.
'''

from dataclasses import dataclass, field, replace
from dataclasses import fields as dataclasses_fields

import jax
import jax.numpy as jnp


def _empty():

    r'''An empty array of one value per iteration.'''

    return jnp.empty(0)


def _empty_counts():

    r'''An empty array of one count per iteration.'''

    return jnp.empty(0, dtype=int)


def _empty_rows():

    r'''An empty array of one row per iteration, whose width is not yet known.'''

    return jnp.empty((0, 0))


@jax.tree_util.register_dataclass
@dataclass
class SGDDiagnostics:

    r'''What stochastic gradient descent did at each of its iterations.

    Returned by the `fit` of a prior when it is asked for diagnostics. One iteration is one
    minibatch, not one epoch, so the fields have length `max_epochs * steps_per_epoch`,
    truncated to the iterations actually performed if the fit converged early. The two
    convergence-check fields are the exception, with one entry per check instead.

    The parameters are those the optimizer works with, which are unconstrained, so the
    history and the norms are on that scale rather than on the scale of the estimates a fit
    stores. The `fit` of each prior documents the order of its parameters and the transform
    back. The loss, the gradient, and the parameters all describe the parameters an
    iteration started from; the step norm and the learning rate describe the update it then
    applied.

    Only a fit that holds markers back has a validation loss to report, so `val_loss` is
    `None` for the rest. A validation loss that climbs while `loss` still falls is the fit
    starting to overfit, which is what the early stopping of a cross-fitted prior watches
    for.

    A fit that is not moving shows it here. A step norm that decays while the gradient norm
    stays flat is the learning rate schedule stalling rather than the fit arriving, and
    `decrement` confirms it by refusing to fall: the remedy is a gentler `decay_rate` or a
    longer `transition_steps`, not more epochs. A loss that jumps between iterations rather
    than descending is minibatch noise that a larger `batch_size` would smooth out.

    Attributes:
        loss (jax.Array): The negative log evidence of the minibatch at each iteration.
            This is a sum over the markers of one minibatch, so it is not comparable across
            batch sizes, and it is noisy across iterations because each iteration sees
            different markers.
        val_loss (jax.Array): The negative log evidence of the held-out markers, or `None`
            for a fit that holds none back. Validation happens once per epoch rather than
            once per minibatch, so the value of an epoch is repeated across that epoch's
            iterations to keep the field aligned with the others. It is a sum over the
            held-out markers, so it is not comparable to `loss`, which is a sum over one
            minibatch of the markers being fit.
        grad_norm (jax.Array): The norm of the gradient of the minibatch negative log
            evidence at each iteration.
        params (jax.Array): The parameters at each iteration, of shape
            `(iterations, n_params)`, laid out in the order the fit that produced them
            documents. The last row is not the fit: it is the parameters the final
            iteration started from, one step short of the estimates the fit stored.
        param_norm (jax.Array): The norm of `params` at each iteration.
        step_norm (jax.Array): The norm of the update applied at each iteration. This says
            what the optimizer did rather than how far it has left to go, which is what
            `decrement` is for: a step norm falls to zero both when the fit arrives and when
            the learning rate schedule winds down.
        learning_rate (jax.Array): The learning rate the schedule supplied at each
            iteration.
        decrement (jax.Array): The Newton decrement at each convergence check, in units of
            the standard errors of the estimate, or `None` for a fit whose convergence is
            not judged that way. Unlike every field above, this has one entry per check
            rather than one per iteration, since a check is only made every `check_every`
            epochs. A fit that ran out of epochs is the one to read it on: the last entry is
            how far from the optimum it gave up, and the trend says whether more epochs
            would have helped.
        decrement_epoch (jax.Array): The epoch after which each check was made, of the same
            length as `decrement`.
    '''

    loss : jax.Array = field(default_factory=_empty)
    val_loss : jax.Array = None
    grad_norm : jax.Array = field(default_factory=_empty)
    params : jax.Array = field(default_factory=_empty_rows)
    param_norm : jax.Array = field(default_factory=_empty)
    step_norm : jax.Array = field(default_factory=_empty)
    learning_rate : jax.Array = field(default_factory=_empty)
    decrement : jax.Array = None
    decrement_epoch : jax.Array = None


@jax.tree_util.register_dataclass
@dataclass
class SimplexDiagnostics:

    r'''What the Cauchy-Simplex algorithm did at each of its iterations.

    Returned by the `fit` of an adaptive shrinkage prior when it is asked for diagnostics.
    One iteration is one optimizer step over every marker, so there are no minibatches here
    and every field has one entry per iteration.

    The loss, the gap, the weights, and the active set all describe the iterate an iteration
    started from. The step norm and the two step sizes describe the update it then applied.

    `suboptimality` is the field to read when a fit runs out of iterations. It bounds the
    log evidence per marker still to be gained, so a fit that stopped with it far above the
    tolerance stopped early rather than finished. Raising `max_iter` is what that needs.

    `loss` falls at every iteration, since the step is chosen by a line search that can
    always fall back on standing still.

    Attributes:
        loss (jax.Array): The negative log evidence of every marker at each iteration,
            summed over markers. Unlike the loss of a minibatch fit, this covers the same
            markers at every iteration, so it is directly comparable across iterations.
        suboptimality (jax.Array): The Frank-Wolfe gap per marker at each iteration. This
            bounds the log evidence per marker that the best reachable weights would add, so
            it is zero only at the optimum, and multiplying it by the number of markers
            gives the bound in nats. It accounts for the components the fit has dropped as
            well as the ones it is using, so it stays positive while a component that should
            be in the mixture is out of it.
        weights (jax.Array): The mixture weights at each iteration, of shape
            `(iterations, n_components)`, laid out like the `pi_hat` the fit stores.
        step_norm (jax.Array): The norm of the change in the weights at each iteration.
        step_size (jax.Array): The step size the line search chose at each iteration,
            which lies inside the margin it holds back from `max_step_size`.
        max_step_size (jax.Array): The largest step at each iteration that keeps the
            weights on the simplex, which is the geometry of the problem rather than a
            setting. It is zero only at a stationary point of the active set, where the
            step direction vanishes and no step would move the weights.
        n_active (jax.Array): The number of components in the active set at each iteration.
            A component whose weight falls below `epsilon` is dropped and stays dropped, so
            this only ever falls.
    '''

    loss : jax.Array = field(default_factory=_empty)
    suboptimality : jax.Array = field(default_factory=_empty)
    weights : jax.Array = field(default_factory=_empty_rows)
    step_norm : jax.Array = field(default_factory=_empty)
    step_size : jax.Array = field(default_factory=_empty)
    max_step_size : jax.Array = field(default_factory=_empty)
    n_active : jax.Array = field(default_factory=_empty_counts)

    @classmethod
    def empty(cls, max_iter, k):

        r'''Create an empty data class with prespecified dimensions.

        The optimization loop carries its whole history, which has to be a fixed shape, so
        the arrays are allocated for the largest number of iterations the fit allows and
        trimmed afterwards to the iterations that ran. Their contents are uninitialized.

        Args:
            max_iter (int): The number of iterations.
            k (int): The number of components.

        Returns:
            diagnostics (SimplexDiagnostics): Uninitialized arrays of the requested
                dimensions, to be filled in one iteration at a time and trimmed to the
                iterations that ran.
        '''

        return cls(
            loss=jnp.empty(max_iter),
            suboptimality=jnp.empty(max_iter),
            weights=jnp.empty((max_iter, k)),
            step_norm=jnp.empty(max_iter),
            step_size=jnp.empty(max_iter),
            max_step_size=jnp.empty(max_iter),
            n_active=jnp.empty(max_iter, dtype=int)
        )

    def update(self, i, **values):

        r'''Records one iteration, returning a new record rather than writing in place.

        Every field is an array with one entry per iteration, so an iteration is written by
        setting index `i` of each of them. The index may be a traced value, which is what
        lets an optimization loop call this from inside a compiled step. Any field left out
        keeps whatever the allocation left at that index, so a caller that skips one has to
        trim it away rather than read it.

        Args:
            i (int): The iteration to write, which may be traced.
            values (dict): The value of each field at that iteration, named after the
                field. A weight vector is written as one row.

        Returns:
            diagnostics (SimplexDiagnostics): A record whose `i`-th entry is `values`.

        Raises:
            TypeError: If a name is given that is not a field of this record.
        '''

        fields = {entry.name for entry in dataclasses_fields(self)}
        unknown = set(values) - fields

        if unknown:
            raise TypeError(
                f'{type(self).__name__} has no field {sorted(unknown)}, so there is '
                f'nowhere to record it. The fields are {sorted(fields)}'
            )

        return replace(self, **{
            name: getattr(self, name).at[i].set(value)
            for name, value in values.items()
        })
