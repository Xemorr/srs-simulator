from __future__ import annotations

from typing import Sequence
from simulator.core import Card
from simulator.models.fsrs import FSRS6Model
from simulator.math.fsrs import (
    Bounds,
    _clamp_s,
    _clamp_d,
    fsrs6_init_state,
    fsrs6_forgetting_curve,
    fsrs6_stability_short_term,
    fsrs6_stability_after_success,
    fsrs6_stability_after_failure,
)
from simulator.math.trueskill import (
    trueskill_update,
    mu_to_fsrs_difficulty,
    fsrs_difficulty_to_mu,
)


class TrueSkillFSRS6Model(FSRS6Model):
    """
    FSRS v6 memory model where difficulty is updated using TrueSkill logic.
    """

    def __init__(self, weights: Sequence[float] | None, bounds: Bounds = Bounds()):
        super().__init__(weights, bounds)
        self.user_mu = 25.0
        self.user_sigma = 25.0 / 3.0

    def init_card(self, card: Card, rating: int) -> None:
        s, d = fsrs6_init_state(self.params, rating)
        mu = fsrs_difficulty_to_mu(d)
        sigma = 25.0 / 3.0

        card.memory_state = {"s": s, "d": d, "mu": mu, "sigma": sigma}
        card.metadata["fsrs_state"] = {"s": s, "d": d}
        card.metadata["trueskill_state"] = {"mu": mu, "sigma": sigma}

    def update_card(self, card: Card, rating: int, elapsed: float) -> None:
        s = float(card.memory_state.get("s", self.params.bounds.s_min))
        d = float(card.memory_state.get("d", self.params.bounds.d_min))
        mu = float(card.memory_state.get("mu", 25.0))
        sigma = float(card.memory_state.get("sigma", 25.0 / 3.0))

        if card.reps == 0:
            s, d = fsrs6_init_state(self.params, rating)
            mu = fsrs_difficulty_to_mu(d)
            sigma = 25.0 / 3.0
        else:
            r = fsrs6_forgetting_curve(self.params, elapsed, s)
            if elapsed < 1.0:
                s = fsrs6_stability_short_term(self.params, s, rating)
            else:
                if rating > 1:
                    s = fsrs6_stability_after_success(self.params, s, r, d, rating)
                else:
                    s = fsrs6_stability_after_failure(self.params, s, r, d)

            # TrueSkill update for difficulty
            # Card is player 2. User is player 1.
            # If rating > 1, User wins. If rating == 1, User loses.
            user_wins = rating > 1
            # In trueskill_update(mu1, sigma1, mu2, sigma2, win)
            # mu1 is User, mu2 is Card. win=True means User wins.
            _, _, new_mu, new_sigma = trueskill_update(
                self.user_mu, self.user_sigma, mu, sigma, win=user_wins
            )
            mu = new_mu
            sigma = new_sigma
            d = mu_to_fsrs_difficulty(mu)

        state = {
            "s": _clamp_s(self.params.bounds, s),
            "d": _clamp_d(self.params.bounds, d),
            "mu": mu,
            "sigma": sigma,
        }
        card.memory_state = state
        card.metadata["fsrs_state"] = {"s": state["s"], "d": state["d"]}
        card.metadata["trueskill_state"] = {"mu": mu, "sigma": sigma}
