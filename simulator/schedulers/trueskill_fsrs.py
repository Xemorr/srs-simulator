from __future__ import annotations

from typing import Sequence, Any
from simulator.core import CardView, Scheduler
from simulator.math.fsrs import (
    Bounds,
    fsrs6_next_interval,
    fsrs6_init_state,
    fsrs6_forgetting_curve,
    fsrs6_stability_short_term,
    fsrs6_stability_after_success,
    fsrs6_stability_after_failure,
    _clamp_s,
)
from simulator.schedulers.fsrs import FSRS6Scheduler
from simulator.math.trueskill import (
    trueskill_update,
    mu_to_fsrs_difficulty,
    fsrs_difficulty_to_mu,
)


class TrueSkillFSRS6Scheduler(FSRS6Scheduler):
    """
    FSRS v6 scheduler where difficulty is updated using TrueSkill logic.
    Note: The scheduler should ideally match the environment's difficulty logic
    if it's trying to be 'optimal' for that environment, but here we are introducing
    a new scheduler variant that uses TrueSkill for difficulty.
    """

    def __init__(
        self,
        weights: Sequence[float] | None = None,
        desired_retention: float = 0.9,
        bounds: Bounds = Bounds(),
        priority_mode: str = "low_retrievability",
    ):
        super().__init__(weights, desired_retention, bounds, priority_mode)
        self.user_mu = 25.0
        self.user_sigma = 25.0 / 3.0

    def init_card(self, card_view: CardView, rating: int, day: float):
        s, d = fsrs6_init_state(self.params, rating)
        mu = fsrs_difficulty_to_mu(d)
        sigma = 25.0 / 3.0
        state = {"s": s, "mu": mu, "sigma": sigma}
        interval = fsrs6_next_interval(self.params, s, self.desired_retention)
        return interval, state

    def schedule(
        self, card_view: CardView, rating: int, elapsed: float, day: float
    ) -> tuple[float, Any]:
        state = card_view.scheduler_state or {
            "s": fsrs6_init_state(self.params, 3)[0],
            "mu": fsrs_difficulty_to_mu(fsrs6_init_state(self.params, 3)[1]),
            "sigma": 25.0 / 3.0,
        }
        s = max(self.params.bounds.s_min, float(state["s"]))
        mu = float(state.get("mu", 25.0))
        sigma = float(state.get("sigma", 25.0 / 3.0))
        d = mu_to_fsrs_difficulty(mu)

        r = fsrs6_forgetting_curve(self.params, elapsed, s)
        if elapsed < 1.0:
            s = fsrs6_stability_short_term(self.params, s, rating)
        else:
            if rating > 1:
                s = fsrs6_stability_after_success(self.params, s, r, d, rating)
            else:
                s = fsrs6_stability_after_failure(self.params, s, r, d)

        # TrueSkill update for difficulty
        user_wins = rating > 1
        _, _, new_mu, new_sigma = trueskill_update(
            self.user_mu, self.user_sigma, mu, sigma, win=user_wins
        )
        mu = new_mu
        sigma = new_sigma

        state = {
            "s": _clamp_s(self.params.bounds, s),
            "mu": mu,
            "sigma": sigma,
        }
        interval = fsrs6_next_interval(self.params, state["s"], self.desired_retention)
        return interval, state
