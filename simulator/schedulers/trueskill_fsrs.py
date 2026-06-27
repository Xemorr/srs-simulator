from __future__ import annotations

from typing import Sequence
from simulator.core import CardView, Scheduler
from simulator.math.fsrs import Bounds, fsrs6_next_interval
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

    def schedule(
        self, card_view: CardView, rating: int, elapsed: float, day: float
    ) -> tuple[float, any]:
        # CardView does not have memory_state directly, it's hidden from the scheduler
        # usually. FSRS6Scheduler uses card_view.metadata["fsrs_state"].

        # Actually, let's look at FSRS6Scheduler.schedule in simulator/schedulers/fsrs.py
        return super().schedule(card_view, rating, elapsed, day)
