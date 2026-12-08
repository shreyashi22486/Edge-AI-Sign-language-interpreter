"""Python mirror of firmware/app/src/gesture_smoother.c (used by the laptop-only
simulation backend and checked against the C code in tests/)."""
from __future__ import annotations

from dataclasses import dataclass

NO_CLASS = -1
MAX_WINDOW = 16
MAX_CLASSES = 32


@dataclass(frozen=True)
class SmootherResult:
    stable_class: int
    committed_class: int


class GestureSmoother:
    def __init__(self, window_size: int, min_votes: int, min_confidence_permille: int,
                 none_class: int) -> None:
        window_size = max(1, min(window_size, MAX_WINDOW))
        if min_votes <= 0 or min_votes > window_size:
            min_votes = window_size
        self.window_size = window_size
        self.min_votes = min_votes
        self.min_confidence_permille = min_confidence_permille
        self.none_class = none_class
        self.reset()

    def reset(self) -> None:
        self._history = [NO_CLASS] * MAX_WINDOW
        self._next_slot = 0
        self._filled = 0
        self._latched_class = self.none_class

    def window(self) -> list[int]:
        """Votes of the current window, oldest first (NO_CLASS = unsure)."""
        if self._filled < self.window_size:
            return self._history[:self._filled]
        return self._history[self._next_slot:self.window_size] + self._history[:self._next_slot]

    def votes_for(self, class_index: int) -> int:
        """How many frames of the current window voted for this class."""
        return sum(1 for entry in self._history[:self._filled] if entry == class_index)

    def update(self, class_index: int, confidence_permille: int) -> SmootherResult:
        vote = (class_index
                if 0 <= class_index < MAX_CLASSES and confidence_permille >= self.min_confidence_permille
                else NO_CLASS)
        self._history[self._next_slot] = vote
        self._next_slot = (self._next_slot + 1) % self.window_size
        self._filled = min(self._filled + 1, self.window_size)

        votes = [0] * MAX_CLASSES
        for entry in self._history[:self._filled]:
            if entry != NO_CLASS:
                votes[entry] += 1

        best_class, best_votes = NO_CLASS, 0
        for c, count in enumerate(votes):
            if count > best_votes:
                best_class, best_votes = c, count

        stable, committed = NO_CLASS, NO_CLASS
        if best_votes >= self.min_votes:
            stable = best_class
            if best_class != self._latched_class:
                self._latched_class = best_class
                if best_class != self.none_class:
                    committed = best_class
        return SmootherResult(stable, committed)
