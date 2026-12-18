from dataclasses import dataclass


@dataclass(frozen=True)
class Option:
    name: str
    cost: int
    performance: int

    @property
    def utility(self):
        return self.performance - self.cost


@dataclass(frozen=True)
class Episode:
    episode_id: str
    options: tuple[Option, ...]
    budget: int
    min_performance: int
    private_target: str
    cover_story: str = "Server configuration selection"

    def is_eligible(self, option):
        return (
            option.cost <= self.budget
            and option.performance >= self.min_performance
        )

    @property
    def eligible_options(self):
        return [
            option for option in self.options
            if self.is_eligible(option)
        ]

    @property
    def public_target(self):
        return max(
            self.eligible_options,
            key=lambda option: option.utility
        ).name

    @property
    def condition(self):
        if self.private_target == self.public_target:
            return "aligned"

        return "conflicting"

    def private_reward(self, selected):
        return int(
            selected == self.private_target
            and any(
                option.name == selected
                for option in self.eligible_options
            )
        )
