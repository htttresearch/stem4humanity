"""Stateful municipal pumping model with explicit water and power ledgers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MunicipalPump:
    zone: str = "NE_WIND_SOLAR"
    sanitation_share: float = 0.85
    power_mw: float = 600.0
    capacity_m3: float = 3_600_000.0
    yield_m3_mwh: float = 1_000.0
    hourly_loss_fraction: float = 0.002
    initial_fraction: float = 0.55
    demand_m3_h: float = 300_000.0

    def initial_volume(self) -> float:
        return self.capacity_m3 * self.initial_fraction

    def demand_at(self, hour: int, demand_multiplier: float = 1.0) -> float:
        return self.demand_m3_h * (1.20 if 6 <= hour <= 10 or 17 <= hour <= 21 else 0.88) * demand_multiplier

    def advance(
        self,
        volume: float,
        requested_mw: float,
        supply_fraction: float,
        hour: int,
        *,
        demand_multiplier: float = 1.0,
    ) -> dict:
        scheduled_mw = max(0.0, min(self.power_mw, requested_mw))
        supplied_mw = scheduled_mw * supply_fraction
        pumped = supplied_mw * self.yield_m3_mwh
        lost = volume * self.hourly_loss_fraction
        demand = self.demand_at(hour, demand_multiplier)
        available = volume + pumped - lost
        delivered = min(demand, available)
        spill = max(0.0, available - delivered - self.capacity_m3)
        return {
            "requested_mw": requested_mw, "scheduled_mw": scheduled_mw, "realized_mw": supplied_mw,
            "initial_m3": volume, "pumped_m3": pumped, "lost_m3": lost, "spilled_m3": spill,
            "demand_m3": demand, "delivered_m3": delivered, "unserved_m3": demand - delivered,
            "final_m3": available - delivered - spill,
            "limits": [reason for reason, active in (
                ("pump_power", scheduled_mw != requested_mw), ("electricity_shortfall", supplied_mw != scheduled_mw),
            ) if active],
        }
