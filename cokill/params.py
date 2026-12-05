"""Parameters. Defaults are the values printed in the Supplementary Information of
Johnson et al., Cell 188:4711 (2025) (pdac_therapy / hypoxia models). Units: minutes, micrometres."""
from dataclasses import dataclass, replace

@dataclass(frozen=True)
class Params:
    rho: float = 0.012      # damage repair rate (1/min); SI: 95% repair in 250 min
    T: float = 15.0         # mean attack duration (min)
    rAD: float = 1.0        # damage per attacker per minute (attacker-minutes)
    a0: float = 7.2e-5      # baseline apoptosis rate (1/min), pdac_therapy
    aM: float = 0.023       # maximal apoptosis rate (1/min)
    dh: float = 45.0        # half-max damage
    h: float = 16.0         # Hill power of damage -> apoptosis
    r: float = 7.2e-4       # division rate (1/min) ("live" cycle model)
    step: bool = False      # use step hazard (h -> infinity)
    dD: float = 0.5         # damage grid step for the generator discretisation
    Dmax: float = 220.0     # damage truncation (hazard is saturated far below this)

    def with_(self, **kw):
        return replace(self, **kw)

    @property
    def q(self):            # dimensionless repair-duration product rho*T
        return self.rho * self.T

    @property
    def chi(self):          # cooperativity index: attackers needed to hold damage at d_h in steady state
        return self.rho * self.dh / self.rAD

DEFAULT = Params()
