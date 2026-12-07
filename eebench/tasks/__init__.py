from .t1_three_phase import ThreePhasePowerTask
from .t2_per_unit import PerUnitTransformerTask
from .t3_fault import FaultCurrentTask

TASKS = {t.task_id: t for t in (ThreePhasePowerTask(), PerUnitTransformerTask(), FaultCurrentTask())}

__all__ = ["TASKS"]
