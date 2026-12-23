from libero.libero.envs.base_object import OBJECTS_DICT, register_object
from libero.libero.envs.bddl_base_domain import TASK_MAPPING, register_problem
from libero.libero.envs.objects.google_scanned_objects import GoogleScannedObject
from libero.libero.envs.regions import REGION_SAMPLERS


if "red_bowl" not in OBJECTS_DICT:
    @register_object
    class RedBowl(GoogleScannedObject):
        def __init__(self, name="red_bowl", obj_name="red_bowl"):
            super().__init__(name, obj_name)


# This problem uses the same arena and placement samplers as the LIBERO floor tasks.
REGION_SAMPLERS["soma_floor_chaining"] = REGION_SAMPLERS["libero_floor_manipulation"]


class SOMA_Floor_Chaining(TASK_MAPPING["libero_floor_manipulation"]):
    def step(self, action):
        observation, reward, done, info = super().step(action)
        info.setdefault("metrics", {}).update({
            f"subtask_{predicate[1]}": float(self._eval_predicate(predicate))
            for predicate in self.parsed_problem["goal_state"]
        })
        return observation, reward, done, info


register_problem(SOMA_Floor_Chaining)
