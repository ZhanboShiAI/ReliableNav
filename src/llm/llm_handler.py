import base64
import re
import ast
import matplotlib.pyplot as plt
from typing import Union

from src.utils.logger import Logger
from src.llm.prompt import *

class PromptHandler():
    def __init__(self, config, rgb_path=[], logger: Logger=None): # type: ignore
        self._config = config
        self._img_path = rgb_path
        self._max_single_call = config.LLM.MAX_SINGLE_CALL
        self._logger = logger

    def reset(self):
        self._waypoint_assistant = None
        self._subgoal_assistant = None
        self._subgoal_list = []
        self._warning_list = []
        
        self._direction_candidates = []
        self._double_check_obj = []
        self._incoming_direction = -1
        self._incoming_double_check = False
    
    def _generate_waypoint_prompt(self):
        raise NotImplementedError
    
    def _generate_subgoal_prompt(
            self, instruction, direction_candidates, 
            imgs_path, object_list, _sys_input, _user_input
    ):
        raise NotImplementedError
    
    def _generate_finish_prompt(self, instruction: str):
        raise NotImplementedError
    
    def _get_waypoint_output(self, sys_input, user_input):
        raise NotImplementedError
    
    def _get_subgoal_output(self, sys_input, user_input):
        raise NotImplementedError
    
    def _get_finish_output(self, sys_input, user_input):
        raise NotImplementedError
    
    def _get_trajectory_prompt(self) -> str:
        if len(self._subgoal_list) == 0:
            return INIT_SUBGOAL
        
        trajectory = ""
        for info in self._subgoal_list:
            if info["landmark"] is not None:
                goal = "<{}, {}>".format(info["action"], info["landmark"])
            else:
                goal = "<{}>".format(info["action"])
            trajectory += goal + " -> "
        
        trajectory = trajectory[:-4]
        return trajectory
    
    def _encoded_img(self, img_input):
        with open(img_input, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")

    def _decode_img(self, img_input):
        return base64.b64decode(img_input)

    def add_warning(self, warning: str, warning_type: int):
        self._warning_list.append({
            "warning": warning,
            "warning_type": warning_type
        })

    def get_waypoint(self) -> list[int]:
        sys_input, user_input = self._generate_waypoint_prompt()

        flag = False
        answer = []
        for i in range(self._max_single_call):
            try:
                raw_output = self._get_waypoint_output(sys_input, user_input)
                answer = raw_output.replace(" ", "")
                idx1 = answer.rfind("{")
                idx2 = answer.rfind("}")
                if idx1 != -1 and idx2 != -1:
                    answer = answer[idx1 + 1 : idx2]
                    answer = answer.split(",")

                    waypoints = []
                    for item in answer:
                        match = re.search(r"Image(\d+)", item, re.IGNORECASE)
                        if match:
                            waypoints.append(int(match.group(1)))
                        else:
                            continue
                    
                    if len(waypoints) > 0:
                        flag = True
                        self._waypoint_assistant = f"""""" + raw_output
                        break
            
            except Exception as e:
                msg = f"Function get_waypoint(llm_handler.py) error: {e}"
                print(msg)
                self._logger.log(msg, Logger.LOG, Logger.UNKNOWN_ERROR)
                continue

        self._log_input(sys_input, user_input)
        if flag:
            self._log_output(raw_output, "WAYPOINT")
            return waypoints
        else:
            msg = "Function get_waypoint(llm_handler.py) error: Max LLM call reached, error in getting waypoint"
            self._log_output_error(msg)
            return []
        
    def get_subgoal(
            self, 
            instruction: str,
            direction_candidates: list[int], 
            imgs_path: list[str],
            object_list: list[list[str]],
    ) -> dict:
        self._direction_candidates = direction_candidates

        sys_input = None
        user_input = None

        flag = False
        answer = {}
        for i in range(self._max_single_call):
            try:
                sys_input, user_input = self._generate_subgoal_prompt(
                    instruction, direction_candidates, imgs_path, object_list, 
                    sys_input, user_input
                )

                raw_output = self._get_subgoal_output(sys_input, user_input)
                answer = raw_output.replace(" ", "")
                idx1 = answer.rfind("Answer={")
                idx2 = answer.rfind("}")
                
                if idx1 != -1 and idx2 != -1:
                    answer = answer[idx1 + 7 : idx2 + 1]
                    if "FINISHED" in answer:
                        return {"action": "FINISHED", "direction": None, "landmark": None}

                    answer = ast.literal_eval(answer)
                    if "ACTION" in answer.keys() and "DIRECTION" in answer.keys():
                        action = str(answer["ACTION"])
                        direction = int(answer["DIRECTION"])
                        if "LANDMARK" in answer.keys():
                            landmark = str(answer["LANDMARK"]).lower()
                        else:
                            landmark = None
                        if self._check_subgoal(
                            action, direction, landmark, direction_candidates, object_list
                        ):
                            flag = True
                            self._subgoal_assistant = f"""""" + raw_output
                            if self._incoming_double_check:
                                self._incoming_double_check = False
                            break
            
            except Exception as e:
                msg = f"Function get_subgoal(llm_handler.py) error: {e}"
                print(msg)
                self._logger.log(msg, Logger.LOG, Logger.UNKNOWN_ERROR)
                continue
        
        self._log_input(sys_input, user_input)
        if flag:
            self._log_output(raw_output, "SUBGOAL")
            self._subgoal_list.append({
                "action": action,
                "direction": direction,
                "landmark": landmark
            })
            self._warning_list = []
            return {"action": action, "direction": direction, "landmark": landmark}
        else:
            msg = "Function get_subgoal(llm_handler.py) error: Max LLM call reached, error in getting subgoal"
            self._log_output_error(msg)
            return {"action": None, "direction": None, "landmark": None}
        
    def _check_subgoal(
            self, 
            action: str, 
            direction: int, 
            landmark: Union[str, None],
            direction_candidates: list[int],
            object_list: list[list[str]],
    ) -> bool:
        if action not in [
            "Move_forward", "Go_through_door", "Go_upstairs", "Go_downstairs", 
            "Go_towards", "Go_past_from_left", "Go_past_from_right"
        ]:
            self.add_warning(
                "Do not choose <{}> as your action because it is not in allowed <ACTIONS>.".format(action),
                Logger.LLM_OUTPUT_ERROR
            )
            return False
        
        if direction not in direction_candidates:
            self.add_warning(
                "Do not choose direction {} because it is not in <WAYPOINTS>.".format(direction),
                Logger.LLM_OUTPUT_ERROR
            )
            return False

        if self._incoming_direction != -1 and direction == self._incoming_direction:
            if not self._incoming_double_check:
                if landmark is None:
                    self.add_warning(
                        f"Your last answer in current location is Answer={{'ACTION': {action}, 'DIRECTION': {direction}}}. However, Direction {direction} is the direction you came from. Are you sure that you want to move in this direction, which means you want to go back? If not, please choose another direction.", 
                        Logger.LLM_OUTPUT_ERROR
                    )
                else:
                    self.add_warning(
                        f"Your last answer in current location is Answer={{'ACTION': {action}, 'DIRECTION': {direction}, 'LANDMARK': {landmark}}}. However, Direction {direction} is the direction you came from. Are you sure that you want to move in this direction, which means you want to go back? If not, please choose another direction.", 
                        Logger.LLM_OUTPUT_ERROR
                    )
                self._incoming_double_check = True
                return False
        
        if landmark is not None:
            direction_idx = direction_candidates.index(direction)
            if landmark not in object_list[direction_idx]:
                self.add_warning(
                    "Do not choose <{}> as the landmark because it is not in <Objects in direction {}> list when you choose direction {} as your next subgoal.".format(landmark, direction, direction),
                    Logger.LLM_OUTPUT_ERROR
                )
                return False
        
        if action in ["Move_forward", "Go_upstairs", "Go_downstairs"]:
            if landmark is not None:
                self.add_warning(
                    "Do not set a landmark if your action is <{}>.".format(action),
                    Logger.LLM_OUTPUT_ERROR
                )
                return False
        elif action in ["Go_through_door", "Go_towards", "Go_past_from_left", "Go_past_from_right"]:
            if landmark is None:
                self.add_warning(
                    "You should set a landmark if your action is <{}>.".format(action),
                    Logger.LLM_OUTPUT_ERROR
                )
                return False

        return True
        
    def add_incoming_warning(self, direction: int):
        if direction >= 0:
            self._incoming_direction = direction
            warning = "Direction {} is the direction you came from. If you want to choose this direction as your next subgoal, which means you want to go back, please consider it carefully.".format(direction)
            warning_type = Logger.VISITED_WARNING
            self.add_warning(warning, warning_type)

    def add_unpassable_warning(
            self,
            landmark: Union[str, None],
            direction: int,
    ) -> None:
        if landmark is None:
            warning = "Direction {} is unpassable. Please choose another direction as your next subgoal.".format(direction)
        else:
            warning = "Landmark {} in Direction {} is unpassable. Please choose another landmark and/or direction as your next subgoal.".format(landmark, direction)
        
        self.add_warning(warning, Logger.UNPASSABLE_WARNING)

    def add_double_check_warning(
            self,
            action: str,
            direction: int,
            landmark: str,
    ) -> None:
        warning = f"Your last answer in current location is Answer={{'ACTION': {action}, 'DIRECTION': {direction}, 'LANDMARK': {landmark}}}. The <WAYPOINTS> and <OBJECTS> show that there are multiple {landmark} in current location. Now these {landmark} are marked and tagged with IDs. To make your subgoal more reliable, please check the plan and output the landmark with IDs. For example, if you want to choose the {landmark} with ID 1, your answer should be formatted as Answer={{'ACTION': {action}, 'DIRECTION': {direction}, 'LANDMARK': {landmark}_1}} in this step."
        self.add_warning(warning, Logger.DOUBLE_CHECK_WARNING)

    def add_mask_info(
            self,
            idx: int,
            direction: int,
            landmark: str,
    ) -> None:
        self._double_check_obj.append({
            "direction": direction,
            "landmark": landmark,
            "idx": idx,
        })

    def _replace_landmark_with_idx(
            self,
            directions: list[int],
            objects_list: list[list[str]],
    ) -> None:
        landmark = self._double_check_obj[0]["landmark"]
        direction2idx = {}
        for obj in self._double_check_obj:
            if obj["direction"] not in direction2idx:
                direction2idx[obj["direction"]] = []
            direction2idx[obj["direction"]].append(obj["idx"])
        
        for direction, obj_list in zip(directions, objects_list):
            if landmark in obj_list and direction in direction2idx:
                obj_list.remove(landmark)
                for idx in direction2idx[direction]:
                    obj_list.append(f"{landmark}_{idx}")
        
        self._double_check_obj = []

    def remove_trajectory(self):
        self._subgoal_list.pop()
        
    def check_finish(
            self,
            instruction: str,
    ) -> int:
        sys_input, user_input = self._generate_finish_prompt(instruction)
        return_value = -1
        flag = False
        for i in range(self._max_single_call):
            try:
                raw_output = self._get_finish_output(sys_input, user_input)
                answer = raw_output.replace(" ", "")
                idx1 = answer.rfind("Answer={")
                idx2 = answer.rfind("}")
                if idx1 != -1 and idx2 != -1:
                    answer = answer[idx1 + 7 : idx2 + 1]
                    if "FINISHED" in answer:
                        return_value = 1
                        flag = True
                        break
                    elif "IN_PROGRESS" in answer:
                        return_value = 0
                        flag = True
                        break
            
            except Exception as e:
                msg = f"Function check_finish(llm_handler.py) error: {e}"
                print(msg)
                self._logger.log(msg, Logger.LOG, Logger.UNKNOWN_ERROR)
                continue
        
        self._log_input(sys_input, user_input)
        if flag:
            self._log_output(raw_output, "CHECK_FINISH")
        else:
            msg = "Function check_finish(llm_handler.py) error: Max LLM call reached, error in checking finish"
            self._log_output_error(msg)
        
        return return_value

    def _log_input(self, sys_input, user_input, save_img=False):
        self._logger.log("--------------------------------", Logger.LLM_INPUT)
        print("--------------------------------")

        for content in sys_input:
            if content["type"] == "text":
                self._logger.log(content["text"], Logger.LLM_INPUT)
                print(content["text"])
        idx = 0
        for content in user_input:
            if content["type"] == "text":
                self._logger.log(content["text"], Logger.LLM_INPUT)
                print(content["text"])
            elif content["type"] == "image_url":
                if save_img:
                    encoded_img = content["image_url"]["url"].split(",")[1]
                    decoded_img = self._decode_img(encoded_img)
                    with open(f"data/image/rgb_check/subgoal_{idx}.png", "wb") as f:
                        f.write(decoded_img)
                idx += 1
        self._logger.log("--------------------------------\n", Logger.LLM_INPUT)
        print("--------------------------------\n")

    def _log_output(self, raw_output, output_type: str):
        self._logger.log("--------------------------------", Logger.LLM_OUTPUT)
        print("--------------------------------")
        self._logger.log(f"{output_type} RAW_OUTPUT: {raw_output}", Logger.LLM_OUTPUT)
        print(f"{output_type} RAW_OUTPUT: {raw_output}")
        self._logger.log("--------------------------------\n", Logger.LLM_OUTPUT)
        print("--------------------------------\n")

    def _log_output_error(self, error):
        self._logger.log("--------------------------------", Logger.LLM_OUTPUT)
        print("--------------------------------")
        self._logger.log(error, Logger.LLM_OUTPUT)
        print(error)
        self._logger.log("--------------------------------\n", Logger.LLM_OUTPUT)
        print("--------------------------------\n")