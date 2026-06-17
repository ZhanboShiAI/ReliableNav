from openai import OpenAI

from src.llm.llm_handler import PromptHandler
from src.llm.prompt import *
from src.utils.logger import Logger

class GPTPromptHandler(PromptHandler):
    def __init__(self, config, rgb_path=[], logger=None):
        super().__init__(config, rgb_path, logger)

        self._model_name = config.LLM.GPT_MODEL
        self._client = OpenAI(api_key=config.LLM.OPENAI_API_KEY)

    def reset(self):
        super().reset()

    def _generate_waypoint_prompt(self):
        sys_content = []
        task = {"type": "text", "text": WAYPOINT_PROMPT}
        sys_content.append(task)

        user_content = []
        for i, img in enumerate(self._img_path):
            user_content.append({"type": "text", "text": f"Image {i}:"})
            user_content.append({
                "type": "image_url", 
                "image_url": {"url": f"data:image/png; base64, {self._encoded_img(img)}"}
            })
        
        return sys_content, user_content
    
    def _get_waypoint_output(self, sys_input, user_input) -> str:
        if self._waypoint_assistant is not None:
            messages = [
                {"role": "system", "content": sys_input},
                {"role": "user", "content": user_input},
                {"role": "assistant", 
                 "content": [{"type": "text", "text": self._waypoint_assistant}]
                }
            ]
        else:
            messages = [
                {"role": "system", "content": sys_input},
                {"role": "user", "content": user_input}
            ]
        
        res = self._client.chat.completions.create(
            model=self._model_name,
            messages=messages, # type: ignore
            max_tokens=128,
            temperature=0.0,
        )
        output_text = res.choices[0].message.content
        
        return output_text # type: ignore

    def _generate_subgoal_prompt(
            self, 
            instruction: str,
            direction_candidates: list[int],
            imgs_path: list[str],
            object_list: list[list[str]],
            _sys_input = None,
            _user_input = None,
    ):
        if _sys_input is not None and _user_input is not None:
            user_content = []
            for content in _user_input:
                if content["type"] == "text":
                    if content["text"] == "<WARNING>":
                        break
                user_content.append(content)
            
            warnings_prompt1 = {
                "type": "text",
                "text": "<WARNING>",
            }
            warnings_prompt2 = self._get_warning_prompt()
            user_content.append(warnings_prompt1)
            for content in warnings_prompt2:
                user_content.append(content)
            
            return _sys_input, user_content
        
        sys_content = []
        task = {"type": "text", "text": SUBGOAL_PROMPT}
        sys_content.append(task)
    
        user_content = []
        instruction_prompt = {
            "type": "text", 
            "text": "<BEGIN>\n<INSTRUCTION>\n" + instruction
        }
        trajectory = self._get_trajectory_prompt()
        trajectory_prompt = {
            "type": "text",
            "text": "<TRAJECTORY>\n" + trajectory
        }
        waypoints_prompt1 = {
            "type": "text",
            "text": "<WAYPOINTS>"
        }
        waypoints_prompt2 = self._get_waypoints_prompt(
            direction_candidates, imgs_path
        )
        objects_prompt1 = {
            "type": "text",
            "text": "<OBJECTS>"
        }
        objects_prompt2 = self._get_objects_prompt(direction_candidates, object_list)
        warnings_prompt1 = {
            "type": "text",
            "text": "<WARNING>",
        }
        warnings_prompt2 = self._get_warning_prompt()
        user_content.append(instruction_prompt)
        user_content.append(trajectory_prompt)
        user_content.append(waypoints_prompt1)
        for content in waypoints_prompt2:
            user_content.append(content)
        user_content.append(objects_prompt1)
        for content in objects_prompt2:
            user_content.append(content)
        user_content.append(warnings_prompt1)
        for content in warnings_prompt2:
            user_content.append(content)

        return sys_content, user_content
    
    def _get_waypoints_prompt(
            self,
            direction_candidates: list[int],
            imgs_path: list[str]
    ) -> list:
        content = []
        for i, img in zip(direction_candidates, imgs_path):
            content.append({
                "type": "text",
                "text": f"Direction {i}:"
            })
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png; base64, {self._encoded_img(img)}"
                }
            })
        
        return content
    
    def _get_objects_prompt(
            self, 
            directions: list[int],
            objects_list: list[list[str]],
    ) -> list:
        content = []
        
        if len(self._double_check_obj) > 0:
            self._replace_landmark_with_idx(directions, objects_list)

        for i, objects in zip(directions, objects_list):
            content.append({
                "type": "text",
                "text": f"Objects in direction {i}:"
            })
            content.append({
                "type": "text",
                "text": ", ".join(objects)
            })

        return content
    
    def _get_warning_prompt(self) -> list[str]:
        content = []
        if len(self._warning_list) == 0:
            content.append({
                "type": "text",
                "text": "There are no warnings for the current location."
            })
            return content
        
        sorted_warning = sorted(
            self._warning_list, key=lambda x: x["warning_type"], reverse=True
        )
        for warning in sorted_warning:
            content.append({
                "type": "text",
                "text": warning["warning"],
            })
        
        # remove LLM output format warning prompt
        self._warning_list = [
            warning for warning in self._warning_list 
            if warning["warning_type"] != Logger.LLM_OUTPUT_ERROR
        ]
            
        return content
        
    def _get_subgoal_output(self, sys_input, user_input) -> str:
        if self._subgoal_assistant is not None:
            messages = [
                {"role": "system", "content": sys_input},
                {"role": "user", "content": user_input},
                {"role": "assistant", 
                 "content": [{"type": "text", "text": self._subgoal_assistant}]
                }
            ]
        else:
            messages = [
                {"role": "system", "content": sys_input},
                {"role": "user", "content": user_input}
            ]
            
        res = self._client.chat.completions.create(
            model=self._model_name,
            messages=messages, # type: ignore
            max_tokens=128,
            temperature=0.0,
        )
        output_text = res.choices[0].message.content
        
        return output_text # type: ignore
    
    def _generate_finish_prompt(self, instruction: str):
        sys_content = []
        task = {"type": "text", "text": FINISH_PROMPT}
        sys_content.append(task)
        
        user_content = []
        instruction_prompt = {
            "type": "text",
            "text": "<INSTRUCTION>\n" + instruction
        }
        user_content.append(instruction_prompt)
        trajectory = self._get_trajectory_prompt()
        trajectory_prompt = {
            "type": "text",
            "text": "<TRAJECTORY>\n" + trajectory
        }
        user_content.append(trajectory_prompt)
        for i, img in enumerate(self._img_path):
            user_content.append({
                "type": "text",
                "text": f"Image {i}:"
            })
            user_content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png; base64, {self._encoded_img(img)}"
                }
            })
        
        return sys_content, user_content
    
    def _get_finish_output(self, sys_input, user_input) -> str:
        messages = [
            {"role": "system", "content": sys_input},
            {"role": "user", "content": user_input}
        ]
        
        res = self._client.chat.completions.create(
            model=self._model_name,
            messages=messages, # type: ignore
            max_tokens=128,
            temperature=0.0,
        )
        output_text = res.choices[0].message.content

        return output_text # type: ignore
            

