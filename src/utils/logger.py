import os
import textwrap
import time
import imageio
import numpy as np

from threading import Lock
from datetime import datetime, timedelta
from PIL import Image, ImageDraw, ImageFont

class Logger():
    _instance = None
    _lock = Lock()

    UNKNOWN_ERROR = 1
    META_ERROR = 2
    NAV_ERROR = 3
    MISSING_OBJ_WARNING = 4
    UNPASSABLE_WARNING = 5
    LLM_OUTPUT_ERROR = 6
    VISITED_WARNING = 7
    DOUBLE_CHECK_WARNING = 8
    LOG = 11
    ACTION = 12
    LLM_OUTPUT = 13
    LLM_INPUT = 14

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(Logger, cls).__new__(cls)
        return cls._instance
    
    def reset(self, config, episode_id):
        self._config = config
        self._log_dir = config.LOG.LOG_DIR
        if not os.path.exists(self._log_dir):
            os.makedirs(self._log_dir)

        self._episode_id = episode_id
        
        self._make_file()
        self._clean_file()

    def _dated_msg(self, msg):
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()) + " " + msg
    
    def log(
            self,
            msg: str,
            log_type: int = 0,
            error_code: int = -1,
    ):
        if not self._write_log:
            print(msg)
            return
        
        msg = self._dated_msg(msg)
        if log_type == self.LOG:
            with open(self._log_path, "a") as f:
                f.write(msg + "\n")
        elif log_type == self.ACTION:
            with open(self._act_path, "a") as f:
                f.write(msg + "\n")
        elif log_type == self.LLM_INPUT:
            with open(self._llm_input_path, "a") as f:
                f.write(msg + "\n")
        elif log_type == self.LLM_OUTPUT:
            with open(self._llm_output_path, "a") as f:
                f.write(msg + "\n")
        else:
            return
        
        if error_code != -1:
            with open(self._err_path, "a") as f:
                f.write(str(error_code) + "\n")

    def save_video(self, img_list: list):
        with imageio.get_writer(self._video_path, fps=5) as video:
            for img in img_list:
                new_img = Image.new("RGB", (img.width, img.height), (0, 0, 0))
                new_img.paste(img, (0, 0))
                video.append_data(np.array(new_img))


    def _make_file(self):
        path = os.path.join(self._log_dir, self._episode_id)
        if not os.path.exists(path):
            os.makedirs(path)
        self._act_path = os.path.join(path, 'act.txt')
        self._err_path = os.path.join(path, 'err_code.txt')
        self._llm_input_path = os.path.join(path, 'llm_input.txt')
        self._llm_output_path = os.path.join(path, 'llm_output.txt')
        self._log_path = os.path.join(path, 'log.txt')
        self._video_path = os.path.join(path, 'video.mp4')
    
    def _clean_file(self):
        if self._config.LOG.CLEAN:
            open(self._log_path, "w").close()
            open(self._act_path, "w").close()            
            open(self._err_path, "w").close()
        else:
            open(self._log_path, "a").close()
            open(self._act_path, "a").close()
            open(self._err_path, "a").close()
        
        if self._config.LOG.USE_LLM_LOG:
            open(self._llm_input_path, "a").close()
            open(self._llm_output_path, "a").close()
        else:
            open(self._llm_input_path, "w").close()
            open(self._llm_output_path, "w").close()
        
        self._write_log = self._config.LOG.WRITE_LOG

    def get_logged_action(self) -> list:
        actions = []
        with open(self._act_path, 'r') as f:
            act_lines = f.readlines()
        for line in act_lines:
            action_str = line.split(" ")[2]
            try:
                action = int(action_str)
                actions.append(action)
            except:
                # ignore the delimiter in action log file
                actions.append(-1)
        
        if len(actions) > 0:
            actions.append(0)

        return actions
