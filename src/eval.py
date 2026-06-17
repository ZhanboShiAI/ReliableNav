import json
from collections import defaultdict
from tqdm import trange

from habitat import Env, logger
from habitat.config.default import Config

from src.reliable_agent import ReliableAgent

def eval_agent(config: Config) -> None:
    split = config.EVAL.SPLIT
    config.defrost()
    config.TASK_CONFIG.DATASET.SPLIT = split
    config.TASK_CONFIG.TASK.NDTW.SPLIT = split
    config.TASK_CONFIG.TASK.SDTW.SPLIT = split
    config.freeze()

    env = Env(config=config.TASK_CONFIG)
    agent = ReliableAgent(config=config)

    metrics = defaultdict(float)
    num_episodes = min(config.EVAL.EPISODE_COUNT, len(env.episodes))
    for _ in trange(num_episodes):
        observations = env.reset()
        agent.reset(env)

        while not env.episode_over:
            agent.draw_rgb(observations)
            action = agent.act(observations)
                
            observations = env.step(action)
        agent.save_video()
            
        for m, v in env.get_metrics().items():
            metrics[m] += v
    
    metrics = {k: v / num_episodes for k, v in metrics.items()}

    logger.info(f"Averaged Metrics for {config.EVAL.NONLEARNING.AGENT}: ")
    for key in metrics.keys():
        logger.info("{}: {:3f}".format(key, metrics[key]))
    
    with open(f"stats_{config.EVAL.NONLEARNING.AGENT}_{split}.json", "w") as f:
        json.dump(metrics, f, indent=4)
    