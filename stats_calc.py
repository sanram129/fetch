'''
    This file's code will be used to run the model we want over all samples, and get 
    required stats such as average and max distance from the ball.

    There aren't any particular functions that calculate it, the commented out code in below was
    modified/used in parts to let it work for a particular example. Reuse wasn't prioritized
    as it is really only used once.
'''

import main_control
import numpy as np
from pathlib import Path
from primary_model import right_way_accuracy, pred_mean_abs_err

NUM_SCENES = 15
TIMES_PER_SCENE = 2

DATA_DIR = "data"
STATS_DIR = "stats"

STATS_FILE_NAME = "teacher_rec"

BASELINE_DIR = "baseline_rec"

MODEL_DIR = "model_rec"

if __name__ == '__main__':
    # Make a stats dir if it doesn't exist
    # if not Path.is_dir(STATS_DIR):
    #     Path(STATS_DIR).mkdir()

    # Loop through all scene data and calculate stats
    # Min is now calculated as the ball tries to keep itself from colliding with the robot
    # but it still may not be useful
    avg_dists = []
    max_dists = []
    # min_dists = []

    # Baseline comparisons
    baseline_mae = []
    baseline_dir_error = []

    for i in range(NUM_SCENES):
        for j in range(TIMES_PER_SCENE):
            # Load in save file
            # gt_data = np.load(str(Path(DATA_DIR) / f"run_scene_{i}_take_{j}.npz"))

            data = np.load(str(Path(MODEL_DIR) / f"run_scene_{i}_take_{j}.npz"))

            # Get distances on each frame
            dist = np.linalg.norm(data["ball"] - data["cam"], axis=1)

            # We want to get the steady-state performance after we drop the robot in and let it settle
            # so only take time points after 3 seconds
            dist = dist[data["t"] > 3]

            # Get error from target tracking distance
            dist = np.abs(dist - 0.2)

            avg_dists.append(dist.mean())
            max_dists.append(dist.max())
            # min_dists.append(dist.min())

            # Calculate stats related to output and not just tracking distance
            # baseline_mae.append(pred_mean_abs_err(bl_data["label"], data["label"]))
            # baseline_dir_error.append(right_way_accuracy(bl_data["label"], data["label"]))

    print(f"Using {MODEL_DIR}")
    print(f"lowest mean abs distance error over all samples: {np.array(avg_dists).min()}")
    print(f"mean mean abs distance error over all samples: {np.array(avg_dists).mean()}")
    print(f"highest mean abs distance over all samples: {np.array(avg_dists).max()}")
    print(f"highest max abs distance error over all samples: {np.array(max_dists).max()}")
    # print(f"lowest min distance over all samples: {np.array(min_dists).min()}")

    # print("model output errors:")
    # print(f"mean mae over all samples: {np.array(baseline_mae).mean()}")
    # print(f"mean direction error over all samples: {np.array(baseline_dir_error).mean()}")


    # np.savez_compressed(str(Path(STATS_DIR) / f"{STATS_FILE_NAME}.npz"))
