import os
from tqdm import tqdm, trange
from loguru import logger
import numpy as np
from omegaconf import OmegaConf
from pathlib import Path
import pickle
import open3d as o3d

import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

import sys
sys.path.append('.')

from spatialafford.data.scenefun3d.dataset import SceneFunJsonDataset
from time import time
from collections import defaultdict


import numpy as np
from scipy.optimize import linear_sum_assignment

class VoxelIoUTracker:
    def __init__(self, voxel_size=0.05, combined_thresh=0.35, score_alpha=0.5,
                 max_miss=1000, ema_alpha=0.7, voxel_down_sample=0.03):
        self.voxel_size = voxel_size
        self.combined_thresh = combined_thresh
        self.score_alpha = score_alpha

        self.max_miss = max_miss
        self.ema_alpha = ema_alpha

        self.tracks = []  # 当前所有 track 状态
        self.next_id = 0
        self.frame_idx = 0
        self.voxel_down_sample = voxel_down_sample

    # ------------------------- #
    # 工具函数
    # ------------------------- #
    def voxelize_points(self, points):
        coords = np.floor(points / self.voxel_size).astype(np.int32)
        return {tuple(p) for p in coords}

    def iou_voxel_cached(self, vox1, vox2):
        inter = len(vox1 & vox2)
        union = len(vox1 | vox2)
        return inter / union if union > 0 else 0.0

    def merge_points(self, old_points, new_points):
        merged = np.concatenate([old_points, new_points], axis=0)
        pcld = o3d.geometry.PointCloud()
        pcld.points = o3d.utility.Vector3dVector(merged)
        pcld = pcld.voxel_down_sample(voxel_size=self.voxel_down_sample) 
        merged_points = np.asarray(pcld.points)
        return merged_points

    def update_feature(self, old_feat, new_feat):
        feat = self.ema_alpha * old_feat + (1 - self.ema_alpha) * new_feat
        return feat / (np.linalg.norm(feat) + 1e-8)

    # ------------------------- #
    # 主更新函数
    # ------------------------- #
    def update(self, objs_curr):
        """
        输入: objs_curr = [{'points': Nx3 np.array, 'feat': 768-d np.array, ...}, ...]
        输出: updated_tracks = [仅包含匹配更新和新建track, 含matched_obj字段]
        """
        self.frame_idx += 1

        # ---- 预处理当前帧 ----
        feat_dim = None
        for obj in objs_curr:
            emb = obj.get("obj_embedding", None)
            if emb is None:
                continue
            emb = np.asarray(emb).reshape(-1)
            if emb.size > 0:
                feat_dim = int(emb.shape[0])
                break
        if feat_dim is None:
            if len(self.tracks) > 0 and "feat" in self.tracks[0]:
                feat_dim = int(np.asarray(self.tracks[0]["feat"]).reshape(-1).shape[0])
            else:
                feat_dim = 768

        curr_objs = []
        for obj in objs_curr:
            emb = obj.get("obj_embedding", None)
            if emb is None:
                feat = np.zeros((feat_dim,), dtype=np.float32)
            else:
                feat = np.asarray(emb, dtype=np.float32).reshape(-1)
                if feat.shape[0] != feat_dim:
                    feat = np.zeros((feat_dim,), dtype=np.float32)

            feat = feat / (np.linalg.norm(feat) + 1e-8)
            vox = self.voxelize_points(obj["points"])
            curr_objs.append(
                {
                    "points": obj["points"],
                    "feat": feat,
                    "voxels": vox,
                    **{k: v for k, v in obj.items() if k not in ["points", "obj_embedding"]},
                }
            )

        # ---- 初始化阶段 ----
        if not self.tracks:
            new_tracks = []
            for obj in curr_objs:
                track = {
                    "id": self.next_id,
                    "miss": 0,
                    "points": obj["points"],
                    "feat": obj["feat"],
                    "voxels": obj["voxels"],
                    "matched_obj": obj
                }
                self.next_id += 1
                new_tracks.append(track)
            self.tracks = new_tracks
            return new_tracks  # 所有都是新建

        prev_tracks = self.tracks
        N, M = len(prev_tracks), len(curr_objs)
        sim_matrix = np.zeros((N, M))

        # ---- 匹配矩阵计算 ----
        for i, a in enumerate(prev_tracks):
            for j, b in enumerate(curr_objs):
                iou = self.iou_voxel_cached(a["voxels"], b["voxels"])
                sim = np.dot(a["feat"], b["feat"])
                if iou <= 0.05:
                    sim_matrix[i, j] = 0.0
                else:
                    sim_matrix[i, j] = self.score_alpha * sim + (1 - self.score_alpha) * iou

        # for i, a in enumerate(prev_tracks):
        #     for j, b in enumerate(curr_objs):
        #         iou = self.iou_voxel_cached(a["voxels"], b["voxels"])
        #         # sim = np.dot(a["feat"], b["feat"])
        #         sim_matrix[i, j] = iou

        # ---- 匈牙利匹配 ----
        row_ind, col_ind = linear_sum_assignment(-sim_matrix)
        matched_prev, matched_curr = set(), set()

        updated_tracks = []   # 返回的更新轨迹
        new_state_tracks = [] # 全局状态更新

        # ---- 匹配成功 ----
        for i, j in zip(row_ind, col_ind):
            if sim_matrix[i, j] >= self.combined_thresh:
                prev = prev_tracks[i]
                curr = curr_objs[j]

                merged_points = self.merge_points(prev["points"], curr["points"])
                merged_feat = self.update_feature(prev["feat"], curr["feat"])

                track = {
                    "id": prev["id"],
                    "miss": 0,
                    "points": merged_points,
                    "feat": merged_feat,
                    "voxels": self.voxelize_points(merged_points),
                    "matched_obj": curr  # ✅ 关键字段
                }

                new_state_tracks.append(track)
                updated_tracks.append(track)
                matched_prev.add(i)
                matched_curr.add(j)

        # ---- 未匹配旧track ----
        for i, prev in enumerate(prev_tracks):
            if i not in matched_prev:
                miss = prev.get("miss", 0) + 1
                if miss <= self.max_miss:
                    new_state_tracks.append({
                        "id": prev["id"],
                        "miss": miss,
                        "points": prev["points"],
                        "feat": prev["feat"],
                        "voxels": prev["voxels"]
                    })

        # ---- 未匹配新检测 ----
        for j, curr in enumerate(curr_objs):
            if j not in matched_curr:
                track = {
                    "id": self.next_id,
                    "miss": 0,
                    "points": curr["points"],
                    "feat": curr["feat"],
                    "voxels": curr["voxels"],
                    "matched_obj": curr  # ✅ 关键字段
                }
                self.next_id += 1
                new_state_tracks.append(track)
                updated_tracks.append(track)

        # ---- 更新全局状态 ----
        self.tracks = new_state_tracks
        return updated_tracks


def infer_multi_jsons(config, json_paths, save_dir):
    frame_stride = int(getattr(config, "frame_stride", 1))
    if frame_stride < 1:
        frame_stride = 1

    for json_path in tqdm(json_paths, total=len(json_paths)):
        time_start = time()
        dataset = SceneFunJsonDataset(json_path, use_depth=True)
        frames_obj_infos = dataset.data_dict['frames_obj_infos']

        track_results_dict = defaultdict(list)
        for video_id in dataset.video_ids:      
            tracker = VoxelIoUTracker(combined_thresh=config.combined_thresh, score_alpha=config.score_alpha, voxel_down_sample=config.voxel_down_sample, ema_alpha=config.ema_alpha)
            video_frames_obj_infos = frames_obj_infos[video_id]
            for i, frame_obj_infos in tqdm(enumerate(video_frames_obj_infos), total=len(video_frames_obj_infos)):
                if i % frame_stride != 0:
                    continue
                if len(frame_obj_infos) == 0:
                    continue
                valid_frame_obj_infos = []
                for obj_info in frame_obj_infos:
                    if 'points' not in obj_info or len(obj_info['points']) == 0:
                        continue
                    mask_score = obj_info['mask_score']
                    if mask_score < config.min_mask_score:
                        continue
                    valid_frame_obj_infos.append(obj_info)

                updated_tracks = tracker.update(valid_frame_obj_infos)
                for track in updated_tracks:
                    track_results_dict[f"{video_id}_{track['id']}"].append(track['matched_obj'])

        save_path = os.path.join(save_dir, f"{dataset.scene_id}.pkl")
        if os.path.exists(save_path):
            logger.warning(f"{save_path} exists, skip!")
            continue
        
        logger.info(
            f"infer {dataset.scene_id}"
        )
        track_instance_dict = {}
        for track_id, matched_objs in track_results_dict.items():
            track_instance_dict[track_id] = {
                "track_id": track_id,
                "matched_objs": matched_objs,
            }
        dataset.data_dict['track_instances_dict'] = track_instance_dict
        time_cost = time() - time_start
        logger.info(f"infer {dataset.scene_id} cost {time_cost}")
        dataset.data_dict['time_cost'] = time_cost

        with open(save_path, "wb") as f:
            pickle.dump(dataset.data_dict, f)
        logger.info(f"Save data info to {save_path} done!")


def run_with_mp(config_path):
    full_config = OmegaConf.load(config_path)
    cur_config = full_config.track_with_dino_feat
    inherited_frame_stride = int(
        getattr(
            full_config.gen_dino_feat_and_points,
            "frame_stride",
            1,
        )
    )
    if inherited_frame_stride < 1:
        inherited_frame_stride = 1
    cur_config.frame_stride = int(getattr(cur_config, "frame_stride", inherited_frame_stride))
    if cur_config.frame_stride < 1:
        cur_config.frame_stride = 1

    save_dir = os.path.join(cur_config.save_root, cur_config.save_name)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    input_paths = [
        os.path.join(cur_config.data_source, json_name) for json_name in os.listdir(cur_config.data_source)
    ]
    input_paths = [p for p in input_paths if not os.path.exists(os.path.join(save_dir, f"{Path(p).stem}.pkl"))]

    todo_paths = []
    for input_path in input_paths:
        if not os.path.exists(os.path.join(save_dir, f"{Path(input_path).stem}.pkl")):
            todo_paths.append(input_path)
    input_paths = todo_paths    
    logger.info(f"infer total {len(input_paths)} (frame_stride={cur_config.frame_stride})")
    
    with ProcessPoolExecutor(max_workers=16) as executor:
        futures = []
        for input_path in tqdm(input_paths, desc="add tasks"):
            future = executor.submit(infer_multi_jsons, cur_config, [input_path], save_dir)
            futures.append(future)
        pbar = tqdm(desc="process task", total=len(futures))
        for future in as_completed(futures):
            future.result()
            logger.info(f"process  done!")
            pbar.update()
    logger.info("done!")

    # for input_path in tqdm(input_paths[:50]):
    #     infer_multi_jsons(cur_config, [input_path], save_dir)


if __name__ == "__main__":
    from fire import Fire
    multiprocessing.set_start_method("spawn")

    Fire(run_with_mp)
