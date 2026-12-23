import json
import numpy as np
import cv2
import imageio
from pycocotools import mask as mask_utils
from loguru import logger 

from torch.utils.data import Dataset
import pickle
from spatialafford.geometry.points import generate_point, convert_world_pcd_to_cam_uv_xyz
# from retrying import retry

class SceneFunJsonDataset(Dataset):
    def __init__(self, result_path, use_depth=False):
        super().__init__()
        self.use_depth = use_depth
        if result_path.endswith("json"):
            with open(result_path, "r") as f:
                self.data_dict  = json.load(f)
        else:
            with open(result_path, "rb") as f:
                self.data_dict = pickle.load(f)

        self.json_path = result_path
        self.meta_info = self.data_dict["meta_info"]
        self.visit_id = self.meta_info["visit_id"]
        self.scene_id = self.visit_id
        self.video_ids = self.meta_info["video_ids"]
        self.mesh_path = self.meta_info["mesh_path"]

        self.query_nouns = self.meta_info['query_objects']
        self.texts = ". ".join(self.query_nouns)
        
        self.descriptions = self.meta_info['descriptions']
        self.affordance_querys = self.meta_info['affordance_querys']
        self.affordance_objects = self.meta_info['affordance_objects']

        self.videos_info = self.data_dict['videos_info']
        self.annotations = self.data_dict.get("video_annotations", {})

        frames_info = {}
        for video_id in self.videos_info:
            video_frames_info = self.videos_info[video_id]
            for frame_id in video_frames_info:
                frame_info = video_frames_info[frame_id]
                frames_info[frame_id] = frame_info
        self.frames_info = frames_info

    @property
    def total_video_num(self):
        return len(self.video_ids)

    def get_video_len(self, video_id):
        return len(self.videos_info[video_id])

    def get_video_frames_ids(self, video_id):
        return list(self.videos_info[video_id].keys())


    def get_item_in_video(self, video_id, frame_index):
        all_frames_ids = self.get_video_frames_ids(video_id)
        frame_id = all_frames_ids[frame_index]
        frame_info = self.videos_info[video_id][frame_id]
        image_path = frame_info["image_path"]
        image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
        data_info = {
            "frame_id": frame_id,
            "img": image,
            "pose": frame_info.get('pose', None), # cam to world,
            "image_intrinsics": frame_info.get('intrinsic', None), # cam K
            "depth_intrinsics": frame_info.get('intrinsic', None)
        }

        if self.use_depth:
            depth = imageio.v2.imread(frame_info['depth_path']) / 1000
            data_info["depth"] = depth

        if frame_id in self.annotations[video_id]:
            frame_anno = self.annotations[video_id][frame_id]
            bboxes = [info['bbox'] for info in frame_anno]
            data_info['bboxes'] = bboxes
            if len(bboxes) > 0 and "mask" in frame_anno[0]:
                masks = [info['mask'] for info in frame_anno]
                mask_scores = [info['mask_score'] for info in frame_anno]
                data_info['masks'] = masks
                data_info['mask_scores'] = mask_scores
        else:
            data_info['bboxes'] = []                

        return data_info
    

class SceneFunTrackDataset(Dataset):
    def __init__(self, result_path, use_depth=False):
        super().__init__()
        if result_path.endswith("json"):
            with open(result_path, "r") as f:
                self.data_dict  = json.load(f)
        else:
            with open(result_path, "rb") as f:
                self.data_dict = pickle.load(f)
        self.result_path = result_path
        self.use_depth = use_depth
        self.meta_info = self.data_dict["meta_info"]
        self.visit_id = self.meta_info["visit_id"]
        self.scene_id = self.visit_id
        self.video_ids = self.meta_info["video_ids"]
        self.mesh_path = self.meta_info["mesh_path"]

        self.query_nouns = self.meta_info['query_objects']
        self.texts = ". ".join(self.query_nouns)
        
        self.descriptions = self.meta_info['descriptions']
        self.affordance_querys = self.meta_info['affordance_querys']
        self.affordance_objects = self.meta_info['affordance_objects']

        self.videos_info = self.data_dict['videos_info']
        self.video_annotations = self.data_dict.get("video_annotations", {})
        self.video_track_results = self.data_dict.get("video_track_results", {})

        track_results = {}
        frames_info = {}
        for video_id in self.videos_info:
            video_frames_info = self.videos_info[video_id]
            for frame_id in video_frames_info:
                frame_info = video_frames_info[frame_id]
                frames_info[frame_id] = frame_info
        for video_id in self.video_track_results:
            track_results_in_one_video = self.video_track_results[video_id]
            track_ids = list(track_results_in_one_video.keys())
            for track_id in track_ids:
                new_track_id = f"{video_id}_{track_id}"
                track_result = track_results_in_one_video[track_id]
                track_result['video_id'] = video_id
                track_results[new_track_id] = track_result
        self.frames_info = frames_info
        self.track_results = track_results
        self.track_ids = list(self.track_results.keys())
        self.frame_ids = list(self.frames_info.keys())


    def __len__(self):
        return len(self.track_ids)
    
    def get_track_ids(self):
        return self.track_ids
    
    def get_track_by_id(self, track_id):
        index = self.track_ids.index(track_id)
        return self.__getitem__(index)
    
    def get_ori_track(self, track_id):
        return self.track_results[track_id]['track_infos']
    
    def get_track_length(self, track_id):
        return len(self.get_ori_track(track_id))
    
    def convert_depth_to_image_cam(self, depth, image, depth_intrinsic, image_intrinsic, pose):
        h, w = depth.shape
        depth_points, _ = generate_point(np.ones((h, w, 3)), depth, np.ones((h, w)), depth_intrinsic, pose)
        depth_uv_on_cam_image, depth_points_on_cam_image = convert_world_pcd_to_cam_uv_xyz(depth_points, pose, image_intrinsic)

        image_h, image_w = image.shape[:2]

        proj_mask = (depth_uv_on_cam_image[:, 0] < 0).astype(np.int32) + (depth_uv_on_cam_image[:, 0] >= image_w).astype(np.int32) 
        proj_mask += (depth_uv_on_cam_image[:, 1] < 0).astype(np.int32) + (depth_uv_on_cam_image[:, 1] >= image_h).astype(np.int32) 
        proj_mask += depth_points_on_cam_image[:, -1] <= 0
        valid_uv = depth_uv_on_cam_image[proj_mask == 0]
        valid_points = depth_points_on_cam_image[proj_mask==0]
        image_h, image_w = image.shape[:2]

        new_image = image.copy()
        new_image[valid_uv[:, 1], valid_uv[:, 0]] = (255, 0 , 0)
        new_depth = np.zeros((new_image.shape[0], new_image.shape[1]))
        new_depth[valid_uv[:, 1], valid_uv[:, 0]] = valid_points[:, -1]
        return new_depth    

    def get_frame_info_in_track(self, track_id, frame_id):
        track_result = self.track_results[track_id]
        track_infos = track_result["track_infos"]
        track_frame_ids = [info['frame_id'] for info in track_infos]
        frame_idx_in_track = track_frame_ids.index(frame_id)
        track_info = track_infos[frame_idx_in_track]

        frame_id = track_info['frame_id']
        frame_info = self.frames_info[frame_id]
        image_path = frame_info["image_path"]
        image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)

        data_info = {
            "frame_id": frame_id,
            "frame_idx": self.frame_ids.index(frame_id),
            "img": image,
            "tag": track_info['tag'],
            "score": track_info['score']
        }

        if "pose" in frame_info:
            data_info.update({
                "pose": np.array(frame_info['pose']), # cam to world,
                "image_intrinsic": np.array(frame_info['intrinsic']), # image camera_K
                "depth_intrinsic": np.array(frame_info['intrinsic']), # depth camera K
                "intrinsics":  np.array(frame_info['intrinsic']), # 对齐之前的key, image camera K
            })
            if self.use_depth:
                depth = imageio.v2.imread(frame_info['depth_path']) / 1000
                data_info["depth"] = depth            
        else:
            data_info.update({
                "pose": None, # cam to world,
                "image_intrinsic": None, # image camera_K
                "depth_intrinsic": None, # depth camera K
                "intrinsics":  None, # 对齐之前的key, image camera K
            })

        data_info["bbox"] = track_info['bbox']
        data_info['bbox_area'] = (track_info['bbox'][2] - track_info['bbox'][0]) * (track_info['bbox'][3] - track_info['bbox'][1])
        if 'mask' in track_info:
            data_info['mask'] = mask_utils.decode(track_info['mask']).astype(bool)
        return data_info

    def __getitem__(self, index):
        track_id = self.track_ids[index]
        track_result = self.track_results[track_id]
        track_length = self.get_track_length(track_id)
        track_infos_with_frame_info = []
        track_infos = track_result["track_infos"]
        track_frame_ids = [info['frame_id'] for info in track_infos]        
        for i in range(track_length):
            data_info = self.get_frame_info_in_track(track_id, track_frame_ids[i])
            track_infos_with_frame_info.append(data_info)
        return track_infos_with_frame_info    