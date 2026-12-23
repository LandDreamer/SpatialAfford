"""Apply each model’s CVC decisions through the relation selector."""

import argparse, hashlib, json, os, shutil, sys
from pathlib import Path
import numpy as np
from .common import GEO, REL, SCENEJSON, TRACK, relation, runtime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--scene_ids", required=True)
    args = parser.parse_args()
    m = relation()
    geometry = json.loads((GEO / (args.scene_ids + ".json")).read_text())
    by_id = {row["desc_id"]: row["picked"] for row in geometry["rows"]}
    lookup = {}
    for p in (runtime(args.model) / "cvc_generated").glob(args.scene_ids + "_*.json"):
        d = json.loads(p.read_text())
        if d["model"] != args.model or d["parsed"] is None:
            raise RuntimeError("Invalid model-owned CVC record")
        lookup[(d["prompt"], tuple(d["input_rgb_sha256"]))] = d["response"]

    def candidates(**kw):
        did = kw["desc_rel"]["desc_id"]
        return json.loads(json.dumps(by_id[did]))

    class Replay:
        def get_result(self, text="", images=None, disable_thinking=False):
            hashes = tuple(
                hashlib.sha256(np.asarray(im, dtype=np.uint8).tobytes()).hexdigest()
                for im in images
            )
            key = (text, hashes)
            if key not in lookup:
                raise RuntimeError("Missing model-owned CVC prompt/image result")
            return lookup[key]

    def copy(src, dst, overwrite):
        src, dst = Path(src), Path(dst)
        if dst.exists():
            return True
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
        return True

    m.find_topk_track_frames = candidates
    m._get_llm_checker = lambda a: Replay()
    m._copy_if_needed = copy
    sys.argv = [
        "relation",
        "--track_data_source_dir",
        str(TRACK),
        "--desc_obj_rel_dir",
        str(REL),
        "--out_dir",
        str(runtime(args.model) / "cvc/relation_verified"),
        "--scene_json_root",
        str(SCENEJSON),
        "--min_matched_ratio",
        ".2",
        "--use_locator_relations",
        "--use_llm_track_verify",
        "--scene_ids",
        args.scene_ids,
    ]
    m.main()


if __name__ == "__main__":
    main()
