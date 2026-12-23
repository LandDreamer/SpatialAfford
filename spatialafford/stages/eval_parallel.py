"""Parallelize independent official query matches without changing scoring."""

import ast
import inspect
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

_CONTEXT = None


def _query_match(name):
    module, pred_dir, gt_dir, lengths, excluded = _CONTEXT
    return module._spatialafford_one_match(name, pred_dir, gt_dir, lengths, excluded)


def _parallel_matches(module, names, pred_dir, gt_dir, lengths, excluded):
    global _CONTEXT
    names = list(names)
    if not names:
        return {}
    _CONTEXT = (module, pred_dir, gt_dir, lengths, excluded)
    matches = {}
    try:
        with ProcessPoolExecutor(
            max_workers=min(8, len(names)), mp_context=get_context("fork")
        ) as pool:
            for result in module.tqdm(
                pool.map(_query_match, names), total=len(names), desc="evaluate instances"
            ):
                matches.update(result)
    finally:
        _CONTEXT = None
    return matches


def install(module):
    if getattr(module, "_spatialafford_parallel_installed", False):
        return
    tree = ast.parse(inspect.getsource(module.main))
    main = tree.body[0]
    loops = [
        node
        for node in main.body
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "scene_desc_name"
    ]
    if len(loops) != 1:
        raise RuntimeError("Official query matching loop changed")
    loop = loops[0]
    # Copy the official loop body verbatim into an independent function.
    function = ast.parse(
        "def _spatialafford_one_match(scene_desc_name, pred_dir, gt_dir, "
        "point_cloud_lengths, excluded_point_masks):\n    matches = {}\n"
    ).body[0]
    function.body += loop.body + [ast.Return(value=ast.Name(id="matches", ctx=ast.Load()))]
    replacement = ast.parse(
        "matches = _spatialafford_parallel_matches(_spatialafford_module, "
        "scene_desc_names, pred_dir, gt_dir, point_cloud_lengths, excluded_point_masks)"
    ).body[0]
    main.body[main.body.index(loop)] = replacement
    compiled = ast.fix_missing_locations(ast.Module(body=[function, main], type_ignores=[]))
    module._spatialafford_parallel_matches = _parallel_matches
    module._spatialafford_module = module
    exec(compile(compiled, module.__file__, "exec"), module.__dict__)
    module._spatialafford_parallel_installed = True
