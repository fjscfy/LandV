"""Object Consistency Pass Rate with the frozen two-stage Qwen evaluator."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


DATA = Path(__file__).parent / "data"
CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT")
RELATIONS = {
    "A_cross_view": "same timestamp, different cameras",
    "B_temporal": "same camera, different timestamps separated by {dt_frames} frames",
    "C_cross_view_temporal": "different cameras and different timestamps separated by {dt_frames} frames",
}


def read(name):
    return json.loads((DATA / name).read_text())


def object_crop(image, box, geometry, kind):
    """Normalize the entire frame, crop its projected box, then letterbox to 512."""
    source = geometry["source_geometry"][kind]
    if list(image.size) != source["native_wh"]:
        raise ValueError(f"Expected native {kind} image size {source['native_wh']}; received {image.size}")
    sx, sy, tx, ty = source["raw_to_native_affine"]
    roi = np.asarray(geometry["common_raw_fov_xyxy"]) * [sx, sy, sx, sy] + [tx, ty, tx, ty]
    content = image.resize(tuple(geometry["content_wh"]), Image.Resampling.BICUBIC, box=tuple(roi))
    canvas = Image.new("RGB", (832, 480), (127, 127, 127))
    canvas.paste(content, tuple(geometry["padding_left_top"]))
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    size = tuple(max(1, round(s * 512 / max(width, height))) for s in (width, height))
    crop = canvas.resize(size, Image.Resampling.BICUBIC, box=tuple(box))
    square = Image.new("RGB", (512, 512), (127, 127, 127))
    square.paste(crop, ((512 - size[0]) // 2, (512 - size[1]) // 2))
    return square


def load_video(directory, window):
    scene = window["scene"]
    clip = window["tokens"][0]
    repeat = window["repeat"]
    # An OCPR scene can have several windows. Each has its own first token.
    for path in (directory / f"{scene}_{clip}_r{repeat}.npz",
                 directory / clip / f"{scene}_r{repeat}.npz",
                 directory / f"{scene}_r{repeat}.npz"):
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as z:
            expected = {"scene": scene, "tokens": window["tokens"], "camera_names": CAMERAS,
                        "repeat": repeat, "seed": window["noise_seed"]}
            for key, value in expected.items():
                if key not in z or not np.array_equal(z[key], value):
                    raise ValueError(f"{path}: {key} does not match OCPR window {window['case_id']}")
            video = z["video"]
        if video.dtype != np.uint8 or video.ndim != 5 or video.shape[:3] != (17, 6, 3):
            raise ValueError(f"{path}: expected uint8 RGB [17,6,3,H,W]")
        return video
    raise FileNotFoundError(f"Missing OCPR window {scene}_{clip}_r{repeat}.npz")


def make_judge(model_path, protocol, device):
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    opts = {} if Path(model_path).is_dir() else {"revision": protocol["revision"]}
    processor = AutoProcessor.from_pretrained(model_path, **opts)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa", **opts).to(device).eval()
    eos = np.atleast_1d(model.generation_config.eos_token_id).tolist()

    @torch.inference_mode()
    def ask(images, prompt):
        content = [{"type": "image", "image": im} for im in images]
        messages = [{"role": "user", "content": content + [{"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        if not text.rstrip().endswith("</think>"):
            raise ValueError("The Qwen chat template did not disable thinking")
        inputs = processor(text=[text], images=images, return_tensors="pt").to(device)
        ids = model.generate(**inputs, do_sample=False, max_new_tokens=protocol["answer_tokens"])
        answer = ids[0, inputs["input_ids"].shape[1]:]
        if not any(token in eos for token in answer.tolist()):
            raise ValueError("Judge did not finish its answer")
        return processor.decode(answer, skip_special_tokens=True).strip()

    return ask


def decision(answer, field, options):
    # Accept one JSON decision at the end; never reinterpret an invalid answer as no.
    answer = answer.strip()
    if answer.startswith(("```json", "```\n")) and answer.endswith("```"):
        answer = answer.split("\n", 1)[-1][:-3].strip()
    objects = []
    for index, char in enumerate(answer):
        if char == "{":
            try:
                value, end = json.JSONDecoder().raw_decode(answer[index:])
            except ValueError:
                continue
            if isinstance(value, dict):
                objects.append((value, index + end))
    if len(objects) != 1 or answer[objects[0][1]:].strip():
        raise ValueError(f"Ambiguous or incomplete judge response: {answer!r}")
    value = objects[0][0].get(field)
    if value not in options:
        raise ValueError(f"Invalid {field} in judge response: {answer!r}")
    if field == "recognizable":
        reason = objects[0][0].get("reason")
        allowed = {"clear"} if value == "yes" else {
            "missing", "wrong_category", "blur_or_too_small", "occluded_or_truncated", "ambiguous"}
        if reason not in allowed:
            raise ValueError(f"Invalid recognition reason in {answer!r}")
    return value


def evaluate_pair(pair, images, protocol, ask):
    prompt = protocol["gate_prompt"].replace("{class_name}", pair["class_name"])
    gates = [decision(ask([im], prompt), "recognizable", {"yes", "no"}) for im in images]
    labels = []
    if gates == ["yes", "yes"]:
        relation = RELATIONS[pair["tier"]].format(**pair)
        prompt = protocol["prompt"].format(class_name=pair["class_name"], relation=relation)
        labels = [decision(ask(order, prompt), "consistent", {"yes", "no", "uncertain"})
                  for order in (images, images[::-1])]
    return {"pair_id": pair["pair_id"], "tier": pair["tier"], "recognition": gates,
            "consistency_ab_ba": labels, "passed": labels == ["yes", "yes"]}


def summary(rows):
    gates = sum(row["recognition"] == ["yes", "yes"] for row in rows)
    passed = sum(row["passed"] for row in rows)
    return {"pairs": len(rows), "recognized": gates, "passed": passed,
            "recognition_percent": 100 * gates / len(rows),
            "consistency_given_recognized_percent": 100 * passed / gates if gates else None,
            "ocpr_percent": 100 * passed / len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--predictions", type=Path)
    source.add_argument("--nuscenes", type=Path, help="Score real nuScenes crops as a reference")
    parser.add_argument("--geometry", choices=["ours", "gt", "magicdrive_v2", "dist4t", "uniscene"],
                        default="ours", help="Native RGB geometry of the predictions")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, help="Evaluate the first N pairs as a smoke test")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pairs = read("ocpr_pairs.json")
    if args.limit is not None and not 1 <= args.limit <= len(pairs):
        parser.error(f"--limit must be 1..{len(pairs)}")
    pairs = pairs[:args.limit]
    windows = {row["case_id"]: row for row in read("ocpr_windows.json")}
    protocol = read("ocpr_protocol.json")
    ask = make_judge(args.model, protocol, args.device)
    previous, video = None, None
    rows = []
    for pair in sorted(pairs, key=lambda row: row["case_id"]):
        window = windows[pair["case_id"]]
        if args.predictions and previous != pair["case_id"]:
            video = load_video(args.predictions, window)
            previous = pair["case_id"]
        crops = []
        for endpoint in (pair["a"], pair["b"]):
            if window["tokens"][endpoint["frame"]] != endpoint["token"]:
                raise ValueError(f"{pair['pair_id']}: endpoint token mismatch")
            if args.nuscenes:
                with Image.open(args.nuscenes / endpoint["gt"]) as im:
                    image = im.convert("RGB")
            else:
                rgb = video[endpoint["frame"], CAMERAS.index(endpoint["camera"])]
                image = Image.fromarray(rgb.transpose(1, 2, 0))
            crops.append(object_crop(image, endpoint["box"], protocol["normalization"],
                                     "gt" if args.nuscenes else args.geometry))
        rows.append(evaluate_pair(pair, crops, protocol, ask))
        print(f"{len(rows)}/{len(pairs)}", flush=True)
    result = {"overall": summary(rows), "by_tier": {}, "pairs": rows}
    for tier in RELATIONS:
        group = [r for r in rows if r["tier"] == tier]
        if group:
            result["by_tier"][tier] = summary(group)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
