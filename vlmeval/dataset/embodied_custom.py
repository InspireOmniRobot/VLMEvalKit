import ast
import json
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load, toliststr
from .image_vqa import ImageVQADataset
from .utils.spatial_bench.tools.files import build_eval_paths
from .utils.spatial_bench.tools.utils import Point2DParser


class PointInMaskDataset(ImageVQADataset):
    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    DEFAULT_JUDGE = 'exact_matching'

    DATASET_URL = {
        'Where2Place': '',
        'RefSpatial-Expand-Bench': '',
    }

    TASK_CATEGORIES = {
        'Where2Place': ['seen', 'unseen'],
        'RefSpatial-Expand-Bench': ['location', 'placement'],
    }

    @classmethod
    def supported_datasets(cls):
        return list(cls.DATASET_URL)

    def load_data(self, dataset):
        data_path = os.path.join(LMUDataRoot(), f'{dataset}.tsv')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f'{dataset} TSV not found: {data_path}')
        data = load(data_path)
        if 'image_path' in data and data['image_path'].isna().all():
            data = data.drop(columns=['image_path'])
        return data

    def _task_category(self):
        return self.TASK_CATEGORIES.get(self.dataset_name, [])

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]

        if self.meta_only:
            tgt_path = toliststr(line['image_path'])
        else:
            tgt_path = self.dump_image(line)

        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        msgs.append(dict(type='text', value=str(line['question'])))
        return msgs

    @staticmethod
    def _normalize_path(p):
        if isinstance(p, (list, tuple)):
            return p[0]
        if isinstance(p, str) and p.startswith('[') and p.endswith(']'):
            try:
                v = ast.literal_eval(p)
                if isinstance(v, (list, tuple)) and v:
                    return v[0]
            except Exception:
                pass
        return p

    def parse_prediction(self, pred_text: str, width: int, height: int) -> np.ndarray:
        Point2DParser.log_hint(task_name=getattr(self, 'dataset_name', 'PointInMask'))
        return Point2DParser.parse(pred_text, width, height, output='pixel')

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if 'index' in data.columns:
            data = data.sort_values(by='index')
        data['prediction'] = data['prediction'].astype(str)

        result_file, xlsx_path, acc_tsv_path = build_eval_paths(eval_file, judge_tag='Point2D')

        required = ['category', 'mask_path', 'prediction']
        for col in required:
            if col not in data.columns:
                raise ValueError(f"Column '{col}' not found in eval_file: {eval_file}")

        acc_all = []
        acc_by_cat = defaultdict(list)
        score_list = []
        num_points_list = []
        is_parsable_list = []

        for _, row in data.iterrows():
            cat = str(row['category']).lower()
            pred_text = row['prediction']
            mask_path = str(self._normalize_path(row['mask_path']))

            if not os.path.exists(mask_path):
                print(f'[WARNING] mask not found: {mask_path}')
                score_list.append(0.0)
                num_points_list.append(0)
                is_parsable_list.append(False)
                acc_all.append(0.0)
                acc_by_cat[cat].append(0.0)
                continue

            mask = np.array(Image.open(mask_path)) / 255.0
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            mask = (mask > 0).astype(np.uint8)

            acc = 0.0
            is_parsable = False
            num_points = 0
            try:
                points = self.parse_prediction(pred_text, mask.shape[1], mask.shape[0])
                is_parsable = True
                num_points = len(points)
                if len(points) > 0:
                    in_range = (
                        (points[:, 0] >= 0)
                        & (points[:, 0] < mask.shape[1])
                        & (points[:, 1] >= 0)
                        & (points[:, 1] < mask.shape[0])
                    )
                    if in_range.any():
                        vals = mask[points[in_range, 1], points[in_range, 0]]
                        vals = np.concatenate([vals, np.zeros(points.shape[0] - in_range.sum())])
                        acc = float(vals.mean())
            except Exception as e:
                print(f'[WARN] failed to parse prediction: {pred_text} ({e})')

            acc_all.append(acc)
            acc_by_cat[cat].append(acc)
            score_list.append(acc)
            num_points_list.append(num_points)
            is_parsable_list.append(is_parsable)

        if not acc_all:
            raise ValueError('No valid accuracy computed; check eval_file format and mask_path.')

        data['score'] = score_list
        data['num_points'] = num_points_list
        data['is_parsable'] = is_parsable_list
        dump(data, result_file)
        try:
            data.to_excel(xlsx_path, index=False)
        except Exception as e:
            print(f'[WARN] failed to save xlsx to {xlsx_path}: {e}')

        results = {'overall': float(np.mean(acc_all))}
        for cat in self._task_category():
            vals = acc_by_cat.get(cat, [])
            if vals:
                results[cat] = float(np.mean(vals))

        acc_df = pd.DataFrame([results])
        acc_df.to_csv(acc_tsv_path, index=False, float_format='%.6f')
        return results


class ShareRobotAffordanceDataset(ImageVQADataset):
    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    DEFAULT_JUDGE = 'exact_matching'

    DATASET_URL = {
        'ShareRobot-Affordance': '',
    }

    @classmethod
    def supported_datasets(cls):
        return list(cls.DATASET_URL)

    def load_data(self, dataset):
        data_path = os.path.join(LMUDataRoot(), f'{dataset}.tsv')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f'{dataset} TSV not found: {data_path}')
        data = load(data_path)
        if 'image_path' in data and data['image_path'].isna().all():
            data = data.drop(columns=['image_path'])
        return data

    @staticmethod
    def _affordance_action(line):
        for key in ('instruction', 'action', 'task'):
            if key in line and not pd.isna(line[key]):
                value = str(line[key]).strip()
                if value:
                    return value

        question = str(line.get('question', '')).strip()
        marker = 'predict the affordance region for the action:'
        lower = question.lower()
        if marker in lower:
            start = lower.index(marker) + len(marker)
            action = question[start:].strip()
            action = action.split('Output a JSON object', 1)[0].strip()
            action = action.rstrip('. ')
            if action:
                return action
        return question

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]

        if self.meta_only:
            tgt_path = toliststr(line['image_path'])
        else:
            tgt_path = self.dump_image(line)

        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        action = self._affordance_action(line)
        prompt = (
            'You are a robot using the joint control. '
            + f'The task is "{action}". '
            + 'Please predict a possible affordance area of the end effector. '
            + 'Return only one bounding box in pixel coordinates as [x1, y1, x2, y2]. '
            + 'Do not output explanations, points, trajectories, markdown, or extra text.'
        )
        msgs.append(dict(type='text', value=prompt))
        return msgs

    @staticmethod
    def _loads_maybe_json(value):
        if isinstance(value, (dict, list, tuple)):
            return value
        if pd.isna(value):
            return None
        text = str(value).strip()
        try:
            return json.loads(text)
        except Exception:
            try:
                return ast.literal_eval(text)
            except Exception:
                return None

    @staticmethod
    def _xywh_to_xyxy(box):
        x, y, w, h = [float(v) for v in box]
        return np.array([x, y, x + w, y + h], dtype=float)

    @staticmethod
    def _flatten_numbers(value):
        if isinstance(value, (list, tuple)):
            out = []
            for item in value:
                out.extend(ShareRobotAffordanceDataset._flatten_numbers(item))
            return out
        try:
            return [float(value)]
        except Exception:
            return []

    @staticmethod
    def _bbox_to_xyxy(value):
        nums = ShareRobotAffordanceDataset._flatten_numbers(value)
        if len(nums) < 4:
            return None
        if len(nums) >= 8:
            xs = nums[0::2]
            ys = nums[1::2]
            return np.array([min(xs), min(ys), max(xs), max(ys)], dtype=float)
        return np.array(nums[:4], dtype=float)

    @staticmethod
    def _affordance_region_to_xyxy(value):
        if not isinstance(value, dict):
            return None
        lower = {str(k).lower(): v for k, v in value.items()}
        if 'x' not in lower or 'y' not in lower:
            return None

        xs = ShareRobotAffordanceDataset._flatten_numbers(lower['x'])
        ys = ShareRobotAffordanceDataset._flatten_numbers(lower['y'])
        if len(xs) >= 2 and len(ys) >= 2:
            return np.array([min(xs), min(ys), max(xs), max(ys)], dtype=float)
        if len(xs) == 1 and len(ys) == 1 and 'width' in lower and 'height' in lower:
            wh = ShareRobotAffordanceDataset._flatten_numbers([lower['width'], lower['height']])
            if len(wh) >= 2:
                return ShareRobotAffordanceDataset._xywh_to_xyxy([xs[0], ys[0], wh[0], wh[1]])
        return None

    @staticmethod
    def _sanitize_xyxy(box, width, height):
        x1, y1, x2, y2 = [float(v) for v in box]
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return np.array(
            [
                np.clip(x1, 0, max(width - 1, 0)),
                np.clip(y1, 0, max(height - 1, 0)),
                np.clip(x2, 0, max(width - 1, 0)),
                np.clip(y2, 0, max(height - 1, 0)),
            ],
            dtype=float,
        )

    @classmethod
    def _scale_box_if_needed(cls, box, width, height, scale_hint=None, force_relative_1000=False):
        box = np.array(box, dtype=float)
        max_val = float(np.nanmax(np.abs(box))) if len(box) else 0.0
        if force_relative_1000:
            scale_hint = 'relative_1000'

        if scale_hint == 'relative_1000' and max_val > 1.5 and max_val <= 1000.0:
            box[[0, 2]] = box[[0, 2]] / 1000.0 * width
            box[[1, 3]] = box[[1, 3]] / 1000.0 * height
        elif scale_hint == 'normalized' or max_val <= 1.5:
            box[[0, 2]] *= width
            box[[1, 3]] *= height
        elif max_val > max(width, height) and max_val <= 1000.0:
            box[[0, 2]] = box[[0, 2]] / 1000.0 * width
            box[[1, 3]] = box[[1, 3]] / 1000.0 * height
        return cls._sanitize_xyxy(box, width, height)

    @staticmethod
    def _strip_code_fence(text):
        return re.sub(r'^```(?:json)?|```$', '', text, flags=re.IGNORECASE | re.MULTILINE).strip()

    @classmethod
    def _extract_final_answer(cls, text):
        text = cls._strip_code_fence(str(text or '').strip())
        answer_matches = re.findall(
            r'<\s*answer\b[^>]*>(.*?)<\s*/\s*answer\s*>',
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if answer_matches:
            return cls._strip_code_fence(answer_matches[-1])
        text = re.sub(
            r'<\s*think\b[^>]*>.*?<\s*/\s*think\s*>',
            '',
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if '</think>' in text.lower():
            text = re.split(r'<\s*/\s*think\s*>', text, flags=re.IGNORECASE)[-1]
        return cls._strip_code_fence(text)

    @staticmethod
    def _scale_hint_from_text(text):
        lower = str(text).lower()
        if re.search(r'<\s*object\b', lower):
            return 'relative_1000'
        if re.search(r'\b(?:0\s*[-,~to]+\s*1|unit\s+interval)\b', lower):
            return 'normalized'
        if re.search(r'\b(?:0\s*[-,~to]+\s*1000|1000)\b', lower):
            return 'relative_1000'
        return None

    @staticmethod
    def _is_bare_point_sequence(obj, text):
        text = str(text or '').strip()
        if re.search(r'<\s*object\b|\bbox\b|\bbounding\s+box\b|\bbbox\b', text, flags=re.IGNORECASE):
            return False
        if not (isinstance(obj, (list, tuple)) and obj):
            return False
        if len(obj) == 4 and all(not isinstance(item, (list, tuple, dict)) for item in obj):
            return False
        return all(
            isinstance(item, (list, tuple))
            and len(ShareRobotAffordanceDataset._flatten_numbers(item)) == 2
            for item in obj
        )

    @classmethod
    def parse_prediction(cls, pred_text, width, height):
        text = cls._extract_final_answer(pred_text)
        scale_hint = cls._scale_hint_from_text(str(pred_text))

        obj = cls._loads_maybe_json(text)
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            obj = obj[0]
        if cls._is_bare_point_sequence(obj, text):
            return None
        if isinstance(obj, dict):
            lower = {str(k).lower(): v for k, v in obj.items()}
            if 'scale' in lower:
                scale_text = str(lower['scale']).lower()
                if '1000' in scale_text:
                    scale_hint = 'relative_1000'
                elif '0,1' in scale_text or '0-1' in scale_text or 'normalized' in scale_text:
                    scale_hint = 'normalized'
            if all(k in lower for k in ('x', 'y', 'width', 'height')):
                xywh = cls._flatten_numbers([lower['x'], lower['y'], lower['width'], lower['height']])
                if len(xywh) < 4:
                    return None
                return cls._scale_box_if_needed(
                    cls._xywh_to_xyxy(xywh[:4]),
                    width,
                    height,
                    scale_hint=scale_hint,
                )
            if all(k in lower for k in ('x1', 'y1', 'x2', 'y2')):
                xyxy = cls._flatten_numbers([lower['x1'], lower['y1'], lower['x2'], lower['y2']])
                if len(xyxy) < 4:
                    return None
                return cls._scale_box_if_needed(
                    xyxy[:4],
                    width,
                    height,
                    scale_hint=scale_hint,
                )
            if 'affordance_region' in lower:
                xyxy = cls._affordance_region_to_xyxy(lower['affordance_region'])
                if xyxy is not None:
                    return cls._scale_box_if_needed(
                        xyxy,
                        width,
                        height,
                        scale_hint=scale_hint,
                    )
            for key in ('bbox_2d', 'bbox', 'box', 'area'):
                if key in lower:
                    xyxy = cls._bbox_to_xyxy(lower[key])
                    if xyxy is not None:
                        return cls._scale_box_if_needed(
                            xyxy,
                            width,
                            height,
                            scale_hint=scale_hint,
                        )
        elif isinstance(obj, (list, tuple)) and len(obj) == 4:
            xyxy = cls._bbox_to_xyxy(obj)
            if xyxy is not None:
                return cls._scale_box_if_needed(
                    xyxy,
                    width,
                    height,
                    scale_hint=scale_hint,
                )

        numeric_text = re.sub(r'\[\s*0\s*,\s*1(?:\.0)?\s*\]', ' ', text, flags=re.IGNORECASE)
        numeric_text = re.sub(r'\[\s*0\s*,\s*1000\s*\]', ' ', numeric_text, flags=re.IGNORECASE)
        numeric_text = re.sub(r'\b(?:bbox_2d|box_2d)\b', ' ', numeric_text, flags=re.IGNORECASE)
        if re.search(r'\bpoint_?2d\b|\[\s*\(\s*[-+]?\d', numeric_text, flags=re.IGNORECASE):
            return None
        nums = [float(x) for x in re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', numeric_text)]
        if len(nums) >= 8:
            if not re.search(r'<\s*object\b|\bbox\b|\bbounding\s+box\b|\bbbox\b', text, flags=re.IGNORECASE):
                return None
            xyxy = cls._bbox_to_xyxy(nums)
            return cls._scale_box_if_needed(
                xyxy,
                width,
                height,
                scale_hint=scale_hint,
            )
        if len(nums) >= 4:
            return cls._scale_box_if_needed(
                nums[:4],
                width,
                height,
                scale_hint=scale_hint,
            )
        return None

    @staticmethod
    def iou(box_a, box_b):
        if box_a is None or box_b is None:
            return 0.0
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        denom = area_a + area_b - inter
        return float(inter / denom) if denom > 0 else 0.0

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if 'index' in data.columns:
            data = data.sort_values(by='index')
        data['prediction'] = data['prediction'].astype(str)

        result_file = get_intermediate_file_path(eval_file, '_bbox_result', 'pkl')
        xlsx_path = get_intermediate_file_path(eval_file, '_bbox_result', 'xlsx')
        acc_csv_path = get_intermediate_file_path(eval_file, '_bbox_acc', 'csv')

        thresholds = np.arange(0.5, 1.0, 0.05)
        ious = []
        parsed_flags = []
        pred_boxes = []

        for _, row in data.iterrows():
            width = float(row.get('original_width') or 0) or Image.open(row['image_path']).size[0]
            height = float(row.get('original_height') or 0) or Image.open(row['image_path']).size[1]
            gt_xyxy = self._loads_maybe_json(row['bbox'])
            gt_box = self._scale_box_if_needed(gt_xyxy, width, height)
            pred_box = self.parse_prediction(row['prediction'], width, height)
            parsed = pred_box is not None
            score = self.iou(pred_box, gt_box)
            ious.append(score)
            parsed_flags.append(parsed)
            pred_boxes.append(json.dumps(pred_box.tolist()) if parsed else '')

        ious_arr = np.array(ious, dtype=float)
        results = {
            'mean_iou': float(np.mean(ious_arr)) if len(ious_arr) else 0.0,
            'ap': float(np.mean([(ious_arr >= t).mean() for t in thresholds])) if len(ious_arr) else 0.0,
            'acc@0.5': float((ious_arr >= 0.5).mean()) if len(ious_arr) else 0.0,
            'parse_rate': float(np.mean(parsed_flags)) if parsed_flags else 0.0,
        }

        data['pred_bbox'] = pred_boxes
        data['iou'] = ious
        data['is_parsable'] = parsed_flags
        dump(data, result_file)
        try:
            data.to_excel(xlsx_path, index=False)
        except Exception as e:
            print(f'[WARN] failed to save xlsx to {xlsx_path}: {e}')

        acc_df = pd.DataFrame([results])
        acc_df.to_csv(acc_csv_path, index=False)
        return results


class ShareRobotTrajectoryDataset(ImageVQADataset):
    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    DEFAULT_JUDGE = 'exact_matching'

    DATASET_URL = {
        'ShareRobot-Trajectory': '',
        'ShareRobot-Trajectory_SMOKE': '',
    }

    @classmethod
    def supported_datasets(cls):
        return list(cls.DATASET_URL)

    def load_data(self, dataset):
        data_path = os.path.join(LMUDataRoot(), f'{dataset}.tsv')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f'{dataset} TSV not found: {data_path}')
        data = load(data_path)
        if 'image_path' in data and data['image_path'].isna().all():
            data = data.drop(columns=['image_path'])
        return data

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]

        msgs = []
        image_path = line.get('image_path', '')
        if image_path and not pd.isna(image_path):
            tgt_path = toliststr(image_path)
            msgs.extend([dict(type='image', value=p) for p in tgt_path if p])

        question = str(line.get('question', '')).strip()
        if not question:
            instruction = str(line.get('instruction', '')).strip()
            question = (
                'Predict a plausible end-effector trajectory for the robot task. '
                'Return only a JSON array of [x, y] points in pixel coordinates.'
                f'\nInstruction: {instruction}'
            )
        msgs.append(dict(type='text', value=question))
        return msgs

    @staticmethod
    def _strip_answer(text):
        text = re.sub(r'^```(?:json)?|```$', '', str(text or '').strip(), flags=re.IGNORECASE | re.MULTILINE).strip()
        matches = re.findall(r'<\s*answer\b[^>]*>(.*?)<\s*/\s*answer\s*>', text, flags=re.IGNORECASE | re.DOTALL)
        if matches:
            text = matches[-1]
        text = re.sub(r'<\s*think\b[^>]*>.*?<\s*/\s*think\s*>', '', text, flags=re.IGNORECASE | re.DOTALL)
        if '</think>' in text.lower():
            text = re.split(r'<\s*/\s*think\s*>', text, flags=re.IGNORECASE)[-1]
        return re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.IGNORECASE | re.MULTILINE).strip()

    @classmethod
    def _parse_points(cls, value):
        if isinstance(value, str):
            text = cls._strip_answer(value)
            try:
                value = json.loads(text)
            except Exception:
                pairs = re.findall(
                    r'\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',
                    text,
                )
                value = [[float(x), float(y)] for x, y in pairs]
        if isinstance(value, dict):
            for key in ('trajectory', 'points', 'path'):
                if key in value:
                    value = value[key]
                    break
        pts = []
        if isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, dict) and 'x' in item and 'y' in item:
                    pts.append([float(item['x']), float(item['y'])])
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    try:
                        pts.append([float(item[0]), float(item[1])])
                    except Exception:
                        pass
        return np.array(pts, dtype=float) if pts else np.zeros((0, 2), dtype=float)

    @staticmethod
    def _resample(points, length):
        if len(points) == length:
            return points
        if len(points) == 0 or length <= 0:
            return np.zeros((0, 2), dtype=float)
        if len(points) == 1:
            return np.repeat(points, length, axis=0)
        src = np.linspace(0.0, 1.0, len(points))
        dst = np.linspace(0.0, 1.0, length)
        return np.stack([np.interp(dst, src, points[:, 0]), np.interp(dst, src, points[:, 1])], axis=1)

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if 'index' in data.columns:
            data = data.sort_values(by='index')

        point_errors = []
        endpoint_errors = []
        parse_ok = []
        pred_lengths = []
        gt_lengths = []
        for _, row in data.iterrows():
            gt = self._parse_points(row.get('answer', ''))
            pred = self._parse_points(row.get('prediction', ''))
            gt_lengths.append(len(gt))
            pred_lengths.append(len(pred))
            if len(gt) == 0 or len(pred) == 0:
                parse_ok.append(False)
                point_errors.append(np.nan)
                endpoint_errors.append(np.nan)
                continue
            parse_ok.append(True)
            pred_rs = self._resample(pred, len(gt))
            dist = np.linalg.norm(pred_rs - gt, axis=1)
            point_errors.append(float(np.mean(dist)))
            endpoint_errors.append(float(np.linalg.norm(pred_rs[-1] - gt[-1])))

        data['parse_ok'] = parse_ok
        data['pred_points'] = pred_lengths
        data['gt_points'] = gt_lengths
        data['mean_point_error'] = point_errors
        data['endpoint_error'] = endpoint_errors

        result_file = get_intermediate_file_path(eval_file, '_trajectory_results', 'xlsx')
        dump(data, result_file)

        valid_point = np.array([x for x in point_errors if not np.isnan(x)], dtype=float)
        valid_endpoint = np.array([x for x in endpoint_errors if not np.isnan(x)], dtype=float)
        parse_rate = float(np.mean(parse_ok)) if parse_ok else 0.0
        results = {
            'parse_rate': parse_rate * 100,
            'mean_point_error': float(np.mean(valid_point)) if len(valid_point) else np.nan,
            'endpoint_error': float(np.mean(valid_endpoint)) if len(valid_endpoint) else np.nan,
            'success@10px': float(np.mean(valid_point <= 10.0) * 100) if len(valid_point) else 0.0,
            'success@20px': float(np.mean(valid_point <= 20.0) * 100) if len(valid_point) else 0.0,
        }
        acc_df = pd.DataFrame([results])
        score_file = get_intermediate_file_path(eval_file, '_acc', 'csv')
        acc_df.to_csv(score_file, index=False)
        return results
