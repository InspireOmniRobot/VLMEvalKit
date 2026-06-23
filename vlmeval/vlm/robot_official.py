from __future__ import annotations

import ast
import json
import string

import pandas as pd

from .qwen2_vl import Qwen2VLChat
from .qwen3_vl import Qwen3VLChat


ROBOT_SPATIAL_DATASETS = {
    'RoboSpatialHome',
    'RefSpatial',
    'RefSpatial_wo_unseen',
    'Where2Place',
    'RefSpatial-Expand-Bench',
    'ShareRobot-Affordance',
}

ROBOT_MCQ_DATASETS = {
    'EmbSpatialBench',
    'CV-Bench-2D',
    'CV-Bench-3D',
    'DA-2K',
    'ERQA',
}


def _image_messages(tgt_path):
    if isinstance(tgt_path, list):
        return [dict(type='image', value=p) for p in tgt_path]
    return [dict(type='image', value=tgt_path)]


def _get_text(line, *keys, default=''):
    for key in keys:
        if key in line and not pd.isna(line[key]):
            value = str(line[key]).strip()
            if value:
                return value
    return default


def _build_mcq_text(line):
    question = _get_text(line, 'question')
    options = None
    if 'options' in line and not pd.isna(line['options']):
        options = line['options']
        if isinstance(options, str):
            try:
                options = json.loads(options)
            except Exception:
                try:
                    options = ast.literal_eval(options)
                except Exception:
                    options = None

    if isinstance(options, (list, tuple)):
        option_text = '\n'.join(f'{string.ascii_uppercase[i]}: {opt}' for i, opt in enumerate(options))
        return f'Question: {question}\nOptions:\n{option_text}\nGive me the answer letter directly. The best answer is:'

    option_keys = [cand for cand in string.ascii_uppercase if cand in line and not pd.isna(line[cand])]
    if option_keys:
        option_text = '\n'.join(f'{cand}: {line[cand]}' for cand in option_keys)
        return f'Question: {question}\nOptions:\n{option_text}\nGive me the answer letter directly. The best answer is:'

    return question


def _build_affordance_query(line) -> str:
    instruction = _get_text(line, 'instruction', 'action', 'task')
    if instruction:
        return instruction

    question = _get_text(line, 'question', 'prompt')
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


class OfficialRobotPromptMixin:
    official_prompt_datasets = ROBOT_SPATIAL_DATASETS | ROBOT_MCQ_DATASETS

    def use_custom_prompt(self, dataset: str) -> bool:
        return dataset in self.official_prompt_datasets

    def build_prompt(self, line, dataset: str):
        tgt_path = self.dump_image(line, dataset)
        msgs = _image_messages(tgt_path)
        if dataset == 'DA-2K':
            prompt = _get_text(line, 'question') + " Answer with 'point1' or 'point2'."
        elif dataset in ROBOT_MCQ_DATASETS:
            prompt = _build_mcq_text(line)
        elif dataset == 'RoboSpatialHome' and _get_text(line, 'category') != 'context':
            prompt = _get_text(line, 'question')
        elif dataset == 'ShareRobot-Affordance':
            prompt = self._build_affordance_prompt(line, dataset)
        else:
            prompt = self._build_pointing_prompt(line, dataset)
        msgs.append(dict(type='text', value=prompt))
        return msgs

    def _spatial_query(self, line, dataset: str) -> str:
        if dataset in {'RefSpatial', 'RefSpatial_wo_unseen'}:
            prompt = _get_text(line, 'question')
            return prompt.split('Output the point coordinates in JSON format.')[0].strip()
        if dataset == 'ShareRobot-Affordance':
            return _build_affordance_query(line)
        if dataset in {'Where2Place', 'RefSpatial-Expand-Bench'}:
            return _get_text(line, 'question', 'prompt')
        if dataset == 'RoboSpatialHome':
            raw_q = _get_text(line, 'question')
            return raw_q.split('Your answer should')[0].strip()
        return _get_text(line, 'question', 'prompt')


class RynnBrainOfficialChat(OfficialRobotPromptMixin, Qwen3VLChat):
    """RynnBrain official prompt adapter.

    The official examples use Qwen3-VL chat template plus [0,1000] visual
    coordinates and XML-wrapped tuple outputs for grounding.
    """

    def _build_pointing_prompt(self, line, dataset: str) -> str:
        query = self._spatial_query(line, dataset)
        return (
            f'{query}\n'
            'Generate coordinates for one point. Constraints: x,y in [0,1000]. '
            'Response must be in the format: <point> (x, y) </point>'
        )

    def _build_grounding_prompt(self, line, dataset: str) -> str:
        query = self._spatial_query(line, dataset)
        return (
            f'{query}\n'
            'Generate coordinates for one object bounding box. Constraints: x1,y1,x2,y2 in [0,1000]. '
            'Response must be in the format: <object> (x1, y1), (x2, y2) </object>'
        )

    def _build_affordance_prompt(self, line, dataset: str) -> str:
        query = self._spatial_query(line, dataset)
        return (
            'You are a robot using the joint control. '
            f'The task is "{query}". Please predict a possible affordance area of the end effector.\n'
            'Generate coordinates for one affordance-area bounding box. Constraints: x1,y1,x2,y2 in [0,1000]. '
            'Response must be in the format: <object> (x1, y1), (x2, y2) </object>'
        )


class MiMoOfficialChat(OfficialRobotPromptMixin, Qwen2VLChat):
    """MiMo-Embodied official-style prompt adapter.

    MiMo-Embodied is Qwen2.5-VL based, while its embodied grounding tasks use
    robot-style [0,1000] visual coordinates. The generic VQA prompt can make it
    answer with mixed normalized/pixel coordinates, so use the same pointing
    contract as the official robot prompt adapters.
    """

    def _build_pointing_prompt(self, line, dataset: str) -> str:
        query = self._spatial_query(line, dataset)
        return (
            f'{query}\n'
            'Generate coordinates for one point. Constraints: x,y in [0,1000]. '
            'Response must be in the format: <point> (x, y) </point>'
        )

    def _build_grounding_prompt(self, line, dataset: str) -> str:
        query = self._spatial_query(line, dataset)
        return (
            f'{query}\n'
            'Generate coordinates for one object bounding box. Constraints: x1,y1,x2,y2 in [0,1000]. '
            'Response must be in the format: <object> (x1, y1), (x2, y2) </object>'
        )

    def _build_affordance_prompt(self, line, dataset: str) -> str:
        query = self._spatial_query(line, dataset)
        return (
            'You are a robot using the joint control. '
            f'The task is "{query}". Please predict a possible affordance area of the end effector.\n'
            'Generate coordinates for one affordance-area bounding box. Constraints: x1,y1,x2,y2 in [0,1000]. '
            'Response must be in the format: <object> (x1, y1), (x2, y2) </object>'
        )


class RoboBrain2OfficialChat(OfficialRobotPromptMixin, Qwen3VLChat):
    """RoboBrain2 official prompt adapter.

    The official inference code appends task-specific pointing / grounding
    instructions and interprets x/y/bbox coordinates as relative [0,1000].
    """

    def _build_pointing_prompt(self, line, dataset: str) -> str:
        query = self._spatial_query(line, dataset)
        return (
            f'{query}. Please provide its 2D coordinates. Your answer should be formatted as a tuple, '
            'i.e. [(x, y)], where the tuple contains the x and y coordinates of a point satisfying '
            'the conditions above.'
        )

    def _build_grounding_prompt(self, line, dataset: str) -> str:
        query = self._spatial_query(line, dataset)
        return (
            f'Please provide the bounding box coordinate of the region this sentence describes: {query}. '
            'Your answer should be formatted only as [x1, y1, x2, y2], where all coordinates are '
            'relative image coordinates in [0,1000].'
        )

    def _build_affordance_prompt(self, line, dataset: str) -> str:
        query = self._spatial_query(line, dataset)
        return (
            'You are a robot using the joint control. '
            f'The task is "{query}". Please predict a possible affordance area of the end effector. '
            'Your answer should be formatted only as [x1, y1, x2, y2], where all coordinates are '
            'relative image coordinates in [0,1000].'
        )
