import os
import sys
from pathlib import Path

import torch

from .base import BaseModel


class HYEmbodiedChat(BaseModel):
    INSTALL_REQ = False
    INTERLEAVE = True
    VIDEO_LLM = False

    def __init__(
        self,
        model_path,
        max_new_tokens=32768,
        temperature=0.05,
        enable_thinking=False,
        torch_dtype='bfloat16',
        trust_remote_code=True,
        **kwargs,
    ):
        super().__init__()
        self._use_custom_prompt = kwargs.pop('use_custom_prompt', False)
        self.model_path = model_path
        self.max_new_tokens = int(os.environ.get('HY_MAX_NEW_TOKENS', max_new_tokens))
        self.temperature = float(os.environ.get('HY_TEMPERATURE', temperature))
        env_enable_thinking = os.environ.get('HY_ENABLE_THINKING')
        if env_enable_thinking is not None:
            enable_thinking = env_enable_thinking.lower() in {'1', 'true', 'yes', 'on'}
        self.enable_thinking = enable_thinking
        self.trust_remote_code = trust_remote_code
        self.torch_dtype = self._resolve_torch_dtype(torch_dtype)

        from transformers import AutoModelForImageTextToText

        self.processor = self._load_processor(model_path, trust_remote_code)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=self.torch_dtype,
            device_map='auto',
            trust_remote_code=trust_remote_code,
        ).eval()

    def use_custom_prompt(self, dataset):
        return self._use_custom_prompt

    @staticmethod
    def _load_processor(model_path, trust_remote_code):
        from transformers import AutoImageProcessor, AutoProcessor, AutoTokenizer, AutoVideoProcessor

        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        if hasattr(processor, 'image_processor') and hasattr(processor, 'tokenizer'):
            return processor

        model_dir = Path(model_path)
        sys.path.insert(0, str(model_dir))
        try:
            from processing_hunyuan_vl_mot import HunYuanVLMoTProcessor
        finally:
            try:
                sys.path.remove(str(model_dir))
            except ValueError:
                pass

        image_processor = AutoImageProcessor.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        video_processor = AutoVideoProcessor.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        chat_template = getattr(tokenizer, 'chat_template', None)
        template_path = model_dir / 'chat_template.jinja'
        if chat_template is None and template_path.exists():
            chat_template = template_path.read_text()

        return HunYuanVLMoTProcessor(
            image_processor=image_processor,
            tokenizer=tokenizer,
            video_processor=video_processor,
            chat_template=chat_template,
        )

    @staticmethod
    def _resolve_torch_dtype(torch_dtype):
        if not isinstance(torch_dtype, str):
            return torch_dtype
        name = torch_dtype.lower()
        if name in {'bf16', 'bfloat16'}:
            return torch.bfloat16
        if name in {'fp16', 'float16', 'half'}:
            return torch.float16
        if name in {'fp32', 'float32'}:
            return torch.float32
        if name == 'auto':
            return 'auto'
        raise ValueError(f'Unsupported torch_dtype: {torch_dtype}')

    @staticmethod
    def _to_content(message):
        content = []
        for item in message:
            if item['type'] == 'image':
                content.append({'type': 'image', 'image': item['value']})
            elif item['type'] == 'video':
                content.append({'type': 'video', 'video': item['value']})
            elif item['type'] == 'text':
                content.append({'type': 'text', 'text': item['value']})
            else:
                raise ValueError(f"Unsupported message type for HY-Embodied: {item['type']}")
        return content

    def generate_inner(self, message, dataset=None):
        messages = [{'role': 'user', 'content': self._to_content(message)}]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors='pt',
            enable_thinking=self.enable_thinking,
        ).to(self.model.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                use_cache=True,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
            )

        output_ids = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
        return self.processor.batch_decode(
            output_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
