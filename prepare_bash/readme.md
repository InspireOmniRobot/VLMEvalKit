下面按「整体架构 → 加数据集 → 加模型 → 运行方式」说明 VLMEvalKit 在你这套工程里该怎么自定义。你们已经在 `embodied_custom.py` 和 `run_prepared_custom_datasets.sh` 里有一套完整范例，可以直接对照。

---

## 一、整体架构：两条主线

VLMEvalKit 的扩展点主要就两条：


| 扩展对象    | 核心位置                                      | 运行时入口                                 |
| ------- | ----------------------------------------- | ------------------------------------- |
| **数据集** | `vlmeval/dataset/*.py` + `__init__.py` 注册 | `build_dataset(name)`                 |
| **模型**  | `vlmeval/config.py` 或 CLI `--base-url`    | `supported_VLM[name]` 或 `LMDeployAPI` |


整体流程：

```mermaid
flowchart LR
    A[run.py CLI] --> B[build_dataset]
    A --> C[build model]
    B --> D[dataset.build_prompt]
    C --> E[model.generate]
    D --> E
    E --> F[保存 prediction TSV/xlsx]
    F --> G[dataset.evaluate]
    G --> H[acc.csv / 指标文件]
```



你们当前主要走 **API 模式**（`--api-mode`），模型通过 DashScope 等 OpenAI 兼容接口调用，**不必改 `config.py`**；数据集如果要自定义评测指标，则需要写 Dataset 类并注册。

---

## 二、添加自定义数据集：要改什么、改成什么样

### 2.1 三种难度（由简到难）

#### 方式 A：零代码，仅推理（不能算分）

把 TSV 放到 `$LMUData/{数据集名}.tsv`，`run.py --data 数据集名` 即可推理。

`build_dataset()` 会自动 fallback 到 `CustomVQADataset` / `CustomMCQDataset`：

```387:417:/storage/code/xxx/VLMEvalKit/vlmeval/dataset/__init__.py
def build_dataset(dataset_name, **kwargs):
    for cls in DATASET_CLASSES:
        ...
        elif dataset_name in cls.supported_datasets():
            return cls(dataset=dataset_name, **kwargs)

    warnings.warn(f'Dataset {dataset_name} is not officially supported. ')
    data_file = osp.join(LMUDataRoot(), f'{dataset_name}.tsv')
    ...
    else:
        warnings.warn(f'Will assume unsupported dataset {dataset_name} as a Custom VQA dataset. ')
        return CustomVQADataset(dataset=dataset_name, **kwargs)
```

限制：`CustomVQADataset.evaluate()` 会 `raise NotImplementedError`，**只能 infer，不能 eval**。

---

#### 方式 B：自定义 Dataset 类 + 自定义评测（你们现在的做法，推荐）

需要改 **2 个地方**：

**① 新建/扩展 dataset 类**（例如 `embodied_custom.py`）

每个 Dataset 类通常要实现这些接口：


| 方法/属性                  | 作用                                                |
| ---------------------- | ------------------------------------------------- |
| `TYPE`                 | `'VQA'` / `'MCQ'` 等，影响 judge 选择                   |
| `MODALITY`             | `'IMAGE'` / `'VIDEO'`                             |
| `DATASET_URL`          | 支持的数据集名 → 下载 URL（本地数据可留空 `''`）                    |
| `supported_datasets()` | 返回支持的名字列表                                         |
| `load_data()`          | 从 `$LMUData/{name}.tsv` 读数据                       |
| `build_prompt(line)`   | 构造多模态消息 `[{type:'image',...}, {type:'text',...}]` |
| `evaluate(eval_file)`  | 读 prediction，算指标，写 acc.csv                        |


你们已有的 `PointInMaskDataset` 就是标准模板：

```17:60:/storage/code/xxx/VLMEvalKit/vlmeval/dataset/embodied_custom.py
class PointInMaskDataset(ImageVQADataset):
    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    DEFAULT_JUDGE = 'exact_matching'

    DATASET_URL = {
        'Where2Place': '',
        'RefSpatial-Expand-Bench': '',
    }
    ...
    def load_data(self, dataset):
        data_path = os.path.join(LMUDataRoot(), f'{dataset}.tsv')
        ...
    def build_prompt(self, line):
        ...
        msgs.append(dict(type='text', value=str(line['question'])))
        return msgs
```

`evaluate()` 里做解析 + 打分（点是否在 mask 内、bbox IoU 等）。

**如果要加一个新数据集，改成类似这样：**

```python
# vlmeval/dataset/my_custom.py
from .image_vqa import ImageVQADataset
from vlmeval.smp import LMUDataRoot, load, dump

class MyNewDataset(ImageVQADataset):
    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    DEFAULT_JUDGE = 'exact_matching'  # 或 'gpt-4o-mini' 等 LLM judge

    DATASET_URL = {
        'MyNewBench': '',   # 本地 TSV，URL 留空
    }

    @classmethod
    def supported_datasets(cls):
        return list(cls.DATASET_URL)

    def load_data(self, dataset):
        path = os.path.join(LMUDataRoot(), f'{dataset}.tsv')
        return load(path)

    def build_prompt(self, line):
        # 按需定制 prompt 格式
        ...

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        # 自定义指标逻辑
        results = {'overall': 0.85}
        # 写 acc.csv
        return results
```

**② 在 `__init__.py` 注册**

```31:31:/storage/code/xxx/VLMEvalKit/vlmeval/dataset/__init__.py
from .embodied_custom import PointInMaskDataset, ShareRobotAffordanceDataset
```

```306:311:/storage/code/xxx/VLMEvalKit/vlmeval/dataset/__init__.py
IMAGE_DATASET += [
    ...
    PointInMaskDataset, ShareRobotAffordanceDataset
]
```

新类同样 import 并 append 到 `IMAGE_DATASET`（或 `VIDEO_DATASET` / `TEXT_DATASET`）。

---

#### 方式 C：带自动下载的官方 benchmark（如 ERQA）

在 `DATASET_URL` 里填 HuggingFace URL，`load_data` 用基类 `prepare_tsv` 自动下载：

```18:23:/storage/code/xxx/VLMEvalKit/vlmeval/dataset/erqabench.py
    DATASET_URL = {
        'ERQA': 'https://huggingface.co/datasets/lmms-lab-si/EASI-Leaderboard-Data/resolve/main/ERQA.tsv',
    }
    DATASET_MD5 = {
        'ERQA': '40d45d4f0bb1852dbc68b28ee70d4ca5',
    }
```

---

### 2.2 TSV 数据格式（放在 `$LMUData/`）

基类 `ImageBaseDataset.build_prompt()` 默认需要：

- 必须有：`question`
- 图片二选一：`image`（base64）或 `image_path`（绝对/相对路径）
- MCQ 额外需要：`A`, `B`, ... 和 `answer`

你们 Where2Place 的 TSV 列（来自 `convert_downloaded_datasets.py`）：

```118:131:/storage/dataset/VLM/LMUData/data2LMUData/convert_downloaded_datasets.py
            rows.append(
                {
                    "index": item["question_id"],
                    "question": clean_text(item["text"]),
                    "prompt": clean_text(item["text"]),
                    "image_path": str(image_path.resolve()),
                    "mask_path": str(mask_path.resolve()),
                    "answer": "",
                    "category": clean_text(item.get("category", "")),
                    ...
                }
            )
```

自定义评测时，`evaluate()` 里用到的列（如 `mask_path`, `bbox`, `category`）也要写进 TSV。

**数据准备脚本**（推荐单独维护）：

```bash
# 把原始 json/jsonl 转成 LMUData/*.tsv
python "$LMUData/data2LMUData/convert_downloaded_datasets.py" \
  --datasets where2place refspatial_expand sharerobot_affordance \
  --strict
```

新数据集：在 `convert_downloaded_datasets.py` 里加一个 `convert_xxx()` 函数，并在 `--datasets` 选项里注册。

---

### 2.3 数据集注册后的目录结构示意

```
/storage/dataset/VLM/
├── LMUData/
│   ├── Where2Place.tsv          # 索引文件
│   ├── RefSpatial-Expand-Bench.tsv
│   ├── ShareRobot-Affordance.tsv
│   └── data2LMUData/
│       └── convert_downloaded_datasets.py
├── where2place/images/...       # 原始图片（TSV 里用绝对路径引用）
└── val_results/                 # 评测结果

/storage/code/xxx/VLMEvalKit/
└── vlmeval/dataset/
    ├── __init__.py              # ← 注册
    └── embodied_custom.py       # ← Dataset 类
```

---

## 三、添加自定义模型：要改什么、改成什么样

你们目前用的是 **API 模式 + `--base-url`**，这是最简单的方式，**通常不需要改 `config.py`**。

### 3.1 方式 A：CLI 直接指定（你们现在的做法，推荐）

```35:51:/storage/code/xxx/VLMEvalKit/run_dataset.sh
python run.py \
  --api-mode \
  --data CV-Bench-2D CV-Bench-3D DA-2K EmbSpatialBench RoboSpatialHome RefSpatial ERQA \
  --model qwen3-vl-8b-thinking \
  --base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --key "$DASHSCOPE_API_KEY" \
  --custom-prompt qwen3 \
  --max-tokens 32768 \
  --temperature 1 \
  --work-dir /storage/dataset/VLM/val_results \
  --judge qwen-plus \
  ...
```

原理：`--base-url` 会动态构造 `LMDeployAPI`：

```202:224:/storage/code/xxx/VLMEvalKit/run.py
def build_model_from_base_url(args):
    model_args = dict(
        model=args.model[0] if isinstance(args.model, list) else args.model,
        api_base=f"{args.base_url.rstrip('/')}/chat/completions",
        key=args.key,
        custom_prompt=args.custom_prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        ...
    )
```

换模型只需改 `--model` 和生成参数：


| 模型类型     | max-tokens  | temperature |
| -------- | ----------- | ----------- |
| Instruct | 16384       | 0.7         |
| Thinking | 32768~40960 | 1.0         |


---

### 3.2 方式 B：在 `config.py` 注册 API 模型（固定 endpoint 时用）

在 `api_models` 或新 dict 里加：

```python
# vlmeval/config.py
"my-model-api": partial(
    api.LMDeployAPI,
    model="my-model-name",                    # API 上的 model id
    api_base="http://your-server:8000/v1/chat/completions",
    custom_prompt="qwen3",                    # 可选 adapter
    temperature=0.7,
    max_tokens=16384,
),
```

并确保该 dict 在 `model_groups` 里。之后：

```bash
python run.py --api-mode --model my-model-api --data ERQA ...
# 不需要 --base-url
```

---

### 3.3 方式 C：本地 GPU 推理（不用 API）

在 `config.py` 的 series dict 里注册，例如 `qwen3vl_series`：

```1379:1391:/storage/code/xxx/VLMEvalKit/vlmeval/config.py
qwen3vl_series = {
    "Qwen3-VL-235B-A22B-Instruct": partial(
        vlm.Qwen3VLChat,
        model_path="Qwen/Qwen3-VL-235B-A22B-Instruct",
        use_custom_prompt=False,
        use_vllm=True,
        temperature=0.7, 
        max_new_tokens=16384,
        ...
    ),
```

运行（**不加** `--api-mode`）：

```bash
python run.py \
  --data ERQA \
  --model Qwen3-VL-8B-Thinking \
  --work-dir /storage/dataset/VLM/val_results
```

本地模式会从 `supported_VLM[model_name]` 加载；API 模式则要求 `--base-url` 或 config 里已有该名字。

---

### 3.4 模型 Adapter（`--custom-prompt`）

当某个 API 模型需要特殊 payload / prompt 格式时，写 adapter：

```4:14:/storage/code/xxx/VLMEvalKit/vlmeval/api/adapters/qwen3.py
@register_adapter('qwen3')
class Qwen3Adapter(ModelAdapter):
    def process_payload(self, payload, dataset=None):
        if self.max_pixels:
            payload = payload.copy()
            payload['mm_processor_kwargs'] = {'max_pixels': self.max_pixels}
        return payload
```

Adapter 可重写的方法：


| 方法                                  | 用途            |
| ----------------------------------- | ------------- |
| `use_custom_prompt()`               | 是否用自定义 prompt |
| `build_prompt(line, dataset)`       | 改 prompt 格式   |
| `process_payload(payload, dataset)` | 改 API 请求体     |
| `postprocess(response, dataset)`    | 改模型输出         |


新 adapter 示例：

```python
# vlmeval/api/adapters/my_model.py
from .base import ModelAdapter, register_adapter

@register_adapter('my_model')
class MyModelAdapter(ModelAdapter):
    def build_prompt(self, line, dataset=None):
        # 返回 msgs 列表
        ...
    def postprocess(self, response, dataset=None):
        # 从 thinking 输出里提取最终答案
        return response.split('')[-1].strip()
```

然后在 `vlmeval/api/adapters/__init__.py` 里 import 该模块（确保注册生效），运行时：

```bash
--custom-prompt my_model
```

---

## 四、完整「从零加一个新 benchmark + 新模型」清单

假设要加 `MyRobotBench`（bbox IoU 评测）+ 用新 API 模型 `my-vlm-7b`：

### Step 1：准备数据

```python
# convert 脚本里加 convert_my_robot_bench()
# 输出 $LMUData/MyRobotBench.tsv，列：index, question, image_path, bbox, category
```

### Step 2：写 Dataset 类

```python
# vlmeval/dataset/my_robot_bench.py
class MyRobotBench(ImageVQADataset):
    DATASET_URL = {'MyRobotBench': ''}
    # load_data, build_prompt, evaluate (IoU)
```

### Step 3：注册

```python
# vlmeval/dataset/__init__.py
from .my_robot_bench import MyRobotBench
IMAGE_DATASET += [..., MyRobotBench]
```

### Step 4：写运行脚本

```bash
#!/usr/bin/env bash
export LMUData=/storage/dataset/VLM/LMUData
export DASHSCOPE_API_KEY='...'

python run.py \
  --api-mode \
  --data MyRobotBench \
  --model my-vlm-7b \
  --base-url https://your-api.com/compatible-mode/v1 \
  --key "$API_KEY" \
  --custom-prompt qwen3 \
  --max-tokens 16384 \
  --temperature 0.7 \
  --work-dir /storage/dataset/VLM/val_results \
  --judge exact_matching \
  --reuse \
  --verbose
```

### Step 5：结果位置

```
/storage/dataset/VLM/val_results/
└── my-vlm-7b/
    └── {eval_id}/
        ├── MyRobotBench.xlsx          # 推理结果
        └── MyRobotBench_bbox_acc.csv  # 评测指标（由 evaluate() 写出）
```

---

## 五、和你们现有脚本的对应关系


| 脚本                                       | 用途                                                |
| ---------------------------------------- | ------------------------------------------------- |
| `run_dataset.sh`                         | 跑 EmbSpatial / ERQA 等已有 benchmark + DashScope API |
| `run_prepared_custom_datasets.sh`        | 跑 Where2Place / RefSpatial / ShareRobot 三个自定义集    |
| `run_prepared_custom_thinking_models.sh` | 批量跑 8B / 30B thinking 模型                          |


自定义数据集跑法（已有）：

```35:48:/storage/code/xxx/VLMEvalKit/run_prepared_custom_datasets.sh
python run.py \
  --api-mode \
  --data Where2Place RefSpatial-Expand-Bench ShareRobot-Affordance \
  --model "$MODEL" \
  --base-url "$BASE_URL" \
  ...
  --judge exact_matching \
  --reuse \
  --verbose
```

---

## 六、决策树：你该怎么选

```
加数据集
├── 只要看模型输出，不算分 → 只放 TSV，用 CustomVQADataset
├── 要自定义指标（点/bbox/IoU等） → 写 Dataset 类 + 注册（像 embodied_custom.py）
└── 要自动下载 + 官方指标 → 写完整 benchmark 类（像 erqabench.py）

加模型
├── 远程 OpenAI 兼容 API → --base-url + --model（最简单）
├── 固定 endpoint，常复用 → 注册到 config.py api_models
├── 本地 GPU + vLLM → 注册到 config.py qwen3vl_series，不用 --api-mode
└── 特殊 prompt/payload → 写 adapter + --custom-prompt
```

---

## 七、常见坑

1. `**LMUData` 环境变量**：必须指向 TSV 目录，否则 `load_data` 找不到文件。
2. **数据集名大小写**：`--data Where2Place` 必须和 `DATASET_URL` 的 key 完全一致。
3. **API 模式只支持单模型**：`--model` 不能传多个。
4. `**--custom-prompt` 必须在 registry 里**：否则会 assert 失败。
5. **judge 选择**：自定义 spatial 任务一般用 `--judge exact_matching`；需要 LLM 判分的才用 `qwen-plus` / `gpt-4o-mini`。
6. `**--reuse`**：断点续跑，不会重跑已有 prediction。
7. **图片路径**：TSV 里建议用绝对路径，或在 `meta_only` 模式下确保相对路径能解析。

---

