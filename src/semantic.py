# -*- coding: utf-8 -*-
"""语义裁决层：调用本地开源权重模型完成语义判定。

设计边界（对齐赛题合规要求）：
- 特征提取、几何求交、时间换算、检索过滤与排序：确定性算法（本包 src/ 中实现）。
- “这段航迹是什么形态”“哪个选项描述与实际过程一致”“查询里的行为词指哪种模式”：
  由本模块调用的本地模型判定，不由规则表决定。
- 模型缺失/不可用时抛出 LLMSemanticUnavailable，由调用方显式降级并在日志标注，绝不伪造判定结果。
"""
import json, os, re, sys
from pathlib import Path


class LLMSemanticUnavailable(RuntimeError):
    pass


class LocalSemanticJudge:
    """封装 Qwen2.5-Instruct 系列的本地推理。"""

    def __init__(self, model_dir, threads=None):
        self.model_dir = Path(model_dir)
        self._model = None
        self._tok = None
        self._threads = threads

    # ---------- 加载 ----------
    def load(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as e:  # 缺依赖时明确报错
            raise LLMSemanticUnavailable(f"缺少推理依赖: {e}")
        if not (self.model_dir / "config.json").exists():
            raise LLMSemanticUnavailable(f"模型目录不存在或不完整: {self.model_dir}")
        if self._threads:
            torch.set_num_threads(self._threads)
        self._tok = AutoTokenizer.from_pretrained(str(self.model_dir))
        dtype = torch.float32  # CPU 上 fp32 比 bf16 快；有 GPU 时可改 float16/bfloat16
        self._model = AutoModelForCausalLM.from_pretrained(str(self.model_dir), dtype=dtype)
        self._model.eval()

    # ---------- 推理 ----------
    def _chat(self, system, user, max_new_tokens=6):
        import torch
        if self._model is None:
            self.load()
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self._tok([text], return_tensors="pt")
        n_in = ids["input_ids"].shape[1]
        with torch.no_grad():
            out = self._model.generate(**ids, max_new_tokens=max_new_tokens,
                                       do_sample=False, pad_token_id=self._tok.eos_token_id)
        return self._tok.decode(out[0][n_in:], skip_special_tokens=True).strip()

    # ---------- 语义任务 ----------
    def pick_option(self, stage_features, option_text):
        """给定逐段数值特征与四个选项，判定最符合的一项，返回 'A'..'D' 或 None。"""
        sys_p = "你是航迹语义判定器。根据各阶段的数值特征判断哪个选项的标签序列最符合观测，只输出一个字母A/B/C/D。"
        user = (f"各阶段数值特征：\n{stage_features}\n\n候选选项：\n{option_text}\n\n"
                f"哪一项最符合？只输出字母。")
        raw = self._chat(sys_p, user, max_new_tokens=4)
        m = re.search(r"[A-D]", raw)
        return m.group(0) if m else None

    def label_window(self, win_features, candidates):
        """给单个时间窗口在候选标签集合里指定一个标签，返回标签串或 None。"""
        sys_p = "你是航迹语义判定器。只能在给定标签集合里选一个，输出标签原文，不要解释。"
        user = (f"标签集合：{', '.join(candidates)}\n窗口特征：{win_features}\n"
                f"该窗口最符合哪个标签？")
        raw = self._chat(sys_p, user, max_new_tokens=12)
        for c in candidates:
            if c in raw:
                return c
        return None

    def parse_behavior_phrase(self, phrase, vocab):
        """把自然语言行为短语映射到标准标签，返回标签串或 None。"""
        sys_p = "你是航迹语义解析器。只能输出标签集合里的一个标签原文。"
        user = (f"标签集合：{', '.join(vocab)}\n短语：{phrase}\n"
                f"这个短语对应哪个标签？")
        raw = self._chat(sys_p, user, max_new_tokens=12)
        for c in sorted(vocab, key=len, reverse=True):
            if c in raw:
                return c
        return None


def get_judge(model_root, name, threads=None):
    """按配置取一个裁决器实例；未启用或不可用时返回 None。"""
    try:
        j = LocalSemanticJudge(Path(model_root) / name, threads=threads)
        j.load()
        return j
    except LLMSemanticUnavailable as e:
        print(f"[warn] 语义模型不可用，降级为确定性路径：{e}", flush=True)
        return None
