# prompts/prompt_learner_multi_class.py
#
# Multi-class learnable prompt learner for PointAD
# Extends the binary AnomalyCLIP_PromptLearner to support multiple defect types
# Each defect type has its own learnable context vectors optimized during training

import os
from typing import Union, List
from pkg_resources import packaging
import torch
import numpy as np
from AnomalyCLIP_lib.simple_tokenizer import SimpleTokenizer as _Tokenizer
from copy import deepcopy
import torch.nn as nn

_tokenizer = _Tokenizer()


def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[torch.IntTensor, torch.LongTensor]:
    """
    Tokenize input texts.

    Parameters
    ----------
    texts : Union[str, List[str]]
        An input string or a list of input strings to tokenize
    context_length : int
        The context length to use; all CLIP models use 77 as the context length
    truncate: bool
        Whether to truncate the text in case its encoding is longer than the context length

    Returns
    -------
    A two-dimensional tensor containing the resulting tokens, shape = [number of input strings, context_length].
    """
    if isinstance(texts, str):
        texts = [texts]

    sot_token = _tokenizer.encoder["<|startoftext|>"]
    eot_token = _tokenizer.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    else:
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(tokens)] = torch.tensor(tokens)

    return result


def _get_clones(module, N):
    return nn.ModuleList([deepcopy(module) for i in range(N)])


class AnomalyCLIP_PromptLearner_MultiClass(nn.Module):
    """
    Multi-class learnable prompt learner for PointAD.

    Extends the binary AnomalyCLIP_PromptLearner to support multiple defect types.
    Each defect type has its own learnable context vectors optimized during training.

    This is fundamentally different from MultiADS which uses fixed prompt ensembles.
    Here, prompts are learned end-to-end during training.
    """

    def __init__(self, clip_model, design_details, defect_types):
        """
        Args:
            clip_model: CLIP model
            design_details: dict with Prompt_length, learnabel_text_embedding_depth, learnabel_text_embedding_length
            defect_types: list of defect type names e.g. ['good', 'contamination', 'crack', 'hole']
        """
        super().__init__()

        self.defect_types = defect_types
        self.n_classes = len(defect_types)
        self.n_ctx = design_details["Prompt_length"]
        self.text_encoder_n_ctx = design_details["learnabel_text_embedding_length"]

        ctx_init = ""
        dtype = clip_model.transformer.get_cast_dtype()
        ctx_dim = clip_model.ln_final.weight.shape[0]

        # Learnable context vectors for EACH defect type
        # Shape: (n_classes, n_ctx, ctx_dim)
        ctx_vectors = torch.empty(self.n_classes, self.n_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(ctx_vectors, std=0.02)
        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        # Compound prompts for text encoder (same as original)
        self.compound_prompts_depth = design_details["learnabel_text_embedding_depth"]
        self.compound_prompts_text = nn.ParameterList([
            nn.Parameter(torch.empty(self.text_encoder_n_ctx, ctx_dim))
            for _ in range(self.compound_prompts_depth - 1)
        ])
        for single_para in self.compound_prompts_text:
            nn.init.normal_(single_para, std=0.02)

        single_layer = nn.Linear(ctx_dim, 896)
        self.compound_prompt_projections = _get_clones(single_layer, self.compound_prompts_depth - 1)

        # Tokenize class names
        classnames = [name.replace("_", " ") for name in defect_types]
        prompts = []
        for classname in classnames:
            prompts.append(" ".join(["X"] * self.n_ctx) + " " + classname + ".")

        tokenized_prompts = []
        for p in prompts:
            tokenized_prompts.append(tokenize(p))
        tokenized_prompts = torch.cat(tokenized_prompts)

        # Get fixed token embeddings
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])  # CLS token
        self.register_buffer("token_suffix", embedding[:, 1 + self.n_ctx:, :])
        self.register_buffer("tokenized_prompts", tokenized_prompts)

        print(f"MultiClass PromptLearner: {self.n_classes} classes, defects: {defect_types}")

    def forward(self, cls_id=None):
        """
        Generate learnable prompts for all defect types.

        Args:
            cls_id: optional class id for conditional generation (not used in current implementation)

        Returns:
            prompts: (n_classes, seq_len, ctx_dim) - learnable prompts for each defect type
            tokenized_prompts: corresponding tokens
            compound_prompts_text: for text encoder
        """
        ctx = self.ctx  # (n_classes, n_ctx, ctx_dim)
        prefix = self.token_prefix  # (n_classes, 1, ctx_dim)
        suffix = self.token_suffix  # (n_classes, *, ctx_dim)

        # Concatenate: [CLS] + [learnable_ctx] + [classname] + [.]
        prompts = torch.cat([prefix, ctx, suffix], dim=1)

        return prompts, self.tokenized_prompts, self.compound_prompts_text


# Factory function for convenient instantiation
def create_multi_class_prompt_learner(clip_model, design_details, class_name):
    """
    Create prompt learner for specific product class.

    Args:
        clip_model: CLIP model
        design_details: dict with Prompt_length, learnabel_text_embedding_depth, learnabel_text_embedding_length
        class_name: product class name e.g., 'bagel'

    Returns:
        AnomalyCLIP_PromptLearner_MultiClass instance
    """
    # Import here to avoid circular dependency
    from configs.mvtec_3d_defect_types import product_type2defect_type_mvtec_3d

    defect_types = product_type2defect_type_mvtec_3d.get(class_name, ['good'])
    return AnomalyCLIP_PromptLearner_MultiClass(clip_model, design_details, defect_types)
