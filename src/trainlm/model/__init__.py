from .compatibility import (
    ModelCompatibilityExplanation,
    SupportLevel,
    explain_huggingface_compatibility,
)
from .attention import (
    AttentionKind,
    AttentionLayout,
    ProjectionKind,
    detect_attention_layout,
)
from .block import (
    BlockLayout,
    MlpKind,
    NormKind,
    ResidualKind,
    detect_block_layout,
)
from .dispatch import (
    BatchDispatch,
    ForwardBatchDispatcher,
    ForwardSignature,
    ForwardSignatureError,
    dispatch_model_batch,
)
from .huggingface import (
    HuggingFaceCausalLMProvider,
    HuggingFaceModelMetadata,
    LoadedCausalLM,
    load_huggingface_causal_lm,
)
from .outputs import CausalLMOutput, normalize_causal_lm_output
from .position import PositionKind, PositionSemantics, detect_position_semantics
from .trainlm import (
    LaughLMLoopForCausalLM,
    LaughLMLoopModel,
    TrainLMForCausalLM,
    TrainLMModel,
    TrainLMPreTrainedModel,
    TrainLMStaticKVCache,
    compute_packed_doc_ids,
)

__all__ = [
    "BatchDispatch",
    "AttentionKind",
    "AttentionLayout",
    "BlockLayout",
    "CausalLMOutput",
    "ForwardBatchDispatcher",
    "ForwardSignature",
    "ForwardSignatureError",
    "HuggingFaceCausalLMProvider",
    "HuggingFaceModelMetadata",
    "LaughLMLoopForCausalLM",
    "LaughLMLoopModel",
    "LoadedCausalLM",
    "ModelCompatibilityExplanation",
    "SupportLevel",
    "TrainLMPreTrainedModel",
    "TrainLMModel",
    "TrainLMForCausalLM",
    "TrainLMStaticKVCache",
    "compute_packed_doc_ids",
    "dispatch_model_batch",
    "explain_huggingface_compatibility",
    "load_huggingface_causal_lm",
    "normalize_causal_lm_output",
    "ProjectionKind",
    "MlpKind",
    "NormKind",
    "ResidualKind",
    "detect_block_layout",
    "detect_attention_layout",
    "PositionKind",
    "PositionSemantics",
    "detect_position_semantics",
]
