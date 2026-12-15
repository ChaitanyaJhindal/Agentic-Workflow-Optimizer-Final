"""Framework-agnostic canonical WorkflowIR contracts."""

from awo.ir.models import (
    AgentNode,
    DataEdge,
    ExecutionTrace,
    ModelConfig,
    NodeTelemetryStats,
    OptimizationCandidate,
    OptimizationPlan,
    PromptTemplate,
    SpanRecord,
    ToolSpec,
    VerificationReport,
    WorkflowGraph,
    WorkflowStats,
)
from awo.ir.parallel_models import (
    BernsteinConflict,
    IntraNodeParallelOpportunity,
    ParallelismDiagnostics,
    ParallelRateLimitWarning,
    PurityStatus,
    SpeculativeBranchFinding,
)

__all__ = [
    "AgentNode",
    "BernsteinConflict",
    "DataEdge",
    "ExecutionTrace",
    "IntraNodeParallelOpportunity",
    "ModelConfig",
    "NodeTelemetryStats",
    "OptimizationCandidate",
    "OptimizationPlan",
    "ParallelRateLimitWarning",
    "ParallelismDiagnostics",
    "PromptTemplate",
    "PurityStatus",
    "SpanRecord",
    "SpeculativeBranchFinding",
    "ToolSpec",
    "VerificationReport",
    "WorkflowGraph",
    "WorkflowStats",
]
