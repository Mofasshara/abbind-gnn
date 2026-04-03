"""Domain-specific exceptions for AbBind-GNN."""


class AbBindError(Exception):
    """Base exception for all AbBind-GNN errors."""


class EmbeddingError(AbBindError):
    """Raised when sequence embedding fails."""


class GraphConstructionError(AbBindError):
    """Raised when graph cannot be built from structure/sequence."""


class StructurePredictionError(AbBindError):
    """Raised when ESMFold or structure prediction fails."""


class DesignLoopError(AbBindError):
    """Raised when the iterative design loop encounters an unrecoverable error."""


class DataError(AbBindError):
    """Raised when data loading or processing fails."""


class ModelNotFoundError(AbBindError):
    """Raised when a model checkpoint cannot be located."""
