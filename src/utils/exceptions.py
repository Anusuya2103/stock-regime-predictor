"""Custom exception classes for the project."""


class ProjectException(Exception):
    """Base exception for all project-specific exceptions."""
    
    def __init__(self, message: str, details: dict = None):
        self.message = message
        self.details = details or {}
        super().__init__(self.message)
    
    def __str__(self) -> str:
        if self.details:
            details_str = ", ".join(f"{k}={v}" for k, v in self.details.items())
            return f"{self.message} ({details_str})"
        return self.message


class DataException(ProjectException):
    """Exception raised for data-related errors."""
    pass


class DataCollectionError(DataException):
    """Error during data collection."""
    pass


class DataProcessingError(DataException):
    """Error during data processing."""
    pass


class DataValidationError(DataException):
    """Error during data validation."""
    pass


class ModelException(ProjectException):
    """Exception raised for model-related errors."""
    pass


class ModelTrainingError(ModelException):
    """Error during model training."""
    pass


class ModelInferenceError(ModelException):
    """Error during model inference."""
    pass


class ModelArchitectureError(ModelException):
    """Error in model architecture configuration."""
    pass


class HMMError(ModelException):
    """Error in HMM regime detection."""
    pass


class ConfigurationException(ProjectException):
    """Exception raised for configuration-related errors."""
    pass


class EvaluationException(ProjectException):
    """Exception raised for evaluation-related errors."""
    pass


class EvaluationMetricsError(EvaluationException):
    """Error in evaluation metrics calculation."""
    pass


class BenchmarkError(EvaluationException):
    """Error in benchmark model execution."""
    pass


class VisualizationException(ProjectException):
    """Exception raised for visualization-related errors."""
    pass


class PipelineException(ProjectException):
    """Exception raised for pipeline execution errors."""
    pass


class ValidationException(ProjectException):
    """Exception raised for validation errors."""
    pass