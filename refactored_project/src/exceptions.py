class SudokuPipelineError(Exception):
    """Base class for exceptions in the Sudoku pipeline."""


class GridNotFoundError(SudokuPipelineError):
    """Raised when the Sudoku grid cannot be detected in the image."""


class PerspectiveTransformError(SudokuPipelineError):
    """Raised when the perspective warp fails."""


class InvalidBoardError(SudokuPipelineError):
    """Raised when a Sudoku board has invalid dimensions or values."""


class UnsolvableSudokuError(SudokuPipelineError):
    """Raised when the Sudoku solver cannot find a solution."""
