
from pathlib import Path


class ProjectPaths:
    """Centralized project path management."""

    ROOT_DIR = Path(__file__).resolve().parents[2]

    CONFIG_DIR = ROOT_DIR / "config"
    DATA_DIR = ROOT_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"

    MODELS_DIR = ROOT_DIR / "models"
    ARTIFACTS_DIR = ROOT_DIR / "artifacts"
    PLOTS_DIR = ARTIFACTS_DIR / "plots"
    REPORTS_DIR = ARTIFACTS_DIR / "reports"

    LOGS_DIR = ROOT_DIR / "logs"

    @classmethod
    def create_directories(cls) -> None:
        """Create required runtime directories."""

        directories = [
            cls.RAW_DATA_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.MODELS_DIR,
            cls.PLOTS_DIR,
            cls.REPORTS_DIR,
            cls.LOGS_DIR,
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def resolve(cls, path: str | Path) -> Path:
        """Resolve a path relative to the project root."""

        candidate = Path(path)

        if candidate.is_absolute():
            return candidate

        return (cls.ROOT_DIR / candidate).resolve()
