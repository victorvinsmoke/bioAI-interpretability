"""CPU-first, protocol-governed framework for biological AI mechanistic interpretability."""

from bioai_interp.env import EnvironmentReport, configure_headless_env, detect_environment
from bioai_interp.protocol import ProtocolIntegrityResult, verify_protocol_integrity
from bioai_interp.verifier import VerificationReport, verify_case_study

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "EnvironmentReport",
    "ProtocolIntegrityResult",
    "VerificationReport",
    "configure_headless_env",
    "detect_environment",
    "verify_case_study",
    "verify_protocol_integrity",
]
