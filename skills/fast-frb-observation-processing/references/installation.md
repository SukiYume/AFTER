# Installation and validation

Read this reference when the request is to install AFTER or this skill, or to validate an existing installation.

## Install AFTER

Clone `https://github.com/SukiYume/AFTER.git` when no checkout exists, then follow **Installation** and **Validate the installation** in the repository README; those sections hold the dependency and self-check commands. Persist `DATA_PROCESSING_ROOT` as the absolute path of the repository root so that later sessions find the checkout. Validation-only work uses the existing checkout and environment.

## Install and validate the skill

Copy the complete skill folder, including `agents/`, `references/`, and `scripts/`, when skill installation is requested. Verify the installed `SKILL.md`, `agents/openai.yaml`, the linked references, and the scripts. Run an available skill validator, using `PYTHONUTF8=1` on Windows when needed. If the host lacks that validator, check YAML metadata, reference resolution, and README runtime checks, then report that validation scope.

Read the installed skill directly during the installation task; a new Codex task discovers it, and a restarted app or CLI receives newly persisted environment variables.
