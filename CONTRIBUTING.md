# Contributing to SpeedSentinel

## Welcome

SpeedSentinel is currently led by two researchers and is being developed as a research-first repository. This project is under active academic review — external pull requests will not be merged during this period. Community feedback on methodology, reproducibility, or deployment realism is welcome via Issues.

## Researchers

- Denzel Limbe — Lead researcher, project direction, architecture, and final review
- Stanley Isaac — Co-researcher, documentation, implementation support, and validation support

## Commit Convention

All commits must follow this format:

`type(scope): short description in lowercase`

Supported types:

- `feat` — new code or functionality
- `docs` — markdown files, documentation, comments
- `chore` — setup, config, structure, dependencies
- `test` — test files or validation scripts
- `fix` — bug fixes
- `refactor` — restructuring without behavior change

Rules:

- One commit per file or per logical unit of work
- Never batch unrelated changes into a single commit
- Never commit broken code
- Pull before pushing when collaborating with another person
- Use meaningful commit messages only

Examples:

- `docs(dataset): add full dataset schema and simulation parameters`
- `feat(simulate): implement RidingProfile dataclass with tamper flag`
- `chore(repo): add requirements.txt with pinned dependencies`

Push pattern:

`git push origin main`

## Branch Strategy

- The `main` branch must remain stable at all times.
- Feature branches should use the format `feature/short-description`.
- When collaborating, merge changes through a pull request with at least one review.

## File Naming Conventions

- Python files use `snake_case`, for example `simulate.py` and `preprocess.py`.
- Notebooks use a numbered prefix, for example `01_data_simulation.ipynb`.
- Data files use `snake_case` with descriptive names.
- No file or folder name should contain spaces.

## What Not To Commit

- Raw data files larger than 50 MB
- Jupyter notebook outputs
- API keys, credentials, or personal information
- `__pycache__` directories
- `.ipynb_checkpoints` directories

## Pull Request Template

Use the following template for pull requests:

```md
## What does this PR do?

## Which ROADMAP milestone does it complete?

## Has it been tested?
```
