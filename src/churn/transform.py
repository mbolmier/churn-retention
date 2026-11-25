"""Run the dbt project (cleaning, cutoffs, features, labels) on a DuckDB warehouse.

Usage:
    uv run python -m churn.transform                 # dbt build: models + tests
    uv run python -m churn.transform run -s marts    # any dbt arguments
"""

import json
import os
import sys
from pathlib import Path

from dbt.cli.main import dbtRunner, dbtRunnerResult

from churn import config


def run_dbt(
    args: list[str],
    warehouse: Path = config.WAREHOUSE_PATH,
    dbt_vars: dict | None = None,
    work_dir: Path | None = None,
) -> dbtRunnerResult:
    """Invoke dbt in-process. Raises if any model or test fails.

    ``work_dir`` redirects dbt's target and log folders (used by tests to keep runs
    isolated from each other and from the repository).
    """
    cli = [*args, "--project-dir", str(config.DBT_DIR), "--profiles-dir", str(config.DBT_DIR)]
    if dbt_vars:
        cli += ["--vars", json.dumps(dbt_vars)]
    if work_dir:
        cli += ["--target-path", str(work_dir / "target"), "--log-path", str(work_dir / "logs")]

    previous = os.environ.get("CHURN_WAREHOUSE")
    os.environ["CHURN_WAREHOUSE"] = str(warehouse)
    try:
        result = dbtRunner().invoke(cli)
    finally:
        if previous is None:
            os.environ.pop("CHURN_WAREHOUSE", None)
        else:
            os.environ["CHURN_WAREHOUSE"] = previous

    if not result.success:
        raise RuntimeError(f"dbt {' '.join(args)} failed: {result.exception or 'see output'}")
    return result


def main() -> None:
    run_dbt(sys.argv[1:] or ["build"])


if __name__ == "__main__":
    main()
