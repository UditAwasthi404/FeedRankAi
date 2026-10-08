from typing import Any, Dict, List
from fastapi import APIRouter, Depends, HTTPException
from feedrankai.app.api.dependencies import get_experiment_manager
from feedrankai.app.models.schemas import ExperimentSummary

router = APIRouter()


@router.get("", response_model=List[ExperimentSummary])
def list_all_experiments(
    manager=Depends(get_experiment_manager)
) -> List[ExperimentSummary]:
    """
    Retrieves metadata summaries of all tracked runs under the experiments directory.
    """
    try:
        experiments_raw = manager.list_experiments()
        summaries = []
        for exp in experiments_raw:
            summaries.append(
                ExperimentSummary(
                    experiment_id=exp["experiment_id"],
                    config=exp["config"],
                    metrics=exp["metrics"]
                )
            )
        return summaries
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve experiments list: {e}")


@router.get("/{experiment_id}", response_model=ExperimentSummary)
def get_experiment_details(
    experiment_id: str,
    manager=Depends(get_experiment_manager)
) -> ExperimentSummary:
    """
    Queries details for a specific experiment run ID.
    """
    try:
        exp = manager.get_experiment(experiment_id)
        return ExperimentSummary(
            experiment_id=exp["experiment_id"],
            config=exp["config"],
            metrics=exp["metrics"]
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to query experiment info: {e}")
