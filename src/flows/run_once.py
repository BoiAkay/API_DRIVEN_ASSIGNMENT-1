"""Run the flow one time right now, without a schedule (Member 1).

Use this to check changes quickly:  python -m src.flows.run_once
"""
from src.flows.pipeline_flow import pipeline

if __name__ == "__main__":
    print("Finished run:", pipeline())
