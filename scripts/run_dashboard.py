#!/usr/bin/env python3
"""
Script to launch the Streamlit dashboard
"""

import sys
import subprocess
from pathlib import Path
import argparse


def main():
    """Launch the dashboard"""
    parser = argparse.ArgumentParser(description="Launch HMM-Gated BiLSTM Dashboard")
    parser.add_argument("--port", type=int, default=8501, help="Port to run the dashboard on")
    parser.add_argument("--host", type=str, default="localhost", help="Host to bind to")
    args = parser.parse_args()
    
    # Get the dashboard path
    dashboard_path = Path(__file__).parent.parent / "src" / "visualization" / "dashboards" / "streamlit_app.py"
    
    if not dashboard_path.exists():
        print(f"Error: Dashboard not found at {dashboard_path}")
        sys.exit(1)
    
    # Launch streamlit
    cmd = [
        "streamlit", "run",
        str(dashboard_path),
        "--server.port", str(args.port),
        "--server.address", args.host,
        "--browser.gatherUsageStats", "false"
    ]
    
    print(f"Launching dashboard at http://{args.host}:{args.port}")
    subprocess.run(cmd)


if __name__ == "__main__":
    main()
