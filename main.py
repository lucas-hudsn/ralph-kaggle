from kaggle.api.kaggle_api_extended import KaggleApi
import os
import zipfile
from pathlib import Path
import typer
from solver import KaggleSolver

# Define the competition name and download path
download_path = Path('data')


def download_competition_data(competition_name: str):
    """
    Download data from a Kaggle competition.
    
    Args:
        competition_name: Name of the Kaggle competition
    """
    api = KaggleApi()
    api.authenticate()
    download_directory = download_path / competition_name
    
    # Create the directory if it doesn't exist
    if not os.path.exists(download_path):
        os.makedirs(download_path)

    print(f"Downloading competition '{competition_name}' data to {download_path}...")

    # Download all files from the competition
    api.competition_download_files(competition_name, path=download_path)
    
    # Extract zip file
    zip_file = str(download_directory) + ".zip"
    if os.path.exists(zip_file):
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall(download_directory)
        print("Download complete and files extracted.")
        print(f"Files available in {download_directory}: {os.listdir(download_directory)}")
    else:
        print(f"Warning: Could not find zip file at {zip_file}")


def solve_kaggle_problem(
    competition_name: str,
    task_description: str = None,
    max_iterations: int = 50,
    download: bool = False
):
    """
    Run the Ralph Wiggum loop to solve a Kaggle problem.
    
    Args:
        competition_name: Name of the Kaggle competition
        task_description: Detailed description of what to solve
        max_iterations: Maximum iterations for the loop
        download: Whether to download data first
    """
    # Download data if requested
    if download:
        download_competition_data(competition_name)
    
    # Use default task description if none provided
    if not task_description:
        task_description = f"""
Solve the Kaggle competition '{competition_name}'.

Your goal:
1. Explore and understand the dataset
2. Create meaningful features from the data
3. Train machine learning models to make predictions
4. Evaluate and improve model performance
5. When you have a working solution with good performance, output: <KAGGLE_SOLUTION_COMPLETE>

After each iteration, save your work and describe what you've learned and what issues you've encountered.
Include code snippets and test results.
"""
    
    # Initialize and run the solver
    solver = KaggleSolver(competition_name)
    result = solver.run_loop(task_description, max_iterations=max_iterations)
    
    print(f"\n{'='*60}")
    print(f"Final Status: {result['status']}")
    print(f"{'='*60}")
    
    if result['approach']:
        print(f"\nApproach Summary:\n{result['approach'][:500]}...")
    
    if result['issues'] and result['issues'].lower() != 'none':
        print(f"\nFinal Issues:\n{result['issues'][:500]}...")


def main():
    """Main CLI for Ralph Kaggle Solver."""
    app = typer.Typer(help="Ralph Wiggum loop for solving Kaggle problems")
    
    @app.command()
    def download(competition_name: str = typer.Argument(..., help="Kaggle competition name")):
        """Download data for a Kaggle competition."""
        download_competition_data(competition_name)
    
    @app.command()
    def solve(
        competition_name: str = typer.Argument(..., help="Kaggle competition name"),
        task: str = typer.Option(None, "--task", "-t", help="Task description"),
        iterations: int = typer.Option(50, "--iterations", "-i", help="Max iterations"),
        download_first: bool = typer.Option(False, "--download", "-d", help="Download data first")
    ):
        """Run Ralph loop to solve a Kaggle problem."""
        solve_kaggle_problem(
            competition_name,
            task_description=task,
            max_iterations=iterations,
            download=download_first
        )
    
    app()


if __name__ == "__main__":
    main()

