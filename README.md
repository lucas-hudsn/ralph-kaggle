# Ralph Kaggle Solver

A Ralph Wiggum-style iterative loop for solving Kaggle competitions using LangChain and Qwen3-Coder via Ollama.

## What is Ralph?

Ralph is an iterative development methodology that uses a self-referential feedback loop. The AI agent:
1. Works on the task
2. Tries to exit (complete)
3. The loop blocks the exit
4. Feeds the same prompt back with updated context
5. Repeats until completion

This approach is perfect for Kaggle competitions where solutions improve through iteration, testing, and refinement.

## Setup

### 1. Install Ollama

Download and install Ollama from https://ollama.ai. Make sure it's running on your system.

### 2. Pull the Qwen2.5-Coder Model

```bash
ollama pull qwen2.5-coder:30b
```

This will download the 30B parameter Qwen2.5-Coder model (approximately 20GB).

### 3. Start Ollama (if not already running)

```bash
ollama serve
```

Ollama will be available at `http://localhost:11434` by default.

### 4. Install Python Dependencies

```bash
pip install -e .
```

Or manually:

```bash
pip install langchain langchain-ollama python-dotenv pandas scikit-learn kaggle typer
```

### 5. Configure Kaggle Credentials

Set up Kaggle credentials:
- Download your `kaggle.json` from https://www.kaggle.com/settings/account
- Place it in `~/.kaggle/kaggle.json`
- Run: `chmod 600 ~/.kaggle/kaggle.json`

### 6. (Optional) Configure Environment

Copy `.env.example` to `.env` and customize if needed:
```bash
cp .env.example .env
```

You can override the Ollama URL and model name if running on a different host or using a different model.

## Usage

### Download Competition Data

```bash
python main.py download house-prices-advanced-regression-techniques
```

### Run the Ralph Loop to Solve a Problem

```bash
# With default task description
python main.py solve house-prices-advanced-regression-techniques

# With custom task description
python main.py solve house-prices-advanced-regression-techniques \
  --task "Predict house prices. Create features, train models, achieve RMSE < 0.15 on test set."

# With iteration limit
python main.py solve house-prices-advanced-regression-techniques --iterations 20

# Download data first, then solve
python main.py solve house-prices-advanced-regression-techniques --download
```

### Command Line Options

- `competition_name`: Name of the Kaggle competition (required)
- `--task, -t`: Custom task description (optional)
- `--iterations, -i`: Maximum iterations (default: 50)
- `--download, -d`: Download data before solving (flag)

## How It Works

1. **Initialization**: The solver loads competition data and sets up LangChain with Ollama (Qwen3-Coder)
2. **Iteration Loop**: For each iteration (up to max):
   - Qwen3-Coder analyzes the data and previous iteration results
   - Designs an approach to improve the solution
   - Writes and tests code
   - Reports results and issues
   - Saves iteration data as JSON

3. **Context Persistence**: Each iteration:
   - Reads all previous iteration files
   - Provides summaries to Qwen2.5-Coder
   - Allows Qwen to learn from past attempts

4. **Completion**: Loop ends when:
   - Qwen outputs `<KAGGLE_SOLUTION_COMPLETE>`
   - OR max iterations is reached

## Output Structure

Results are saved in `iterations/{competition_name}/`:

```
iterations/
└── house-prices-advanced-regression-techniques/
    ├── iteration_001.json
    ├── iteration_002.json
    ├── iteration_003.json
    └── ...
```

Each JSON file contains:
- `approach`: Strategy for that iteration
- `code`: Python code implemented
- `results`: Output and performance metrics
- `issues`: Problems encountered
- `status`: "IN_PROGRESS" or "COMPLETE"
- `iteration`: Iteration number
- `timestamp`: When it ran

## Tips for Success

### 1. Clear Completion Criteria
✅ Good:
```
Your goal is to:
1. Achieve RMSE < 0.15 on the test set
2. Create at least 5 new features
3. Try 3 different model types
4. Document the final solution
Output <KAGGLE_SOLUTION_COMPLETE> when done
```

❌ Bad:
```
Solve the Kaggle problem and make it good
```

### 2. Iterative Improvement
- First iteration: Explore and understand data
- Second iteration: Create features and baselines
- Later iterations: Try new models and techniques
- Final iterations: Fine-tune and validate

### 3. Self-Correction
Include instructions for Claude to:
- Run tests after each change
- Compare with previous iterations
- Learn from failures
- Debug and fix issues

### 4. Safety Nets
- Always set `--iterations` to a reasonable limit
- Monitor token usage (early iterations can be expensive)
- Check iteration files periodically

## Example: House Prices Competition

```bash
# Download data
python main.py download house-prices-advanced-regression-techniques

# Run solver with custom task
python main.py solve house-prices-advanced-regression-techniques \
  --task "
  Solve the house prices prediction task:
  1. Load and explore train/test data
  2. Create meaningful features (temporal, structural, location-based)
  3. Train multiple models (Linear Regression, XGBoost, Neural Network)
  4. Ensemble models for better predictions
  5. Achieve RMSE < 0.15 on test set
  6. Output <KAGGLE_SOLUTION_COMPLETE> when RMSE goal is met
  " \
  --iterations 20
```

## Architecture

- **main.py**: CLI entry point with download and solve commands
- **solver.py**: Core `KaggleSolver` class using LangChain
  - Manages iterations and state
  - Parses LLM responses
  - Saves results to JSON

## Requirements

- Python >= 3.11
- Ollama installed and running locally
- Qwen2.5-Coder:30b model (pulled via `ollama pull qwen2.5-coder:30b`)
- LangChain >= 0.1.0
- Kaggle API credentials
- pandas, scikit-learn for data science tasks

## Limitations & Considerations

**Good for:**
- Well-defined competitions with clear metrics
- Tasks requiring iterative refinement
- Exploratory model development
- Feature engineering

**Not suitable for:**
- Real-time submissions (need manual review)
- Complex multi-stage competitions
- Tasks requiring human judgment

## Real-World Results

Similar Ralph loop approaches have achieved:
- Generated working solutions overnight for competitive problems
- Cost-effective problem solving ($297 API cost for $50k project)
- Automated feature engineering and model selection

## Extending the Solver

To customize the solver for your needs:

1. **Custom Ollama Model**:
   ```python
   solver = KaggleSolver(
       "my-competition",
       model="mistral:latest"  # or any other ollama model
   )
   ```

2. **Custom Ollama Host**:
   ```python
   solver = KaggleSolver(
       "my-competition",
       base_url="http://192.168.1.100:11434"
   )
   ```

3. **Custom Completion Marker**:
   ```python
   solver.completion_marker = "SOLUTION_READY"
   ```

4. **Custom Prompts**:
   Edit the `solve_iteration` method's `prompt_template` in `solver.py`

## License

MIT
