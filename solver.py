"""
Ralph Wiggum Kaggle Solver - Iterative LangChain-based problem solver
"""

from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from pathlib import Path
import json
from datetime import datetime


class KaggleSolver:
    """Iterative Kaggle problem solver using LangChain and Ollama."""
    
    def __init__(self, competition_name: str, model: str = "qwen3-coder:30b", base_url: str = "http://localhost:11434"):
        """
        Initialize the Kaggle solver.
        
        Args:
            competition_name: Name of the Kaggle competition
            model: Ollama model to use (default: qwen3-coder:30b)
            base_url: Ollama API base URL (default: http://localhost:11434)
        """
        self.competition_name = competition_name
        self.data_dir = Path('data') / competition_name
        self.iterations_dir = Path('iterations') / competition_name
        self.iterations_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize LangChain components
        self.llm = ChatOllama(
            model=model,
            base_url=base_url,
            temperature=0.7,
            num_predict=4096
        )
        
        self.iteration_count = 0
        self.max_iterations = 50
        self.completion_marker = "<KAGGLE_SOLUTION_COMPLETE>"
        
    def _get_data_summary(self) -> str:
        """Summarize available data files and their basic info."""
        if not self.data_dir.exists():
            return "Data directory not found. Please download data first."
        
        summary = f"Data files in {self.competition_name}:\n"
        try:
            import pandas as pd
            for file in self.data_dir.glob("*.csv"):
                df = pd.read_csv(file)
                summary += f"\n- {file.name}: Shape {df.shape}, Columns: {list(df.columns)[:5]}...\n"
        except Exception as e:
            summary += f"Could not read CSV files: {e}\n"
            for file in self.data_dir.glob("*"):
                summary += f"- {file.name}\n"
        
        return summary
    
    def _get_iteration_context(self) -> str:
        """Get context from previous iterations."""
        iteration_files = sorted(self.iterations_dir.glob("iteration_*.json"))
        
        if not iteration_files:
            return "This is the first iteration."
        
        # Get the last iteration
        last_iteration = iteration_files[-1]
        with open(last_iteration) as f:
            last_data = json.load(f)
        
        context = f"Previous iteration ({last_iteration.name}):\n"
        context += f"- Approach: {last_data.get('approach', 'N/A')[:200]}...\n"
        context += f"- Results: {last_data.get('results', 'N/A')[:200]}...\n"
        context += f"- Issues: {last_data.get('issues', 'None')}\n"
        
        return context
    
    def solve_iteration(self, task_description: str) -> dict:
        """
        Run one iteration of the solver.
        
        Args:
            task_description: Description of what to solve
            
        Returns:
            Dictionary with approach, code, results, and issues
        """
        self.iteration_count += 1
        
        prompt_template = PromptTemplate(
            input_variables=["task", "data_summary", "iteration_context", "iteration_num"],
            partial_variables={"max_iterations": self.max_iterations, "completion_marker": self.completion_marker},
            template="""You are an expert Kaggle competitor solving a competition problem.

Competition: {task}

Available Data:
{data_summary}

Previous Iteration Context:
{iteration_context}

Current Iteration: {iteration_num}/{max_iterations}

Your task:
1. Analyze the problem and available data
2. Design an approach to improve or solve it
3. Write Python code (using pandas, scikit-learn, etc.) to implement your approach
4. Describe any issues encountered and how you addressed them
5. When the solution is complete and tested, output: {completion_marker}

Provide your response in this format:
APPROACH:
[Your detailed approach]

CODE:
[Your Python code implementation]

RESULTS:
[Results from running the code, improvements made]

ISSUES:
[Any problems encountered, or "None" if everything worked]

STATUS:
[Either "IN_PROGRESS" or the completion marker when done]"""
        )
        
        data_summary = self._get_data_summary()
        iteration_context = self._get_iteration_context()
        
        # Create LCEL chain: prompt | llm
        chain = prompt_template | self.llm
        
        # Invoke the chain with input variables
        response = chain.invoke({
            "task": task_description,
            "data_summary": data_summary,
            "iteration_context": iteration_context,
            "iteration_num": self.iteration_count
        })
        
        # Extract text from response object
        response_text = response.content if hasattr(response, 'content') else str(response)
        
        # Parse response
        result = self._parse_response(response_text)
        result['iteration'] = self.iteration_count
        result['timestamp'] = datetime.now().isoformat()
        
        # Save iteration
        iteration_file = self.iterations_dir / f"iteration_{self.iteration_count:03d}.json"
        with open(iteration_file, 'w') as f:
            json.dump(result, f, indent=2)
        
        return result
    
    def _parse_response(self, response: str) -> dict:
        """Parse the LLM response into structured format."""
        result = {
            'approach': '',
            'code': '',
            'results': '',
            'issues': '',
            'status': 'IN_PROGRESS'
        }
        
        sections = {
            'APPROACH:': 'approach',
            'CODE:': 'code',
            'RESULTS:': 'results',
            'ISSUES:': 'issues',
            'STATUS:': 'status'
        }
        
        current_section = None
        lines = []
        
        for line in response.split('\n'):
            # Check if this line starts a new section
            found_section = False
            for marker, key in sections.items():
                if line.strip().startswith(marker):
                    if current_section and lines:
                        result[current_section] = '\n'.join(lines).strip()
                    current_section = key
                    lines = []
                    found_section = True
                    break
            
            if not found_section and current_section:
                lines.append(line)
        
        # Add the last section
        if current_section and lines:
            result[current_section] = '\n'.join(lines).strip()
        
        # Check if complete
        if self.completion_marker in response:
            result['status'] = 'COMPLETE'
        
        return result
    
    def run_loop(self, task_description: str, max_iterations: int = None):
        """
        Run the Ralph Wiggum loop for solving the Kaggle problem.
        
        Args:
            task_description: Description of the task to solve
            max_iterations: Maximum iterations (default: 50)
        """
        if max_iterations:
            self.max_iterations = max_iterations
        
        print(f"\n🎯 Starting Ralph Loop for: {self.competition_name}")
        print(f"📋 Task: {task_description[:80]}...")
        print(f"🔄 Max iterations: {self.max_iterations}\n")
        
        while self.iteration_count < self.max_iterations:
            print(f"⏳ Running iteration {self.iteration_count + 1}/{self.max_iterations}...")
            
            result = self.solve_iteration(task_description)
            
            print(f"✓ Iteration {self.iteration_count} complete")
            print(f"  Status: {result['status']}")
            if result['issues'] and result['issues'].lower() != 'none':
                print(f"  Issues: {result['issues'][:100]}...")
            
            if result['status'] == 'COMPLETE':
                print(f"\n🎉 Solution complete after {self.iteration_count} iterations!")
                return result
            
            print()
        
        print(f"\n⚠️  Reached max iterations ({self.max_iterations}) without completion.")
        return result
