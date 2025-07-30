# Agent Guidelines for MFIF

## Build & Test Commands
- **Setup**: `uv sync` (preferred) or `pip install -r requirements.txt`
- **Train**: `cd scripts && python train.py` (update data_root path first)
- **Test single script**: `python scripts/<script_name>.py`
- **Inference**: `cd scripts && python inference.py --model <path> --near <path> --far <path>`
- **Jupyter**: `jupyter notebook` or `jupyter lab`

## Code Style
- **Language**: Python 3.12+, PyTorch-based ML project
- **Imports**: Standard library first, third-party, then local imports
- **Naming**: snake_case for functions/variables, PascalCase for classes
- **Types**: Use type hints (`torch.Tensor`, `Tuple`, etc.)
- **Docstrings**: Use for public functions, follow NumPy style
- **Error handling**: Use try/except for file I/O and model operations

## Project Structure
- **scripts/**: Core implementation (model.py, train.py, losses.py, metrics.py, etc.)
- **notebooks/**: Jupyter notebooks for experimentation
- **No tests directory**: Manual testing via script execution

## Key Conventions
- Update `data_root` path in train.py before running
- Model checkpoints saved to `checkpoints/` directory
- Use `torch.device('cuda' if torch.cuda.is_available() else 'cpu')`
- Follow existing loss function patterns in losses.py
- Use tqdm for progress bars in training loops
