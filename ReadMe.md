FOr Install Package --

pip install -r requirements.txt


For Run Server --

uvicorn main:app --host 0.0.0.0 --port 3002 --reload

uvicorn main:app --reload --port 8000  --offline run

#On another Terminal and run --

# if not already installed
winget install Ollama.Ollama

# then run it
ollama run mistral     #most Importend 

# maine Local model ka use kiya hai hugging Face se model ko locally Download kiya hai aur use kiya hai . 3 terminal chahiye hai 1st frontend ke liye . 2nd backend ke liye. 3rd Ollama Model ke liye bas .

# virtul env bna kr package installl kro aur uvicorn run kro 

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt